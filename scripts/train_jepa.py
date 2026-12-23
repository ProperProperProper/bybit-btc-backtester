#!/usr/bin/env python3
"""Train a lightweight 1D/MLP Joint-Embedding Predictive Architecture (JEPA)
on closed 35m candle features (returns, volatility, efficiency, volume).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sqlite3
import urllib.request
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


FEATURE_NAMES = ("returns", "volatility", "efficiency", "volume")


def select_device() -> torch.device:
    """Select MPS on Apple Silicon when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_features_from_ohlcv(rows: Sequence[tuple[float, float, float, float, float]]) -> list[list[float]]:
    """Compute (returns, volatility, efficiency, volume) from (open, high, low, close, volume) rows."""
    features: list[list[float]] = []
    prev_close: float | None = None
    for o, h, l, c, v in rows:
        ret = math.log(c / prev_close) if prev_close and prev_close > 0 and c > 0 else 0.0
        vol = (h - l) / c if c > 0 else 0.0
        eff = abs(c - o) / (h - l) if (h - l) > 1e-12 else 0.0
        log_vol = math.log1p(max(v, 0.0))
        features.append([ret, vol, eff, log_vol])
        prev_close = c
    return features


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_sqlite_features(db_path: Path) -> list[list[float]]:
    """Load closed candle features from bars.sqlite3 or market_cache.sqlite3."""
    if not db_path.exists():
        return []

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        tables = [
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        for table in tables:
            q_table = _quote_ident(table)
            cols = {
                row[1].lower(): row[1]
                for row in cur.execute(f"PRAGMA table_info({q_table})").fetchall()
            }
            if all(k in cols for k in FEATURE_NAMES):
                select_cols = ", ".join(_quote_ident(cols[k]) for k in FEATURE_NAMES)
                rows = cur.execute(f"SELECT {select_cols} FROM {q_table}").fetchall()
                return [[float(x) for x in r] for r in rows]

            ohlcv_keys = ("open", "high", "low", "close", "volume")
            if all(k in cols for k in ohlcv_keys):
                select_cols = ", ".join(_quote_ident(cols[k]) for k in ohlcv_keys)
                where_parts: list[str] = []
                params: list[object] = []
                if "symbol" in cols:
                    where_parts.append(f"{_quote_ident(cols['symbol'])} = ?")
                    params.append("BTCUSDT")
                if "timeframe" in cols:
                    where_parts.append(f"{_quote_ident(cols['timeframe'])} IN (?, ?)")
                    params.extend(["30m", "30"])
                elif "interval_minutes" in cols:
                    where_parts.append(f"{_quote_ident(cols['interval_minutes'])} = ?")
                    params.append(30)
                where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
                order_col = cols.get("timestamp") or cols.get("ts") or cols.get("open_time")
                order_clause = f" ORDER BY {_quote_ident(order_col)} ASC" if order_col else ""
                rows = cur.execute(
                    f"SELECT {select_cols} FROM {q_table}{where_clause}{order_clause}",
                    params,
                ).fetchall()
                if not rows and where_clause:
                    rows = cur.execute(
                        f"SELECT {select_cols} FROM {q_table}{order_clause}"
                    ).fetchall()
                if rows:
                    return _extract_features_from_ohlcv([(float(a), float(b), float(c), float(d), float(e)) for a, b, c, d, e in rows])
    return []


def load_jsonl_features(jsonl_path: Path) -> list[list[float]]:
    """Load candle or strategy feature records from learned_strategies.jsonl."""
    if not jsonl_path.exists():
        return []

    features: list[list[float]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if all(k in rec for k in FEATURE_NAMES):
                features.append([float(rec[k]) for k in FEATURE_NAMES])
            elif "features" in rec and isinstance(rec["features"], dict):
                fdict = rec["features"]
                if all(k in fdict for k in FEATURE_NAMES):
                    features.append([float(fdict[k]) for k in FEATURE_NAMES])
    return features


def load_chart_features(url: str) -> list[list[float]]:
    """Fetch candle JSON from a chart endpoint and compute (returns, volatility, efficiency, volume) features."""
    if not url:
        return []
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    candles = payload.get("candles", [])
    rows = [
        (
            float(c["o"]),
            float(c["h"]),
            float(c["l"]),
            float(c["c"]),
            float(c["v"]),
        )
        for c in candles
    ]
    return _extract_features_from_ohlcv(rows)


class CandleSequenceDataset(Dataset):
    """Sliding-window dataset producing (context_window, target_window) pairs."""

    def __init__(
        self,
        data: torch.Tensor,
        context_len: int,
        target_len: int,
    ) -> None:
        self.data = data
        self.context_len = context_len
        self.target_len = target_len
        self.total_len = context_len + target_len
        if len(data) < self.total_len:
            raise ValueError(
                f"Need at least {self.total_len} rows, got {len(data)}."
            )

    def __len__(self) -> int:
        return len(self.data) - self.total_len + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self.data[idx : idx + self.context_len]
        tgt = self.data[idx + self.context_len : idx + self.total_len]
        return ctx, tgt


class Encoder1DMLP(nn.Module):
    """Lightweight 1D-Conv + MLP encoder for candle feature windows."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 64,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, in_features) -> (batch, in_features, seq_len)
        h = self.conv(x.transpose(1, 2))
        pooled = h.mean(dim=-1)
        return self.proj(pooled)


class LatentPredictor(nn.Module):
    """MLP predictor mapping context latent to predicted target latent."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return self.net(z_ctx)


@torch.no_grad()
def update_ema(target: nn.Module, context: nn.Module, decay: float) -> None:
    """Update target encoder parameters as an exponential moving average of context encoder."""
    for p_tgt, p_ctx in zip(target.parameters(), context.parameters()):
        p_tgt.data.mul_(decay).add_(p_ctx.data, alpha=1.0 - decay)


def train_jepa(args: argparse.Namespace) -> None:
    device = select_device()
    print(f"Using device: {device}")

    raw_features: list[list[float]] = []
    for db_candidate in args.db:
        raw_features.extend(load_sqlite_features(Path(db_candidate)))
    if args.jsonl:
        raw_features.extend(load_jsonl_features(Path(args.jsonl)))
    if not raw_features and args.chart_url:
        raw_features.extend(load_chart_features(args.chart_url))

    raw_features = [row for row in raw_features if all(math.isfinite(x) for x in row)]
    if not raw_features:
        raise RuntimeError(
            "No finite candle features found. Provide a valid --db (bars.sqlite3 / "
            "market_cache.sqlite3), --jsonl (learned_strategies.jsonl), or --chart-url."
        )
    if args.epochs <= 0 or args.batch_size <= 0 or args.context_len <= 0 or args.target_len <= 0:
        raise ValueError("epochs, batch_size, context_len, and target_len must be positive.")
    if not (0.0 <= args.ema_decay < 1.0):
        raise ValueError("ema_decay must be in [0.0, 1.0).")

    tensor_data = torch.tensor(raw_features, dtype=torch.float32)
    split_idx = max(args.context_len + args.target_len, int(len(tensor_data) * 0.8))
    split_idx = min(split_idx, len(tensor_data))
    mean = tensor_data[:split_idx].mean(dim=0, keepdim=True)
    std = tensor_data[:split_idx].std(dim=0, keepdim=True).clamp_min(1e-6)
    norm_data = (tensor_data - mean) / std

    dataset = CandleSequenceDataset(norm_data, args.context_len, args.target_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    context_encoder = Encoder1DMLP(
        in_features=len(FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
    ).to(device)
    target_encoder = copy.deepcopy(context_encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad = False

    predictor = LatentPredictor(
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(context_encoder.parameters()) + list(predictor.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    for epoch in range(1, args.epochs + 1):
        context_encoder.train()
        predictor.train()
        total_loss = 0.0
        steps = 0

        for ctx, tgt in loader:
            ctx = ctx.to(device)
            tgt = tgt.to(device)

            z_ctx = context_encoder(ctx)
            z_pred = F.normalize(predictor(z_ctx), dim=-1)
            with torch.no_grad():
                z_tgt = F.normalize(target_encoder(tgt), dim=-1)

            mse_loss = F.mse_loss(z_pred, z_tgt)
            # Light VICReg-style variance term prevents latent collapse on small datasets.
            var_loss = (
                F.relu(0.1 - z_pred.std(dim=0, unbiased=False)).mean()
                if z_pred.shape[0] > 1
                else torch.tensor(0.0, device=device)
            )
            loss = mse_loss + 0.1 * var_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema(target_encoder, context_encoder, args.ema_decay)

            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} - loss: {avg_loss:.6f}")

    checkpoint = {
        "context_encoder": context_encoder.state_dict(),
        "target_encoder": target_encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "feature_mean": mean.squeeze(0),
        "feature_std": std.squeeze(0),
        "config": vars(args),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    print(f"Saved JEPA checkpoint to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a local PyTorch JEPA on 35m candle features.")
    parser.add_argument(
        "--db",
        nargs="*",
        default=["bars.sqlite3", "market_cache.sqlite3"],
        help="SQLite database paths to read closed 35m candle features from.",
    )
    parser.add_argument(
        "--jsonl",
        default="learned_strategies.jsonl",
        help="Optional JSONL file with candle/strategy features.",
    )
    parser.add_argument(
        "--chart-url",
        default="http://127.0.0.1:8788/chart",
        help="Chart endpoint URL to fetch candle JSON from if DB/JSONL are empty.",
    )
    parser.add_argument("--out", default="jepa_checkpoint.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--context-len", type=int, default=16)
    parser.add_argument("--target-len", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    return parser.parse_args()


if __name__ == "__main__":
    train_jepa(parse_args())
