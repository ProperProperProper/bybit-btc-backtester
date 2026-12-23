#!/usr/bin/env python3
"""
Deep Apple Silicon (MPS) / CUDA / CPU Temporal-Transformer NeuralJEPA trainer
for Bybit BTC Strategy Lab.

Loads closed 30m BTCUSDT candles from bars.sqlite3 (with fallback to the local
backtester /chart endpoint), computes 11 strictly causal market features,
trains a deep 4-layer Causal Transformer + Residual-MLP ContextEncoder with an
EMA TargetEncoder ("EMA(ContextEncoder)") and Residual Predictor using a
chronological 80/20 train/validation split, and writes
`neural_jepa_capability.json` matching `neural-jepa-capability-v1`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_RUNTIME_DIR = (
    Path.home() / "Library" / "Application Support" / "Bybit BTC Strategy Lab"
)


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "none"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_candles_from_sqlite(db_path: Path) -> list[tuple[int, float, float, float, float, float]]:
    if not db_path.exists():
        return []
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        for table in tables:
            q_table = _quote_ident(table)
            cols = {
                r[1].lower(): r[1]
                for r in cur.execute(f"PRAGMA table_info({q_table})").fetchall()
            }
            ts_col = cols.get("ts") or cols.get("timestamp") or cols.get("open_time")
            ohlcv = ("open", "high", "low", "close", "volume")
            if ts_col and all(k in cols for k in ohlcv):
                sel = ", ".join([_quote_ident(ts_col)] + [_quote_ident(cols[k]) for k in ohlcv])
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
                rows = cur.execute(
                    f"SELECT {sel} FROM {q_table}{where_clause} ORDER BY {_quote_ident(ts_col)} ASC",
                    params,
                ).fetchall()
                if not rows and where_clause:
                    rows = cur.execute(
                        f"SELECT {sel} FROM {q_table} ORDER BY {_quote_ident(ts_col)} ASC"
                    ).fetchall()
                if rows:
                    return [
                        (int(ts), float(o), float(h), float(l), float(c), float(v))
                        for ts, o, h, l, c, v in rows
                    ]
    return []


def load_candles_from_bybit(limit_bars: int = 1440) -> list[tuple[int, float, float, float, float, float]]:
    """Fetch up to `limit_bars` (~30 days) of closed 30m BTCUSDT linear candles from Bybit public API."""
    collected: dict[int, tuple[int, float, float, float, float, float]] = {}
    end_ms: int | None = None
    import time
    now_s = int(time.time())
    for _ in range(8):
        if len(collected) >= limit_bars:
            break
        url = "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=30&limit=200"
        if end_ms is not None:
            url += f"&end={end_ms}"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "NeuralJEPA/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = (payload.get("result") or {}).get("list") or []
        if not rows:
            break
        oldest_ms = None
        for r in rows:
            ts_ms = int(r[0])
            ts_s = ts_ms // 1000
            if ts_s + 1800 > now_s:
                continue  # skip still-forming candle
            collected[ts_s] = (ts_s, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
            if oldest_ms is None or ts_ms < oldest_ms:
                oldest_ms = ts_ms
        if oldest_ms is None:
            break
        end_ms = oldest_ms - 1
    return [collected[k] for k in sorted(collected.keys())][-limit_bars:]


def load_candles_from_chart(url: str) -> list[tuple[int, float, float, float, float, float]]:
    if not url:
        return []
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [
        (int(c["ts"]), float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"]))
        for c in payload.get("candles", [])
    ]


def build_causal_dataset(
    candles: list[tuple[int, float, float, float, float, float]]
) -> tuple[list[int], list[list[float]], list[int]]:
    """Build 11 strictly causal features and causal regime labels (0=Compression, 1=Trend, 2=Expansion)."""
    timestamps: list[int] = []
    feats: list[list[float]] = []
    regimes: list[int] = []

    alpha_fast = 2.0 / 13.0
    alpha_slow = 2.0 / 27.0
    ema_fast = 0.0
    ema_slow = 0.0
    atr = 1e-6
    vol_ema = 1.0
    ret_sq_ema = 1e-6
    prev_close = 0.0
    atr_history: list[float] = []

    for i, (ts, o, h, l, c, v) in enumerate(candles):
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and c > 0.0):
            continue
        v = max(v, 0.0) if math.isfinite(v) else 0.0
        if i == 0 or prev_close <= 0.0:
            ema_fast = c
            ema_slow = c
            prev_close = o if o > 0.0 else c
            atr = max(abs(h - l), 1e-6)
            vol_ema = max(math.log1p(v), 1e-3)

        ret1 = math.log(c / prev_close) if prev_close > 0.0 else 0.0
        tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
        atr = (atr * 13.0 + tr) / 14.0
        atr_pct = max(atr / c, 1e-6)
        range_pct = max((h - l) / c, 0.0)
        body_eff = abs(c - o) / max(h - l, 1e-12)
        upper_wick = max(h - max(o, c), 0.0) / max(h - l, 1e-12)
        lower_wick = max(min(o, c) - l, 0.0) / max(h - l, 1e-12)

        ema_fast = alpha_fast * c + (1.0 - alpha_fast) * ema_fast
        ema_slow = alpha_slow * c + (1.0 - alpha_slow) * ema_slow
        ema_slope = (ema_fast - ema_slow) / max(ema_slow, 1e-6)
        price_vs_slow = (c - ema_slow) / max(ema_slow, 1e-6)

        log_vol = math.log1p(v)
        vol_ema = 0.9 * vol_ema + 0.1 * log_vol
        vol_ratio = log_vol / max(vol_ema, 1e-3)

        ret_sq_ema = 0.9 * ret_sq_ema + 0.1 * (ret1 * ret1)
        realized_vol = math.sqrt(max(ret_sq_ema, 1e-12))

        atr_history.append(atr_pct)
        sorted_atr = sorted(atr_history)
        med_atr = sorted_atr[len(sorted_atr) // 2]

        if atr_pct > max(med_atr * 1.45, 0.008):
            reg = 2  # Expansion / High-Vol
        elif abs(ema_slope) > 0.0018:
            reg = 1  # Trend
        else:
            reg = 0  # Compression

        row = [
            ret1,
            range_pct,
            atr_pct,
            body_eff,
            upper_wick,
            lower_wick,
            ema_slope,
            price_vs_slow,
            log_vol,
            vol_ratio,
            realized_vol,
        ]
        if all(math.isfinite(x) for x in row):
            timestamps.append(ts)
            feats.append(row)
            regimes.append(reg)
        prev_close = c

    return timestamps, feats, regimes


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeepTemporalContextEncoder(nn.Module):
    """4-layer Causal Transformer + Residual-MLP JEPA Context Encoder."""

    def __init__(
        self,
        in_dim: int = 11,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        seq_len: int = 16,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.res_proj = nn.Sequential(
            ResidualBlock(d_model, dropout=dropout),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, latent_dim),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        # 3 regime logits: [compression, trend, expansion]
        self.regime_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        # 4 counterfactual heads: [entry, exit, exposure_grid, drawdown]
        self.cf_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        # x: (batch, seq_len, in_dim)
        seq_len = x.shape[1]
        h = self.input_proj(x) + self.pos_emb[:, :seq_len, :]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        h = self.transformer(h, mask=causal_mask)
        # Fuse final token (most recent bar) with mean-pooled temporal summary
        fused = 0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)
        z = self.res_proj(fused)
        unc = self.uncertainty_head(z)
        regime_logits = self.regime_head(z)
        cf = self.cf_head(z)
        return z, unc, regime_logits, cf


class DeepLatentPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z)
        h = self.res2(self.res1(h))
        return self.out_proj(h)


def build_windows(features: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Create strictly causal sliding windows of length `seq_len`: shape (N - seq_len + 1, seq_len, F)."""
    return features.unfold(0, seq_len, 1).permute(0, 2, 1).contiguous()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars-db", type=Path, default=DEFAULT_RUNTIME_DIR / "bars.sqlite3")
    parser.add_argument("--chart-url", type=str, default="http://127.0.0.1:8788/chart")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.epochs <= 0 or args.seq_len < 4:
        print("epochs must be positive and seq_len >= 4", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candles = load_candles_from_sqlite(args.bars_db)
    if len(candles) < 1000:
        try:
            bybit_candles = load_candles_from_bybit(1440)
            if len(bybit_candles) > len(candles):
                candles = bybit_candles
        except Exception as exc:
            print(f"bybit 30d history fetch skipped: {exc}", file=sys.stderr)
    if len(candles) < args.seq_len + 16 and args.chart_url:
        try:
            candles = load_candles_from_chart(args.chart_url)
        except Exception as exc:
            print(f"chart fallback failed: {exc}", file=sys.stderr)

    timestamps, feat_rows, regime_rows = build_causal_dataset(candles)
    if len(feat_rows) < args.seq_len + 16:
        print(f"Need at least {args.seq_len + 16} valid 30m bars, got {len(feat_rows)}", file=sys.stderr)
        return 1

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    print(
        f"Training Deep Temporal-Transformer NeuralJEPA (4L/128d/4H, seq={args.seq_len}) "
        f"on device={device} with {len(feat_rows)} completed 30m bars..."
    )

    raw_features = torch.tensor(feat_rows, dtype=torch.float32, device=device)
    split_idx = max(args.seq_len + 8, int(len(feat_rows) * 0.8))
    if split_idx >= len(feat_rows) - 2:
        split_idx = len(feat_rows) - 2
    mean = raw_features[:split_idx].mean(dim=0, keepdim=True)
    std = raw_features[:split_idx].std(dim=0, keepdim=True).clamp_min(1e-6)
    features = (raw_features - mean) / std
    regimes = torch.tensor(regime_rows, dtype=torch.long, device=device)

    windows = build_windows(features, args.seq_len)  # (W, seq_len, 11)
    # Strictly causal next-bar window prediction: window ending at t -> window ending at t+1
    x_t = windows[:-1]
    x_next = windows[1:]
    end_indices = list(range(args.seq_len - 1, len(feat_rows) - 1))
    y_regime = regimes[args.seq_len - 1 : -1]
    next_ret = raw_features[args.seq_len :, 0]
    cur_atr = raw_features[args.seq_len - 1 : -1, 2]
    cur_abs_ret = raw_features[args.seq_len - 1 : -1, 0].abs()
    cur_range = raw_features[args.seq_len - 1 : -1, 1]
    entry_target = (next_ret > 0.0).float()
    exit_target = (next_ret < 0.0).float()
    exposure_target = (1.0 - (cur_atr * 25.0).clamp(0.0, 1.0))
    dd_target = (cur_abs_ret * 2.0 + cur_range * 0.5).clamp(0.0, 1.0)
    cf_target = torch.stack([entry_target, exit_target, exposure_target, dd_target], dim=-1)

    train_n = max(8, sum(1 for idx in end_indices if idx < split_idx))
    if train_n >= len(x_t) - 2:
        train_n = len(x_t) - 2
    x_tr, x_tr_next, y_tr_reg, cf_tr = x_t[:train_n], x_next[:train_n], y_regime[:train_n], cf_target[:train_n]
    x_va, x_va_next, y_va_reg, cf_va = x_t[train_n:], x_next[train_n:], y_regime[train_n:], cf_target[train_n:]

    context_enc = DeepTemporalContextEncoder(seq_len=args.seq_len).to(device)
    target_enc = DeepTemporalContextEncoder(seq_len=args.seq_len).to(device)
    predictor = DeepLatentPredictor().to(device)

    ckpt_path = args.out_dir / "neural_jepa.pt"
    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            context_enc.load_state_dict(ckpt["context_encoder"])
            target_enc.load_state_dict(ckpt["target_encoder"])
            predictor.load_state_dict(ckpt["predictor"])
            print(f"Warm-started Deep NeuralJEPA from {ckpt_path}")
        except Exception as exc:
            print(f"Starting fresh Deep NeuralJEPA (previous checkpoint incompatible: {exc})")
            target_enc.load_state_dict(context_enc.state_dict())
    else:
        target_enc.load_state_dict(context_enc.state_dict())

    for p in target_enc.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        list(context_enc.parameters()) + list(predictor.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    ema_decay = 0.995

    best_val_loss = float("inf")
    best_state = None
    last_train_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        context_enc.train()
        predictor.train()
        z_t, unc, reg_logits, cf = context_enc(x_tr)
        z_pred = F.normalize(predictor(z_t), dim=-1)
        with torch.no_grad():
            z_target, _, _, _ = target_enc(x_tr_next)
            z_target = F.normalize(z_target, dim=-1)

        jepa_loss = F.smooth_l1_loss(z_pred, z_target)
        var_loss = F.relu(0.1 - z_pred.std(dim=0, unbiased=False)).mean()
        reg_loss = F.cross_entropy(reg_logits, y_tr_reg)
        cf_loss = F.mse_loss(cf, cf_tr)
        pred_err = (z_pred.detach() - z_target).abs().mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        unc_loss = F.mse_loss(unc, pred_err)

        loss = jepa_loss + 0.1 * var_loss + 0.25 * reg_loss + 0.25 * cf_loss + 0.25 * unc_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(context_enc.parameters()) + list(predictor.parameters()), max_norm=1.0
        )
        opt.step()
        sched.step()
        last_train_loss = float(loss.item())

        with torch.no_grad():
            for p_ctx, p_tgt in zip(context_enc.parameters(), target_enc.parameters()):
                p_tgt.data.mul_(ema_decay).add_(p_ctx.data, alpha=1.0 - ema_decay)

            context_enc.eval()
            predictor.eval()
            zv_t, uv, rv, cfv = context_enc(x_va)
            zv_pred = F.normalize(predictor(zv_t), dim=-1)
            zv_tgt, _, _, _ = target_enc(x_va_next)
            zv_tgt = F.normalize(zv_tgt, dim=-1)
            v_jepa = F.smooth_l1_loss(zv_pred, zv_tgt)
            v_reg = F.cross_entropy(rv, y_va_reg)
            v_cf = F.mse_loss(cfv, cf_va)
            v_err = (zv_pred - zv_tgt).abs().mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
            v_unc = F.mse_loss(uv, v_err)
            val_loss = float((v_jepa + 0.25 * v_reg + 0.25 * v_cf + 0.25 * v_unc).item())

        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                "context_encoder": {k: v.detach().cpu().clone() for k, v in context_enc.state_dict().items()},
                "target_encoder": {k: v.detach().cpu().clone() for k, v in target_enc.state_dict().items()},
                "predictor": {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
            }

        if epoch in (1, max(1, args.epochs // 2), args.epochs):
            print(
                f"  epoch {epoch:02d}/{args.epochs}: train={last_train_loss:.4f} val={val_loss:.4f} (jepa={jepa_loss.item():.4f})"
            )

    if best_state is None:
        print("Validation failed to produce a finite model; keeping existing capability file.", file=sys.stderr)
        return 1

    context_enc.load_state_dict({k: v.to(device) for k, v in best_state["context_encoder"].items()})
    torch.save(best_state, ckpt_path)

    context_enc.eval()
    with torch.no_grad():
        z_last, unc_last, reg_last, cf_last = context_enc(windows[-1:])

    latest_ts = int(timestamps[-1])
    record = {
        "schema_version": "neural-jepa-capability-v1",
        "decision_ts": latest_ts,
        "available_ts": latest_ts,
        "latent_vector": [round(float(v), 6) for v in z_last[0].cpu().tolist()],
        "capabilities": {
            "uncertainty": [round(float(unc_last[0, 0].cpu().item()), 6)],
            "regime_logits": [round(float(v), 6) for v in reg_last[0].cpu().tolist()],
            "counterfactual": {
                "entry": round(float(cf_last[0, 0].cpu().item()), 6),
                "exit": round(float(cf_last[0, 1].cpu().item()), 6),
                "exposure_grid": round(float(cf_last[0, 2].cpu().item()), 6),
                "drawdown": round(float(cf_last[0, 3].cpu().item()), 6),
            },
        },
        "provenance": {
            "source_db_sha256": sha256_file(args.bars_db),
            "encoder": "DeepTemporalTransformerJEPA(4L-128d-4H)",
            "target_encoder": "EMA(DeepTemporalTransformerJEPA)",
            "seq_len": args.seq_len,
            "train_loss": round(last_train_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "train_windows": train_n,
            "val_windows": len(x_va),
        },
    }

    out_path = args.out_dir / "neural_jepa_capability.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (decision_ts={latest_ts}, unc={record['capabilities']['uncertainty'][0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
