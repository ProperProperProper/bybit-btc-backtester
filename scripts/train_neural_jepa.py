#!/usr/bin/env python3
"""
State-of-the-art Apple Silicon (MPS) / CUDA / CPU DeepTemporalTransformerJEPA v2
for Bybit BTC Strategy Lab.

Features:
- 6-Layer Pre-Norm Causal Transformer (d_model=192, nhead=6, seq_len=32)
  with Rotary Positional Embeddings (RoPE) and SwiGLU FFN.
- Multi-timeframe training across 5m, 15m, and 30m BTCUSDT candles from
  bars.sqlite3 with learned timeframe embeddings (5m=0, 15m=1, 30m=2).
- 16 strictly causal market & adaptive candle conviction microstructure features.
- EMA Target Encoder with cosine momentum schedule (0.996 -> 0.999).
- VICReg (Variance + Invariance + Covariance) regularization to prevent collapse.
- Multi-Horizon Latent Predictor predicting future latents at t+1, t+2, t+4.
- Strictly trading-useful heads (combined LONG+SHORT):
  * 4-class regime head (TrendingUp, TrendingDown, MeanReverting, HighVolChop)
    plus backwards-compatible 3-class regime_logits.
  * Candle continuation / conviction head (candle_continuation_prob in [0, 1]).
  * Epistemic uncertainty head calibrated to multi-horizon latent prediction error.
  * Counterfactual risk heads (entry, exit, exposure_grid, drawdown).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_RUNTIME_DIR = (
    Path.home() / "Library" / "Application Support" / "Bybit BTC Strategy Lab"
)
REPO_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

TIMEFRAMES = ("5m", "15m", "30m")
TF_TO_ID = {"5m": 0, "15m": 1, "30m": 2}
TF_TO_MINUTES = {"5m": 5, "15m": 15, "30m": 30}
HORIZONS = (1, 2, 4)
REGIME_4_NAMES = ("TrendingUp", "TrendingDown", "MeanReverting", "HighVolChop")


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


def load_candles_from_sqlite(
    db_path: Path, tf: str = "30m"
) -> list[tuple[int, float, float, float, float, float]]:
    if not db_path.exists():
        return []
    tf_minutes = TF_TO_MINUTES[tf]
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
            o_col = cols.get("open") or cols.get("o")
            h_col = cols.get("high") or cols.get("h")
            l_col = cols.get("low") or cols.get("l")
            c_col = cols.get("close") or cols.get("c")
            v_col = cols.get("volume") or cols.get("v")
            if not (ts_col and o_col and h_col and l_col and c_col and v_col):
                continue

            sel = ", ".join(
                _quote_ident(col) for col in (ts_col, o_col, h_col, l_col, c_col, v_col)
            )
            where_parts: list[str] = []
            params: list[object] = []
            if "symbol" in cols:
                where_parts.append(f"{_quote_ident(cols['symbol'])} = ?")
                params.append("BTCUSDT")
            tf_col = cols.get("tf") or cols.get("timeframe")
            if tf_col:
                where_parts.append(f"{_quote_ident(tf_col)} IN (?, ?)")
                params.extend([tf, str(tf_minutes)])
            elif "interval_minutes" in cols:
                where_parts.append(f"{_quote_ident(cols['interval_minutes'])} = ?")
                params.append(tf_minutes)

            where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            rows = cur.execute(
                f"SELECT {sel} FROM {q_table}{where_clause} ORDER BY {_quote_ident(ts_col)} ASC",
                params,
            ).fetchall()
            if rows:
                return [
                    (int(ts), float(o), float(h), float(l), float(c), float(v))
                    for ts, o, h, l, c, v in rows
                ]
    return []


def load_candles_from_bybit(
    tf: str = "30m", limit_bars: int = 1000
) -> list[tuple[int, float, float, float, float, float]]:
    """Fetch closed BTCUSDT linear candles from Bybit public API as fallback."""
    tf_minutes = TF_TO_MINUTES[tf]
    interval_sec = tf_minutes * 60
    collected: dict[int, tuple[int, float, float, float, float, float]] = {}
    end_ms: int | None = None
    now_s = int(time.time())
    for _ in range(6):
        if len(collected) >= limit_bars:
            break
        url = (
            f"https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT"
            f"&interval={tf_minutes}&limit=200"
        )
        if end_ms is not None:
            url += f"&end={end_ms}"
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "NeuralJEPA/2.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = (payload.get("result") or {}).get("list") or []
        if not rows:
            break
        oldest_ms = None
        for r in rows:
            ts_ms = int(r[0])
            ts_s = ts_ms // 1000
            if ts_s + interval_sec > now_s:
                continue
            collected[ts_s] = (
                ts_s,
                float(r[1]),
                float(r[2]),
                float(r[3]),
                float(r[4]),
                float(r[5]),
            )
            if oldest_ms is None or ts_ms < oldest_ms:
                oldest_ms = ts_ms
        if oldest_ms is None:
            break
        end_ms = oldest_ms - 1
    return [collected[k] for k in sorted(collected.keys())][-limit_bars:]


def build_causal_dataset(
    candles: list[tuple[int, float, float, float, float, float]]
) -> tuple[list[int], list[list[float]], list[int], list[int], list[float]]:
    """
    Build 16 strictly causal features, 4-class regime labels, 3-class legacy regime
    labels, and directional bar sign (+1/-1/0) for continuation targets.

    4-class regimes:
      0 = TrendingUp
      1 = TrendingDown
      2 = MeanReverting
      3 = HighVolChop
    3-class legacy regimes:
      0 = Compression
      1 = Trend
      2 = Expansion
    """
    timestamps: list[int] = []
    feats: list[list[float]] = []
    regimes_4: list[int] = []
    regimes_3: list[int] = []
    bar_signs: list[float] = []

    alpha_fast = 2.0 / 13.0
    alpha_slow = 2.0 / 27.0
    ema_fast = 0.0
    ema_slow = 0.0
    atr = 1e-6
    vol_ema = 1.0
    raw_vol_ema = 1.0
    ret_sq_ema = 1e-6
    prev_close = 0.0

    closes_hist: list[float] = []
    atr_history: list[float] = []
    conviction_hist: list[float] = []

    for i, (ts, o, h, l, c, v) in enumerate(candles):
        if not (
            math.isfinite(o)
            and math.isfinite(h)
            and math.isfinite(l)
            and math.isfinite(c)
            and c > 0.0
        ):
            continue
        v = max(v, 0.0) if math.isfinite(v) else 0.0
        if i == 0 or prev_close <= 0.0:
            ema_fast = c
            ema_slow = c
            prev_close = o if o > 0.0 else c
            atr = max(abs(h - l), 1e-6)
            vol_ema = max(math.log1p(v), 1e-3)
            raw_vol_ema = max(v, 1e-3)

        ret1 = math.log(c / prev_close) if prev_close > 0.0 else 0.0
        closes_hist.append(c)
        c_3 = closes_hist[-4] if len(closes_hist) >= 4 else prev_close
        ret3 = math.log(c / c_3) if c_3 > 0.0 else 0.0

        tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
        atr = (atr * 13.0 + tr) / 14.0
        atr_pct = max(atr / c, 1e-6)
        bar_range = max(h - l, 1e-12)
        range_pct = max((h - l) / c, 0.0)

        ema_fast = alpha_fast * c + (1.0 - alpha_fast) * ema_fast
        ema_slow = alpha_slow * c + (1.0 - alpha_slow) * ema_slow
        ema_slope = (ema_fast - ema_slow) / max(ema_slow, 1e-6)
        price_vs_slow = (c - ema_slow) / max(ema_slow, 1e-6)

        # Strictly causal 8-bar Kaufman directional efficiency
        if len(closes_hist) >= 9:
            net_move = abs(closes_hist[-1] - closes_hist[-9])
            path_len = sum(
                abs(closes_hist[-k] - closes_hist[-k - 1]) for k in range(1, 9)
            )
            efficiency = net_move / max(path_len, 1e-12)
        else:
            efficiency = abs(c - o) / bar_range

        ret_sq_ema = 0.9 * ret_sq_ema + 0.1 * (ret1 * ret1)
        realized_vol = math.sqrt(max(ret_sq_ema, 1e-12))

        log_vol = math.log1p(v)
        vol_ema = 0.9 * vol_ema + 0.1 * log_vol
        raw_vol_ema = 0.9 * raw_vol_ema + 0.1 * max(v, 1e-3)
        rel_volume = min(v / max(raw_vol_ema, 1e-3), 10.0)

        # Adaptive candle conviction microstructure features
        body_ratio = abs(c - o) / bar_range
        signed_body = (c - o) / bar_range
        clv_strength = ((c - l) - (h - c)) / bar_range  # [-1, 1]
        range_atr = min((h - l) / max(atr, 1e-12), 10.0)
        upper_wick = max(h - max(o, c), 0.0) / bar_range

        raw_conviction = (
            body_ratio
            * abs(clv_strength)
            * min(range_atr, 3.0)
            * min(rel_volume, 3.0)
        )
        conviction_hist.append(raw_conviction)
        window_conv = conviction_hist[-64:]
        conviction_pct = sum(1 for x in window_conv if x <= raw_conviction) / len(
            window_conv
        )

        # Strictly causal regime labels
        atr_history.append(atr_pct)
        recent_atr = atr_history[-256:]
        sorted_atr = sorted(recent_atr)
        med_atr = sorted_atr[len(sorted_atr) // 2]

        is_high_vol = atr_pct > max(med_atr * 1.45, 0.006)
        if is_high_vol and efficiency < 0.35:
            reg4 = 3  # HighVolChop
        elif ema_slope > 0.0012 and efficiency >= 0.25:
            reg4 = 0  # TrendingUp
        elif ema_slope < -0.0012 and efficiency >= 0.25:
            reg4 = 1  # TrendingDown
        elif is_high_vol:
            reg4 = 3  # HighVolChop
        else:
            reg4 = 2  # MeanReverting

        if atr_pct > max(med_atr * 1.45, 0.008):
            reg3 = 2  # Expansion
        elif abs(ema_slope) > 0.0018:
            reg3 = 1  # Trend
        else:
            reg3 = 0  # Compression

        row = [
            ret1,
            ret3,
            range_pct,
            atr_pct,
            ema_slope,
            price_vs_slow,
            efficiency,
            realized_vol,
            log_vol,
            rel_volume,
            body_ratio,
            signed_body,
            clv_strength,
            range_atr,
            upper_wick,
            conviction_pct,
        ]
        if all(math.isfinite(x) for x in row):
            timestamps.append(ts)
            feats.append(row)
            regimes_4.append(reg4)
            regimes_3.append(reg3)
            bar_signs.append(1.0 if c > o else (-1.0 if c < o else 0.0))
        prev_close = c

    return timestamps, feats, regimes_4, regimes_3, bar_signs


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, half_dim)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: (B, nhead, T, head_dim)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos[:, :, : x.shape[2], :]
    s = sin[:, :, : x.shape[2], :]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalRoPESelfAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, nhead, T, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class PreNormRoPETransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalRoPESelfAttention(d_model, nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        # Standard SwiGLU hidden dim ~ 8/3 * d_model, rounded to multiple of 32
        ffn_hidden = int(((d_model * 8) // 3 + 31) // 32 * 32)
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout=dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeepTemporalTransformerJEPA(nn.Module):
    """
    DeepTemporalTransformerJEPA v2:
    6-Layer Pre-Norm Causal Transformer (d_model=192, nhead=6, seq_len=32)
    with RoPE, SwiGLU FFN, learned timeframe embeddings, and trading heads.
    """

    def __init__(
        self,
        in_dim: int = 16,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 6,
        seq_len: int = 32,
        latent_dim: int = 16,
        num_timeframes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.tf_emb = nn.Embedding(num_timeframes, d_model)
        nn.init.normal_(self.tf_emb.weight, std=0.02)

        cos, sin = precompute_rope_freqs(d_model // nhead, seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList(
            [
                PreNormRoPETransformerBlock(d_model, nhead, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.latent_proj = nn.Sequential(
            ResidualBlock(d_model, dropout=dropout),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, latent_dim),
        )

        # Trading-useful heads
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        # 4-class regime: [TrendingUp, TrendingDown, MeanReverting, HighVolChop]
        self.regime_4_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        # Legacy 3-class regime: [Compression, Trend, Expansion]
        self.regime_3_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        # Candle continuation / conviction probability in [0, 1]
        self.continuation_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        # Counterfactual risk heads: [entry, exit, exposure_grid, drawdown]
        self.cf_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor, tf_id: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.tf_emb(tf_id).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        h = self.final_norm(h)
        fused = 0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)
        return self.latent_proj(fused)

    def forward(self, x: torch.Tensor, tf_id: torch.Tensor):
        z = self.encode(x, tf_id)
        unc = self.uncertainty_head(z)
        reg4 = self.regime_4_head(z)
        reg3 = self.regime_3_head(z)
        cont = self.continuation_head(z)
        cf = self.cf_head(z)
        return z, unc, reg4, reg3, cont, cf


class MultiHorizonLatentPredictor(nn.Module):
    """Predicts future latent embeddings at horizons t+1, t+2, t+4."""

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 192,
        num_horizons: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_horizons = num_horizons
        self.latent_dim = latent_dim
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, latent_dim),
                )
                for _ in range(num_horizons)
            ]
        )

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        h = self.res2(self.res1(self.in_proj(z)))
        return [head(h) for head in self.heads]


def vicreg_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    sim_weight: float = 1.0,
    var_weight: float = 0.25,
    cov_weight: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    VICReg (Variance-Invariance-Covariance Regularization) on latent embeddings.
    Returns (total_vicreg_loss, invariance_loss).
    """
    inv_loss = F.smooth_l1_loss(z_pred, z_target)

    # Variance term: keep per-dimension std >= 1.0
    std_pred = torch.sqrt(z_pred.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std_pred).mean()

    # Covariance term: decorrelate off-diagonal latent dimensions
    n, d = z_pred.shape
    z_centered = z_pred - z_pred.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / d

    total = sim_weight * inv_loss + var_weight * var_loss + cov_weight * cov_loss
    return total, inv_loss


def build_windows(features: torch.Tensor, seq_len: int) -> torch.Tensor:
    return features.unfold(0, seq_len, 1).permute(0, 2, 1).contiguous()


def prepare_timeframe_samples(
    tf: str,
    candles: list[tuple[int, float, float, float, float, float]],
    seq_len: int,
) -> dict | None:
    timestamps, feat_rows, reg4_rows, reg3_rows, bar_signs = build_causal_dataset(candles)
    max_h = max(HORIZONS)
    min_needed = seq_len + max_h + 16
    if len(feat_rows) < min_needed:
        return None

    raw_features = torch.tensor(feat_rows, dtype=torch.float32)
    split_idx = max(seq_len + max_h + 8, int(len(feat_rows) * 0.8))
    if split_idx >= len(feat_rows) - max_h - 2:
        split_idx = len(feat_rows) - max_h - 2

    # Strictly causal normalization using train split only
    mean = raw_features[:split_idx].mean(dim=0, keepdim=True)
    std = raw_features[:split_idx].std(dim=0, keepdim=True).clamp_min(1e-6)
    features = ((raw_features - mean) / std).clamp(-8.0, 8.0)

    windows = build_windows(features, seq_len)  # (W, seq_len, 16)
    n_samples = len(windows) - max_h
    if n_samples < 16:
        return None

    x_t = windows[:n_samples]
    x_future = [windows[h : h + n_samples] for h in HORIZONS]
    tf_ids = torch.full((n_samples,), TF_TO_ID[tf], dtype=torch.long)

    # Targets aligned to window end index t = seq_len - 1 .. seq_len - 1 + n_samples - 1
    end_start = seq_len - 1
    end_stop = end_start + n_samples
    y_reg4 = torch.tensor(reg4_rows[end_start:end_stop], dtype=torch.long)
    y_reg3 = torch.tensor(reg3_rows[end_start:end_stop], dtype=torch.long)

    cur_ret = raw_features[end_start:end_stop, 0]
    next_ret = raw_features[end_start + 1 : end_stop + 1, 0]
    cur_range = raw_features[end_start:end_stop, 2]
    cur_atr = raw_features[end_start:end_stop, 3]
    cur_sign = torch.tensor(bar_signs[end_start:end_stop], dtype=torch.float32)

    # Combined LONG+SHORT symmetric candle continuation target
    next_sign = torch.sign(next_ret)
    y_cont = ((cur_sign * next_sign) > 0.0).float().unsqueeze(-1)

    # Combined LONG+SHORT counterfactual targets
    entry_target = (next_ret.abs() > (cur_atr * 0.35)).float()
    exit_target = (
        ((cur_ret * next_ret) < 0.0) & (next_ret.abs() > (cur_atr * 0.25))
    ).float()
    exposure_target = 1.0 - (cur_atr * 25.0).clamp(0.0, 1.0)
    dd_target = (cur_ret.abs() * 2.0 + cur_range * 0.5).clamp(0.0, 1.0)
    cf_target = torch.stack(
        [entry_target, exit_target, exposure_target, dd_target], dim=-1
    )

    end_indices = list(range(end_start, end_stop))
    train_n = max(8, sum(1 for idx in end_indices if idx < split_idx))
    if train_n >= n_samples - 4:
        train_n = n_samples - 4

    return {
        "tf": tf,
        "tf_id": TF_TO_ID[tf],
        "latest_ts": int(timestamps[-1]),
        "latest_window": windows[-1:],  # (1, seq_len, 16)
        "total_bars": len(feat_rows),
        "train_n": train_n,
        "val_n": n_samples - train_n,
        "train": {
            "x": x_t[:train_n],
            "x_future": [xf[:train_n] for xf in x_future],
            "tf_id": tf_ids[:train_n],
            "reg4": y_reg4[:train_n],
            "reg3": y_reg3[:train_n],
            "cont": y_cont[:train_n],
            "cf": cf_target[:train_n],
        },
        "val": {
            "x": x_t[train_n:],
            "x_future": [xf[train_n:] for xf in x_future],
            "tf_id": tf_ids[train_n:],
            "reg4": y_reg4[train_n:],
            "reg3": y_reg3[train_n:],
            "cont": y_cont[train_n:],
            "cf": cf_target[train_n:],
        },
    }


def concat_splits(datasets: list[dict], split: str) -> dict[str, object]:
    return {
        "x": torch.cat([d[split]["x"] for d in datasets], dim=0),
        "x_future": [
            torch.cat([d[split]["x_future"][h_idx] for d in datasets], dim=0)
            for h_idx in range(len(HORIZONS))
        ],
        "tf_id": torch.cat([d[split]["tf_id"] for d in datasets], dim=0),
        "reg4": torch.cat([d[split]["reg4"] for d in datasets], dim=0),
        "reg3": torch.cat([d[split]["reg3"] for d in datasets], dim=0),
        "cont": torch.cat([d[split]["cont"] for d in datasets], dim=0),
        "cf": torch.cat([d[split]["cf"] for d in datasets], dim=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bars-db", type=Path, default=DEFAULT_RUNTIME_DIR / "bars.sqlite3"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--repo-config-dir", type=Path, default=REPO_CONFIG_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=6e-4)
    args = parser.parse_args()

    if args.epochs <= 0 or args.seq_len < 8:
        print("epochs must be positive and seq_len >= 8", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.repo_config_dir.mkdir(parents=True, exist_ok=True)

    tf_datasets: list[dict] = []
    for tf in TIMEFRAMES:
        candles = load_candles_from_sqlite(args.bars_db, tf=tf)
        if len(candles) < args.seq_len + max(HORIZONS) + 16:
            try:
                fetched = load_candles_from_bybit(tf=tf, limit_bars=800)
                if len(fetched) > len(candles):
                    candles = fetched
            except Exception as exc:
                print(f"[{tf}] bybit fallback skipped: {exc}", file=sys.stderr)
        ds = prepare_timeframe_samples(tf, candles, args.seq_len)
        if ds is not None:
            tf_datasets.append(ds)
        else:
            print(f"[{tf}] skipped (insufficient bars: {len(candles)})", file=sys.stderr)

    if not tf_datasets:
        print("No timeframe had enough bars to train NeuralJEPA v2.", file=sys.stderr)
        return 1

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    tf_summary = ", ".join(
        f"{d['tf']}={d['train_n']}tr/{d['val_n']}va" for d in tf_datasets
    )
    print(
        f"Training DeepTemporalTransformerJEPA v2 ({args.num_layers}L/{args.d_model}d/{args.nhead}H, "
        f"RoPE+SwiGLU+VICReg, seq={args.seq_len}) on device={device}"
    )
    print(f"Timeframe windows: {tf_summary}")

    train_data = concat_splits(tf_datasets, "train")
    val_data = concat_splits(tf_datasets, "val")
    n_train = train_data["x"].shape[0]
    n_val = val_data["x"].shape[0]

    context_enc = DeepTemporalTransformerJEPA(
        in_dim=16,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        seq_len=args.seq_len,
        latent_dim=16,
        num_timeframes=len(TIMEFRAMES),
    ).to(device)
    target_enc = DeepTemporalTransformerJEPA(
        in_dim=16,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        seq_len=args.seq_len,
        latent_dim=16,
        num_timeframes=len(TIMEFRAMES),
    ).to(device)
    predictor = MultiHorizonLatentPredictor(
        latent_dim=16, hidden_dim=args.d_model, num_horizons=len(HORIZONS)
    ).to(device)

    target_enc.load_state_dict(context_enc.state_dict())
    for p in target_enc.parameters():
        p.requires_grad_(False)
    target_enc.eval()

    opt = torch.optim.AdamW(
        list(context_enc.parameters()) + list(predictor.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    ema_start = 0.996
    ema_end = 0.999

    best_val_loss = float("inf")
    best_state = None
    last_train_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        context_enc.train()
        predictor.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        epoch_jepa = 0.0
        steps = 0

        # Cosine EMA momentum schedule: 0.996 -> 0.999
        progress = (epoch - 1) / max(args.epochs - 1, 1)
        ema_decay = ema_end - 0.5 * (ema_end - ema_start) * (
            1.0 + math.cos(math.pi * progress)
        )

        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            if len(idx) < 4:
                continue
            xb = train_data["x"][idx].to(device)
            tfb = train_data["tf_id"][idx].to(device)
            reg4_b = train_data["reg4"][idx].to(device)
            reg3_b = train_data["reg3"][idx].to(device)
            cont_b = train_data["cont"][idx].to(device)
            cf_b = train_data["cf"][idx].to(device)

            z_t, unc, reg4_logits, reg3_logits, cont_prob, cf = context_enc(xb, tfb)
            z_preds = predictor(z_t)

            jepa_total = torch.tensor(0.0, device=device)
            inv_total = torch.tensor(0.0, device=device)
            err_accum = torch.zeros((len(idx), 1), device=device)

            with torch.no_grad():
                z_targets = [
                    target_enc.encode(
                        train_data["x_future"][h_idx][idx].to(device), tfb
                    )
                    for h_idx in range(len(HORIZONS))
                ]

            for h_idx in range(len(HORIZONS)):
                v_loss, inv_l = vicreg_loss(z_preds[h_idx], z_targets[h_idx])
                jepa_total = jepa_total + v_loss / len(HORIZONS)
                inv_total = inv_total + inv_l / len(HORIZONS)
                err_accum = err_accum + (
                    (z_preds[h_idx].detach() - z_targets[h_idx])
                    .abs()
                    .mean(dim=-1, keepdim=True)
                    / len(HORIZONS)
                )

            pred_err = err_accum.clamp(0.0, 1.0)
            reg4_loss = F.cross_entropy(reg4_logits, reg4_b)
            reg3_loss = F.cross_entropy(reg3_logits, reg3_b)
            cont_loss = F.binary_cross_entropy(cont_prob, cont_b)
            cf_loss = F.mse_loss(cf, cf_b)
            unc_loss = F.mse_loss(unc, pred_err)

            loss = (
                jepa_total
                + 0.25 * reg4_loss
                + 0.15 * reg3_loss
                + 0.25 * cont_loss
                + 0.25 * cf_loss
                + 0.25 * unc_loss
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(context_enc.parameters()) + list(predictor.parameters()),
                max_norm=1.0,
            )
            opt.step()

            with torch.no_grad():
                for p_ctx, p_tgt in zip(
                    context_enc.parameters(), target_enc.parameters()
                ):
                    p_tgt.data.mul_(ema_decay).add_(p_ctx.data, alpha=1.0 - ema_decay)

            epoch_loss += float(loss.item())
            epoch_jepa += float(inv_total.item())
            steps += 1

        sched.step()
        last_train_loss = epoch_loss / max(steps, 1)
        avg_jepa = epoch_jepa / max(steps, 1)

        # Validation
        context_enc.eval()
        predictor.eval()
        with torch.no_grad():
            val_loss_sum = 0.0
            val_steps = 0
            for start in range(0, n_val, args.batch_size):
                end = min(start + args.batch_size, n_val)
                xb = val_data["x"][start:end].to(device)
                tfb = val_data["tf_id"][start:end].to(device)
                reg4_b = val_data["reg4"][start:end].to(device)
                reg3_b = val_data["reg3"][start:end].to(device)
                cont_b = val_data["cont"][start:end].to(device)
                cf_b = val_data["cf"][start:end].to(device)

                zv, uv, r4v, r3v, cv, cfv = context_enc(xb, tfb)
                zv_preds = predictor(zv)
                zv_tgts = [
                    target_enc.encode(
                        val_data["x_future"][h_idx][start:end].to(device), tfb
                    )
                    for h_idx in range(len(HORIZONS))
                ]
                v_jepa = sum(
                    F.smooth_l1_loss(zv_preds[h_idx], zv_tgts[h_idx])
                    for h_idx in range(len(HORIZONS))
                ) / len(HORIZONS)
                v_err = (
                    sum(
                        (zv_preds[h_idx] - zv_tgts[h_idx])
                        .abs()
                        .mean(dim=-1, keepdim=True)
                        for h_idx in range(len(HORIZONS))
                    )
                    / len(HORIZONS)
                ).clamp(0.0, 1.0)
                v_reg4 = F.cross_entropy(r4v, reg4_b)
                v_reg3 = F.cross_entropy(r3v, reg3_b)
                v_cont = F.binary_cross_entropy(cv, cont_b)
                v_cf = F.mse_loss(cfv, cf_b)
                v_unc = F.mse_loss(uv, v_err)
                v_loss = (
                    v_jepa
                    + 0.25 * v_reg4
                    + 0.15 * v_reg3
                    + 0.25 * v_cont
                    + 0.25 * v_cf
                    + 0.25 * v_unc
                )
                val_loss_sum += float(v_loss.item())
                val_steps += 1
            val_loss = val_loss_sum / max(val_steps, 1)

        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                "context_encoder": {
                    k: v.detach().cpu().clone()
                    for k, v in context_enc.state_dict().items()
                },
                "target_encoder": {
                    k: v.detach().cpu().clone()
                    for k, v in target_enc.state_dict().items()
                },
                "predictor": {
                    k: v.detach().cpu().clone()
                    for k, v in predictor.state_dict().items()
                },
                "config": {
                    "arch": "DeepTemporalTransformerJEPA-v2",
                    "in_dim": 16,
                    "d_model": args.d_model,
                    "nhead": args.nhead,
                    "num_layers": args.num_layers,
                    "seq_len": args.seq_len,
                    "latent_dim": 16,
                    "horizons": list(HORIZONS),
                    "timeframes": list(TIMEFRAMES),
                },
            }

        if epoch in (1, max(1, args.epochs // 2), args.epochs):
            print(
                f"  epoch {epoch:02d}/{args.epochs}: train={last_train_loss:.4f} "
                f"val={val_loss:.4f} (jepa_inv={avg_jepa:.4f}, ema={ema_decay:.4f})"
            )

    if best_state is None:
        print("Validation failed to produce a finite model.", file=sys.stderr)
        return 1

    context_enc.load_state_dict(
        {k: v.to(device) for k, v in best_state["context_encoder"].items()}
    )

    # Save checkpoints to both repo config and runtime Application Support dir
    repo_ckpt_path = args.repo_config_dir / "neural_jepa.pt"
    runtime_ckpt_path = args.out_dir / "jepa_checkpoint.pt"
    torch.save(best_state, repo_ckpt_path)
    torch.save(best_state, runtime_ckpt_path)

    # Inference on latest window for each trained timeframe
    context_enc.eval()
    timeframe_capabilities: dict[str, dict] = {}
    primary_ds = next((d for d in tf_datasets if d["tf"] == "30m"), tf_datasets[-1])
    primary_out: dict | None = None

    with torch.no_grad():
        for ds in tf_datasets:
            w = ds["latest_window"].to(device)
            tf_t = torch.tensor([ds["tf_id"]], dtype=torch.long, device=device)
            z_last, unc_last, reg4_last, reg3_last, cont_last, cf_last = context_enc(
                w, tf_t
            )
            reg4_probs = F.softmax(reg4_last[0], dim=-1).cpu().tolist()
            tf_entry = {
                "decision_ts": ds["latest_ts"],
                "latent_vector": [round(float(v), 6) for v in z_last[0].cpu().tolist()],
                "uncertainty": [round(float(unc_last[0, 0].cpu().item()), 6)],
                "regime_logits": [
                    round(float(v), 6) for v in reg3_last[0].cpu().tolist()
                ],
                "regime_4_logits": {
                    name: round(float(val), 6)
                    for name, val in zip(REGIME_4_NAMES, reg4_last[0].cpu().tolist())
                },
                "regime_4_probs": {
                    name: round(float(val), 6)
                    for name, val in zip(REGIME_4_NAMES, reg4_probs)
                },
                "candle_continuation_prob": round(
                    float(cont_last[0, 0].cpu().item()), 6
                ),
                "counterfactual": {
                    "entry": round(float(cf_last[0, 0].cpu().item()), 6),
                    "exit": round(float(cf_last[0, 1].cpu().item()), 6),
                    "exposure_grid": round(float(cf_last[0, 2].cpu().item()), 6),
                    "drawdown": round(float(cf_last[0, 3].cpu().item()), 6),
                },
            }
            timeframe_capabilities[ds["tf"]] = tf_entry
            if ds["tf"] == primary_ds["tf"]:
                primary_out = tf_entry

    assert primary_out is not None
    record = {
        "schema_version": "neural-jepa-capability-v1",
        "decision_ts": primary_out["decision_ts"],
        "available_ts": primary_out["decision_ts"],
        "latent_vector": primary_out["latent_vector"],
        "capabilities": {
            "uncertainty": primary_out["uncertainty"],
            "regime_logits": primary_out["regime_logits"],
            "regime_4_logits": primary_out["regime_4_logits"],
            "regime_4_probs": primary_out["regime_4_probs"],
            "candle_continuation_prob": primary_out["candle_continuation_prob"],
            "counterfactual": primary_out["counterfactual"],
        },
        "timeframe_capabilities": timeframe_capabilities,
        "provenance": {
            "source_db_sha256": sha256_file(args.bars_db),
            "encoder": f"DeepTemporalTransformerJEPA-v2({args.num_layers}L-{args.d_model}d-{args.nhead}H-RoPE-SwiGLU)",
            "target_encoder": "EMA(DeepTemporalTransformerJEPA-v2,0.996->0.999)",
            "predictor": "MultiHorizonLatentPredictor(t+1,t+2,t+4,VICReg)",
            "device": str(device),
            "seq_len": args.seq_len,
            "num_features": 16,
            "train_loss": round(last_train_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "train_windows": int(n_train),
            "val_windows": int(n_val),
            "windows_per_timeframe": {
                d["tf"]: {
                    "bars": d["total_bars"],
                    "train_windows": d["train_n"],
                    "val_windows": d["val_n"],
                }
                for d in tf_datasets
            },
        },
    }

    payload_text = json.dumps(record, indent=2) + "\n"
    runtime_out_path = args.out_dir / "neural_jepa_capability.json"
    repo_out_path = args.repo_config_dir / "neural_jepa_capability.json"
    runtime_out_path.write_text(payload_text, encoding="utf-8")
    repo_out_path.write_text(payload_text, encoding="utf-8")

    print(
        f"Wrote {repo_out_path} and {runtime_out_path} "
        f"(primary_tf={primary_ds['tf']}, decision_ts={record['decision_ts']}, "
        f"unc={record['capabilities']['uncertainty'][0]}, "
        f"cont_prob={record['capabilities']['candle_continuation_prob']})"
    )
    print(f"Saved checkpoints to {repo_ckpt_path} and {runtime_ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
