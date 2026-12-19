"""Causal 5-minute OHLCV + bid/ask spread data pipeline, labeling, and walk-forward splits.

Designed so that ALL feature engineering and sanitization run strictly backward-looking
(causal). Scalers and volatility-regime thresholds are fit strictly on training slices
to eliminate lookahead bias and data leakage.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

FEATURE_NAMES: list[str] = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "vol_12",
    "vol_36",
    "rsi_14",
    "spread_bps",
    "spread_z_36",
    "vol_z_36",
    "candle_body_ratio",
    "upper_wick_ratio",
    "tod_sin",
    "tod_cos",
]


@dataclass(frozen=True)
class Bar5m:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid: float
    ask: float
    minute_of_day: int
    day_of_week: int

    @property
    def spread_bps(self) -> float:
        mid = 0.5 * (self.bid + self.ask)
        if mid <= 0.0 or not math.isfinite(mid):
            return 0.0
        raw = ((self.ask - self.bid) / mid) * 10_000.0
        return max(0.0, raw) if math.isfinite(raw) else 0.0


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_idx: list[int]
    val_idx: list[int]
    embargo_idx: list[int]
    regime_thresholds: tuple[float, float]  # (low_vol_cut, crisis_cut) fit on train only
    train_regimes: list[str]
    val_regimes: list[str]


@dataclass
class PreparedDataset:
    symbol: str
    asset_class: str
    feature_names: list[str]
    timestamps: list[str]
    X: list[list[float]]              # strictly causal feature matrix
    y_dir: list[int]                  # 1 = net profitable long, 0 = flat/short cost-adjusted
    y_fwd_ret_net: list[float]        # cost-adjusted triple-barrier or horizon return (label)
    bar_return_1: list[float]         # 1-bar next return close[t+1]/close[t] - 1 (execution PnL)
    spread_bps: list[float]           # bar spread in bps at bar t
    rolling_vol: list[float]          # causal volatility used for regime tagging
    can_enter: list[bool]             # session-close guard (blocks entries < 2h before close)
    horizon_bars: int
    sanitized_count: int


def generate_synthetic_5m_bars(
    n_bars: int = 3600,
    seed: int = 42,
    symbol: str = "QQQ",
    asset_class: str = "equities",
) -> list[Bar5m]:
    """Generate realistic synthetic 5m OHLCV + bid/ask spread bars across 3 volatility regimes.

    Regimes cycled deterministically:
      - low_vol_trend: smooth drift with tight spread (~1.5 bps)
      - high_vol_chop: elevated mean-reverting volatility with wider spread (~4.0 bps)
      - crisis_spike:  sharp liquidation shocks & wide liquidity spreads (~10–18 bps)
    """
    rng = random.Random(seed)
    bars: list[Bar5m] = []
    price = 400.0
    dt = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)  # 09:30 ET

    # Inject mild, learnable causal autocorrelation structure in low-vol and crisis regimes
    prev_ret = 0.0
    for i in range(n_bars):
        cycle_pos = (i % 900) / 900.0
        if cycle_pos < 0.45:
            # Low-vol trend (gentle momentum)
            sigma = 0.0012
            drift = 0.00018 + 0.35 * prev_ret
            base_spread_bps = 1.5 + rng.uniform(0.0, 0.8)
            base_vol = 120_000.0
        elif cycle_pos < 0.80:
            # High-vol chop (mild mean reversion)
            sigma = 0.0032
            drift = -0.25 * prev_ret
            base_spread_bps = 3.8 + rng.uniform(0.0, 2.2)
            base_vol = 210_000.0
        else:
            # Crisis / liquidation spike (wide spread + shock tails)
            shock = rng.uniform(-0.015, 0.009) if rng.random() < 0.12 else 0.0
            sigma = 0.0062
            drift = -0.0004 + 0.25 * prev_ret + shock
            base_spread_bps = 9.0 + rng.uniform(0.0, 8.0)
            base_vol = 420_000.0

        ret = drift + rng.gauss(0.0, sigma)
        ret = max(-0.08, min(0.08, ret))
        open_p = price
        close_p = max(1.0, open_p * (1.0 + ret))
        wick_up = abs(rng.gauss(0.0, sigma * 0.45))
        wick_dn = abs(rng.gauss(0.0, sigma * 0.45))
        high_p = max(open_p, close_p) * (1.0 + wick_up)
        low_p = max(0.5, min(open_p, close_p) * (1.0 - wick_dn))

        half_spr = close_p * (base_spread_bps / 20_000.0)
        bid = max(0.01, close_p - half_spr)
        ask = close_p + half_spr
        vol = max(100.0, base_vol * math.exp(rng.gauss(0.0, 0.35)))

        bar_in_day = i % 78
        if asset_class == "equities":
            minute_of_day = 9 * 60 + 30 + bar_in_day * 5
            day_offset = i // 78
            ts = dt + timedelta(days=day_offset, minutes=bar_in_day * 5)
        else:
            minute_of_day = (i * 5) % 1440
            ts = dt + timedelta(minutes=i * 5)

        bars.append(
            Bar5m(
                timestamp=ts.isoformat(),
                open=round(open_p, 4),
                high=round(high_p, 4),
                low=round(low_p, 4),
                close=round(close_p, 4),
                volume=round(vol, 2),
                bid=round(bid, 4),
                ask=round(ask, 4),
                minute_of_day=minute_of_day,
                day_of_week=ts.weekday(),
            )
        )
        prev_ret = ret
        price = close_p

    return bars


def sanitize_bars_causal(raw_bars: Sequence[Bar5m]) -> tuple[list[Bar5m], int]:
    """Sanitize NaN/Inf/non-positive prices, inverted spreads, and zero-volume bars CAUSALLY.

    Uses strictly forward-fill from the last valid bar (never backward-fill, which leaks future data).
    """
    if not raw_bars:
        raise ValueError("Input bar sequence is empty.")

    cleaned: list[Bar5m] = []
    sanitized = 0
    last_valid_close: float | None = None
    last_valid_spread_bps = 2.0

    for bar in raw_bars:
        close_ok = math.isfinite(bar.close) and bar.close > 0.0
        if not close_ok:
            if last_valid_close is None:
                sanitized += 1
                continue  # Cannot forward-fill before first valid price
            c = last_valid_close
            sanitized += 1
        else:
            c = bar.close
            last_valid_close = c

        o = bar.open if (math.isfinite(bar.open) and bar.open > 0.0) else c
        h_raw = bar.high if (math.isfinite(bar.high) and bar.high > 0.0) else max(o, c)
        l_raw = bar.low if (math.isfinite(bar.low) and bar.low > 0.0) else min(o, c)
        h = max(h_raw, o, c)
        l = max(1e-6, min(l_raw, o, c))

        vol = bar.volume if (math.isfinite(bar.volume) and bar.volume >= 0.0) else 0.0
        if vol == 0.0:
            sanitized += 1

        # Fix crossed/inverted/missing bid/ask quotes causally
        if math.isfinite(bar.bid) and math.isfinite(bar.ask) and bar.ask >= bar.bid > 0.0:
            bid, ask = bar.bid, bar.ask
            mid = 0.5 * (bid + ask)
            if mid > 0.0:
                last_valid_spread_bps = max(0.0, ((ask - bid) / mid) * 10_000.0)
        else:
            half_spr = c * (last_valid_spread_bps / 20_000.0)
            bid = max(1e-6, c - half_spr)
            ask = c + half_spr
            sanitized += 1

        cleaned.append(
            Bar5m(
                timestamp=bar.timestamp,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=vol,
                bid=bid,
                ask=ask,
                minute_of_day=bar.minute_of_day,
                day_of_week=bar.day_of_week,
            )
        )

    if len(cleaned) < 80:
        raise ValueError(f"Insufficient valid bars after causal sanitization ({len(cleaned)} < 80).")
    return cleaned, sanitized


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _compute_rsi_causal(closes: Sequence[float], period: int = 14) -> list[float]:
    n = len(closes)
    out = [50.0] * n
    gains: list[float] = [0.0] * n
    losses: list[float] = [0.0] * n
    for i in range(1, n):
        delta = closes[i] - closes[i - 1]
        gains[i] = max(0.0, delta)
        losses[i] = max(0.0, -delta)
        if i >= period:
            avg_g = _mean(gains[i - period + 1 : i + 1])
            avg_l = _mean(losses[i - period + 1 : i + 1])
            if avg_l <= 1e-12:
                out[i] = 100.0 if avg_g > 0.0 else 50.0
            else:
                rs = avg_g / avg_l
                out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _session_key(bar: Bar5m) -> str:
    return bar.timestamp[:10] if len(bar.timestamp) >= 10 else str(bar.day_of_week)


def _triple_barrier_net_return(
    bars: Sequence[Bar5m],
    entry_idx: int,
    horizon_bars: int,
    tp_mult: float,
    sl_mult: float,
    entry_vol: float,
    commission_bps: float,
    slippage_bps: float,
    fee_multiplier: float = 1.0,
    restrict_same_session: bool = False,
) -> float:
    """Cost-adjusted triple-barrier forward return for a long entered at bar[entry_idx].

    Charges entry half-spread + slippage + commission at `entry_idx`, and exit half-spread +
    slippage + commission at the ACTUAL exit bar `t+k` (never double-counted).
    Conservative execution assumptions:
      - Gapped opens fill at `bk.open` (never better than market).
      - Ambiguous same-bar dual breaches (both TP & SL hit) fill at stop-loss first.
      - For equities intraday strategies, exits are capped at session close.
    """
    entry_bar = bars[entry_idx]
    entry_cost_bps = (0.5 * entry_bar.spread_bps + slippage_bps + commission_bps) * fee_multiplier
    eff_entry = entry_bar.close * (1.0 + entry_cost_bps / 10_000.0)

    vol = max(entry_vol, 0.0005)
    upper = entry_bar.close * (1.0 + tp_mult * vol * math.sqrt(horizon_bars))
    lower = entry_bar.close * (1.0 - sl_mult * vol * math.sqrt(horizon_bars))

    max_exit_idx = min(len(bars) - 1, entry_idx + horizon_bars)
    entry_session = _session_key(entry_bar)
    if restrict_same_session:
        for k in range(entry_idx + 1, max_exit_idx + 1):
            if _session_key(bars[k]) != entry_session:
                max_exit_idx = k - 1
                break

    exit_idx = max_exit_idx
    exit_price = bars[exit_idx].close

    for k in range(entry_idx + 1, max_exit_idx + 1):
        bk = bars[k]
        # 1. Check opening gaps first (fill at open, never at fictitious barrier limit)
        if bk.open <= lower:
            exit_idx = k
            exit_price = bk.open
            break
        if bk.open >= upper:
            exit_idx = k
            exit_price = bk.open
            break
        # 2. Conservative intrabar ordering: stop-loss checked before take-profit
        if bk.low <= lower:
            exit_idx = k
            exit_price = lower
            break
        if bk.high >= upper:
            exit_idx = k
            exit_price = upper
            break

    exit_bar = bars[exit_idx]
    exit_cost_bps = (0.5 * exit_bar.spread_bps + slippage_bps + commission_bps) * fee_multiplier
    eff_exit = exit_price * (1.0 - exit_cost_bps / 10_000.0)
    return (eff_exit / eff_entry) - 1.0


def build_features_and_labels(
    raw_bars: Sequence[Bar5m],
    symbol: str = "QQQ",
    asset_class: str = "equities",
    horizon_bars: int = 24,          # 24 * 5m = 2-hour max holding window
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    tp_mult: float = 1.8,
    sl_mult: float = 1.2,
    use_triple_barrier: bool = True,
    intraday_session_rules: bool = True,
) -> PreparedDataset:
    """Build strictly causal features and cost-adjusted labels."""
    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1.")
    if commission_bps < 0.0 or slippage_bps < 0.0:
        raise ValueError("commission_bps and slippage_bps must be non-negative.")

    bars, sanitized_count = sanitize_bars_causal(raw_bars)
    n = len(bars)
    closes = [b.close for b in bars]
    volumes = [b.volume for b in bars]
    spreads = [b.spread_bps for b in bars]
    rets_1 = [0.0] + [
        (closes[i] / closes[i - 1]) - 1.0 if closes[i - 1] > 0.0 else 0.0
        for i in range(1, n)
    ]
    is_equities = (asset_class == "equities") and intraday_session_rules
    rsi_14 = _compute_rsi_causal(closes, period=14)

    warmup = 36
    end_idx = n - horizon_bars - 1
    if end_idx <= warmup + 10:
        raise ValueError("Not enough bars for warmup + 2-hour horizon labeling.")

    timestamps: list[str] = []
    X: list[list[float]] = []
    y_dir: list[int] = []
    y_fwd_ret_net: list[float] = []
    bar_return_1: list[float] = []
    out_spreads: list[float] = []
    out_vol: list[float] = []
    can_enter: list[bool] = []

    for i in range(warmup, end_idx):
        c = closes[i]
        b = bars[i]
        ret_1 = rets_1[i]
        ret_3 = (c / closes[i - 3]) - 1.0
        ret_6 = (c / closes[i - 6]) - 1.0
        ret_12 = (c / closes[i - 12]) - 1.0

        # Strictly backward-looking volatility windows (include bar i, never i+1)
        vol_12 = _std(rets_1[i - 11 : i + 1])
        vol_36 = _std(rets_1[i - 35 : i + 1])

        spr_win = spreads[i - 35 : i + 1]
        spr_std = _std(spr_win)
        spread_z_36 = (spreads[i] - _mean(spr_win)) / (spr_std if spr_std > 1e-8 else 1.0)

        vol_win = volumes[i - 35 : i + 1]
        vol_std = _std(vol_win)
        vol_z_36 = (volumes[i] - _mean(vol_win)) / (vol_std if vol_std > 1e-8 else 1.0)

        candle_range = max(1e-8, b.high - b.low)
        candle_body_ratio = (b.close - b.open) / candle_range
        upper_wick_ratio = (b.high - max(b.open, b.close)) / candle_range

        angle = 2.0 * math.pi * (b.minute_of_day / 1440.0)
        tod_sin = math.sin(angle)
        tod_cos = math.cos(angle)

        row = [
            ret_1,
            ret_3,
            ret_6,
            ret_12,
            vol_12,
            vol_36,
            (rsi_14[i] - 50.0) / 50.0,
            spreads[i],
            max(-5.0, min(5.0, spread_z_36)),
            max(-5.0, min(5.0, vol_z_36)),
            candle_body_ratio,
            upper_wick_ratio,
            tod_sin,
            tod_cos,
        ]
        row = [0.0 if not math.isfinite(v) else float(v) for v in row]

        if use_triple_barrier:
            fwd_net = _triple_barrier_net_return(
                bars,
                i,
                horizon_bars=horizon_bars,
                tp_mult=tp_mult,
                sl_mult=sl_mult,
                entry_vol=vol_12,
                commission_bps=commission_bps,
                slippage_bps=slippage_bps,
                fee_multiplier=1.0,
                restrict_same_session=is_equities,
            )
        else:
            exit_idx = i + horizon_bars
            if is_equities:
                entry_session = _session_key(b)
                for k in range(i + 1, exit_idx + 1):
                    if _session_key(bars[k]) != entry_session:
                        exit_idx = k - 1
                        break
            exit_bar = bars[exit_idx]
            entry_cost = (0.5 * b.spread_bps + slippage_bps + commission_bps) / 10_000.0
            exit_cost = (0.5 * exit_bar.spread_bps + slippage_bps + commission_bps) / 10_000.0
            fwd_net = ((exit_bar.close * (1.0 - exit_cost)) / (b.close * (1.0 + entry_cost))) - 1.0

        # For equities regular session (09:30–16:00 ET), block new 2h entries after 14:00 ET (840 min)
        allow_entry = True if not is_equities else (b.minute_of_day <= 14 * 60)

        # Prevent overnight gaps from leaking into intraday execution PnL
        next_same_session = (not is_equities) or (_session_key(bars[i + 1]) == _session_key(b))
        exec_ret_1 = rets_1[i + 1] if next_same_session else 0.0

        timestamps.append(b.timestamp)
        X.append(row)
        y_fwd_ret_net.append(fwd_net)
        y_dir.append(1 if fwd_net > 0.0 else 0)
        bar_return_1.append(exec_ret_1)  # Executed 1-bar mark-to-market return from bar i -> i+1
        out_spreads.append(spreads[i])
        out_vol.append(vol_36)
        can_enter.append(allow_entry)

    return PreparedDataset(
        symbol=symbol,
        asset_class=asset_class,
        feature_names=list(FEATURE_NAMES),
        timestamps=timestamps,
        X=X,
        y_dir=y_dir,
        y_fwd_ret_net=y_fwd_ret_net,
        bar_return_1=bar_return_1,
        spread_bps=out_spreads,
        rolling_vol=out_vol,
        can_enter=can_enter,
        horizon_bars=horizon_bars,
        sanitized_count=sanitized_count,
    )


def fit_standard_scaler(X_train: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Fit mean/std strictly on the training slice (zero leakage)."""
    if not X_train:
        raise ValueError("Cannot fit scaler on empty training matrix.")
    n_rows = len(X_train)
    n_cols = len(X_train[0])
    means = [sum(row[c] for row in X_train) / n_rows for c in range(n_cols)]
    stds: list[float] = []
    for c in range(n_cols):
        var = sum((row[c] - means[c]) ** 2 for row in X_train) / n_rows
        s = math.sqrt(var)
        stds.append(s if s > 1e-8 else 1.0)
    return means, stds


def apply_standard_scaler(
    X: Sequence[Sequence[float]],
    means: Sequence[float],
    stds: Sequence[float],
) -> list[list[float]]:
    out: list[list[float]] = []
    for row in X:
        out.append([
            max(-8.0, min(8.0, (val - m) / s)) if math.isfinite(val) else 0.0
            for val, m, s in zip(row, means, stds)
        ])
    return out


def _quantile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def tag_regimes_with_thresholds(
    vols: Sequence[float],
    low_cut: float,
    crisis_cut: float,
) -> list[str]:
    out: list[str] = []
    for v in vols:
        if v >= crisis_cut:
            out.append("crisis_spike")
        elif v >= low_cut:
            out.append("high_vol_chop")
        else:
            out.append("low_vol_trend")
    return out


def purged_walk_forward_splits(
    rolling_vol: Sequence[float],
    n_folds: int = 3,
    horizon_bars: int = 24,
    embargo_bars: int = 12,
    val_frac: float = 0.16,
) -> list[WalkForwardFold]:
    """Generate expanding walk-forward folds with explicit purge + embargo gaps.

    Guarantees:
      max(train_idx) + horizon_bars < min(val_idx)
      (so no multi-bar label inside train can ever touch a validation bar price).
    Regime volatility thresholds are fit STRICTLY on each fold's training slice.
    """
    n = len(rolling_vol)
    val_size = max(horizon_bars * 3, int(n * val_frac))
    min_train = max(horizon_bars * 4, int(n * 0.25))
    purge_gap = horizon_bars + 1  # Strictly prevents boundary overlap

    folds: list[WalkForwardFold] = []
    for f in range(n_folds):
        val_end = n - (n_folds - 1 - f) * val_size
        val_start = val_end - val_size
        train_end = val_start - purge_gap
        embargo_start = val_end
        embargo_end = min(n, val_end + embargo_bars)

        if train_end < min_train or val_start < 0 or val_end > n:
            continue

        train_idx = list(range(0, train_end))
        val_idx = list(range(val_start, val_end))
        embargo_idx = list(range(embargo_start, embargo_end))

        # Fit regime thresholds ONLY on train_idx to prevent future volatility leakage
        tr_vols = [rolling_vol[i] for i in train_idx]
        low_cut = _quantile(tr_vols, 0.45)
        crisis_cut = _quantile(tr_vols, 0.82)

        train_regimes = tag_regimes_with_thresholds(tr_vols, low_cut, crisis_cut)
        val_regimes = tag_regimes_with_thresholds(
            [rolling_vol[i] for i in val_idx],
            low_cut,
            crisis_cut,
        )

        folds.append(
            WalkForwardFold(
                fold_id=f,
                train_idx=train_idx,
                val_idx=val_idx,
                embargo_idx=embargo_idx,
                regime_thresholds=(low_cut, crisis_cut),
                train_regimes=train_regimes,
                val_regimes=val_regimes,
            )
        )

    if not folds:
        raise ValueError("Dataset too short to construct purged walk-forward splits.")
    return folds
