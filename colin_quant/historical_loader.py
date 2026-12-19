"""Historical market data ingestion (2000-present) for the Colin Quant Pipeline.

Supports BOTH:
  1. Local CSV parsing (`load_bars_from_csv`) for 5-minute OHLCV + bid/ask CSVs
     or standard daily/intraday OHLCV CSVs.
  2. Automated public OHLCV fetching (`fetch_yahoo_historical`) via Yahoo Finance
     v8 chart API (stdlib-only `urllib`, zero API key required):
       - Daily / weekly / monthly bars: full 2000-01-01 -> present history.
       - Intraday 5m / 15m / 60m bars: Yahoo's recent intraday rolling window
         (5m up to ~60 days; 60m up to ~730 days).

Spread honesty guarantee:
  - When a CSV provides valid `bid` and `ask` quotes, `spread_source` is
    `"observed_bid_ask"`.
  - When only `spread_bps` is provided, `spread_source` is `"provided_spread_bps"`.
  - When neither is available (e.g., standard OHLCV CSV or Yahoo Finance API),
    spreads are estimated STRICTLY CAUSALLY from each bar's high/low range
    (never using future bars) and flagged `"estimated_causal_range"`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

_NY_TZ = ZoneInfo("America/New_York")


def _session_minute_of_day(dt: datetime, asset_class: str, interval: str) -> int:
    if asset_class == "equities" and interval in {"5m", "15m", "60m"}:
        local = dt.astimezone(_NY_TZ)
        return local.hour * 60 + local.minute
    return dt.hour * 60 + dt.minute

from .data_pipeline import (
    Bar5m,
    PreparedDataset,
    WalkForwardFold,
    build_features_and_labels,
    purged_walk_forward_splits,
    sanitize_bars_causal,
)

SYMBOL_RE = re.compile(r"^[A-Za-z0-9.^=\-]{1,16}$")
ALLOWED_INTERVALS = {"5m", "15m", "60m", "1d", "1wk", "1mo"}
ALLOWED_ASSET_CLASSES = {"equities", "fx", "crypto"}

# Conservative causal spread bounds (bps) when bid/ask quotes are unavailable
SPREAD_BOUNDS_BPS: dict[str, tuple[float, float]] = {
    "equities": (1.0, 25.0),
    "fx": (0.8, 20.0),
    "crypto": (2.5, 60.0),
}


@dataclass(frozen=True)
class DatasetMetadata:
    dataset_id: str
    symbol: str
    interval: str
    asset_class: str
    source: str
    spread_source: str
    bar_count: int
    skipped_rows: int
    sanitized_count: int
    start_date: str
    end_date: str
    avg_spread_bps: float
    sha256: str
    csv_path: str


@dataclass
class HistoricalLoadResult:
    bars: list[Bar5m]
    metadata: DatasetMetadata


def _validate_symbol(symbol: str) -> str:
    clean = symbol.strip().upper()
    if not SYMBOL_RE.match(clean):
        raise ValueError(f"Invalid ticker symbol: {symbol!r}")
    return clean


def _safe_dataset_path(base_dir: Path, filename: str) -> Path:
    resolved_base = base_dir.resolve()
    resolved_base.mkdir(parents=True, exist_ok=True)
    candidate = (resolved_base / filename).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise ValueError(f"Dataset path escapes directory: {filename!r}")
    return candidate


def _parse_timestamp(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    # Numeric epoch (seconds or milliseconds)
    if re.fullmatch(r"\d{10,13}(\.\d+)?", text):
        val = float(text)
        if val > 1e11:
            val /= 1000.0
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None

    iso = text.replace("Z", "+00:00").replace("z", "+00:00")
    for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            dt = datetime.fromisoformat(iso) if fmt is None else datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _safe_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "")
    if not text or text.lower() in {"nan", "null", "none", "n/a", "-"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _estimate_causal_spread_bps(high: float, low: float, close: float, asset_class: str) -> float:
    """Strictly causal per-bar spread proxy derived solely from the bar's own H-L range."""
    lo_bps, hi_bps = SPREAD_BOUNDS_BPS.get(asset_class, (1.0, 25.0))
    if close <= 0.0 or high < low:
        return lo_bps
    range_bps = ((high - low) / close) * 10_000.0
    # Use a conservative fraction of intrabar range floored/capped by asset class
    est = lo_bps + 0.04 * max(0.0, range_bps)
    return max(lo_bps, min(hi_bps, est))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finalize_bars(
    raw_bars: Sequence[tuple[datetime, Bar5m]],
    *,
    dataset_id: str,
    symbol: str,
    interval: str,
    asset_class: str,
    source: str,
    spread_source: str,
    skipped_rows: int,
    raw_digest: str,
    csv_path: str,
) -> HistoricalLoadResult:
    if not raw_bars:
        raise ValueError("No valid historical OHLCV bars were parsed.")

    # Sort chronologically and deduplicate keeping the last bar for any duplicate timestamp
    dedup: dict[str, tuple[datetime, Bar5m]] = {}
    for dt, bar in sorted(raw_bars, key=lambda pair: pair[0]):
        dedup[dt.isoformat()] = (dt, bar)
    ordered = [pair[1] for pair in sorted(dedup.values(), key=lambda pair: pair[0])]

    cleaned, sanitized_count = sanitize_bars_causal(ordered)
    avg_spread = sum(b.spread_bps for b in cleaned) / len(cleaned)
    meta = DatasetMetadata(
        dataset_id=dataset_id,
        symbol=symbol,
        interval=interval,
        asset_class=asset_class,
        source=source,
        spread_source=spread_source,
        bar_count=len(cleaned),
        skipped_rows=skipped_rows,
        sanitized_count=sanitized_count,
        start_date=cleaned[0].timestamp[:10],
        end_date=cleaned[-1].timestamp[:10],
        avg_spread_bps=round(avg_spread, 3),
        sha256=raw_digest,
        csv_path=csv_path,
    )
    return HistoricalLoadResult(bars=cleaned, metadata=meta)


def parse_csv_text(
    csv_text: str,
    *,
    symbol: str = "CUSTOM",
    interval: str = "5m",
    asset_class: str = "equities",
    source: str = "local_csv",
    dataset_id: str | None = None,
    csv_path: str = "",
) -> HistoricalLoadResult:
    """Parse OHLCV (+ optional bid/ask or spread_bps) CSV text into sanitized Bar5m records."""
    clean_symbol = _validate_symbol(symbol)
    if asset_class not in ALLOWED_ASSET_CLASSES:
        raise ValueError(f"Unsupported asset_class: {asset_class!r}")
    if interval not in ALLOWED_INTERVALS:
        interval = "1d"

    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("CSV must contain a header row and at least one data row.")

    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError("CSV header row is missing.")

    norm_map: dict[str, str] = {}
    for col in reader.fieldnames:
        key = col.strip().lower().replace(" ", "_").replace("-", "_")
        norm_map[key] = col

    def find_col(candidates: Sequence[str]) -> str | None:
        for cand in candidates:
            if cand in norm_map:
                return norm_map[cand]
        return None

    ts_col = find_col(("timestamp", "datetime", "date", "time", "ts", "utc_time"))
    o_col = find_col(("open", "o"))
    h_col = find_col(("high", "h"))
    l_col = find_col(("low", "l"))
    c_col = find_col(("close", "c", "adj_close", "adjclose"))
    v_col = find_col(("volume", "vol", "v"))
    bid_col = find_col(("bid", "bid_price", "best_bid"))
    ask_col = find_col(("ask", "ask_price", "best_ask"))
    spr_col = find_col(("spread_bps", "spread"))

    if not all((ts_col, o_col, h_col, l_col, c_col)):
        raise ValueError(
            "CSV missing required columns. Need timestamp/date, open, high, low, close "
            f"(got: {reader.fieldnames})."
        )

    observed_quotes = 0
    provided_spreads = 0
    estimated_spreads = 0
    skipped = 0
    parsed: list[tuple[datetime, Bar5m]] = []

    for row in reader:
        dt = _parse_timestamp(str(row.get(ts_col, "")))
        c = _safe_float(row.get(c_col))
        o = _safe_float(row.get(o_col))
        h = _safe_float(row.get(h_col))
        l = _safe_float(row.get(l_col))
        v = _safe_float(row.get(v_col)) if v_col else 0.0

        if dt is None or c is None or c <= 0.0:
            skipped += 1
            continue

        o_val = o if (o is not None and o > 0.0) else c
        h_val = max(h if (h is not None and h > 0.0) else c, o_val, c)
        l_val = max(1e-6, min(l if (l is not None and l > 0.0) else c, o_val, c))
        v_val = max(0.0, v) if v is not None else 0.0

        bid = _safe_float(row.get(bid_col)) if bid_col else None
        ask = _safe_float(row.get(ask_col)) if ask_col else None
        spr = _safe_float(row.get(spr_col)) if spr_col else None

        if bid is not None and ask is not None and ask >= bid > 0.0:
            observed_quotes += 1
        elif spr is not None and spr >= 0.0:
            half = c * (spr / 20_000.0)
            bid = max(1e-6, c - half)
            ask = c + half
            provided_spreads += 1
        else:
            est_bps = _estimate_causal_spread_bps(h_val, l_val, c, asset_class)
            half = c * (est_bps / 20_000.0)
            bid = max(1e-6, c - half)
            ask = c + half
            estimated_spreads += 1

        parsed.append(
            (
                dt,
                Bar5m(
                    timestamp=dt.isoformat(),
                    open=round(o_val, 6),
                    high=round(h_val, 6),
                    low=round(l_val, 6),
                    close=round(c, 6),
                    volume=round(v_val, 2),
                    bid=round(bid, 6),
                    ask=round(ask, 6),
                    minute_of_day=_session_minute_of_day(dt, asset_class, interval),
                    day_of_week=dt.weekday(),
                ),
            )
        )

    if observed_quotes > 0 and estimated_spreads == 0 and provided_spreads == 0:
        spread_source = "observed_bid_ask"
    elif observed_quotes > 0:
        spread_source = "mixed_bid_ask_and_estimated"
    elif provided_spreads > 0 and estimated_spreads == 0:
        spread_source = "provided_spread_bps"
    else:
        spread_source = "estimated_causal_range"

    digest = _sha256_bytes(csv_text.encode("utf-8"))
    ds_id = dataset_id or f"{clean_symbol.lower()}_{interval}_{digest[:8]}"
    return _finalize_bars(
        parsed,
        dataset_id=ds_id,
        symbol=clean_symbol,
        interval=interval,
        asset_class=asset_class,
        source=source,
        spread_source=spread_source,
        skipped_rows=skipped,
        raw_digest=digest,
        csv_path=csv_path,
    )


def load_bars_from_csv(
    path: str | Path,
    *,
    symbol: str | None = None,
    interval: str = "5m",
    asset_class: str = "equities",
) -> HistoricalLoadResult:
    """Load historical OHLCV (+ optional bid/ask) bars from a local CSV file.

    Preserves `source` and `spread_source` from a sibling `<stem>.meta.json`
    when reloading a cached dataset so estimated spreads are never mislabeled
    as observed bid/ask quotes.
    """
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Historical CSV not found: {csv_path}")
    inferred_symbol = symbol or csv_path.stem.split("_")[0].upper()
    text = csv_path.read_text(encoding="utf-8-sig")
    res = parse_csv_text(
        text,
        symbol=inferred_symbol,
        interval=interval,
        asset_class=asset_class,
        source="local_csv",
        csv_path=str(csv_path),
    )
    meta_sidecar = csv_path.with_name(f"{csv_path.stem}.meta.json")
    if meta_sidecar.is_file():
        try:
            sidecar = json.loads(meta_sidecar.read_text(encoding="utf-8"))
            if isinstance(sidecar, dict):
                merged = asdict(res.metadata)
                for field in ("dataset_id", "source", "spread_source", "symbol", "interval", "asset_class"):
                    val = sidecar.get(field)
                    if isinstance(val, str) and val.strip():
                        merged[field] = val.strip()
                res = HistoricalLoadResult(bars=res.bars, metadata=DatasetMetadata(**merged))
        except (OSError, ValueError):
            pass
    return res


def write_bars_csv(bars: Sequence[Bar5m], out_path: Path) -> str:
    """Write canonical Bar5m CSV (`timestamp,open,high,low,close,volume,bid,ask`) and return SHA-256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "timestamp,open,high,low,close,volume,bid,ask\n"
    rows = [
        f"{b.timestamp},{b.open},{b.high},{b.low},{b.close},{b.volume},{b.bid},{b.ask}\n"
        for b in bars
    ]
    payload = header + "".join(rows)
    out_path.write_text(payload, encoding="utf-8")
    return _sha256_bytes(payload.encode("utf-8"))


def fetch_yahoo_historical(
    symbol: str,
    *,
    interval: str = "1d",
    start_date: str = "2000-01-01",
    end_date: str | None = None,
    asset_class: str = "equities",
    cache_dir: str | Path = Path(__file__).resolve().parent / "datasets",
    timeout: float = 15.0,
) -> HistoricalLoadResult:
    """Fetch OHLCV history from Yahoo Finance v8 chart API (no API key required) and cache CSV."""
    clean_symbol = _validate_symbol(symbol)
    if interval not in ALLOWED_INTERVALS:
        raise ValueError(f"Unsupported interval {interval!r}; allowed: {sorted(ALLOWED_INTERVALS)}")
    if asset_class not in ALLOWED_ASSET_CLASSES:
        raise ValueError(f"Unsupported asset_class: {asset_class!r}")

    encoded_symbol = urllib.parse.quote(clean_symbol, safe="")
    if interval in {"5m", "15m"}:
        query = urllib.parse.urlencode({"interval": interval, "range": "60d"})
    elif interval == "60m":
        query = urllib.parse.urlencode({"interval": interval, "range": "730d"})
    else:
        start_dt = _parse_timestamp(start_date)
        if start_dt is None:
            raise ValueError(f"Invalid start_date: {start_date!r}")
        end_dt = _parse_timestamp(end_date) if end_date else datetime.now(tz=timezone.utc)
        if end_dt is None:
            raise ValueError(f"Invalid end_date: {end_date!r}")
        p1 = int(start_dt.timestamp())
        p2 = int(end_dt.timestamp())
        if p2 <= p1:
            raise ValueError("end_date must be after start_date.")
        query = urllib.parse.urlencode({"interval": interval, "period1": p1, "period2": p2})

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_symbol}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_payload = resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Historical fetch HTTP {exc.code} for {clean_symbol} ({interval}).") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Historical fetch network error for {clean_symbol}: {exc.reason}") from exc

    doc = json.loads(raw_payload.decode("utf-8"))
    results = doc.get("chart", {}).get("result")
    if not results:
        err_msg = doc.get("chart", {}).get("error", {}).get("description", "No chart data returned.")
        raise ValueError(f"Yahoo Finance returned no data for {clean_symbol}: {err_msg}")

    entry = results[0]
    timestamps = entry.get("timestamp") or []
    quote = (entry.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    parsed: list[tuple[datetime, Bar5m]] = []
    skipped = 0
    for idx, ts in enumerate(timestamps):
        c = _safe_float(closes[idx] if idx < len(closes) else None)
        if ts is None or c is None or c <= 0.0:
            skipped += 1
            continue
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        o_raw = _safe_float(opens[idx] if idx < len(opens) else None)
        h_raw = _safe_float(highs[idx] if idx < len(highs) else None)
        l_raw = _safe_float(lows[idx] if idx < len(lows) else None)
        v_raw = _safe_float(volumes[idx] if idx < len(volumes) else None)

        o_val = o_raw if (o_raw is not None and o_raw > 0.0) else c
        h_val = max(h_raw if (h_raw is not None and h_raw > 0.0) else c, o_val, c)
        l_val = max(1e-6, min(l_raw if (l_raw is not None and l_raw > 0.0) else c, o_val, c))
        v_val = max(0.0, v_raw) if v_raw is not None else 0.0

        est_bps = _estimate_causal_spread_bps(h_val, l_val, c, asset_class)
        half = c * (est_bps / 20_000.0)
        bid = max(1e-6, c - half)
        ask = c + half

        parsed.append(
            (
                dt,
                Bar5m(
                    timestamp=dt.isoformat(),
                    open=round(o_val, 6),
                    high=round(h_val, 6),
                    low=round(l_val, 6),
                    close=round(c, 6),
                    volume=round(v_val, 2),
                    bid=round(bid, 6),
                    ask=round(ask, 6),
                    minute_of_day=_session_minute_of_day(dt, asset_class, interval),
                    day_of_week=dt.weekday(),
                ),
            )
        )

    safe_slug = re.sub(r"[^a-z0-9._-]+", "-", clean_symbol.lower()).strip("-")
    ds_id = f"{safe_slug}_{interval}_yahoo"
    base_dir = Path(cache_dir)
    csv_out = _safe_dataset_path(base_dir, f"{ds_id}.csv")
    meta_out = _safe_dataset_path(base_dir, f"{ds_id}.meta.json")

    result = _finalize_bars(
        parsed,
        dataset_id=ds_id,
        symbol=clean_symbol,
        interval=interval,
        asset_class=asset_class,
        source="yahoo_finance",
        spread_source="estimated_causal_range",
        skipped_rows=skipped,
        raw_digest=_sha256_bytes(raw_payload),
        csv_path=str(csv_out),
    )

    csv_digest = write_bars_csv(result.bars, csv_out)
    updated_meta = DatasetMetadata(**{**asdict(result.metadata), "sha256": csv_digest})
    meta_out.write_text(json.dumps(asdict(updated_meta), indent=2), encoding="utf-8")
    return HistoricalLoadResult(bars=result.bars, metadata=updated_meta)


def prepare_pipeline_from_history(
    result: HistoricalLoadResult,
    *,
    horizon_bars: int = 24,
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    n_folds: int = 3,
    embargo_bars: int = 12,
    use_triple_barrier: bool = True,
) -> tuple[PreparedDataset, list[WalkForwardFold]]:
    """Convert loaded real historical bars directly into causal features + purged walk-forward folds."""
    is_intraday = result.metadata.interval in {"5m", "15m", "60m"}
    ds = build_features_and_labels(
        result.bars,
        symbol=result.metadata.symbol,
        asset_class=result.metadata.asset_class,
        horizon_bars=horizon_bars,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        use_triple_barrier=use_triple_barrier,
        intraday_session_rules=is_intraday,
    )
    folds = purged_walk_forward_splits(
        ds.rolling_vol,
        n_folds=n_folds,
        horizon_bars=horizon_bars,
        embargo_bars=embargo_bars,
    )
    return ds, folds


def _fit_ridge_causal(X: Sequence[Sequence[float]], y: Sequence[float], l2: float = 50.0) -> tuple[list[float], float]:
    n = len(X)
    d = len(X[0])
    y_mean = sum(y) / n
    A = [[(l2 if r == c else 0.0) for c in range(d)] for r in range(d)]
    b = [0.0] * d
    for row, yi in zip(X, y):
        yc = yi - y_mean
        for r in range(d):
            xr = row[r]
            b[r] += xr * yc
            ar = A[r]
            for c in range(d):
                ar[c] += xr * row[c]
    aug = [A[r] + [b[r]] for r in range(d)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            continue
        for c in range(col, d + 1):
            aug[col][c] /= diag
        for r in range(d):
            if r != col:
                factor = aug[r][col]
                for c in range(col, d + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[r][d] for r in range(d)], y_mean


def evaluate_real_history(
    result: HistoricalLoadResult,
    *,
    horizon_bars: int = 5,
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    entry_threshold: float = 0.0004,
    n_folds: int = 3,
) -> dict[str, Any]:
    """Run honest, strictly causal purged walk-forward + 2x fee gate on real historical bars."""
    from .baseline_xgb import _scores_to_positions
    from .data_pipeline import apply_standard_scaler, fit_standard_scaler
    from .metrics import compute_backtest_metrics, compute_regime_metrics, evaluate_promotion_gate

    ds, folds = prepare_pipeline_from_history(
        result,
        horizon_bars=horizon_bars,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        n_folds=n_folds,
        embargo_bars=min(12, horizon_bars),
    )

    oos_ret: list[float] = []
    oos_spr: list[float] = []
    oos_reg: list[str] = []
    base_pos: list[float] = []
    reg_pos: list[float] = []

    for f in folds:
        X_tr_raw = [ds.X[i] for i in f.train_idx]
        y_tr = [ds.y_fwd_ret_net[i] for i in f.train_idx]
        X_va_raw = [ds.X[i] for i in f.val_idx]
        means, stds = fit_standard_scaler(X_tr_raw)
        X_tr = apply_standard_scaler(X_tr_raw, means, stds)
        X_va = apply_standard_scaler(X_va_raw, means, stds)

        gw, gb = _fit_ridge_causal(X_tr, y_tr, l2=60.0)
        base_scores = [gb + sum(wi * xi for wi, xi in zip(gw, row)) for row in X_va]

        by_reg_X: dict[str, list[list[float]]] = {}
        by_reg_y: dict[str, list[float]] = {}
        for rx, idx, reg in zip(X_tr, f.train_idx, f.train_regimes):
            by_reg_X.setdefault(reg, []).append(rx)
            by_reg_y.setdefault(reg, []).append(ds.y_fwd_ret_net[idx])
        reg_models = {
            reg: _fit_ridge_causal(rx, by_reg_y[reg], l2=60.0)
            for reg, rx in by_reg_X.items()
            if len(rx) >= 40
        }
        reg_scores = [
            (reg_models.get(reg, (gw, gb))[1] + sum(wi * xi for wi, xi in zip(reg_models.get(reg, (gw, gb))[0], row)))
            for row, reg in zip(X_va, f.val_regimes)
        ]

        can = [ds.can_enter[i] for i in f.val_idx]
        base_pos.extend(_scores_to_positions(base_scores, can, entry_threshold=entry_threshold, max_hold_bars=horizon_bars))
        reg_pos.extend(_scores_to_positions(reg_scores, can, entry_threshold=entry_threshold, max_hold_bars=horizon_bars))
        oos_ret.extend(ds.bar_return_1[i] for i in f.val_idx)
        oos_spr.extend(ds.spread_bps[i] for i in f.val_idx)
        oos_reg.extend(f.val_regimes)

    iv = result.metadata.interval
    ac = result.metadata.asset_class
    bm1 = compute_backtest_metrics(base_pos, oos_ret, oos_spr, ac, commission_bps, slippage_bps, 1.0, interval=iv)
    bm2 = compute_backtest_metrics(base_pos, oos_ret, oos_spr, ac, commission_bps, slippage_bps, 2.0, interval=iv)
    bm_reg2 = compute_regime_metrics(base_pos, oos_ret, oos_spr, oos_reg, ac, commission_bps, slippage_bps, 2.0, interval=iv)

    rg1 = compute_backtest_metrics(reg_pos, oos_ret, oos_spr, ac, commission_bps, slippage_bps, 1.0, interval=iv)
    rg2 = compute_backtest_metrics(reg_pos, oos_ret, oos_spr, ac, commission_bps, slippage_bps, 2.0, interval=iv)
    rg_reg2 = compute_regime_metrics(reg_pos, oos_ret, oos_spr, oos_reg, ac, commission_bps, slippage_bps, 2.0, interval=iv)

    decision = evaluate_promotion_gate(rg1, rg2, rg_reg2, bm1, bm2, bm_reg2)
    return {
        "metadata": asdict(result.metadata),
        "oos_bars": len(oos_ret),
        "folds": len(folds),
        "horizon_bars": horizon_bars,
        "baseline_floor_1x": bm1.to_dict(),
        "baseline_floor_2x": bm2.to_dict(),
        "regime_conditional_1x": rg1.to_dict(),
        "regime_conditional_2x": rg2.to_dict(),
        "promotion_decision": decision.to_dict(),
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colin Historical Market Data Loader (2000-present)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch OHLCV history from Yahoo Finance and cache CSV")
    p_fetch.add_argument("--symbol", default="QQQ")
    p_fetch.add_argument("--interval", default="1d", choices=sorted(ALLOWED_INTERVALS))
    p_fetch.add_argument("--start", default="2000-01-01")
    p_fetch.add_argument("--end", default=None)
    p_fetch.add_argument("--asset-class", default="equities", choices=sorted(ALLOWED_ASSET_CLASSES))

    p_load = sub.add_parser("load", help="Validate and inspect a local OHLCV / bid-ask CSV")
    p_load.add_argument("--csv", required=True)
    p_load.add_argument("--symbol", default=None)
    p_load.add_argument("--interval", default="5m", choices=sorted(ALLOWED_INTERVALS))
    p_load.add_argument("--asset-class", default="equities", choices=sorted(ALLOWED_ASSET_CLASSES))

    p_eval = sub.add_parser("eval", help="Run causal purged walk-forward + 2x fee gate on a real CSV")
    p_eval.add_argument("--csv", required=True)
    p_eval.add_argument("--symbol", default=None)
    p_eval.add_argument("--interval", default="1d", choices=sorted(ALLOWED_INTERVALS))
    p_eval.add_argument("--asset-class", default="equities", choices=sorted(ALLOWED_ASSET_CLASSES))
    p_eval.add_argument("--horizon", type=int, default=5)
    p_eval.add_argument("--threshold", type=float, default=0.0004)

    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        res = fetch_yahoo_historical(
            args.symbol,
            interval=args.interval,
            start_date=args.start,
            end_date=args.end,
            asset_class=args.asset_class,
        )
        print(json.dumps(asdict(res.metadata), indent=2))
    elif args.cmd == "eval":
        res = load_bars_from_csv(
            args.csv,
            symbol=args.symbol,
            interval=args.interval,
            asset_class=args.asset_class,
        )
        summary = evaluate_real_history(res, horizon_bars=args.horizon, entry_threshold=args.threshold)
        print(json.dumps(summary, indent=2))
    else:
        res = load_bars_from_csv(
            args.csv,
            symbol=args.symbol,
            interval=args.interval,
            asset_class=args.asset_class,
        )
        print(json.dumps(asdict(res.metadata), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
