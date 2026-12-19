"""Deterministic fee-adjusted backtest metrics and strict 2x fee promotion gate."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

# Standard 5-minute bar annualization factors
BARS_PER_YEAR = {
    "equities": 78 * 252,     # 6.5h regular session * 252 trading days = 19,656 bars/yr
    "fx": 288 * 252,          # 24h weekday session * 252 days = 72,576 bars/yr
    "crypto": 288 * 365,      # 24/7 = 105,120 bars/yr
}


def get_bars_per_year(asset_class: str = "equities", interval: str = "5m") -> float:
    """Return exact annualization factor for the given asset class and bar interval."""
    is_crypto = asset_class == "crypto"
    if interval == "1mo":
        return 12.0
    if interval == "1wk":
        return 52.0
    if interval == "1d":
        return 365.0 if is_crypto else 252.0
    if interval == "60m":
        return (24.0 * 365.0) if is_crypto else (6.5 * 252.0)
    if interval == "15m":
        return (96.0 * 365.0) if is_crypto else (26.0 * 252.0)
    return float(BARS_PER_YEAR.get(asset_class, BARS_PER_YEAR["equities"]))

REGIME_NAMES = ("low_vol_trend", "high_vol_chop", "crisis_spike")


@dataclass(frozen=True)
class BacktestMetrics:
    sharpe: float
    sortino: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    total_return: float
    avg_turnover: float
    trade_count: int
    fee_multiplier: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reasons: list[str]
    regimes_beaten: list[str]
    overall_sharpe_delta: float
    stress_2x_sharpe_delta: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_net_returns(
    positions: Sequence[float],
    forward_returns: Sequence[float],
    spread_bps: Sequence[float],
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    fee_multiplier: float = 1.0,
    close_at_end: bool = True,
) -> tuple[list[float], list[float]]:
    """Apply realistic half-spread + slippage + commission on every position change.

    Also charges the exit leg on the final bar when `close_at_end=True` and a position
    remains open, preventing phantom end-of-fold PnL from omitted closing costs.
    """
    if not (len(positions) == len(forward_returns) == len(spread_bps)):
        raise ValueError("positions, forward_returns, and spread_bps must have identical lengths.")
    if not (math.isfinite(commission_bps) and commission_bps >= 0.0):
        raise ValueError("commission_bps must be a finite non-negative number.")
    if not (math.isfinite(slippage_bps) and slippage_bps >= 0.0):
        raise ValueError("slippage_bps must be a finite non-negative number.")
    if not (math.isfinite(fee_multiplier) and fee_multiplier >= 0.0):
        raise ValueError("fee_multiplier must be a finite non-negative number.")

    n = len(positions)
    net_rets: list[float] = []
    turnovers: list[float] = []
    prev_pos = 0.0
    last_valid_spr_bps = 0.0

    for idx, (pos, fwd_ret, spr_bps) in enumerate(zip(positions, forward_returns, spread_bps)):
        raw_pos = float(pos)
        if not math.isfinite(raw_pos):
            bounded_pos = 0.0
        else:
            bounded_pos = max(-1.0, min(1.0, raw_pos))

        raw_ret = float(fwd_ret)
        safe_ret = raw_ret if math.isfinite(raw_ret) else 0.0

        raw_spr = float(spr_bps)
        if math.isfinite(raw_spr) and raw_spr >= 0.0:
            safe_spr = raw_spr
            last_valid_spr_bps = raw_spr
        else:
            safe_spr = last_valid_spr_bps

        turnover = abs(bounded_pos - prev_pos)
        prev_pos = bounded_pos

        # One-way execution cost = half bid/ask spread + slippage + commission
        one_way_cost_bps = (0.5 * safe_spr + slippage_bps + commission_bps) * fee_multiplier
        cost = turnover * (one_way_cost_bps / 10_000.0)
        bar_net = bounded_pos * safe_ret - cost

        # Charge exit leg if holding a non-zero position at end of evaluation slice
        if close_at_end and idx == n - 1 and abs(prev_pos) > 1e-12:
            exit_turnover = abs(prev_pos)
            exit_cost = exit_turnover * (one_way_cost_bps / 10_000.0)
            bar_net -= exit_cost
            turnover += exit_turnover
            prev_pos = 0.0

        net_rets.append(bar_net)
        turnovers.append(turnover)

    return net_rets, turnovers


def compute_backtest_metrics(
    positions: Sequence[float],
    forward_returns: Sequence[float],
    spread_bps: Sequence[float],
    asset_class: str = "equities",
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    fee_multiplier: float = 1.0,
    close_at_end: bool = True,
    interval: str = "5m",
) -> BacktestMetrics:
    """Compute Sharpe, Sortino, Max Drawdown, Profit Factor, and Win Rate after execution costs."""
    n = len(positions)
    if n == 0:
        return BacktestMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, fee_multiplier)

    net_rets, turnovers = compute_net_returns(
        positions,
        forward_returns,
        spread_bps,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        fee_multiplier=fee_multiplier,
        close_at_end=close_at_end,
    )

    periods_per_year = get_bars_per_year(asset_class, interval)
    ann_factor = math.sqrt(periods_per_year)

    mean_ret = sum(net_rets) / n
    var = sum((r - mean_ret) ** 2 for r in net_rets) / n
    std = math.sqrt(var)
    sharpe = (mean_ret / std) * ann_factor if std > 1e-12 else 0.0

    downside_sq = [min(0.0, r) ** 2 for r in net_rets]
    downside_std = math.sqrt(sum(downside_sq) / n)
    sortino = (mean_ret / downside_std) * ann_factor if downside_std > 1e-12 else 0.0

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in net_rets:
        equity *= max(0.01, 1.0 + r)
        if equity > peak:
            peak = equity
        dd = (equity / peak) - 1.0
        if dd < max_dd:
            max_dd = dd

    active_rets = [
        r for p, r in zip(positions, net_rets)
        if math.isfinite(float(p)) and abs(float(p)) > 1e-6
    ]
    gross_profit = sum(r for r in active_rets if r > 0.0)
    gross_loss = abs(sum(r for r in active_rets if r < 0.0))
    if gross_loss > 1e-12:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = 99.0
    else:
        profit_factor = 0.0

    wins = sum(1 for r in active_rets if r > 0.0)
    win_rate = (wins / len(active_rets)) if active_rets else 0.0
    trade_count = sum(1 for t in turnovers if t > 1e-6)
    avg_turnover = sum(turnovers) / n

    return BacktestMetrics(
        sharpe=round(sharpe, 4),
        sortino=round(sortino, 4),
        max_drawdown=round(max_dd, 4),
        profit_factor=round(profit_factor, 4),
        win_rate=round(win_rate, 4),
        total_return=round(equity - 1.0, 4),
        avg_turnover=round(avg_turnover, 4),
        trade_count=trade_count,
        fee_multiplier=fee_multiplier,
    )


def compute_regime_metrics(
    positions: Sequence[float],
    forward_returns: Sequence[float],
    spread_bps: Sequence[float],
    regimes: Sequence[str],
    asset_class: str = "equities",
    commission_bps: float = 1.0,
    slippage_bps: float = 1.5,
    fee_multiplier: float = 1.0,
    interval: str = "5m",
) -> dict[str, BacktestMetrics]:
    """Evaluate fee-adjusted metrics separately inside each volatility regime."""
    buckets: dict[str, tuple[list[float], list[float], list[float]]] = {}
    for pos, ret, spr, reg in zip(positions, forward_returns, spread_bps, regimes):
        if reg not in buckets:
            buckets[reg] = ([], [], [])
        buckets[reg][0].append(pos)
        buckets[reg][1].append(ret)
        buckets[reg][2].append(spr)

    return {
        reg: compute_backtest_metrics(
            b_pos,
            b_ret,
            b_spr,
            asset_class=asset_class,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            fee_multiplier=fee_multiplier,
            close_at_end=True,
            interval=interval,
        )
        for reg, (b_pos, b_ret, b_spr) in buckets.items()
    }


def evaluate_promotion_gate(
    candidate_1x: BacktestMetrics,
    candidate_2x: BacktestMetrics,
    candidate_regimes_2x: Mapping[str, BacktestMetrics],
    baseline_1x: BacktestMetrics,
    baseline_2x: BacktestMetrics,
    baseline_regimes_2x: Mapping[str, BacktestMetrics],
    min_regimes_beaten: int = 2,
    max_allowed_drawdown: float = -0.25,
    min_trades: int = 20,
) -> PromotionDecision:
    """Strict automated promotion gate with 2x fee stress-test and multi-regime dominance.

    A PyTorch candidate is promoted ONLY if:
      1. It executes at least `min_trades` out-of-sample (blocks trivial always-flat gaming).
      2. Its overall 1x-fee Sharpe strictly beats the XGBoost benchmark floor.
      3. Its overall 2x-fee stress-test Sharpe is > 0 AND strictly beats XGBoost at 2x fees.
      4. It strictly beats XGBoost at 2x fees in at least `min_regimes_beaten` distinct regimes.
      5. Its 2x-fee max drawdown stays inside `max_allowed_drawdown` and profit factor > 1.0.
    """
    reasons: list[str] = []
    regimes_beaten: list[str] = []

    if candidate_2x.trade_count < min_trades:
        reasons.append(f"Insufficient trade count ({candidate_2x.trade_count} < {min_trades}).")

    sharpe_delta_1x = candidate_1x.sharpe - baseline_1x.sharpe
    if sharpe_delta_1x <= 0.0:
        reasons.append(
            f"Failed 1x-fee Sharpe floor ({candidate_1x.sharpe:.3f} <= baseline {baseline_1x.sharpe:.3f})."
        )

    sharpe_delta_2x = candidate_2x.sharpe - baseline_2x.sharpe
    if candidate_2x.sharpe <= 0.0 or sharpe_delta_2x <= 0.0:
        reasons.append(
            f"Failed 2x-fee stress Sharpe ({candidate_2x.sharpe:.3f} vs baseline {baseline_2x.sharpe:.3f})."
        )

    if candidate_2x.profit_factor <= 1.0:
        reasons.append(f"2x-fee profit factor <= 1.0 ({candidate_2x.profit_factor:.3f}).")

    if candidate_2x.max_drawdown < max_allowed_drawdown:
        reasons.append(
            f"2x-fee max drawdown {candidate_2x.max_drawdown:.3f} breached limit {max_allowed_drawdown:.3f}."
        )

    common_regimes: Iterable[str] = sorted(set(candidate_regimes_2x) & set(baseline_regimes_2x))
    for reg in common_regimes:
        c_reg = candidate_regimes_2x[reg]
        b_reg = baseline_regimes_2x[reg]
        if c_reg.sharpe > b_reg.sharpe and c_reg.trade_count >= 5:
            regimes_beaten.append(reg)

    if len(regimes_beaten) < min_regimes_beaten:
        reasons.append(
            f"Beat baseline in {len(regimes_beaten)} regimes at 2x fees (required {min_regimes_beaten})."
        )

    return PromotionDecision(
        promoted=len(reasons) == 0,
        reasons=reasons if reasons else ["Passed all 1x/2x fee, drawdown, and multi-regime gates."],
        regimes_beaten=regimes_beaten,
        overall_sharpe_delta=round(sharpe_delta_1x, 4),
        stress_2x_sharpe_delta=round(sharpe_delta_2x, 4),
    )
