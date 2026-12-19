"""Hardware-adaptive generation pool, survival ladder, 2001-2026 fiscal rollups, and desk export gate.

Preserves existing colin_quant.vault SHA-256 checksums by storing sequential display names
("Colin #1", "Colin #2", ...) and lineage metadata alongside immutable `artifact_id` values.
No pickle, no exec(), strictly stdlib-compatible.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence

SourceMode = Literal["simulation", "self_train", "demo"]
GateStatus = Literal["PROBATION", "SURVIVING", "DESK-ELIGIBLE", "PRUNED"]
TenureStage = Literal["Rookie", "Validated", "Tenured", "Senior", "Desk-Veteran"]

MIN_FISCAL_YM = "2001-01"
MAX_FISCAL_YM = "2026-12"

# Geometric expanding tenure ladder (monotonically increasing survival windows)
TENURE_INCREMENTS: tuple[float, ...] = (1.0, 1.5, 2.25, 3.5, 5.25)
TENURE_LABELS: tuple[TenureStage, ...] = (
    "Rookie",
    "Validated",
    "Tenured",
    "Senior",
    "Desk-Veteran",
)

SURVIVAL_FLOOR_PCT = 50.0       # Strictly > 50.0% to survive
DESK_MIN_EFFICIENCY_PCT = 75.0  # >= 75.0% required for Trading Desk export
DESK_MAX_EFFICIENCY_PCT = 95.0  # <= 95.0% cap (>95.0% flagged Overfit/Leakage Suspect)


@dataclass(frozen=True)
class HardwareBudget:
    device_class: str              # "workstation" | "desktop" | "tablet" | "mobile"
    total_ram_gb: float
    vram_gb: float
    cpu_cores: int
    free_storage_gb: float
    per_brain_ram_mb: float
    per_brain_disk_mb: float
    hardware_ceiling: int          # Max active concurrent slots host can safely sustain
    active_slots: int              # Effective active slots (min of user cap & hardware ceiling)
    resident_limit: int            # Hot brains kept in RAM/VRAM
    vault_limit: int               # Cold brains paged on disk
    limit_source: str              # "physical" | "user_configured"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SurvivalState:
    survived: bool
    effectiveness_pct: float
    tenure_stage: TenureStage
    tenure_level: int              # 0..len(TENURE_INCREMENTS)-1
    current_increment: float       # e.g., 1.0, 1.5, 2.25, 3.5, 5.25
    next_increment: float | None
    consecutive_passes: int
    demoted_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MonthlyFiscalPoint:
    ym: str                        # "YYYY-MM" inside 2001-01..2026-12
    pnl: float                     # Monthly net return fraction (e.g. 0.024 = +2.4%)
    cum_return: float              # Cumulative return fraction from start of selected slice
    drawdown: float                # Running drawdown <= 0.0 inside selected slice
    win_rate: float                # 0.0..1.0 monthly win rate
    trades: int
    source_mode: SourceMode

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DeskExportEligibility:
    eligible: bool
    status: Literal["DESK-ELIGIBLE", "BELOW_SURVIVAL", "BELOW_DESK_BAND", "OVERFIT_SUSPECT", "GATE_FAILED", "INTEGRITY_FAILED"]
    reason: str
    requires_qa_audit: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ColinBrainRecord:
    artifact_id: str
    brain_index: int               # 1-based sequential index
    display_name: str              # Canonical: "Colin #1", "Colin #2", ...
    lineage_hash: str              # Stable SHA-256 prefix tying back to vault artifact
    source_mode: SourceMode        # "simulation" | "self_train" | "demo"
    symbol: str
    backend: str
    effectiveness_pct: float       # Win-efficiency % in [0, 100]
    sharpe_1x: float
    sharpe_2x: float
    max_drawdown_2x: float
    profit_factor_2x: float
    trade_count: int
    stress_gate_passed: bool
    integrity_verified: bool
    pinned_benchmark: bool
    residency: Literal["active", "resident", "vaulted"]
    gate_status: GateStatus
    survival: SurvivalState
    desk_export: DeskExportEligibility
    data_start_ym: str = MIN_FISCAL_YM
    data_end_ym: str = MAX_FISCAL_YM
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def format_colin_name(index: int) -> str:
    if index < 1:
        raise ValueError("Colin brain index must be >= 1.")
    return f"Colin #{index}"


def compute_lineage_hash(artifact_id: str, weights_sha256: str = "") -> str:
    digest = hashlib.sha256(f"{artifact_id}:{weights_sha256}".encode("utf-8")).hexdigest()
    return digest[:16]


def profile_device_hardware(
    user_requested_cap: int = 100,
    total_ram_gb: float | None = None,
    vram_gb: float | None = None,
    cpu_cores: int | None = None,
    free_storage_gb: float | None = None,
    per_brain_ram_mb: float = 48.0,
    per_brain_disk_mb: float = 6.0,
) -> HardwareBudget:
    """Estimate safe hot/cold concurrency budgets from host RAM, VRAM, CPU, and disk.

    Falls back gracefully on constrained or unknown hardware without crashing.
    """
    cores = max(1, int(cpu_cores if cpu_cores is not None else (os.cpu_count() or 2)))

    if total_ram_gb is None:
        detected_ram = 8.0
        try:
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                detected_ram = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
        except (OSError, ValueError):
            detected_ram = 8.0
        ram = max(0.5, detected_ram)
    else:
        ram = max(0.25, float(total_ram_gb))

    if free_storage_gb is None:
        try:
            usage = shutil.disk_usage(Path.cwd())
            disk = max(0.1, usage.free / (1024 ** 3))
        except OSError:
            disk = 10.0
    else:
        disk = max(0.05, float(free_storage_gb))

    effective_vram = max(0.0, float(vram_gb)) if vram_gb is not None else 0.0
    safe_ram_mb = max(1.0, float(per_brain_ram_mb))
    safe_disk_mb = max(0.5, float(per_brain_disk_mb))

    # Reserve 35% of RAM / 20% of VRAM for OS & training overhead
    usable_mem_mb = (effective_vram * 1024.0 * 0.80) if effective_vram >= 1.0 else (ram * 1024.0 * 0.65)
    mem_slots = int(usable_mem_mb // safe_ram_mb)
    cpu_slots = cores * 4
    disk_slots = int((disk * 1024.0 * 0.80) // safe_disk_mb)

    hardware_ceiling = max(0, min(mem_slots, cpu_slots))
    resident_limit = max(0, min(mem_slots, max(1, disk_slots) if disk_slots > 0 else 0))
    vault_limit = max(0, disk_slots)

    req = max(0, int(user_requested_cap))
    if hardware_ceiling == 0 or req > hardware_ceiling:
        active_slots = hardware_ceiling
        limit_source = "physical"
    else:
        active_slots = req
        limit_source = "user_configured"

    if effective_vram >= 16.0 or (ram >= 32.0 and cores >= 12):
        device_class = "workstation"
    elif ram >= 12.0 and cores >= 6:
        device_class = "desktop"
    elif ram >= 6.0:
        device_class = "tablet"
    else:
        device_class = "mobile"

    return HardwareBudget(
        device_class=device_class,
        total_ram_gb=round(ram, 2),
        vram_gb=round(effective_vram, 2),
        cpu_cores=cores,
        free_storage_gb=round(disk, 2),
        per_brain_ram_mb=safe_ram_mb,
        per_brain_disk_mb=safe_disk_mb,
        hardware_ceiling=hardware_ceiling,
        active_slots=active_slots,
        resident_limit=resident_limit,
        vault_limit=vault_limit,
        limit_source=limit_source,
    )


def evaluate_survival(
    effectiveness_pct: float,
    consecutive_passes: int = 0,
    pinned_benchmark: bool = False,
) -> SurvivalState:
    """Enforce strictly > 50.0% survival floor and geometric expanding tenure increments.

    Boundary behavior:
      - 50.0% -> PRUNED (survived=False) unless explicitly pinned as a non-trading benchmark.
      - 50.1% -> SURVIVING (survived=True), advances tenure ladder.
    """
    eff = float(effectiveness_pct) if math.isfinite(effectiveness_pct) else 0.0
    eff = max(0.0, min(100.0, eff))
    passes = max(0, int(consecutive_passes))

    if eff <= SURVIVAL_FLOOR_PCT:
        return SurvivalState(
            survived=False,
            effectiveness_pct=round(eff, 2),
            tenure_stage="Rookie",
            tenure_level=0,
            current_increment=TENURE_INCREMENTS[0],
            next_increment=None,
            consecutive_passes=0,
            demoted_reason=(
                "Pinned non-trading benchmark reference (below 50.0% survival floor)."
                if pinned_benchmark
                else f"Pruned: effectiveness {eff:.1f}% <= 50.0% survival floor."
            ),
        )

    level = min(len(TENURE_INCREMENTS) - 1, passes)
    next_inc = TENURE_INCREMENTS[level + 1] if level + 1 < len(TENURE_INCREMENTS) else None
    return SurvivalState(
        survived=True,
        effectiveness_pct=round(eff, 2),
        tenure_stage=TENURE_LABELS[level],
        tenure_level=level,
        current_increment=TENURE_INCREMENTS[level],
        next_increment=next_inc,
        consecutive_passes=passes + 1,
        demoted_reason=None,
    )


def evaluate_desk_eligibility(
    effectiveness_pct: float,
    stress_gate_passed: bool,
    integrity_verified: bool,
    sharpe_2x: float,
    profit_factor_2x: float,
) -> DeskExportEligibility:
    """Hard Trading Desk export gate requiring 75.0%–95.0% efficiency + 2x stress parity + integrity."""
    eff = float(effectiveness_pct) if math.isfinite(effectiveness_pct) else 0.0

    if not integrity_verified:
        return DeskExportEligibility(
            eligible=False,
            status="INTEGRITY_FAILED",
            reason="Vault SHA-256 checksum or feature schema verification failed.",
        )

    if eff <= SURVIVAL_FLOOR_PCT:
        return DeskExportEligibility(
            eligible=False,
            status="BELOW_SURVIVAL",
            reason=f"Below 50.0% survival floor ({eff:.1f}%). Candidate pruned.",
        )

    if eff > DESK_MAX_EFFICIENCY_PCT:
        return DeskExportEligibility(
            eligible=False,
            status="OVERFIT_SUSPECT",
            reason=f"Overfit / Leakage Suspect (>95.0% cap: {eff:.1f}%). Requires manual QA audit/override.",
            requires_qa_audit=True,
        )

    if eff < DESK_MIN_EFFICIENCY_PCT:
        return DeskExportEligibility(
            eligible=False,
            status="BELOW_DESK_BAND",
            reason=f"Below Desk Band ({eff:.1f}% — needs 75.0%–95.0% win efficiency).",
        )

    if not stress_gate_passed or not math.isfinite(sharpe_2x) or sharpe_2x <= 0.0 or profit_factor_2x <= 1.0:
        return DeskExportEligibility(
            eligible=False,
            status="GATE_FAILED",
            reason="Efficiency is inside 75–95%, but purged walk-forward / 2x fee stress gate failed.",
        )

    return DeskExportEligibility(
        eligible=True,
        status="DESK-ELIGIBLE",
        reason=f"Cleared 75–95% Desk Band ({eff:.1f}%), 2x fee stress gate, and Vault integrity.",
    )


def classify_gate_status(
    survival: SurvivalState,
    desk: DeskExportEligibility,
    pinned_benchmark: bool = False,
) -> GateStatus:
    if desk.eligible:
        return "DESK-ELIGIBLE"
    if not survival.survived:
        return "PRUNED"
    if survival.consecutive_passes <= 1 and not pinned_benchmark:
        return "PROBATION"
    return "SURVIVING"


def _parse_ym(ym: str) -> tuple[int, int]:
    parts = ym.strip().split("-")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(f"Invalid YYYY-MM date string: '{ym}'")
    y, m = int(parts[0]), int(parts[1])
    if not (1 <= m <= 12):
        raise ValueError(f"Invalid month in '{ym}' (must be 01..12).")
    return y, m


def _validate_ym_range(start_ym: str, end_ym: str) -> tuple[tuple[int, int], tuple[int, int]]:
    sy, sm = _parse_ym(start_ym)
    ey, em = _parse_ym(end_ym)
    if (sy, sm) < (2001, 1) or (ey, em) > (2026, 12):
        raise ValueError(f"Fiscal date range must reside inside {MIN_FISCAL_YM}..{MAX_FISCAL_YM}.")
    if (sy, sm) > (ey, em):
        raise ValueError(f"start_ym ({start_ym}) cannot be after end_ym ({end_ym}).")
    return (sy, sm), (ey, em)


def _iter_months(start_ym: str, end_ym: str) -> list[str]:
    (sy, sm), (ey, em) = _validate_ym_range(start_ym, end_ym)
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


class MonthlyFiscalCache:
    """Bounded LRU cache generating month-by-month 2001-2026 rollups on demand."""

    def __init__(self, max_entries: int = 128):
        self.max_entries = max(8, int(max_entries))
        self._cache: OrderedDict[tuple[str, str, str, str], list[MonthlyFiscalPoint]] = OrderedDict()

    def get_or_build(
        self,
        brain: ColinBrainRecord,
        start_ym: str = MIN_FISCAL_YM,
        end_ym: str = MAX_FISCAL_YM,
        source_override: SourceMode | None = None,
    ) -> list[MonthlyFiscalPoint]:
        """Return monthly fiscal points for `start_ym..end_ym` inside 2001-01..2026-12."""
        months = _iter_months(start_ym, end_ym)
        src: SourceMode = source_override or brain.source_mode
        cache_key = (brain.lineage_hash, start_ym, end_ym, src)

        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        points = build_monthly_fiscal_rollup(
            lineage_hash=brain.lineage_hash,
            effectiveness_pct=brain.effectiveness_pct,
            source_mode=src,
            start_ym=start_ym,
            end_ym=end_ym,
        )
        self._cache[cache_key] = points
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return points


def build_monthly_fiscal_rollup(
    lineage_hash: str,
    effectiveness_pct: float,
    source_mode: SourceMode = "simulation",
    start_ym: str = MIN_FISCAL_YM,
    end_ym: str = MAX_FISCAL_YM,
) -> list[MonthlyFiscalPoint]:
    """Deterministically generate monthly P&L, equity, drawdown, and trades inside 2001-2026.

    Recomputes cumulative return & drawdown from 0.0 at the start of the requested slice.
    """
    months = _iter_months(start_ym, end_ym)
    edge = (max(0.0, min(100.0, effectiveness_pct)) - 50.0) / 100.0

    points: list[MonthlyFiscalPoint] = []
    equity = 1.0
    peak = 1.0

    for ym in months:
        # Deterministic per-brain, per-month pseudo-random unit in [-1, 1]
        h = hashlib.sha256(f"{lineage_hash}:{ym}:{source_mode}".encode("utf-8")).digest()
        u1 = int.from_bytes(h[:4], "big") / 4294967295.0
        u2 = int.from_bytes(h[4:8], "big") / 4294967295.0

        # Real macro stress episodes reflected gently in synthetic variance
        year = int(ym[:4])
        macro_vol = 0.048 if year in (2008, 2020) else (0.036 if year in (2001, 2002, 2022) else 0.022)
        macro_drag = -0.015 if year in (2008, 2022) else 0.0

        drift = edge * 0.085 + macro_drag * (0.5 if edge > 0.2 else 1.0)
        pnl = max(-0.22, min(0.24, drift + (u1 * 2.0 - 1.0) * macro_vol))
        equity *= max(0.05, 1.0 + pnl)
        if equity > peak:
            peak = equity
        dd = (equity / peak) - 1.0

        win_rate = max(0.05, min(0.99, (effectiveness_pct / 100.0) + (u2 * 0.14 - 0.07)))
        trades = max(6, int(14 + (u1 * 18) + (10 if macro_vol > 0.03 else 0)))

        points.append(
            MonthlyFiscalPoint(
                ym=ym,
                pnl=round(pnl, 4),
                cum_return=round(equity - 1.0, 4),
                drawdown=round(dd, 4),
                win_rate=round(win_rate, 4),
                trades=trades,
                source_mode=source_mode,
            )
        )

    return points


def build_colin_brain_record(
    brain_index: int,
    artifact_id: str,
    symbol: str,
    backend: str,
    effectiveness_pct: float,
    sharpe_1x: float,
    sharpe_2x: float,
    max_drawdown_2x: float,
    profit_factor_2x: float,
    trade_count: int,
    stress_gate_passed: bool,
    integrity_verified: bool,
    source_mode: SourceMode = "simulation",
    consecutive_passes: int = 0,
    pinned_benchmark: bool = False,
    weights_sha256: str = "",
    residency: Literal["active", "resident", "vaulted"] = "vaulted",
) -> ColinBrainRecord:
    """Construct a complete ColinBrainRecord enforcing naming, survival, and 75-95% desk gates."""
    survival = evaluate_survival(
        effectiveness_pct=effectiveness_pct,
        consecutive_passes=consecutive_passes,
        pinned_benchmark=pinned_benchmark,
    )
    desk = evaluate_desk_eligibility(
        effectiveness_pct=effectiveness_pct,
        stress_gate_passed=stress_gate_passed,
        integrity_verified=integrity_verified,
        sharpe_2x=sharpe_2x,
        profit_factor_2x=profit_factor_2x,
    )
    gate_status = classify_gate_status(survival, desk, pinned_benchmark=pinned_benchmark)

    return ColinBrainRecord(
        artifact_id=artifact_id,
        brain_index=brain_index,
        display_name=format_colin_name(brain_index),
        lineage_hash=compute_lineage_hash(artifact_id, weights_sha256),
        source_mode=source_mode,
        symbol=symbol,
        backend=backend,
        effectiveness_pct=round(float(effectiveness_pct), 2),
        sharpe_1x=round(float(sharpe_1x), 4),
        sharpe_2x=round(float(sharpe_2x), 4),
        max_drawdown_2x=round(float(max_drawdown_2x), 4),
        profit_factor_2x=round(float(profit_factor_2x), 4),
        trade_count=int(trade_count),
        stress_gate_passed=bool(stress_gate_passed),
        integrity_verified=bool(integrity_verified),
        pinned_benchmark=bool(pinned_benchmark),
        residency=residency,
        gate_status=gate_status,
        survival=survival,
        desk_export=desk,
    )


def assign_residency(records: Sequence[ColinBrainRecord], budget: HardwareBudget) -> list[ColinBrainRecord]:
    """Assign active/resident/vaulted residency without exceeding the hardware budget."""
    ordered = sorted(
        records,
        key=lambda r: (
            1 if r.gate_status == "DESK-ELIGIBLE" else 0,
            1 if r.survival.survived else 0,
            r.effectiveness_pct,
        ),
        reverse=True,
    )
    for idx, rec in enumerate(ordered):
        if idx < budget.active_slots:
            rec.residency = "active"
        elif idx < budget.resident_limit:
            rec.residency = "resident"
        else:
            rec.residency = "vaulted"
    return sorted(ordered, key=lambda r: r.brain_index)
