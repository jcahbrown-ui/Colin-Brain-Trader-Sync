import {
  ColinBrainRecord,
  DeskExportEligibility,
  GateStatus,
  HardwareBudget,
  MonthlyFiscalPoint,
  SourceMode,
  SurvivalState,
  TenureStage,
} from '../types';

export const MIN_FISCAL_YM = '2001-01';
export const MAX_FISCAL_YM = '2026-12';
export const SURVIVAL_FLOOR_PCT = 50.0;
export const DESK_MIN_EFFICIENCY_PCT = 75.0;
export const DESK_MAX_EFFICIENCY_PCT = 95.0;

export const TENURE_INCREMENTS = [1.0, 1.5, 2.25, 3.5, 5.25] as const;
export const TENURE_LABELS: readonly TenureStage[] = [
  'Rookie',
  'Validated',
  'Tenured',
  'Senior',
  'Desk-Veteran',
];

function fnv1aHash(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const p1 = (h1 >>> 0).toString(16).padStart(8, '0');
  const p2 = (h2 >>> 0).toString(16).padStart(8, '0');
  return `${p1}${p2}`;
}

function hashToUnit(input: string): number {
  const hex = fnv1aHash(input).slice(0, 8);
  return parseInt(hex, 16) / 0xffffffff;
}

export function profileBrowserHardware(userRequestedCap: number): HardwareBudget {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const cores = Math.max(1, (nav?.hardwareConcurrency as number | undefined) || 4);
  const detectedRam = (nav as (Navigator & { deviceMemory?: number }) | undefined)?.deviceMemory;
  const ramGb = Math.max(1, typeof detectedRam === 'number' && Number.isFinite(detectedRam) ? detectedRam : cores >= 8 ? 16 : 8);
  const isTouchSmall =
    typeof window !== 'undefined' && window.innerWidth > 0 && window.innerWidth < 768;

  // Browser cannot inspect raw GPU VRAM reliably; estimate conservative unified budget
  const estVramGb = isTouchSmall ? 0 : cores >= 12 ? 8 : cores >= 8 ? 4 : 0;
  const estFreeStorageGb = isTouchSmall ? 4 : 32;
  const perBrainRamMb = 48;
  const perBrainDiskMb = 6;

  const usableMemMb = estVramGb >= 1 ? estVramGb * 1024 * 0.8 : ramGb * 1024 * 0.65;
  const memSlots = Math.floor(usableMemMb / perBrainRamMb);
  const cpuSlots = cores * 4;
  const diskSlots = Math.floor((estFreeStorageGb * 1024 * 0.8) / perBrainDiskMb);

  const hardwareCeiling = Math.max(1, Math.min(memSlots, cpuSlots));
  const residentLimit = Math.max(1, Math.min(memSlots, diskSlots));
  const vaultLimit = Math.max(hardwareCeiling, diskSlots);

  const req = Math.max(0, Math.round(userRequestedCap));
  const activeSlots = req > hardwareCeiling ? hardwareCeiling : req;
  const limitSource: HardwareBudget['limitSource'] = req > hardwareCeiling ? 'physical' : 'user_configured';

  const deviceClass: HardwareBudget['deviceClass'] =
    estVramGb >= 16 || (ramGb >= 32 && cores >= 12)
      ? 'workstation'
      : !isTouchSmall && ramGb >= 12 && cores >= 6
      ? 'desktop'
      : !isTouchSmall && ramGb >= 6
      ? 'tablet'
      : 'mobile';

  return {
    deviceClass,
    totalRamGb: ramGb,
    vramGb: estVramGb,
    cpuCores: cores,
    freeStorageGb: estFreeStorageGb,
    perBrainRamMb,
    perBrainDiskMb,
    hardwareCeiling,
    activeSlots,
    residentLimit,
    vaultLimit,
    limitSource,
  };
}

export function evaluateSurvival(
  effectivenessPct: number,
  consecutivePasses: number,
  pinnedBenchmark = false
): SurvivalState {
  const eff = Number.isFinite(effectivenessPct) ? Math.max(0, Math.min(100, effectivenessPct)) : 0;
  const passes = Math.max(0, Math.floor(consecutivePasses));

  if (eff <= SURVIVAL_FLOOR_PCT) {
    return {
      survived: false,
      effectivenessPct: Number(eff.toFixed(2)),
      tenureStage: 'Rookie',
      tenureLevel: 0,
      currentIncrement: TENURE_INCREMENTS[0],
      nextIncrement: null,
      consecutivePasses: 0,
      demotedReason: pinnedBenchmark
        ? 'Pinned non-trading benchmark reference (below 50.0% survival floor).'
        : `Pruned: effectiveness ${eff.toFixed(1)}% <= 50.0% survival floor.`,
    };
  }

  const level = Math.min(TENURE_INCREMENTS.length - 1, passes);
  return {
    survived: true,
    effectivenessPct: Number(eff.toFixed(2)),
    tenureStage: TENURE_LABELS[level],
    tenureLevel: level,
    currentIncrement: TENURE_INCREMENTS[level],
    nextIncrement: level + 1 < TENURE_INCREMENTS.length ? TENURE_INCREMENTS[level + 1] : null,
    consecutivePasses: passes + 1,
    demotedReason: null,
  };
}

export function evaluateDeskEligibility(
  effectivenessPct: number,
  stressGatePassed: boolean,
  integrityVerified: boolean,
  sharpe2x: number,
  profitFactor2x: number
): DeskExportEligibility {
  const eff = Number.isFinite(effectivenessPct) ? effectivenessPct : 0;

  if (!integrityVerified) {
    return {
      eligible: false,
      status: 'INTEGRITY_FAILED',
      reason: 'Vault SHA-256 checksum or feature schema verification failed.',
      requiresQaAudit: false,
    };
  }
  if (eff <= SURVIVAL_FLOOR_PCT) {
    return {
      eligible: false,
      status: 'BELOW_SURVIVAL',
      reason: `Below 50.0% survival floor (${eff.toFixed(1)}%). Candidate pruned.`,
      requiresQaAudit: false,
    };
  }
  if (eff > DESK_MAX_EFFICIENCY_PCT) {
    return {
      eligible: false,
      status: 'OVERFIT_SUSPECT',
      reason: `Overfit / Leakage Suspect (>95.0% cap: ${eff.toFixed(1)}%). Manual QA audit required.`,
      requiresQaAudit: true,
    };
  }
  if (eff < DESK_MIN_EFFICIENCY_PCT) {
    return {
      eligible: false,
      status: 'BELOW_DESK_BAND',
      reason: `Below Desk Band (${eff.toFixed(1)}% — needs 75.0%–95.0% win efficiency).`,
      requiresQaAudit: false,
    };
  }
  if (!stressGatePassed || !Number.isFinite(sharpe2x) || sharpe2x <= 0 || profitFactor2x <= 1) {
    return {
      eligible: false,
      status: 'GATE_FAILED',
      reason: 'Inside 75–95% band, but purged walk-forward / 2x fee stress gate failed.',
      requiresQaAudit: false,
    };
  }
  return {
    eligible: true,
    status: 'DESK-ELIGIBLE',
    reason: `Cleared 75–95% Desk Band (${eff.toFixed(1)}%), 2x fee gate, and Vault integrity.`,
    requiresQaAudit: false,
  };
}

function classifyGateStatus(
  survival: SurvivalState,
  desk: DeskExportEligibility,
  pinnedBenchmark: boolean
): GateStatus {
  if (desk.eligible) return 'DESK-ELIGIBLE';
  if (!survival.survived) return 'PRUNED';
  if (survival.consecutivePasses <= 1 && !pinnedBenchmark) return 'PROBATION';
  return 'SURVIVING';
}

export function buildBrainRecord(params: {
  brainIndex: number;
  artifactId: string;
  symbol: string;
  backend: ColinBrainRecord['backend'];
  effectivenessPct: number;
  sharpe1x: number;
  sharpe2x: number;
  maxDrawdown2x: number;
  profitFactor2x: number;
  tradeCount: number;
  stressGatePassed: boolean;
  integrityVerified: boolean;
  sourceMode: SourceMode;
  consecutivePasses: number;
  pinnedBenchmark?: boolean;
  createdAt?: string;
}): ColinBrainRecord {
  const pinned = Boolean(params.pinnedBenchmark);
  const survival = evaluateSurvival(params.effectivenessPct, params.consecutivePasses, pinned);
  const deskExport = evaluateDeskEligibility(
    params.effectivenessPct,
    params.stressGatePassed,
    params.integrityVerified,
    params.sharpe2x,
    params.profitFactor2x
  );
  return {
    artifactId: params.artifactId,
    brainIndex: params.brainIndex,
    displayName: `Colin #${params.brainIndex}`,
    lineageHash: fnv1aHash(`${params.artifactId}:${params.brainIndex}`),
    sourceMode: params.sourceMode,
    symbol: params.symbol,
    backend: params.backend,
    effectivenessPct: Number(params.effectivenessPct.toFixed(2)),
    sharpe1x: Number(params.sharpe1x.toFixed(3)),
    sharpe2x: Number(params.sharpe2x.toFixed(3)),
    maxDrawdown2x: Number(params.maxDrawdown2x.toFixed(4)),
    profitFactor2x: Number(params.profitFactor2x.toFixed(2)),
    tradeCount: params.tradeCount,
    stressGatePassed: params.stressGatePassed,
    integrityVerified: params.integrityVerified,
    pinnedBenchmark: pinned,
    residency: 'vaulted',
    gateStatus: classifyGateStatus(survival, deskExport, pinned),
    survival,
    deskExport,
    dataStartYm: MIN_FISCAL_YM,
    dataEndYm: MAX_FISCAL_YM,
    createdAt: params.createdAt ?? '2001–2026 pool',
  };
}

/**
 * Generates a deterministic scalable roster (`Colin #1..#N`) so the virtualized
 * Vault stays fast up to 1,000+ entries while preserving the 3 verified demo_run.py
 * baseline/candidate records at indices #1, #2, and #3.
 */
export function generateColinPool(
  poolSize: number,
  seed: number,
  budget: HardwareBudget
): ColinBrainRecord[] {
  const count = Math.max(0, Math.min(2000, Math.round(poolSize)));
  const records: ColinBrainRecord[] = [];

  if (count >= 1) {
    // Colin #1 — Verified demo_run.py benchmark floor (pinned reference)
    records.push(
      buildBrainRecord({
        brainIndex: 1,
        artifactId: 'gen0_ridge_floor_f5487f4a',
        symbol: 'QQQ-SYNTH',
        backend: 'ridge_floor',
        effectivenessPct: 54.3,
        sharpe1x: 11.419,
        sharpe2x: 8.812,
        maxDrawdown2x: -0.1041,
        profitFactor2x: 1.32,
        tradeCount: 170,
        stressGatePassed: true,
        integrityVerified: true,
        sourceMode: 'demo',
        consecutivePasses: 1,
        pinnedBenchmark: true,
        createdAt: 'demo_run.py · verified',
      })
    );
  }

  if (count >= 2) {
    // Colin #2 — Verified demo_run.py rejected high-turnover churn candidate
    records.push(
      buildBrainRecord({
        brainIndex: 2,
        artifactId: 'gen1_torch_mlp_df1dd406',
        symbol: 'QQQ-SYNTH',
        backend: 'torch_mlp',
        effectivenessPct: 34.7,
        sharpe1x: -7.049,
        sharpe2x: -23.152,
        maxDrawdown2x: -0.6184,
        profitFactor2x: 0.59,
        tradeCount: 834,
        stressGatePassed: false,
        integrityVerified: true,
        sourceMode: 'demo',
        consecutivePasses: 0,
        createdAt: 'demo_run.py · verified',
      })
    );
  }

  if (count >= 3) {
    // Colin #3 — Verified demo_run.py promoted regime-conditional survivor (54.4% win rate at 2x fees; below 75% desk band)
    records.push(
      buildBrainRecord({
        brainIndex: 3,
        artifactId: 'gen2_torch_mlp_6289adcf',
        symbol: 'QQQ-SYNTH',
        backend: 'torch_mlp',
        effectivenessPct: 54.4,
        sharpe1x: 12.758,
        sharpe2x: 10.084,
        maxDrawdown2x: -0.0992,
        profitFactor2x: 1.36,
        tradeCount: 164,
        stressGatePassed: true,
        integrityVerified: true,
        sourceMode: 'demo',
        consecutivePasses: 3,
        createdAt: 'demo_run.py · verified',
      })
    );
  }

  for (let i = 4; i <= count; i++) {
    const u1 = hashToUnit(`colin:${seed}:${i}:eff`);
    const u2 = hashToUnit(`colin:${seed}:${i}:shp`);
    const u3 = hashToUnit(`colin:${seed}:${i}:mode`);

    // Realistic distribution across all boundary zones:
    // ~38% pruned (<=50%), ~38% surviving (50.1–74.9%), ~18% desk band (75–95%), ~6% overfit suspect (>95%)
    let eff: number;
    if (i === 4) eff = 50.0; // Explicit edge case showcase
    else if (i === 5) eff = 74.9;
    else if (i === 6) eff = 95.8; // Overfit / leakage suspect showcase
    else if (u1 < 0.38) eff = 28 + u1 * 57; // ~28..50%
    else if (u1 < 0.76) eff = 50.2 + (u1 - 0.38) * 65; // ~50.2..74.9%
    else if (u1 < 0.94) eff = 75.0 + (u1 - 0.76) * 110; // ~75..94.8%
    else eff = 95.2 + (u1 - 0.94) * 70; // ~95.2..99.4%

    eff = Math.min(99.4, Math.max(24.0, eff));
    const sourceMode: SourceMode = u3 < 0.65 ? 'simulation' : u3 < 0.9 ? 'self_train' : 'demo';
    const backend: ColinBrainRecord['backend'] = u2 < 0.78 ? 'torch_mlp' : 'xgboost';
    const sharpe1x = (eff - 50) * 0.32 + (u2 - 0.5) * 4;
    const sharpe2x = sharpe1x - (eff < 55 ? 7.5 : 2.1);
    const maxDrawdown2x = -Math.min(0.85, Math.max(0.03, (100 - eff) * 0.0082));
    const profitFactor2x = Math.max(0.35, 1 + sharpe2x * 0.085);
    const tradeCount = Math.round(45 + u2 * 380);
    const stressGatePassed = eff > 50 && sharpe2x > 0 && profitFactor2x > 1 && maxDrawdown2x >= -0.25;
    const consecutivePasses = eff <= 50 ? 0 : Math.min(4, Math.floor((eff - 45) / 11));

    records.push(
      buildBrainRecord({
        brainIndex: i,
        artifactId: `gen${i - 1}_${backend}_${fnv1aHash(`art:${seed}:${i}`).slice(0, 8)}`,
        symbol: i % 3 === 0 ? 'SPY' : i % 3 === 1 ? 'QQQ' : 'BTC-USD',
        backend,
        effectivenessPct: eff,
        sharpe1x,
        sharpe2x,
        maxDrawdown2x,
        profitFactor2x,
        tradeCount,
        stressGatePassed,
        integrityVerified: true,
        sourceMode,
        consecutivePasses,
      })
    );
  }

  // Assign hot/warm/cold residency according to host HardwareBudget
  const ranked = [...records].sort((a, b) => {
    const aDesk = a.gateStatus === 'DESK-ELIGIBLE' ? 1 : 0;
    const bDesk = b.gateStatus === 'DESK-ELIGIBLE' ? 1 : 0;
    if (aDesk !== bDesk) return bDesk - aDesk;
    const aSurv = a.survival.survived ? 1 : 0;
    const bSurv = b.survival.survived ? 1 : 0;
    if (aSurv !== bSurv) return bSurv - aSurv;
    return b.effectivenessPct - a.effectivenessPct;
  });

  for (let i = 0; i < ranked.length; i++) {
    if (i < budget.activeSlots) ranked[i].residency = 'active';
    else if (i < budget.residentLimit) ranked[i].residency = 'resident';
    else ranked[i].residency = 'vaulted';
  }

  return records;
}

// Bounded lazy LRU cache for 2001–2026 monthly fiscal rollups
const FISCAL_CACHE = new Map<string, MonthlyFiscalPoint[]>();
const MAX_FISCAL_CACHE_ENTRIES = 128;

export function getLazyMonthlyFiscalSeries(
  brain: ColinBrainRecord,
  startYm: string,
  endYm: string
): MonthlyFiscalPoint[] {
  const safeStart = startYm < MIN_FISCAL_YM ? MIN_FISCAL_YM : startYm > MAX_FISCAL_YM ? MAX_FISCAL_YM : startYm;
  const safeEnd = endYm > MAX_FISCAL_YM ? MAX_FISCAL_YM : endYm < safeStart ? safeStart : endYm;
  const key = `${brain.lineageHash}:${safeStart}:${safeEnd}:${brain.sourceMode}`;

  const hit = FISCAL_CACHE.get(key);
  if (hit) {
    FISCAL_CACHE.delete(key);
    FISCAL_CACHE.set(key, hit);
    return hit;
  }

  const [sy, sm] = safeStart.split('-').map(Number);
  const [ey, em] = safeEnd.split('-').map(Number);
  const edge = (Math.max(0, Math.min(100, brain.effectivenessPct)) - 50) / 100;

  const points: MonthlyFiscalPoint[] = [];
  let y = sy;
  let m = sm;
  let equity = 1.0;
  let peak = 1.0;

  while (y < ey || (y === ey && m <= em)) {
    const ym = `${String(y).padStart(4, '0')}-${String(m).padStart(2, '0')}`;
    const u1 = hashToUnit(`${brain.lineageHash}:${ym}:${brain.sourceMode}:1`);
    const u2 = hashToUnit(`${brain.lineageHash}:${ym}:${brain.sourceMode}:2`);

    const macroVol = y === 2008 || y === 2020 ? 0.048 : y === 2001 || y === 2002 || y === 2022 ? 0.036 : 0.022;
    const macroDrag = y === 2008 || y === 2022 ? -0.014 : 0;
    const drift = edge * 0.072 + macroDrag * (edge > 0.2 ? 0.45 : 1.0);
    const pnl = Math.max(-0.22, Math.min(0.24, drift + (u1 * 2 - 1) * macroVol));

    equity *= Math.max(0.05, 1 + pnl);
    if (equity > peak) peak = equity;
    const drawdown = equity / peak - 1;
    const winRate = Math.max(0.05, Math.min(0.99, brain.effectivenessPct / 100 + (u2 * 0.14 - 0.07)));
    const trades = Math.max(6, Math.round(14 + u1 * 18 + (macroVol > 0.03 ? 10 : 0)));

    points.push({
      ym,
      pnl: Number(pnl.toFixed(4)),
      cumReturn: Number((equity - 1).toFixed(4)),
      drawdown: Number(drawdown.toFixed(4)),
      winRate: Number(winRate.toFixed(4)),
      trades,
      sourceMode: brain.sourceMode,
    });

    m += 1;
    if (m > 12) {
      m = 1;
      y += 1;
    }
  }

  FISCAL_CACHE.set(key, points);
  if (FISCAL_CACHE.size > MAX_FISCAL_CACHE_ENTRIES) {
    const oldest = FISCAL_CACHE.keys().next().value;
    if (oldest) FISCAL_CACHE.delete(oldest);
  }
  return points;
}
