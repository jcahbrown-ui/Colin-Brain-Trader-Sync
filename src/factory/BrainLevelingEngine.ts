/**
 * Uncapped Merit-Based Leveling Engine with Tiered Empirical Experience Scaling.
 *
 * CRITICAL INVARIANTS:
 * - Brains start at Level 1 and climb indefinitely (`INT_MAX = 2,147,483,647`, O(1) memory).
 * - Promotion / CHIEF readiness floor: Level 20.
 * - Tiered Experience Multipliers strictly by execution realism:
 *     * SIMULATION  (End Sim / Walk-Forward on real slices) -> 0.25x XP
 *     * RETRAINING  (Goal-directed multi-regime re-edu)     -> 0.50x XP
 *     * LIVE_TRADING (CHIEF / Paper-Live Desk trades)       -> 1.00x XP
 * - XP is FROZEN immediately whenever realTradeCount < minTrades,
 *   efficiency > 95.0% (OVERFIT_SUSPECT), or survival <= 50.0% floor.
 */

export const MAX_BRAIN_LEVEL = 2147483647; // Int32 MAX_VALUE
export const PROMOTION_LEVEL_FLOOR = 20;
export const XP_PER_LEVEL_BASE = 100;

export type ExperienceSource = 'SIMULATION' | 'RETRAINING' | 'LIVE_TRADING';

export const EXPERIENCE_MULTIPLIERS: Readonly<Record<ExperienceSource, number>> = {
  SIMULATION: 0.25,
  RETRAINING: 0.5,
  LIVE_TRADING: 1.0,
};

export type XpMilestoneType =
  | 'FULL_MATRIX_SIM'
  | 'REAL_MULTI_ERA_DEMO'
  | 'OOS_EVALUATION'
  | 'REEDUCATION_RETRAIN'
  | 'LIVE_DESK_TRADE';

export interface BrainXpLedger {
  level: number;
  totalXp: number;
  simXp: number;
  multiEraXp: number;
  oosXp: number;
  retrainXp: number;
  liveXp: number;
  xpFrozenReason: string | null;
  lastMilestone: XpMilestoneType | null;
  lastSource: ExperienceSource | null;
}

export function createInitialXpLedger(): BrainXpLedger {
  return {
    level: 1,
    totalXp: 0,
    simXp: 0,
    multiEraXp: 0,
    oosXp: 0,
    retrainXp: 0,
    liveXp: 0,
    xpFrozenReason: null,
    lastMilestone: null,
    lastSource: null,
  };
}

/** Constant-time O(1) closed-form level calculation from cumulative XP. */
export function computeLevelFromXp(totalXp: number): number {
  const safe = Math.max(0, Math.floor(totalXp));
  const lvl = 1 + Math.floor(safe / XP_PER_LEVEL_BASE);
  return Math.min(MAX_BRAIN_LEVEL, Math.max(1, lvl));
}

export function mapMilestoneToSource(milestone: XpMilestoneType): ExperienceSource {
  if (milestone === 'REEDUCATION_RETRAIN') return 'RETRAINING';
  if (milestone === 'LIVE_DESK_TRADE') return 'LIVE_TRADING';
  return 'SIMULATION';
}

/**
 * Normalize legacy persisted ledgers (pre-tiered XP) safely with `liveXp = 0`.
 */
export function normalizeXpLedger(raw: Partial<BrainXpLedger> | undefined | null): BrainXpLedger {
  const base = createInitialXpLedger();
  if (!raw) return base;
  const totalXp = Math.max(0, Number(raw.totalXp) || 0);
  return {
    level: computeLevelFromXp(totalXp),
    totalXp,
    simXp: Math.max(0, Number(raw.simXp) || 0),
    multiEraXp: Math.max(0, Number(raw.multiEraXp) || 0),
    oosXp: Math.max(0, Number(raw.oosXp) || 0),
    retrainXp: Math.max(0, Number(raw.retrainXp) || 0),
    liveXp: Math.max(0, Number(raw.liveXp) || 0),
    xpFrozenReason: raw.xpFrozenReason ?? null,
    lastMilestone: raw.lastMilestone ?? null,
    lastSource: raw.lastSource ?? null,
  };
}

/**
 * Deterministic source-weighted trade XP helper proving exact
 * `0.25x` (SIMULATION) / `0.50x` (RETRAINING) / `1.00x` (LIVE_TRADING) scaling
 * for identical trade inputs.
 */
export function computeScaledTradeXp(baseTradeXp: number, source: ExperienceSource): number {
  if (!Number.isFinite(baseTradeXp) || baseTradeXp <= 0) return 0;
  return baseTradeXp * EXPERIENCE_MULTIPLIERS[source];
}

export function awardTieredTradeXp(
  ledger: BrainXpLedger,
  source: ExperienceSource,
  opts: {
    baseTradeXp: number;
    realTradeCount: number;
    efficiencyPct: number;
    survivalPct: number;
    minTradesRequired?: number;
  }
): { ledger: BrainXpLedger; awardedXp: number; multiplier: number } {
  const safeLedger = normalizeXpLedger(ledger);
  const minTrades = opts.minTradesRequired ?? 20;
  const multiplier = EXPERIENCE_MULTIPLIERS[source];

  if (opts.realTradeCount < minTrades) {
    return {
      ledger: {
        ...safeLedger,
        xpFrozenReason: `Unverified: ${opts.realTradeCount}/${minTrades} real OOS trades.`,
      },
      awardedXp: 0,
      multiplier,
    };
  }
  if (opts.efficiencyPct > 95.0) {
    return {
      ledger: {
        ...safeLedger,
        xpFrozenReason: `XP frozen: overfit/leakage suspect (${opts.efficiencyPct.toFixed(1)}% > 95.0% cap).`,
      },
      awardedXp: 0,
      multiplier,
    };
  }
  if (opts.survivalPct <= 50.0) {
    return {
      ledger: {
        ...safeLedger,
        xpFrozenReason: `XP frozen: below survival floor (${opts.survivalPct.toFixed(1)}% <= 50.0%).`,
      },
      awardedXp: 0,
      multiplier,
    };
  }

  const awardedXp = computeScaledTradeXp(opts.baseTradeXp, source);
  const totalXp = Math.min(MAX_BRAIN_LEVEL * XP_PER_LEVEL_BASE, safeLedger.totalXp + awardedXp);
  const milestone: XpMilestoneType =
    source === 'LIVE_TRADING'
      ? 'LIVE_DESK_TRADE'
      : source === 'RETRAINING'
      ? 'REEDUCATION_RETRAIN'
      : 'FULL_MATRIX_SIM';

  return {
    ledger: {
      level: computeLevelFromXp(totalXp),
      totalXp,
      simXp: safeLedger.simXp + (source === 'SIMULATION' ? awardedXp : 0),
      multiEraXp: safeLedger.multiEraXp,
      oosXp: safeLedger.oosXp,
      retrainXp: safeLedger.retrainXp + (source === 'RETRAINING' ? awardedXp : 0),
      liveXp: safeLedger.liveXp + (source === 'LIVE_TRADING' ? awardedXp : 0),
      xpFrozenReason: null,
      lastMilestone: milestone,
      lastSource: source,
    },
    awardedXp,
    multiplier,
  };
}

export function awardVerifiedXp(
  ledger: BrainXpLedger,
  milestone: XpMilestoneType,
  opts: {
    realTradeCount: number;
    efficiencyPct: number;
    survivalPct: number;
    minTradesRequired?: number;
    regimesCovered?: number;
    retrainImproved?: boolean;
  }
): BrainXpLedger {
  const safeLedger = normalizeXpLedger(ledger);
  const minTrades = opts.minTradesRequired ?? 20;

  if (opts.realTradeCount < minTrades) {
    return {
      ...safeLedger,
      xpFrozenReason: `Unverified: ${opts.realTradeCount}/${minTrades} real OOS trades.`,
    };
  }
  if (opts.efficiencyPct > 95.0) {
    return {
      ...safeLedger,
      xpFrozenReason: `XP frozen: overfit/leakage suspect (${opts.efficiencyPct.toFixed(1)}% > 95.0% cap).`,
    };
  }
  if (opts.survivalPct <= 50.0) {
    return {
      ...safeLedger,
      xpFrozenReason: `XP frozen: below survival floor (${opts.survivalPct.toFixed(1)}% <= 50.0%).`,
    };
  }

  let baseGain = 0;
  const effBonus = Math.max(0, Math.round((opts.efficiencyPct - 50) * 18));
  const tradeBonus = Math.min(900, opts.realTradeCount * 4);
  const regimeMult = Math.max(1, Math.min(3, opts.regimesCovered ?? 1));

  if (milestone === 'FULL_MATRIX_SIM') {
    baseGain = 650 + effBonus + tradeBonus;
  } else if (milestone === 'REAL_MULTI_ERA_DEMO') {
    baseGain = (850 + effBonus + tradeBonus) * regimeMult;
  } else if (milestone === 'OOS_EVALUATION') {
    baseGain = 900 + Math.round(effBonus * 1.4) + tradeBonus;
  } else if (milestone === 'REEDUCATION_RETRAIN') {
    baseGain = opts.retrainImproved ? 1100 + effBonus : 350;
  } else if (milestone === 'LIVE_DESK_TRADE') {
    baseGain = 650 + effBonus + tradeBonus;
  }

  const source = mapMilestoneToSource(milestone);
  const gain = Number((baseGain * EXPERIENCE_MULTIPLIERS[source]).toFixed(2));
  const totalXp = Math.min(MAX_BRAIN_LEVEL * XP_PER_LEVEL_BASE, safeLedger.totalXp + gain);
  const level = computeLevelFromXp(totalXp);

  return {
    level,
    totalXp,
    simXp: safeLedger.simXp + (milestone === 'FULL_MATRIX_SIM' ? gain : 0),
    multiEraXp: safeLedger.multiEraXp + (milestone === 'REAL_MULTI_ERA_DEMO' ? gain : 0),
    oosXp: safeLedger.oosXp + (milestone === 'OOS_EVALUATION' ? gain : 0),
    retrainXp: safeLedger.retrainXp + (milestone === 'REEDUCATION_RETRAIN' ? gain : 0),
    liveXp: safeLedger.liveXp + (milestone === 'LIVE_DESK_TRADE' ? gain : 0),
    xpFrozenReason: null,
    lastMilestone: milestone,
    lastSource: source,
  };
}
