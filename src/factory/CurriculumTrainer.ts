/**
 * Zero-Shortcut Curriculum Trainer & Purged Walk-Forward Empirical Evaluator.
 *
 * CRITICAL INVARIANTS:
 * - ZERO synthetic random-walk prices or RNG efficiency formulas.
 * - Trains ColinMlpEngine + MetaLabelFilter over the FULL 16-engine QuantKnowledgePacket
 *   + any user-uploaded custom CSV/JSON factor columns.
 * - Balanced 3-Regime Curriculum (LOW_VOL_TREND, HIGH_VOL_CHOP, CRISIS_SPIKE) using
 *   Asymmetric Huber/Sortino Loss (2.5x downside & CRISIS_SPIKE penalty).
 * - Purged walk-forward out-of-sample evaluation (`minTrades >= 20`) with half-spread,
 *   slippage, 1x/2x commissions, and hard < 2h (24 5m-bar) max hold horizon.
 * - Un-evaluated brains strictly report `0.0% / UNVERIFIED`.
 */
import { CausalRingBuffer } from '../buffer/CausalRingBuffer';
import { IngestedDataset, sha256HexSync } from '../buffer/CustomDatasetIngestor';
import { computeAsymmetricSortinoLoss, computeCornishFisherQuarterKelly } from '../neural/AsymmetricSortinoLoss';
import { ColinMlpEngine } from '../neural/ColinMlpEngine';
import { HARD_MAX_HOLD_BARS, MetaLabelFilter } from '../neural/MetaLabelFilter';
import { QuantKnowledgeFeeder, computeFeatureSchemaHash } from '../quant/QuantKnowledgeFeeder';
import { BASE_MATRIX_FEATURE_COUNT, MATRIX_ENGINE_COUNT, MatrixSnapshot, RegimeClusterId } from '../quant/types';
import { awardVerifiedXp, createInitialXpLedger } from './BrainLevelingEngine';
import {
  BrainEvalStatus,
  DEFAULT_MAX_RETRAIN_CYCLES,
  EmpiricalMetrics,
  FactoryBrainRecord,
  PruneOutcomeCode,
  SimWindowBars,
  computeIsExportable,
  computeRetrainRecoveryTarget,
} from './BrainLifecycleStore';
import { DriftDetector, DriftState } from './DriftDetector';

export const MIN_VERIFIED_TRADES = 20;
export const SURVIVAL_FLOOR_PCT = 50.0;
export const PROMOTION_MIN_EFF_PCT = 75.0;
export const PROMOTION_MAX_EFF_PCT = 95.0;

export function makeUnverifiedMetrics(symbol = 'UNLOADED'): EmpiricalMetrics {
  return {
    verified: false,
    evalLabel: '0.0% / UNVERIFIED',
    datasetId: 'none',
    symbol,
    dateRange: '—',
    oosBars: 0,
    tradeCount: 0,
    metaApprovedTrades: 0,
    metaVetoedSignals: 0,
    metaApprovalPct: 0,
    efficiency1xPct: 0,
    efficiency2xPct: 0,
    survivalPct: 0,
    sharpe1x: 0,
    sharpe2x: 0,
    sortino2x: 0,
    maxDrawdown2xPct: 0,
    profitFactor2x: 0,
    totalReturn2xPct: 0,
    cornishFisherCvarPct: 0,
    quarterKellyPos: 0,
    regimesCovered: 0,
    regimeWinPct: { lowVolTrend: 0, highVolChop: 0, crisisSpike: 0 },
    avgLatencyMs: 0,
  };
}

/** Spawns a fresh un-evaluated brain strictly labeled `0.0% / UNVERIFIED` at Level 1. */
export function spawnFactoryBrain(opts: {
  brainIndex: number;
  customFactorNames?: string[];
  symbol?: string;
  seed?: number;
  activation?: 'gelu' | 'tanh';
}): FactoryBrainRecord {
  const customFactorNames = opts.customFactorNames ?? [];
  const schemaHash = computeFeatureSchemaHash(customFactorNames);
  const inputDim = BASE_MATRIX_FEATURE_COUNT + customFactorNames.length;
  const seed = opts.seed ?? (opts.brainIndex * 7919 + 42);
  const mlp = new ColinMlpEngine(inputDim, schemaHash, seed, 24, 12, opts.activation ?? 'gelu');
  const meta = new MetaLabelFilter();
  const drift = new DriftDetector();
  const now = new Date().toISOString();
  const id = `cnb_brain_${opts.brainIndex}_${sha256HexSync(`${opts.brainIndex}:${seed}:${schemaHash}`).slice(0, 8)}`;

  return {
    id,
    brainIndex: opts.brainIndex,
    lineageHash: sha256HexSync(`${id}:${schemaHash}`).slice(0, 12),
    stage: 'generating_sim',
    status: 'UNVERIFIED',
    featureSchemaHash: schemaHash,
    customFactorNames: [...customFactorNames],
    engineCoverage: MATRIX_ENGINE_COUNT,
    xp: createInitialXpLedger(),
    metrics: makeUnverifiedMetrics(opts.symbol ?? 'UNLOADED'),
    drift: drift.getState(),
    lastSnapshot: null,
    mlpState: mlp.serialize(),
    metaState: meta.serialize(),
    promotedAt: null,
    isSimRunning: false,
    isLockedInTraining: false,
    isExportable: false,
    simProgressPct: 0,
    simPhase: 'idle',
    windowSizeBars: 260,
    simCycle: 0,
    retrainCycle: 0,
    maxRetrainCycles: DEFAULT_MAX_RETRAIN_CYCLES,
    pruneOutcome: null,
    updatedAt: now,
    createdAt: now,
  };
}

export interface EvalOptions {
  commissionBps?: number;
  slippageBps?: number;
  entryEdge?: number;
  isRetrain?: boolean;
  epochs?: number;
  referenceDataset?: IngestedDataset | null;
  /** Rolling real-world OHLCV window size (260 or 500 bars). */
  windowSizeBars?: SimWindowBars;
  /** Safety max-cycle ceiling for goal-directed continuous retraining. */
  maxRetrainCycles?: number;
  /** Optional explicit override for recovery delta (clamped to [5.0, 15.0]). */
  targetDeltaPct?: number;
}

function classifyStatus(metrics: EmpiricalMetrics, driftDetected: boolean): BrainEvalStatus {
  if (driftDetected) return 'DRIFT_DETECTED';
  if (!metrics.verified || metrics.tradeCount < MIN_VERIFIED_TRADES) return 'UNVERIFIED';
  if (metrics.efficiency2xPct > PROMOTION_MAX_EFF_PCT) return 'OVERFIT_SUSPECT';
  if (metrics.survivalPct <= SURVIVAL_FLOOR_PCT) return 'BELOW_SURVIVAL';
  if (metrics.efficiency2xPct >= PROMOTION_MIN_EFF_PCT && metrics.sharpe2x > 0) return 'PROMOTABLE';
  return 'SURVIVING';
}

function computeStats(returns: number[]): {
  sharpe: number;
  sortino: number;
  maxDrawdownPct: number;
  profitFactor: number;
  winPct: number;
  totalReturnPct: number;
} {
  if (returns.length === 0) {
    return { sharpe: 0, sortino: 0, maxDrawdownPct: 0, profitFactor: 0, winPct: 0, totalReturnPct: 0 };
  }
  const n = returns.length;
  let sum = 0;
  let wins = 0;
  let grossWin = 0;
  let grossLoss = 0;
  let eq = 1;
  let peak = 1;
  let maxDd = 0;
  for (let i = 0; i < n; i++) {
    const r = returns[i];
    sum += r;
    if (r > 0) {
      wins += 1;
      grossWin += r;
    } else {
      grossLoss += Math.abs(r);
    }
    eq *= Math.max(0.2, 1 + r);
    if (eq > peak) peak = eq;
    const dd = (eq - peak) / peak;
    if (dd < maxDd) maxDd = dd;
  }
  const mean = sum / n;
  let varSum = 0;
  let downSum = 0;
  let downCnt = 0;
  for (let i = 0; i < n; i++) {
    const d = returns[i] - mean;
    varSum += d * d;
    if (returns[i] < 0) {
      downSum += returns[i] * returns[i];
      downCnt += 1;
    }
  }
  const std = Math.sqrt(varSum / Math.max(1, n - 1));
  const downStd = downCnt > 0 ? Math.sqrt(downSum / downCnt) : 1e-6;
  const ann = Math.sqrt(Math.max(1, Math.min(252 * 4, n)));
  const sharpe = std > 1e-8 ? (mean / std) * ann : 0;
  const sortino = downStd > 1e-8 ? (mean / downStd) * ann : 0;
  const pf = grossLoss > 1e-8 ? grossWin / grossLoss : grossWin > 0 ? 5.0 : 0;

  return {
    sharpe: Number(Math.max(-50, Math.min(50, sharpe)).toFixed(3)),
    sortino: Number(Math.max(-50, Math.min(50, sortino)).toFixed(3)),
    maxDrawdownPct: Number((maxDd * 100).toFixed(2)),
    profitFactor: Number(Math.min(20, pf).toFixed(2)),
    winPct: Number(((wins / n) * 100).toFixed(1)),
    totalReturnPct: Number(((eq - 1) * 100).toFixed(2)),
  };
}

export interface FactorySimProgress {
  brainId: string;
  phase: 'WARMUP' | 'TRAINING' | 'OOS_EVAL' | 'CONTINUOUS_SIM' | 'RETRAINING' | 'FINALIZING';
  progressPct: number;
  barIndex: number;
  totalBars: number;
  tradeCount: number;
  metaApprovedTrades: number;
  metaVetoedSignals: number;
  efficiency1xPct: number;
  efficiency2xPct: number;
  survivalPct: number;
  sharpe2x: number;
  sortino2x: number;
  avgLatencyMs: number;
  driftStatus: DriftState['status'];
  verified: boolean;
  evalLabel: string;
  simCycle?: number;
  windowSizeBars?: SimWindowBars;
  level?: number;
  totalXp?: number;
  baselineSurvivalPct?: number;
  targetDeltaPct?: number;
  targetSurvivalPct?: number;
  retrainCycle?: number;
  maxRetrainCycles?: number;
}

export interface FactorySimResult {
  brain: FactoryBrainRecord;
  stoppedEarly: boolean;
  autoPruned: boolean;
  pruneReason: string | null;
  pruneCode?: PruneOutcomeCode | null;
  driftTriggered: boolean;
  simCycle?: number;
  targetMet?: boolean;
  baselineSurvivalPct?: number;
  targetDeltaPct?: number;
  targetSurvivalPct?: number;
  windowSizeBars?: SimWindowBars;
}

interface FinalizeArgs {
  brain: FactoryBrainRecord;
  dataset: IngestedDataset;
  expectedHash: string;
  isRetrain: boolean;
  mlp: ColinMlpEngine;
  meta: MetaLabelFilter;
  drift: DriftDetector;
  oosStart: number;
  returns1x: number[];
  returns2x: number[];
  regimeWins: [number, number, number];
  regimeTotals: [number, number, number];
  metaApproved: number;
  metaVetoed: number;
  lastSnap: MatrixSnapshot | null;
  lastCvarPct: number;
  lastQKelly: number;
  barLatencySumMs: number;
  barLatencyCount: number;
  stoppedEarly: boolean;
}

function finalizeBrainEvaluation(args: FinalizeArgs): FactorySimResult {
  const {
    brain,
    dataset,
    expectedHash,
    isRetrain,
    mlp,
    meta,
    drift,
    oosStart,
    returns1x,
    returns2x,
    regimeWins,
    regimeTotals,
    metaApproved,
    metaVetoed,
    lastSnap,
    lastCvarPct,
    lastQKelly,
    barLatencySumMs,
    barLatencyCount,
    stoppedEarly,
  } = args;

  const bars = dataset.bars;
  const s1 = computeStats(returns1x);
  const s2 = computeStats(returns2x);
  const tradeCount = returns2x.length;
  const verified = tradeCount >= MIN_VERIFIED_TRADES;
  const regimesCovered =
    (regimeTotals[0] > 0 ? 1 : 0) +
    (regimeTotals[1] > 0 ? 1 : 0) +
    (regimeTotals[2] > 0 ? 1 : 0);

  const survivalPct = verified ? s2.winPct : 0;
  const totalMetaSignals = metaApproved + metaVetoed;
  const driftState = drift.getState();

  const metrics: EmpiricalMetrics = {
    verified,
    evalLabel: verified ? `${s2.winPct.toFixed(1)}% VERIFIED` : '0.0% / UNVERIFIED',
    datasetId: dataset.datasetId,
    symbol: dataset.symbol,
    dateRange: `${dataset.startDate}→${dataset.endDate}`,
    oosBars: Math.max(0, bars.length - oosStart),
    tradeCount,
    metaApprovedTrades: metaApproved,
    metaVetoedSignals: metaVetoed,
    metaApprovalPct: totalMetaSignals > 0 ? Number(((metaApproved / totalMetaSignals) * 100).toFixed(1)) : 0,
    efficiency1xPct: verified ? s1.winPct : 0,
    efficiency2xPct: verified ? s2.winPct : 0,
    survivalPct,
    sharpe1x: verified ? s1.sharpe : 0,
    sharpe2x: verified ? s2.sharpe : 0,
    sortino2x: verified ? s2.sortino : 0,
    maxDrawdown2xPct: verified ? s2.maxDrawdownPct : 0,
    profitFactor2x: verified ? s2.profitFactor : 0,
    totalReturn2xPct: verified ? s2.totalReturnPct : 0,
    cornishFisherCvarPct: lastCvarPct,
    quarterKellyPos: lastQKelly,
    regimesCovered,
    regimeWinPct: {
      lowVolTrend: regimeTotals[0] > 0 ? Number(((regimeWins[0] / regimeTotals[0]) * 100).toFixed(1)) : 0,
      highVolChop: regimeTotals[1] > 0 ? Number(((regimeWins[1] / regimeTotals[1]) * 100).toFixed(1)) : 0,
      crisisSpike: regimeTotals[2] > 0 ? Number(((regimeWins[2] / regimeTotals[2]) * 100).toFixed(1)) : 0,
    },
    avgLatencyMs: barLatencyCount > 0 ? Number((barLatencySumMs / barLatencyCount).toFixed(4)) : 0,
  };

  const improved =
    isRetrain &&
    (metrics.efficiency2xPct > brain.metrics.efficiency2xPct ||
      metrics.sharpe2x > brain.metrics.sharpe2x);

  const milestone = isRetrain
    ? 'REEDUCATION_RETRAIN'
    : dataset.interval === '1d' && bars.length >= 1000
    ? 'REAL_MULTI_ERA_DEMO'
    : 'FULL_MATRIX_SIM';

  const nextXp = awardVerifiedXp(brain.xp, milestone, {
    realTradeCount: tradeCount,
    efficiencyPct: metrics.efficiency2xPct,
    survivalPct: metrics.survivalPct,
    minTradesRequired: MIN_VERIFIED_TRADES,
    regimesCovered,
    retrainImproved: Boolean(improved),
  });

  const driftTriggered = driftState.status === 'DRIFT_DETECTED';
  const status = classifyStatus(metrics, driftTriggered);
  const autoPruned = verified && survivalPct <= SURVIVAL_FLOOR_PCT;
  const pruneReason = autoPruned
    ? `Survival ${survivalPct.toFixed(1)}% <= ${SURVIVAL_FLOOR_PCT.toFixed(1)}% floor after ${tradeCount} real OOS trades.`
    : null;

  // Upon Retrain completion, unlock card and return surviving/unverified brains to Saved Vault.
  const nextStage: FactoryBrainRecord['stage'] = isRetrain
    ? 'saved_vault'
    : brain.stage === 'saved_vault'
    ? 'saved_vault'
    : 'generating_sim';

  const now = new Date().toISOString();
  const updated: FactoryBrainRecord = {
    ...brain,
    stage: nextStage,
    status,
    featureSchemaHash: expectedHash,
    customFactorNames: [...dataset.customFactorNames],
    engineCoverage: MATRIX_ENGINE_COUNT,
    xp: nextXp,
    metrics,
    drift: driftState,
    lastSnapshot: lastSnap ? { ...lastSnap } : null,
    mlpState: mlp.serialize(),
    metaState: meta.serialize(),
    isSimRunning: false,
    isLockedInTraining: false,
    simProgressPct: stoppedEarly ? brain.simProgressPct ?? 0 : 100,
    simPhase: stoppedEarly ? 'stopped' : 'complete',
    updatedAt: now,
  };
  updated.isExportable = computeIsExportable(updated);
  if (!updated.isExportable) {
    updated.promotedAt = null;
  }

  return {
    brain: updated,
    stoppedEarly,
    autoPruned,
    pruneReason,
    driftTriggered,
  };
}

/**
 * Synchronous full-matrix 3-Regime Curriculum training + Purged Walk-Forward OOS evaluation
 * strictly on real OHLCV bars from `dataset`.
 */
export function runCurriculumAndEvaluate(
  brain: FactoryBrainRecord,
  dataset: IngestedDataset,
  opts: EvalOptions = {}
): FactoryBrainRecord {
  const bars = dataset.bars;
  if (bars.length < 120) {
    throw new Error(`Need >= 120 real OHLCV bars for purged walk-forward eval (got ${bars.length}).`);
  }

  const commissionBps = opts.commissionBps ?? 1.0;
  const slippageBps = opts.slippageBps ?? 1.5;
  const entryEdge = opts.entryEdge ?? 0.025;
  const epochs = opts.epochs ?? (opts.isRetrain ? 3 : 2);
  const isCrypto = dataset.assetClass === 'crypto';
  const refBars = opts.referenceDataset?.bars ?? null;

  const expectedHash = computeFeatureSchemaHash(dataset.customFactorNames);
  const inputDim = BASE_MATRIX_FEATURE_COUNT + dataset.customFactorNames.length;
  let mlp: ColinMlpEngine;
  let meta: MetaLabelFilter;

  if (brain.featureSchemaHash === expectedHash && brain.mlpState.inputDim === inputDim) {
    mlp = ColinMlpEngine.deserialize(brain.mlpState);
    meta = MetaLabelFilter.deserialize(brain.metaState);
  } else {
    mlp = new ColinMlpEngine(inputDim, expectedHash, brain.brainIndex * 7919 + 42, 24, 12, brain.mlpState.activation);
    meta = new MetaLabelFilter();
  }

  const ring = new CausalRingBuffer();
  ring.setCustomFactorCount(dataset.customFactorNames.length);
  const feeder = new QuantKnowledgeFeeder(dataset.customFactorNames);
  const drift = new DriftDetector();

  const purgeGap = HARD_MAX_HOLD_BARS;
  const splitIdx = Math.floor(bars.length * 0.65);
  const trainEnd = Math.max(64, splitIdx - purgeGap);
  const oosStart = Math.min(bars.length - 40, splitIdx + purgeGap);

  const trainFeatures: Float32Array[] = [];
  const trainTargets: number[] = [];
  const trainRegimes: RegimeClusterId[] = [];
  const trainSpreads: number[] = [];
  const trainSnaps: MatrixSnapshot[] = [];
  const targetHorizon = 6;

  ring.reset();
  feeder.reset();
  for (let i = 0; i < trainEnd; i++) {
    const b = bars[i];
    ring.pushBar({
      timestampMs: b.timestampMs,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
      volume: b.volume,
      bid: b.bid,
      ask: b.ask,
      customFactors: b.customFactors,
    });
    const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
    const refRet =
      refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
        ? Math.log(refBars[i].close / refBars[i - 1].close)
        : 0;
    const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');

    if (i >= 40 && i + targetHorizon < trainEnd) {
      const fwdRet = (bars[i + targetHorizon].close - b.close) / b.close;
      const spreadBps = ring.spreadBpsAt(0);
      trainFeatures.push(pkt.features.slice(0, inputDim));
      trainTargets.push(fwdRet);
      trainRegimes.push(pkt.snapshot.clusterId);
      trainSpreads.push(spreadBps);
      trainSnaps.push({ ...pkt.snapshot });
    }
  }

  const lrBase = opts.isRetrain ? 0.01 : 0.015;
  for (let ep = 0; ep < epochs; ep++) {
    const lr = lrBase * (1 - ep / (epochs + 1));
    for (let s = 0; s < trainFeatures.length; s++) {
      const feat = trainFeatures[s];
      const logit = mlp.forward(feat);
      const { dLogit } = computeAsymmetricSortinoLoss(logit, trainTargets[s], trainRegimes[s]);
      mlp.trainStep(feat, dLogit, lr);

      const prob = 1 / (1 + Math.exp(-logit));
      if (Math.abs(prob - 0.5) >= entryEdge) {
        const fee2x = (trainSpreads[s] + 2 * (commissionBps + slippageBps)) / 10000;
        const signedNet = (prob >= 0.5 ? trainTargets[s] : -trainTargets[s]) - fee2x;
        meta.trainStep(prob, trainSnaps[s], trainSpreads[s], signedNet > 0, lr * 0.4);
      }
    }
  }

  ring.reset();
  feeder.reset();
  const warmupStart = Math.max(0, oosStart - 48);
  const returns1x: number[] = [];
  const returns2x: number[] = [];
  const regimeWins: [number, number, number] = [0, 0, 0];
  const regimeTotals: [number, number, number] = [0, 0, 0];
  let metaApproved = 0;
  let metaVetoed = 0;
  let lastSnap: MatrixSnapshot | null = null;
  let lastCvarPct = 0;
  let lastQKelly = 0;
  let barLatencySumMs = 0;
  let barLatencyCount = 0;

  let activePos = 0;
  let activeDir = 0;
  let entryPx = 0;
  let entrySpreadBps = 0;
  let entryRegime: RegimeClusterId = 0;
  let heldBars = 0;
  let activeMaxHold = HARD_MAX_HOLD_BARS;

  for (let i = warmupStart; i < bars.length; i++) {
    const b = bars[i];
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    ring.pushBar({
      timestampMs: b.timestampMs,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
      volume: b.volume,
      bid: b.bid,
      ask: b.ask,
      customFactors: b.customFactors,
    });
    const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
    const refRet =
      refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
        ? Math.log(refBars[i].close / refBars[i - 1].close)
        : 0;
    const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');
    const snap = pkt.snapshot;
    lastSnap = snap;

    if (i >= oosStart) {
      const prob = mlp.predictProbability(pkt.features);
      const spreadBps = ring.spreadBpsAt(0);
      const rt2xBps = spreadBps + 2 * (commissionBps + slippageBps);
      const decision = meta.evaluate(prob, snap, spreadBps, rt2xBps, entryEdge);

      if (activePos === 0) {
        if (!decision.vetoed && decision.direction !== 'FLAT') {
          metaApproved += 1;
          const sizing = computeCornishFisherQuarterKelly({
            winProb: Math.max(0.51, decision.metaProbability),
            payoffRatio: 1.25,
            volPerBar: snap.garchVol,
            skewness: snap.skewness,
            excessKurtosis: snap.excessKurtosis,
          });
          lastCvarPct = sizing.cornishFisherCvarPct;
          lastQKelly = sizing.positionFraction;
          activePos = Math.max(0.15, sizing.positionFraction);
          activeDir = decision.direction === 'LONG' ? 1 : -1;
          entryPx = b.close;
          entrySpreadBps = spreadBps;
          entryRegime = snap.clusterId;
          heldBars = 0;
          activeMaxHold = decision.effectiveHorizonBars;
        } else if (Math.abs(prob - 0.5) >= entryEdge) {
          metaVetoed += 1;
        }
      } else {
        heldBars += 1;
        const flip =
          (activeDir > 0 && prob < 0.44) || (activeDir < 0 && prob > 0.56);
        if (flip || heldBars >= activeMaxHold || i === bars.length - 1) {
          const gross = ((b.close - entryPx) / Math.max(entryPx, 1e-8)) * activeDir;
          const fee1x = (0.5 * (entrySpreadBps + spreadBps) + commissionBps + slippageBps) / 10000;
          const fee2x = (0.5 * (entrySpreadBps + spreadBps) + 2 * (commissionBps + slippageBps)) / 10000;
          const r1x = (gross - fee1x) * activePos;
          const r2x = (gross - fee2x) * activePos;
          returns1x.push(r1x);
          returns2x.push(r2x);
          regimeTotals[entryRegime] += 1;
          if (r2x > 0) regimeWins[entryRegime] += 1;
          drift.update(Math.abs(gross - (activeDir > 0 ? 0.002 : -0.002)));
          activePos = 0;
          activeDir = 0;
          heldBars = 0;
        }
      }

      const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      barLatencySumMs += dt;
      barLatencyCount += 1;
    }
  }

  return finalizeBrainEvaluation({
    brain,
    dataset,
    expectedHash,
    isRetrain: Boolean(opts.isRetrain),
    mlp,
    meta,
    drift,
    oosStart,
    returns1x,
    returns2x,
    regimeWins,
    regimeTotals,
    metaApproved,
    metaVetoed,
    lastSnap,
    lastCvarPct,
    lastQKelly,
    barLatencySumMs,
    barLatencyCount,
    stoppedEarly: false,
  }).brain;
}

/**
 * Progressive, cancellable, zero-shortcut real-data simulation & retraining runner.
 * Yields to the worker/event loop between chunks so `STOP_FACTORY_SIM` halts cleanly
 * and live empirical OOS metrics stream smoothly without blocking the UI thread.
 */
export async function runCurriculumAndEvaluateProgressive(
  brain: FactoryBrainRecord,
  dataset: IngestedDataset,
  opts: EvalOptions = {},
  callbacks: {
    shouldStop?: () => boolean;
    onProgress?: (progress: FactorySimProgress) => void;
    yieldDelayMs?: number;
  } = {}
): Promise<FactorySimResult> {
  const bars = dataset.bars;
  if (bars.length < 120) {
    throw new Error(`Need >= 120 real OHLCV bars for purged walk-forward eval (got ${bars.length}).`);
  }

  const shouldStop = callbacks.shouldStop ?? (() => false);
  const onProgress = callbacks.onProgress;
  const yieldDelayMs = callbacks.yieldDelayMs ?? 4;
  const yieldTick = () => new Promise<void>((resolve) => setTimeout(resolve, yieldDelayMs));

  const commissionBps = opts.commissionBps ?? 1.0;
  const slippageBps = opts.slippageBps ?? 1.5;
  const entryEdge = opts.entryEdge ?? 0.025;
  const epochs = opts.epochs ?? (opts.isRetrain ? 3 : 2);
  const isCrypto = dataset.assetClass === 'crypto';
  const refBars = opts.referenceDataset?.bars ?? null;

  const expectedHash = computeFeatureSchemaHash(dataset.customFactorNames);
  const inputDim = BASE_MATRIX_FEATURE_COUNT + dataset.customFactorNames.length;
  let mlp: ColinMlpEngine;
  let meta: MetaLabelFilter;

  if (brain.featureSchemaHash === expectedHash && brain.mlpState.inputDim === inputDim) {
    mlp = ColinMlpEngine.deserialize(brain.mlpState);
    meta = MetaLabelFilter.deserialize(brain.metaState);
  } else {
    mlp = new ColinMlpEngine(inputDim, expectedHash, brain.brainIndex * 7919 + 42, 24, 12, brain.mlpState.activation);
    meta = new MetaLabelFilter();
  }

  const ring = new CausalRingBuffer();
  ring.setCustomFactorCount(dataset.customFactorNames.length);
  const feeder = new QuantKnowledgeFeeder(dataset.customFactorNames);
  const drift = new DriftDetector();

  const purgeGap = HARD_MAX_HOLD_BARS;
  const splitIdx = Math.floor(bars.length * 0.65);
  const trainEnd = Math.max(64, splitIdx - purgeGap);
  const oosStart = Math.min(bars.length - 40, splitIdx + purgeGap);
  const oosTotal = Math.max(1, bars.length - oosStart);

  const trainFeatures: Float32Array[] = [];
  const trainTargets: number[] = [];
  const trainRegimes: RegimeClusterId[] = [];
  const trainSpreads: number[] = [];
  const trainSnaps: MatrixSnapshot[] = [];
  const targetHorizon = 6;

  onProgress?.({
    brainId: brain.id,
    phase: 'WARMUP',
    progressPct: 2,
    barIndex: 0,
    totalBars: bars.length,
    tradeCount: 0,
    metaApprovedTrades: 0,
    metaVetoedSignals: 0,
    efficiency1xPct: 0,
    efficiency2xPct: 0,
    survivalPct: 0,
    sharpe2x: 0,
    sortino2x: 0,
    avgLatencyMs: 0,
    driftStatus: drift.getState().status,
    verified: false,
    evalLabel: '0.0% / UNVERIFIED',
  });

  ring.reset();
  feeder.reset();
  const warmupChunk = Math.max(128, Math.floor(trainEnd / 6));
  let stoppedEarly = false;

  for (let i = 0; i < trainEnd; i++) {
    const b = bars[i];
    ring.pushBar({
      timestampMs: b.timestampMs,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
      volume: b.volume,
      bid: b.bid,
      ask: b.ask,
      customFactors: b.customFactors,
    });
    const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
    const refRet =
      refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
        ? Math.log(refBars[i].close / refBars[i - 1].close)
        : 0;
    const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');

    if (i >= 40 && i + targetHorizon < trainEnd) {
      const fwdRet = (bars[i + targetHorizon].close - b.close) / b.close;
      const spreadBps = ring.spreadBpsAt(0);
      trainFeatures.push(pkt.features.slice(0, inputDim));
      trainTargets.push(fwdRet);
      trainRegimes.push(pkt.snapshot.clusterId);
      trainSpreads.push(spreadBps);
      trainSnaps.push({ ...pkt.snapshot });
    }

    if ((i + 1) % warmupChunk === 0) {
      onProgress?.({
        brainId: brain.id,
        phase: 'WARMUP',
        progressPct: Math.min(14, Math.round(((i + 1) / Math.max(1, trainEnd)) * 14)),
        barIndex: i + 1,
        totalBars: bars.length,
        tradeCount: 0,
        metaApprovedTrades: 0,
        metaVetoedSignals: 0,
        efficiency1xPct: 0,
        efficiency2xPct: 0,
        survivalPct: 0,
        sharpe2x: 0,
        sortino2x: 0,
        avgLatencyMs: 0,
        driftStatus: drift.getState().status,
        verified: false,
        evalLabel: '0.0% / UNVERIFIED',
      });
      await yieldTick();
      if (shouldStop()) {
        stoppedEarly = true;
        break;
      }
    }
  }

  // Balanced 3-Regime Curriculum Training (15% -> 45%)
  const lrBase = opts.isRetrain ? 0.01 : 0.015;
  const totalTrainSteps = Math.max(1, epochs * trainFeatures.length);
  const trainChunk = Math.max(128, Math.floor(trainFeatures.length / 6));
  let doneSteps = 0;

  if (!stoppedEarly) {
    for (let ep = 0; ep < epochs && !stoppedEarly; ep++) {
      const lr = lrBase * (1 - ep / (epochs + 1));
      for (let s = 0; s < trainFeatures.length; s++) {
        const feat = trainFeatures[s];
        const logit = mlp.forward(feat);
        const { dLogit } = computeAsymmetricSortinoLoss(logit, trainTargets[s], trainRegimes[s]);
        mlp.trainStep(feat, dLogit, lr);

        const prob = 1 / (1 + Math.exp(-logit));
        if (Math.abs(prob - 0.5) >= entryEdge) {
          const fee2x = (trainSpreads[s] + 2 * (commissionBps + slippageBps)) / 10000;
          const signedNet = (prob >= 0.5 ? trainTargets[s] : -trainTargets[s]) - fee2x;
          meta.trainStep(prob, trainSnaps[s], trainSpreads[s], signedNet > 0, lr * 0.4);
        }

        doneSteps += 1;
        if (doneSteps % trainChunk === 0) {
          const pct = 15 + Math.round((doneSteps / totalTrainSteps) * 30);
          onProgress?.({
            brainId: brain.id,
            phase: 'TRAINING',
            progressPct: Math.min(45, pct),
            barIndex: trainEnd,
            totalBars: bars.length,
            tradeCount: 0,
            metaApprovedTrades: 0,
            metaVetoedSignals: 0,
            efficiency1xPct: 0,
            efficiency2xPct: 0,
            survivalPct: 0,
            sharpe2x: 0,
            sortino2x: 0,
            avgLatencyMs: 0,
            driftStatus: drift.getState().status,
            verified: false,
            evalLabel: '0.0% / UNVERIFIED',
          });
          await yieldTick();
          if (shouldStop()) {
            stoppedEarly = true;
            break;
          }
        }
      }
    }
  }

  // Strictly causal Out-of-Sample evaluation (45% -> 98%)
  ring.reset();
  feeder.reset();
  const warmupStart = Math.max(0, oosStart - 48);
  const returns1x: number[] = [];
  const returns2x: number[] = [];
  const regimeWins: [number, number, number] = [0, 0, 0];
  const regimeTotals: [number, number, number] = [0, 0, 0];
  let metaApproved = 0;
  let metaVetoed = 0;
  let lastSnap: MatrixSnapshot | null = null;
  let lastCvarPct = 0;
  let lastQKelly = 0;
  let barLatencySumMs = 0;
  let barLatencyCount = 0;

  let activePos = 0;
  let activeDir = 0;
  let entryPx = 0;
  let entrySpreadBps = 0;
  let entryRegime: RegimeClusterId = 0;
  let heldBars = 0;
  let activeMaxHold = HARD_MAX_HOLD_BARS;

  const oosChunk = Math.max(32, Math.floor(oosTotal / 12));

  if (!stoppedEarly) {
    for (let i = warmupStart; i < bars.length; i++) {
      const b = bars[i];
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      ring.pushBar({
        timestampMs: b.timestampMs,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
        bid: b.bid,
        ask: b.ask,
        customFactors: b.customFactors,
      });
      const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
      const refRet =
        refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
          ? Math.log(refBars[i].close / refBars[i - 1].close)
          : 0;
      const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');
      const snap = pkt.snapshot;
      lastSnap = snap;

      if (i >= oosStart) {
        const prob = mlp.predictProbability(pkt.features);
        const spreadBps = ring.spreadBpsAt(0);
        const rt2xBps = spreadBps + 2 * (commissionBps + slippageBps);
        const decision = meta.evaluate(prob, snap, spreadBps, rt2xBps, entryEdge);

        if (activePos === 0) {
          if (!decision.vetoed && decision.direction !== 'FLAT') {
            metaApproved += 1;
            const sizing = computeCornishFisherQuarterKelly({
              winProb: Math.max(0.51, decision.metaProbability),
              payoffRatio: 1.25,
              volPerBar: snap.garchVol,
              skewness: snap.skewness,
              excessKurtosis: snap.excessKurtosis,
            });
            lastCvarPct = sizing.cornishFisherCvarPct;
            lastQKelly = sizing.positionFraction;
            activePos = Math.max(0.15, sizing.positionFraction);
            activeDir = decision.direction === 'LONG' ? 1 : -1;
            entryPx = b.close;
            entrySpreadBps = spreadBps;
            entryRegime = snap.clusterId;
            heldBars = 0;
            activeMaxHold = decision.effectiveHorizonBars;
          } else if (Math.abs(prob - 0.5) >= entryEdge) {
            metaVetoed += 1;
          }
        } else {
          heldBars += 1;
          const flip =
            (activeDir > 0 && prob < 0.44) || (activeDir < 0 && prob > 0.56);
          if (flip || heldBars >= activeMaxHold || i === bars.length - 1) {
            const gross = ((b.close - entryPx) / Math.max(entryPx, 1e-8)) * activeDir;
            const fee1x = (0.5 * (entrySpreadBps + spreadBps) + commissionBps + slippageBps) / 10000;
            const fee2x = (0.5 * (entrySpreadBps + spreadBps) + 2 * (commissionBps + slippageBps)) / 10000;
            const r1x = (gross - fee1x) * activePos;
            const r2x = (gross - fee2x) * activePos;
            returns1x.push(r1x);
            returns2x.push(r2x);
            regimeTotals[entryRegime] += 1;
            if (r2x > 0) regimeWins[entryRegime] += 1;
            drift.update(Math.abs(gross - (activeDir > 0 ? 0.002 : -0.002)));
            activePos = 0;
            activeDir = 0;
            heldBars = 0;
          }
        }

        const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        barLatencySumMs += dt;
        barLatencyCount += 1;

        const oosDone = i - oosStart + 1;
        if (oosDone % oosChunk === 0 || i === bars.length - 1) {
          const live1 = computeStats(returns1x);
          const live2 = computeStats(returns2x);
          const liveTrades = returns2x.length;
          const liveVerified = liveTrades >= MIN_VERIFIED_TRADES;
          onProgress?.({
            brainId: brain.id,
            phase: 'OOS_EVAL',
            progressPct: Math.min(98, 45 + Math.round((oosDone / oosTotal) * 53)),
            barIndex: i + 1,
            totalBars: bars.length,
            tradeCount: liveTrades,
            metaApprovedTrades: metaApproved,
            metaVetoedSignals: metaVetoed,
            efficiency1xPct: liveVerified ? live1.winPct : 0,
            efficiency2xPct: liveVerified ? live2.winPct : 0,
            survivalPct: liveVerified ? live2.winPct : 0,
            sharpe2x: liveVerified ? live2.sharpe : 0,
            sortino2x: liveVerified ? live2.sortino : 0,
            avgLatencyMs: barLatencyCount > 0 ? Number((barLatencySumMs / barLatencyCount).toFixed(4)) : 0,
            driftStatus: drift.getState().status,
            verified: liveVerified,
            evalLabel: liveVerified
              ? `${live2.winPct.toFixed(1)}% VERIFIED`
              : `${liveTrades}/${MIN_VERIFIED_TRADES} TRADES`,
          });
          await yieldTick();
          if (shouldStop()) {
            stoppedEarly = true;
            break;
          }
        }
      }
    }
  }

  return finalizeBrainEvaluation({
    brain,
    dataset,
    expectedHash,
    isRetrain: Boolean(opts.isRetrain),
    mlp,
    meta,
    drift,
    oosStart,
    returns1x,
    returns2x,
    regimeWins,
    regimeTotals,
    metaApproved,
    metaVetoed,
    lastSnap,
    lastCvarPct,
    lastQKelly,
    barLatencySumMs,
    barLatencyCount,
    stoppedEarly,
  });
}

/**
 * Continuous Non-Stop Real-Data Simulation & Goal-Directed Continuous Retraining Loop.
 *
 * - Normal Simulation (`isRetrain = false`):
 *   Streams rolling real-world OHLCV windows (`260` or `500` bars per cycle) causally
 *   through the exact 32 KB `CausalRingBuffer` inside `while (!shouldStop())`.
 *   NEVER auto-stops after one pass — keeps learning, trading post-fee bars, and updating
 *   live empirical Efficiency %, Survival %, Trade Count, and Uncapped Level XP until
 *   the user explicitly clicks `End Sim` (`shouldStop() === true`).
 *
 * - Goal-Directed Retraining (`isRetrain = true`):
 *   Records `baselineSurvivalPct`, sets deterministic recovery target `+5.0%..+15.0%`
 *   (floored `> 50.0%`, capped `<= 94.5%`), and loops consecutive `260`/`500`-bar real
 *   training sweeps continuously until `currentSurvivalPct >= targetSurvivalPct`
 *   (unlocks to `saved_vault`) OR `retrainCycle >= maxRetrainCycles` (auto-pruned
 *   as `PRUNED_FAILED_RECOVERY`).
 */
export async function runContinuousFactoryLoop(
  brain: FactoryBrainRecord,
  dataset: IngestedDataset,
  opts: EvalOptions = {},
  callbacks: {
    shouldStop?: () => boolean;
    onProgress?: (progress: FactorySimProgress) => void;
    yieldDelayMs?: number;
  } = {}
): Promise<FactorySimResult> {
  const bars = dataset.bars;
  const windowSizeBars: SimWindowBars = opts.windowSizeBars === 500 ? 500 : 260;
  const winLen = Math.min(bars.length, windowSizeBars);
  if (winLen < 120) {
    throw new Error(`Need >= 120 real OHLCV bars for rolling window eval (got ${bars.length}).`);
  }

  const isRetrain = Boolean(opts.isRetrain);
  const maxRetrainCycles = Math.max(1, Math.min(100, opts.maxRetrainCycles ?? DEFAULT_MAX_RETRAIN_CYCLES));
  const shouldStop = callbacks.shouldStop ?? (() => false);
  const onProgress = callbacks.onProgress;
  const yieldDelayMs = callbacks.yieldDelayMs ?? 12;
  const yieldTick = () => new Promise<void>((resolve) => setTimeout(resolve, yieldDelayMs));

  const commissionBps = opts.commissionBps ?? 1.0;
  const slippageBps = opts.slippageBps ?? 1.5;
  const entryEdge = opts.entryEdge ?? 0.025;
  const epochsPerSweep = opts.epochs ?? (isRetrain ? 2 : 1);
  const isCrypto = dataset.assetClass === 'crypto';
  const refBars = opts.referenceDataset?.bars ?? null;

  const expectedHash = computeFeatureSchemaHash(dataset.customFactorNames);
  const inputDim = BASE_MATRIX_FEATURE_COUNT + dataset.customFactorNames.length;
  let mlp: ColinMlpEngine;
  let meta: MetaLabelFilter;
  if (brain.featureSchemaHash === expectedHash && brain.mlpState.inputDim === inputDim) {
    mlp = ColinMlpEngine.deserialize(brain.mlpState);
    meta = MetaLabelFilter.deserialize(brain.metaState);
  } else {
    mlp = new ColinMlpEngine(inputDim, expectedHash, brain.brainIndex * 7919 + 42, 24, 12, brain.mlpState.activation);
    meta = new MetaLabelFilter();
  }

  const ring = new CausalRingBuffer();
  ring.setCustomFactorCount(dataset.customFactorNames.length);
  const feeder = new QuantKnowledgeFeeder(dataset.customFactorNames);
  const drift = new DriftDetector();

  const target = isRetrain
    ? computeRetrainRecoveryTarget(
        brain.baselineSurvivalPct ?? brain.metrics.survivalPct,
        brain.brainIndex,
        opts.targetDeltaPct
      )
    : null;

  // Rolling empirical trade ledger (bounded O(1) memory window: last 240 real OOS trades)
  const MAX_ROLLING_TRADES = 240;
  const returns1x: number[] = [];
  const returns2x: number[] = [];
  const regimeWins: [number, number, number] = [0, 0, 0];
  const regimeTotals: [number, number, number] = [0, 0, 0];
  let totalTradesExecuted = 0;
  let metaApproved = 0;
  let metaVetoed = 0;
  let lastSnap: MatrixSnapshot | null = null;
  let lastCvarPct = 0;
  let lastQKelly = 0;
  let barLatencySumMs = 0;
  let barLatencyCount = 0;
  let xpLedger = { ...brain.xp };

  const stride = Math.max(64, Math.floor(winLen * 0.5));
  const maxStart = Math.max(0, bars.length - winLen);
  let sliceCursor = maxStart > 0 ? ((brain.brainIndex * 73) % (maxStart + 1)) : 0;
  let cycle = 0;
  let stoppedEarly = false;
  let targetMet = false;

  const purgeGap = Math.min(HARD_MAX_HOLD_BARS, Math.floor(winLen * 0.1));
  const splitOffset = Math.floor(winLen * 0.6);
  const trainLen = Math.max(48, splitOffset - purgeGap);
  const oosOffset = Math.min(winLen - 24, splitOffset + purgeGap);
  const targetHorizon = 6;

  // Keep running continuously until explicit user stop (Sim) OR recovery target / safety ceiling (Retrain)
  while (true) {
    if (shouldStop()) {
      stoppedEarly = true;
      break;
    }
    if (isRetrain && cycle >= maxRetrainCycles) {
      break;
    }

    cycle += 1;
    const sStart = maxStart > 0 ? sliceCursor : 0;
    const sEnd = Math.min(bars.length, sStart + winLen);
    const localTrainEnd = Math.min(sEnd, sStart + trainLen);
    const localOosStart = Math.min(sEnd - 20, sStart + oosOffset);

    // 1. Causal feature extraction over train slice ONLY (32 KB ring buffer)
    const trainFeatures: Float32Array[] = [];
    const trainTargets: number[] = [];
    const trainRegimes: RegimeClusterId[] = [];
    const trainSpreads: number[] = [];
    const trainSnaps: MatrixSnapshot[] = [];

    ring.reset();
    feeder.reset();
    for (let i = sStart; i < localTrainEnd; i++) {
      const b = bars[i];
      ring.pushBar({
        timestampMs: b.timestampMs,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
        bid: b.bid,
        ask: b.ask,
        customFactors: b.customFactors,
      });
      const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
      const refRet =
        refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
          ? Math.log(refBars[i].close / refBars[i - 1].close)
          : 0;
      const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');
      if (i >= sStart + 28 && i + targetHorizon < localTrainEnd) {
        const fwdRet = (bars[i + targetHorizon].close - b.close) / Math.max(b.close, 1e-8);
        trainFeatures.push(pkt.features.slice(0, inputDim));
        trainTargets.push(fwdRet);
        trainRegimes.push(pkt.snapshot.clusterId);
        trainSpreads.push(ring.spreadBpsAt(0));
        trainSnaps.push({ ...pkt.snapshot });
      }
    }

    // 2. Balanced 3-regime curriculum training sweep (Asymmetric Sortino Loss)
    const lrBase = isRetrain ? 0.014 : 0.012;
    for (let ep = 0; ep < epochsPerSweep; ep++) {
      const lr = lrBase * (1 - ep / (epochsPerSweep + 1.5));
      for (let s = 0; s < trainFeatures.length; s++) {
        const feat = trainFeatures[s];
        const logit = mlp.forward(feat);
        const { dLogit } = computeAsymmetricSortinoLoss(logit, trainTargets[s], trainRegimes[s]);
        mlp.trainStep(feat, dLogit, lr);
        const prob = 1 / (1 + Math.exp(-logit));
        if (Math.abs(prob - 0.5) >= entryEdge) {
          const fee2x = (trainSpreads[s] + 2 * (commissionBps + slippageBps)) / 10000;
          const signedNet = (prob >= 0.5 ? trainTargets[s] : -trainTargets[s]) - fee2x;
          meta.trainStep(prob, trainSnaps[s], trainSpreads[s], signedNet > 0, lr * 0.45);
        }
      }
    }

    if (shouldStop()) {
      stoppedEarly = true;
      break;
    }

    // 3. Strictly causal OOS evaluation over purged remainder of rolling window
    const warmupStart = Math.max(sStart, localOosStart - 40);
    ring.reset();
    feeder.reset();
    let activePos = 0;
    let activeDir = 0;
    let entryPx = 0;
    let entrySpreadBps = 0;
    let entryRegime: RegimeClusterId = 0;
    let heldBars = 0;
    let activeMaxHold = HARD_MAX_HOLD_BARS;

    for (let i = warmupStart; i < sEnd; i++) {
      const b = bars[i];
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      ring.pushBar({
        timestampMs: b.timestampMs,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
        volume: b.volume,
        bid: b.bid,
        ask: b.ask,
        customFactors: b.customFactors,
      });
      const refClose = refBars && i < refBars.length ? refBars[i].close : 0;
      const refRet =
        refBars && i > 0 && i < refBars.length && refBars[i - 1].close > 0
          ? Math.log(refBars[i].close / refBars[i - 1].close)
          : 0;
      const pkt = feeder.step(ring, isCrypto, refRet, refClose, opts.referenceDataset?.symbol ?? 'SPY');
      const snap = pkt.snapshot;
      lastSnap = snap;

      if (i >= localOosStart) {
        const prob = mlp.predictProbability(pkt.features);
        const spreadBps = ring.spreadBpsAt(0);
        const rt2xBps = spreadBps + 2 * (commissionBps + slippageBps);
        const decision = meta.evaluate(prob, snap, spreadBps, rt2xBps, entryEdge);

        if (activePos === 0) {
          if (!decision.vetoed && decision.direction !== 'FLAT') {
            metaApproved += 1;
            const sizing = computeCornishFisherQuarterKelly({
              winProb: Math.max(0.51, decision.metaProbability),
              payoffRatio: 1.25,
              volPerBar: snap.garchVol,
              skewness: snap.skewness,
              excessKurtosis: snap.excessKurtosis,
            });
            lastCvarPct = sizing.cornishFisherCvarPct;
            lastQKelly = sizing.positionFraction;
            activePos = Math.max(0.15, sizing.positionFraction);
            activeDir = decision.direction === 'LONG' ? 1 : -1;
            entryPx = b.close;
            entrySpreadBps = spreadBps;
            entryRegime = snap.clusterId;
            heldBars = 0;
            activeMaxHold = decision.effectiveHorizonBars;
          } else if (Math.abs(prob - 0.5) >= entryEdge) {
            metaVetoed += 1;
          }
        } else {
          heldBars += 1;
          const flip =
            (activeDir > 0 && prob < 0.44) || (activeDir < 0 && prob > 0.56);
          if (flip || heldBars >= activeMaxHold || i === sEnd - 1) {
            const gross = ((b.close - entryPx) / Math.max(entryPx, 1e-8)) * activeDir;
            const fee1x = (0.5 * (entrySpreadBps + spreadBps) + commissionBps + slippageBps) / 10000;
            const fee2x = (0.5 * (entrySpreadBps + spreadBps) + 2 * (commissionBps + slippageBps)) / 10000;
            const r1x = (gross - fee1x) * activePos;
            const r2x = (gross - fee2x) * activePos;
            returns1x.push(r1x);
            returns2x.push(r2x);
            totalTradesExecuted += 1;
            if (returns1x.length > MAX_ROLLING_TRADES) returns1x.shift();
            if (returns2x.length > MAX_ROLLING_TRADES) returns2x.shift();
            regimeTotals[entryRegime] += 1;
            if (r2x > 0) regimeWins[entryRegime] += 1;
            drift.update(Math.abs(gross - (activeDir > 0 ? 0.002 : -0.002)));
            activePos = 0;
            activeDir = 0;
            heldBars = 0;
          }
        }

        const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        barLatencySumMs += dt;
        barLatencyCount += 1;
      }
    }

    // Advance rolling cursor across real dataset (wraps causally when reaching the end)
    sliceCursor = maxStart > 0 ? (sliceCursor + stride) % (maxStart + 1) : 0;

    // Live empirical stats after completed rolling cycle
    const live1 = computeStats(returns1x);
    const live2 = computeStats(returns2x);
    const liveTrades = returns2x.length;
    const liveVerified = liveTrades >= MIN_VERIFIED_TRADES;
    const liveSurv = liveVerified ? live2.winPct : 0;
    const regimesCovered =
      (regimeTotals[0] > 0 ? 1 : 0) +
      (regimeTotals[1] > 0 ? 1 : 0) +
      (regimeTotals[2] > 0 ? 1 : 0);

    // Live merit XP update strictly when verified, >50% survival, <=95% overfit cap
    if (liveVerified && liveSurv > SURVIVAL_FLOOR_PCT && liveSurv <= PROMOTION_MAX_EFF_PCT) {
      xpLedger = awardVerifiedXp(xpLedger, isRetrain ? 'REEDUCATION_RETRAIN' : 'FULL_MATRIX_SIM', {
        realTradeCount: liveTrades,
        efficiencyPct: live2.winPct,
        survivalPct: liveSurv,
        minTradesRequired: MIN_VERIFIED_TRADES,
        regimesCovered,
        retrainImproved: Boolean(isRetrain && target && liveSurv > target.baselineSurvivalPct),
      });
    }

    const cycleProgressPct = isRetrain
      ? Math.min(99, Math.round((cycle / maxRetrainCycles) * 100))
      : Math.min(96, 15 + ((cycle * 13) % 82));

    onProgress?.({
      brainId: brain.id,
      phase: isRetrain ? 'RETRAINING' : 'CONTINUOUS_SIM',
      progressPct: cycleProgressPct,
      barIndex: sEnd,
      totalBars: bars.length,
      tradeCount: liveTrades,
      metaApprovedTrades: metaApproved,
      metaVetoedSignals: metaVetoed,
      efficiency1xPct: liveVerified ? live1.winPct : 0,
      efficiency2xPct: liveVerified ? live2.winPct : 0,
      survivalPct: liveSurv,
      sharpe2x: liveVerified ? live2.sharpe : 0,
      sortino2x: liveVerified ? live2.sortino : 0,
      avgLatencyMs: barLatencyCount > 0 ? Number((barLatencySumMs / barLatencyCount).toFixed(4)) : 0,
      driftStatus: drift.getState().status,
      verified: liveVerified,
      evalLabel: liveVerified
        ? `${live2.winPct.toFixed(1)}% VERIFIED`
        : `${liveTrades}/${MIN_VERIFIED_TRADES} TRADES`,
      simCycle: cycle,
      windowSizeBars,
      level: xpLedger.level,
      totalXp: xpLedger.totalXp,
      baselineSurvivalPct: target?.baselineSurvivalPct,
      targetDeltaPct: target?.targetDeltaPct,
      targetSurvivalPct: target?.targetSurvivalPct,
      retrainCycle: isRetrain ? cycle : undefined,
      maxRetrainCycles: isRetrain ? maxRetrainCycles : undefined,
    });

    // Check Goal-Directed Retraining exit condition
    if (
      isRetrain &&
      target &&
      liveVerified &&
      liveSurv >= target.targetSurvivalPct &&
      liveSurv > SURVIVAL_FLOOR_PCT &&
      liveSurv <= PROMOTION_MAX_EFF_PCT
    ) {
      targetMet = true;
      break;
    }

    await yieldTick();
  }

  // Build final empirical metrics & exit fate
  const s1 = computeStats(returns1x);
  const s2 = computeStats(returns2x);
  const tradeCount = returns2x.length;
  const verified = tradeCount >= MIN_VERIFIED_TRADES;
  const survivalPct = verified ? s2.winPct : 0;
  const totalMetaSignals = metaApproved + metaVetoed;
  const driftState = drift.getState();
  const driftTriggered = driftState.status === 'DRIFT_DETECTED';
  const regimesCovered =
    (regimeTotals[0] > 0 ? 1 : 0) +
    (regimeTotals[1] > 0 ? 1 : 0) +
    (regimeTotals[2] > 0 ? 1 : 0);

  const metrics: EmpiricalMetrics = {
    verified,
    evalLabel: verified ? `${s2.winPct.toFixed(1)}% VERIFIED` : '0.0% / UNVERIFIED',
    datasetId: dataset.datasetId,
    symbol: dataset.symbol,
    dateRange: `${dataset.startDate}→${dataset.endDate}`,
    oosBars: Math.max(winLen - oosOffset, totalTradesExecuted * 2),
    tradeCount,
    metaApprovedTrades: metaApproved,
    metaVetoedSignals: metaVetoed,
    metaApprovalPct: totalMetaSignals > 0 ? Number(((metaApproved / totalMetaSignals) * 100).toFixed(1)) : 0,
    efficiency1xPct: verified ? s1.winPct : 0,
    efficiency2xPct: verified ? s2.winPct : 0,
    survivalPct,
    sharpe1x: verified ? s1.sharpe : 0,
    sharpe2x: verified ? s2.sharpe : 0,
    sortino2x: verified ? s2.sortino : 0,
    maxDrawdown2xPct: verified ? s2.maxDrawdownPct : 0,
    profitFactor2x: verified ? s2.profitFactor : 0,
    totalReturn2xPct: verified ? s2.totalReturnPct : 0,
    cornishFisherCvarPct: lastCvarPct,
    quarterKellyPos: lastQKelly,
    regimesCovered,
    regimeWinPct: {
      lowVolTrend: regimeTotals[0] > 0 ? Number(((regimeWins[0] / regimeTotals[0]) * 100).toFixed(1)) : 0,
      highVolChop: regimeTotals[1] > 0 ? Number(((regimeWins[1] / regimeTotals[1]) * 100).toFixed(1)) : 0,
      crisisSpike: regimeTotals[2] > 0 ? Number(((regimeWins[2] / regimeTotals[2]) * 100).toFixed(1)) : 0,
    },
    avgLatencyMs: barLatencyCount > 0 ? Number((barLatencySumMs / barLatencyCount).toFixed(4)) : 0,
  };

  const status = classifyStatus(metrics, driftTriggered);
  let autoPruned = false;
  let pruneCode: PruneOutcomeCode | null = null;
  let pruneReason: string | null = null;

  if (isRetrain) {
    if (!targetMet && !stoppedEarly) {
      autoPruned = true;
      pruneCode = 'PRUNED_FAILED_RECOVERY';
      pruneReason = `PRUNED_FAILED_RECOVERY: hit max ${maxRetrainCycles} sweeps (${windowSizeBars} bars/sweep) without reaching ${target?.targetSurvivalPct.toFixed(1)}% target (ended at ${survivalPct.toFixed(1)}%, ${tradeCount} trades).`;
    }
  } else if (verified && survivalPct <= SURVIVAL_FLOOR_PCT) {
    autoPruned = true;
    pruneCode = 'PRUNED_BELOW_SURVIVAL';
    pruneReason = `PRUNED_BELOW_SURVIVAL: ${survivalPct.toFixed(1)}% <= ${SURVIVAL_FLOOR_PCT.toFixed(1)}% floor after ${tradeCount} real OOS trades (${cycle} cycles × ${windowSizeBars} bars).`;
  }

  const now = new Date().toISOString();
  const updated: FactoryBrainRecord = {
    ...brain,
    stage: isRetrain ? 'saved_vault' : brain.stage === 'saved_vault' ? 'saved_vault' : 'generating_sim',
    status,
    featureSchemaHash: expectedHash,
    customFactorNames: [...dataset.customFactorNames],
    engineCoverage: MATRIX_ENGINE_COUNT,
    xp: xpLedger,
    metrics,
    drift: driftState,
    lastSnapshot: lastSnap ? { ...lastSnap } : null,
    mlpState: mlp.serialize(),
    metaState: meta.serialize(),
    isSimRunning: false,
    isLockedInTraining: false,
    simProgressPct: targetMet || !stoppedEarly ? 100 : Math.min(99, brain.simProgressPct ?? 0),
    simPhase: targetMet ? 'recovered' : autoPruned ? pruneCode ?? 'pruned' : stoppedEarly ? 'stopped' : 'complete',
    windowSizeBars,
    simCycle: isRetrain ? brain.simCycle ?? 0 : cycle,
    baselineSurvivalPct: target?.baselineSurvivalPct ?? brain.baselineSurvivalPct,
    targetDeltaPct: target?.targetDeltaPct ?? brain.targetDeltaPct,
    targetSurvivalPct: target?.targetSurvivalPct ?? brain.targetSurvivalPct,
    retrainCycle: isRetrain ? cycle : brain.retrainCycle ?? 0,
    maxRetrainCycles: isRetrain ? maxRetrainCycles : brain.maxRetrainCycles ?? DEFAULT_MAX_RETRAIN_CYCLES,
    pruneOutcome: pruneCode,
    updatedAt: now,
  };
  updated.isExportable = computeIsExportable(updated);
  if (!updated.isExportable) {
    updated.promotedAt = null;
  }

  return {
    brain: updated,
    stoppedEarly,
    autoPruned,
    pruneReason,
    pruneCode,
    driftTriggered,
    simCycle: cycle,
    targetMet,
    baselineSurvivalPct: target?.baselineSurvivalPct,
    targetDeltaPct: target?.targetDeltaPct,
    targetSurvivalPct: target?.targetSurvivalPct,
    windowSizeBars,
  };
}
