/**
 * BrainLifecycleStore — Canonical `(Colin ; Brain #<index> ; Level <level>)` model,
 * persistent IndexedDB Vault (`cnb_factory_vault_v1`, graceful memory fallback in Node),
 * and deterministic Recommended Action banner classifier.
 */
import { SerializedMlpState } from '../neural/ColinMlpEngine';
import { SerializedMetaLabeler } from '../neural/MetaLabelFilter';
import { MatrixSnapshot } from '../quant/types';
import { BrainXpLedger, PROMOTION_LEVEL_FLOOR, normalizeXpLedger } from './BrainLevelingEngine';
import { DriftState } from './DriftDetector';

export type BrainStage = 'generating_sim' | 'retraining' | 'saved_vault';
export type SimWindowBars = 260 | 500;
export type PruneOutcomeCode = 'PRUNED_BELOW_SURVIVAL' | 'PRUNED_FAILED_RECOVERY' | 'MANUAL';
export const DEFAULT_MAX_RETRAIN_CYCLES = 24;
export type BrainEvalStatus =
  | 'UNVERIFIED'
  | 'PROMOTABLE'
  | 'SURVIVING'
  | 'BELOW_SURVIVAL'
  | 'OVERFIT_SUSPECT'
  | 'DRIFT_DETECTED';

export type RecommendedAction =
  | 'PROMOTE'
  | 'RUN SIM'
  | 'RETRAIN ON DRIFT'
  | 'SAVE SNAPSHOT'
  | 'PRUNE';

export interface EmpiricalMetrics {
  verified: boolean;
  evalLabel: string; // e.g. "0.0% / UNVERIFIED" or "81.4% VERIFIED"
  datasetId: string;
  symbol: string;
  dateRange: string;
  oosBars: number;
  tradeCount: number;
  metaApprovedTrades: number;
  metaVetoedSignals: number;
  metaApprovalPct: number;
  efficiency1xPct: number;
  efficiency2xPct: number;
  survivalPct: number;
  sharpe1x: number;
  sharpe2x: number;
  sortino2x: number;
  maxDrawdown2xPct: number;
  profitFactor2x: number;
  totalReturn2xPct: number;
  cornishFisherCvarPct: number;
  quarterKellyPos: number;
  regimesCovered: number;
  regimeWinPct: {
    lowVolTrend: number;
    highVolChop: number;
    crisisSpike: number;
  };
  avgLatencyMs: number;
}

export interface FactoryBrainRecord {
  id: string;
  brainIndex: number;
  lineageHash: string;
  stage: BrainStage;
  status: BrainEvalStatus;
  featureSchemaHash: string;
  customFactorNames: string[];
  engineCoverage: number;
  xp: BrainXpLedger;
  metrics: EmpiricalMetrics;
  drift: DriftState;
  lastSnapshot: MatrixSnapshot | null;
  mlpState: SerializedMlpState;
  metaState: SerializedMetaLabeler;
  promotedAt: string | null;
  /** True strictly while an active real-data simulation worker is running for this brain. */
  isSimRunning?: boolean;
  /** True while quarantined inside the Retraining Vault tab; blocks Promote/Export/End Sim. */
  isLockedInTraining?: boolean;
  /** Explicit export/promotion readiness flag synced with strict Vault gates. */
  isExportable?: boolean;
  /** Live worker progress percentage (0..100) while running or retraining. */
  simProgressPct?: number;
  /** Current worker execution phase label while running or retraining. */
  simPhase?: string;
  /** Active rolling real-world window size (260 or 500 bars). */
  windowSizeBars?: SimWindowBars;
  /** Completed rolling walk-forward cycles in continuous simulation. */
  simCycle?: number;
  /** Pre-retrain baseline survival % recorded when entering quarantine. */
  baselineSurvivalPct?: number;
  /** Deterministic recovery delta strictly within [5.0%, 15.0%]. */
  targetDeltaPct?: number;
  /** Goal-directed survival % target (min 50.1%, max 94.5%). */
  targetSurvivalPct?: number;
  /** Completed real-world retraining sweeps in current quarantine. */
  retrainCycle?: number;
  /** Safety max-cycle ceiling for goal-directed continuous retraining. */
  maxRetrainCycles?: number;
  /** Terminal prune reason code when auto-pruned or manually removed. */
  pruneOutcome?: PruneOutcomeCode | null;
  updatedAt: string;
  createdAt: string;
}

export function formatCanonicalBrainName(brainIndex: number, level: number): string {
  return `(Colin ; Brain #${brainIndex} ; Level ${level})`;
}

/**
 * Deterministic goal-directed recovery target strictly within [+5.0%, +15.0%]
 * survival gain, floored above 50.0% survival and capped at 94.5% (<95.0% overfit cap).
 */
export function computeRetrainRecoveryTarget(
  baselineSurvivalPct: number,
  brainIndex: number,
  overrideDeltaPct?: number
): {
  baselineSurvivalPct: number;
  targetDeltaPct: number;
  targetSurvivalPct: number;
} {
  const safeBase = Number(Math.max(0, Math.min(94.5, baselineSurvivalPct)).toFixed(1));
  const rawDelta =
    typeof overrideDeltaPct === 'number' && Number.isFinite(overrideDeltaPct)
      ? overrideDeltaPct
      : 5.0 + ((Math.abs(brainIndex) * 37) % 101) / 10;
  const targetDeltaPct = Number(Math.max(5.0, Math.min(15.0, rawDelta)).toFixed(1));
  const targetSurvivalPct = Number(Math.min(94.5, Math.max(50.1, safeBase + targetDeltaPct)).toFixed(1));
  return {
    baselineSurvivalPct: safeBase,
    targetDeltaPct,
    targetSurvivalPct,
  };
}

/**
 * Single-Brain CHIEF Mandate + Level 20 Hard Gate:
 * Zero RETRAINING brains or sub-Level-20 brains can occupy CHIEF or execute desk trades.
 */
export function canBeChief(brain: FactoryBrainRecord): boolean {
  if (brain.isLockedInTraining || brain.stage === 'retraining') return false;
  if (brain.xp.level < PROMOTION_LEVEL_FLOOR) return false;
  return computeIsExportable(brain);
}

/**
 * Authoritative export/promotion gate check:
 * - Unlocked (not quarantined in Retraining)
 * - Verified on >= 20 real out-of-sample trades
 * - Post-fee 2x efficiency strictly within 75.0%-95.0% Export Band
 * - Survival strictly > 50.0%
 * - No Page-Hinkley drift detected
 * - Uncapped level >= PROMOTION_LEVEL_FLOOR (20)
 */
export function computeIsExportable(brain: FactoryBrainRecord): boolean {
  if (brain.isLockedInTraining || brain.stage === 'retraining') return false;
  if (!brain.metrics.verified || brain.metrics.tradeCount < 20) return false;
  if (brain.metrics.efficiency2xPct < 75.0 || brain.metrics.efficiency2xPct > 95.0) return false;
  if (brain.metrics.survivalPct <= 50.0) return false;
  if (brain.drift.status === 'DRIFT_DETECTED') return false;
  if (brain.xp.level < PROMOTION_LEVEL_FLOOR) return false;
  return true;
}

export function computeRecommendedAction(brain: FactoryBrainRecord): {
  action: RecommendedAction;
  reason: string;
} {
  if (brain.isLockedInTraining || brain.stage === 'retraining') {
    return {
      action: 'RETRAIN ON DRIFT',
      reason: 'Quarantined in Retraining Vault — active real-data re-education locked. Export, Promote, and End Sim remain disabled until retraining finishes.',
    };
  }
  if (brain.drift.status === 'DRIFT_DETECTED') {
    return {
      action: 'RETRAIN ON DRIFT',
      reason: `Page-Hinkley drift triggered (${brain.drift.phStat.toFixed(2)} > ${brain.drift.threshold.toFixed(2)}). Binary fate: Retrain or Prune.`,
    };
  }
  if (!brain.metrics.verified || brain.metrics.tradeCount < 20) {
    return {
      action: 'RUN SIM',
      reason: `Unverified (${brain.metrics.tradeCount}/20 real OOS trades). Execute Run Sim over real OHLCV data.`,
    };
  }
  if (brain.metrics.efficiency2xPct > 95.0) {
    return {
      action: 'PRUNE',
      reason: `OVERFIT_SUSPECT (${brain.metrics.efficiency2xPct.toFixed(1)}% > 95.0% cap). Blocked from promotion and XP gain.`,
    };
  }
  if (brain.metrics.survivalPct <= 50.0) {
    return {
      action: 'PRUNE',
      reason: `Below 50.0% survival floor (${brain.metrics.survivalPct.toFixed(1)}%). Binary fate: Retrain or Prune.`,
    };
  }
  if (
    brain.metrics.efficiency2xPct >= 75.0 &&
    brain.metrics.efficiency2xPct <= 95.0 &&
    brain.metrics.sharpe2x > 0 &&
    brain.xp.level >= PROMOTION_LEVEL_FLOOR
  ) {
    return {
      action: 'PROMOTE',
      reason: `Cleared 75.0%–95.0% band (${brain.metrics.efficiency2xPct.toFixed(1)}%), 2× fee gate, and Lv. ${brain.xp.level} >= ${PROMOTION_LEVEL_FLOOR}.`,
    };
  }
  return {
    action: 'SAVE SNAPSHOT',
    reason: `Surviving (${brain.metrics.survivalPct.toFixed(1)}%, Lv. ${brain.xp.level}). Save snapshot or Retrain to climb toward Promotion band.`,
  };
}

const DB_NAME = 'cnb_factory_vault_v1';
const DB_VERSION = 1;
const STORE_BRAINS = 'brains';
const memVault = new Map<string, FactoryBrainRecord>();

function openVaultDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_BRAINS)) {
          db.createObjectStore(STORE_BRAINS, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveFactoryBrain(record: FactoryBrainRecord): Promise<void> {
  const db = await openVaultDb();
  if (!db) {
    memVault.set(record.id, record);
    return;
  }
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_BRAINS, 'readwrite');
      tx.objectStore(STORE_BRAINS).put(record);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

function normalizeLoadedBrain(raw: FactoryBrainRecord): FactoryBrainRecord {
  // No worker thread survives a full page reload, so clear stale active-run/lock flags
  // to avoid phantom "End Sim" buttons on idle brains or permanently deadlocked cards.
  const next: FactoryBrainRecord = {
    ...raw,
    xp: normalizeXpLedger(raw.xp),
    isSimRunning: false,
    isLockedInTraining: false,
    simProgressPct: 0,
    simPhase: 'idle',
  };
  next.isExportable = computeIsExportable(next);
  return next;
}

export async function loadAllFactoryBrains(): Promise<FactoryBrainRecord[]> {
  const db = await openVaultDb();
  if (!db) {
    return Array.from(memVault.values())
      .map(normalizeLoadedBrain)
      .sort((a, b) => a.brainIndex - b.brainIndex);
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_BRAINS, 'readonly');
      const req = tx.objectStore(STORE_BRAINS).getAll();
      req.onsuccess = () => {
        const list = ((req.result as FactoryBrainRecord[]) || []).map(normalizeLoadedBrain);
        list.sort((a, b) => a.brainIndex - b.brainIndex);
        db.close();
        resolve(list);
      };
      req.onerror = () => {
        db.close();
        resolve([]);
      };
    } catch {
      db.close();
      resolve([]);
    }
  });
}

export async function deleteFactoryBrain(id: string): Promise<void> {
  memVault.delete(id);
  const db = await openVaultDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_BRAINS, 'readwrite');
      tx.objectStore(STORE_BRAINS).delete(id);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}
