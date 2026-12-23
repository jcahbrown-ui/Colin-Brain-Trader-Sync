import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Crown, Database, Lock, Plus, Upload } from 'lucide-react';
import {
  BUNDLED_INTRADAY_FEEDS,
  MACRO_GROUP_LABELS,
  MARKET_ASSET_CATALOG,
  MacroAssetGroup,
  loadBundledRealDataset,
  loadUserUploadedFile,
} from '../buffer/BinaryMarketLoader';
import { IngestedDataset } from '../buffer/CustomDatasetIngestor';
import {
  computeMaxSafeDesks,
  doubleDeskCount,
  evaluateDeskAllocation,
} from '../desk/DeskManager';
import {
  BrainStage,
  DEFAULT_MAX_RETRAIN_CYCLES,
  FactoryBrainRecord,
  SimWindowBars,
  canBeChief,
  computeIsExportable,
  computeRetrainRecoveryTarget,
  deleteFactoryBrain,
  formatCanonicalBrainName,
  loadAllFactoryBrains,
  saveFactoryBrain,
} from '../factory/BrainLifecycleStore';
import {
  FactorySimProgress,
  spawnFactoryBrain,
} from '../factory/CurriculumTrainer';
import { MemoryBudget } from '../utils/memoryBudget';
import { GenerationWorkerPool } from '../utils/workerPool';
import {
  DualRailWalletState,
  WalletRail,
  depositToRail,
  formatRailAmount,
  loadDualRailWallet,
  requestRailSwitch,
  settleEndOfDayBonus,
  settleOpenTrades,
} from '../wallet/DualRailPaperWallet';
import { BrainActionBar } from './BrainActionBar';
import { BrainReportModal } from './BrainReportModal';
import { LiveGenerationTicker } from './LiveGenerationTicker';
import { PaperWalletPanel } from './PaperWalletPanel';

type StageFilter = 'all' | BrainStage;

interface FactoryPipelinePanelProps {
  ramBudget: MemoryBudget;
  workerPool?: GenerationWorkerPool | null;
  onFactoryBrainsChange?: (brains: FactoryBrainRecord[]) => void;
  onShowToast: (kind: 'ok' | 'err', text: string) => void;
}

const STAGE_TABS: Array<{ id: StageFilter; label: string }> = [
  { id: 'all', label: 'All Brains' },
  { id: 'generating_sim', label: 'Generating / Sim' },
  { id: 'retraining', label: 'Retraining' },
  { id: 'saved_vault', label: 'Saved Vault' },
];

export const FactoryPipelinePanel: React.FC<FactoryPipelinePanelProps> = ({
  ramBudget,
  workerPool,
  onFactoryBrainsChange,
  onShowToast,
}) => {
  const [brains, setBrains] = useState<FactoryBrainRecord[]>([]);
  const [stageFilter, setStageFilter] = useState<StageFilter>('all');
  const [dataset, setDataset] = useState<IngestedDataset | null>(null);
  const [referenceDataset, setReferenceDataset] = useState<IngestedDataset | null>(null);
  const [loadingDs, setLoadingDs] = useState(false);
  const [reportBrainId, setReportBrainId] = useState<string | null>(null);
  const [windowSizeBars, setWindowSizeBars] = useState<SimWindowBars>(260);
  const [chiefBrainId, setChiefBrainId] = useState<string | null>(null);
  const [wallet, setWallet] = useState<DualRailWalletState>(() => loadDualRailWallet());
  const [requestedDesks, setRequestedDesks] = useState<number>(1);
  const [simulatedOpenTrades, setSimulatedOpenTrades] = useState<number>(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const localPoolRef = useRef<GenerationWorkerPool | null>(null);
  const brainPoolMapRef = useRef<Map<string, GenerationWorkerPool>>(new Map());
  const brainsRef = useRef<FactoryBrainRecord[]>([]);
  const pendingAutoStartRef = useRef<Set<string>>(new Set());
  const prunedIdsRef = useRef<Set<string>>(new Set());

  const getPool = useCallback((): GenerationWorkerPool => {
    if (workerPool) return workerPool;
    if (!localPoolRef.current) {
      localPoolRef.current = new GenerationWorkerPool(ramBudget);
    }
    return localPoolRef.current;
  }, [workerPool, ramBudget]);

  const stopBrainOnOwnerPool = useCallback((brainId: string): boolean => {
    const owner = brainPoolMapRef.current.get(brainId);
    if (owner) return owner.stopFactorySim(brainId);
    return getPool().stopFactorySim(brainId);
  }, [getPool]);

  useEffect(() => {
    return () => {
      if (localPoolRef.current) {
        localPoolRef.current.terminate();
        localPoolRef.current = null;
      }
      brainPoolMapRef.current.clear();
    };
  }, []);

  useEffect(() => {
    brainsRef.current = brains;
    onFactoryBrainsChange?.(brains);
  }, [brains, onFactoryBrainsChange]);

  const updateAndPersist = useCallback(async (updated: FactoryBrainRecord) => {
    if (prunedIdsRef.current.has(updated.id)) return;
    setBrains((prev) => prev.map((b) => (b.id === updated.id ? updated : b)));
    await saveFactoryBrain(updated);
  }, []);

  const pruneBrain = useCallback(
    async (brainId: string, label: string, reason: string) => {
      prunedIdsRef.current.add(brainId);
      pendingAutoStartRef.current.delete(brainId);
      stopBrainOnOwnerPool(brainId);
      brainPoolMapRef.current.delete(brainId);
      setBrains((prev) => prev.filter((b) => b.id !== brainId));
      setChiefBrainId((curr) => (curr === brainId ? null : curr));
      setReportBrainId((curr) => (curr === brainId ? null : curr));
      await deleteFactoryBrain(brainId);
      onShowToast('err', `Pruned ${label} — ${reason}`);
    },
    [onShowToast, stopBrainOnOwnerPool]
  );

  // Dispatch continuous real-data simulation or goal-directed retraining to generation.worker.ts
  const dispatchWorkerEval = useCallback(
    async (
      brain: FactoryBrainRecord,
      ds: IngestedDataset,
      opts: {
        isRetrain: boolean;
        epochs?: number;
        autoTriggeredReason?: string;
        windowBarsOverride?: SimWindowBars;
      }
    ) => {
      const pool = getPool();
      const label = formatCanonicalBrainName(brain.brainIndex, brain.xp.level);
      const activeWindow: SimWindowBars = opts.windowBarsOverride ?? windowSizeBars;
      const recovery = opts.isRetrain
        ? computeRetrainRecoveryTarget(
            brain.baselineSurvivalPct ?? brain.metrics.survivalPct,
            brain.brainIndex
          )
        : null;

      if (opts.isRetrain) {
        // Immediately evict from CHIEF circulation upon entering Retraining quarantine
        setChiefBrainId((curr) => (curr === brain.id ? null : curr));
      }

      const launching: FactoryBrainRecord = opts.isRetrain
        ? {
            ...brain,
            stage: 'retraining',
            isLockedInTraining: true,
            isExportable: false,
            isSimRunning: false,
            promotedAt: null,
            simPhase: 'RETRAINING',
            simProgressPct: 2,
            windowSizeBars: activeWindow,
            baselineSurvivalPct: recovery?.baselineSurvivalPct,
            targetDeltaPct: recovery?.targetDeltaPct,
            targetSurvivalPct: recovery?.targetSurvivalPct,
            retrainCycle: 0,
            maxRetrainCycles: DEFAULT_MAX_RETRAIN_CYCLES,
            updatedAt: new Date().toISOString(),
          }
        : {
            ...brain,
            stage: brain.stage === 'saved_vault' ? 'saved_vault' : 'generating_sim',
            isSimRunning: true,
            isLockedInTraining: false,
            simPhase: 'STARTING',
            simProgressPct: 2,
            windowSizeBars: activeWindow,
            simCycle: 0,
            updatedAt: new Date().toISOString(),
          };

      await updateAndPersist(launching);

      if (opts.isRetrain && recovery) {
        setStageFilter((curr) =>
          curr === 'saved_vault' || curr === 'generating_sim' ? 'retraining' : curr
        );
        onShowToast(
          'ok',
          `Quarantined ${label} in Retraining Vault (${activeWindow}b · Target ${recovery.baselineSurvivalPct.toFixed(1)}% → ${recovery.targetSurvivalPct.toFixed(1)}%, +${recovery.targetDeltaPct.toFixed(1)}%)${
            opts.autoTriggeredReason ? ` — ${opts.autoTriggeredReason}` : ''
          }.`
        );
      }

      const handleProgress = (p: FactorySimProgress) => {
        if (prunedIdsRef.current.has(p.brainId)) return;
        setBrains((prev) =>
          prev.map((curr) => {
            if (curr.id !== p.brainId) return curr;
            const isMetricPhase =
              p.phase === 'OOS_EVAL' ||
              p.phase === 'CONTINUOUS_SIM' ||
              p.phase === 'RETRAINING';
            const liveMetrics = isMetricPhase
              ? {
                  ...curr.metrics,
                  verified: p.verified,
                  evalLabel: p.evalLabel,
                  datasetId: ds.datasetId,
                  symbol: ds.symbol,
                  dateRange: `${ds.startDate}→${ds.endDate}`,
                  tradeCount: p.tradeCount,
                  metaApprovedTrades: p.metaApprovedTrades,
                  metaVetoedSignals: p.metaVetoedSignals,
                  efficiency1xPct: p.efficiency1xPct,
                  efficiency2xPct: p.efficiency2xPct,
                  survivalPct: p.survivalPct,
                  sharpe2x: p.sharpe2x,
                  sortino2x: p.sortino2x,
                  avgLatencyMs: p.avgLatencyMs,
                }
              : curr.metrics;
            const liveXp =
              typeof p.level === 'number' || typeof p.totalXp === 'number'
                ? {
                    ...curr.xp,
                    level: p.level ?? curr.xp.level,
                    totalXp: p.totalXp ?? curr.xp.totalXp,
                  }
                : curr.xp;
            return {
              ...curr,
              metrics: liveMetrics,
              xp: liveXp,
              simPhase: p.phase,
              simProgressPct: p.progressPct,
              windowSizeBars: p.windowSizeBars ?? curr.windowSizeBars ?? activeWindow,
              simCycle: p.simCycle ?? curr.simCycle,
              retrainCycle: p.retrainCycle ?? curr.retrainCycle,
              maxRetrainCycles: p.maxRetrainCycles ?? curr.maxRetrainCycles,
              baselineSurvivalPct: p.baselineSurvivalPct ?? curr.baselineSurvivalPct,
              targetDeltaPct: p.targetDeltaPct ?? curr.targetDeltaPct,
              targetSurvivalPct: p.targetSurvivalPct ?? curr.targetSurvivalPct,
              isSimRunning: !opts.isRetrain,
              isLockedInTraining: opts.isRetrain,
              isExportable: opts.isRetrain ? false : curr.isExportable,
            };
          })
        );
      };

      try {
        brainPoolMapRef.current.set(brain.id, pool);
        const result = await pool.runFactorySim(
          {
            brain: launching,
            dataset: ds,
            referenceDataset,
            isRetrain: opts.isRetrain,
            epochs: opts.epochs,
            windowSizeBars: activeWindow,
            maxRetrainCycles: DEFAULT_MAX_RETRAIN_CYCLES,
          },
          handleProgress
        );
        brainPoolMapRef.current.delete(brain.id);

        if (prunedIdsRef.current.has(brain.id)) return;

        // Enforce strict >50.0% survival floor & PRUNED_FAILED_RECOVERY ceiling
        if (result.autoPruned) {
          await pruneBrain(
            result.brain.id,
            formatCanonicalBrainName(result.brain.brainIndex, result.brain.xp.level),
            result.pruneReason ?? result.pruneCode ?? 'PRUNED_BELOW_SURVIVAL'
          );
          return;
        }

        // If the finalized brain no longer qualifies for CHIEF (e.g. drift/below band), evict it
        if (!canBeChief(result.brain)) {
          setChiefBrainId((curr) => (curr === result.brain.id ? null : curr));
        }

        await updateAndPersist(result.brain);

        // If Page-Hinkley DRIFT_DETECTED fired during a normal run, auto-quarantine into goal-directed Retraining Vault
        if (!opts.isRetrain && !result.stoppedEarly && result.driftTriggered) {
          setChiefBrainId((curr) => (curr === result.brain.id ? null : curr));
          await dispatchWorkerEval(result.brain, ds, {
            isRetrain: true,
            epochs: 3,
            autoTriggeredReason: 'Page-Hinkley DRIFT_DETECTED',
            windowBarsOverride: activeWindow,
          });
          return;
        }

        const updatedLabel = formatCanonicalBrainName(result.brain.brainIndex, result.brain.xp.level);
        if (opts.isRetrain) {
          const baseStr =
            typeof result.baselineSurvivalPct === 'number'
              ? result.baselineSurvivalPct.toFixed(1)
              : (recovery?.baselineSurvivalPct ?? 0).toFixed(1);
          const targetStr =
            typeof result.targetSurvivalPct === 'number'
              ? result.targetSurvivalPct.toFixed(1)
              : (recovery?.targetSurvivalPct ?? 0).toFixed(1);
          onShowToast(
            'ok',
            `Retrain recovered ${updatedLabel}: ${baseStr}% → ${result.brain.metrics.survivalPct.toFixed(1)}% (target ${targetStr}% ${result.targetMet ? 'MET' : 'STOPPED'}) — unlocked to Saved Vault.`
          );
        } else {
          onShowToast(
            'ok',
            `${result.stoppedEarly ? 'Finalized' : 'Completed'} ${updatedLabel} after ${result.simCycle ?? 0} cycle(s) (${activeWindow}b): ${result.brain.metrics.evalLabel} (${result.brain.metrics.tradeCount} real trades, ${result.brain.metrics.avgLatencyMs.toFixed(3)} ms/bar).`
          );
        }
      } catch (err: unknown) {
        brainPoolMapRef.current.delete(brain.id);
        if (prunedIdsRef.current.has(brain.id)) return;
        const unlocked: FactoryBrainRecord = {
          ...brain,
          stage: opts.isRetrain ? 'saved_vault' : brain.stage,
          isSimRunning: false,
          isLockedInTraining: false,
          simPhase: 'idle',
          simProgressPct: 0,
          updatedAt: new Date().toISOString(),
        };
        unlocked.isExportable = computeIsExportable(unlocked);
        await updateAndPersist(unlocked);
        onShowToast(
          'err',
          err instanceof Error ? err.message : 'Real-data worker execution failed.'
        );
      }
    },
    [getPool, onShowToast, pruneBrain, referenceDataset, updateAndPersist, windowSizeBars]
  );

  // Load persisted brains from IndexedDB Vault (zero fake/synthetic auto-scores)
  useEffect(() => {
    void loadAllFactoryBrains().then((stored) => {
      if (stored.length > 0) {
        setBrains(stored);
      } else {
        // Seed 2 un-evaluated brains strictly labeled 0.0% / UNVERIFIED at Level 1 (stopped -> shows Run Sim)
        const b1 = spawnFactoryBrain({ brainIndex: 1, symbol: 'QQQ', activation: 'gelu' });
        const b2 = spawnFactoryBrain({ brainIndex: 2, symbol: 'SPY', activation: 'tanh' });
        setBrains([b1, b2]);
        void saveFactoryBrain(b1);
        void saveFactoryBrain(b2);
      }
    });
  }, []);

  // Auto-load real bundled QQQ 1d (2000–2026) + SPY 1d reference for DCC/Cointegration on first mount
  useEffect(() => {
    let cancelled = false;
    setLoadingDs(true);
    void Promise.all([
      loadBundledRealDataset('qqq_1d_yahoo'),
      loadBundledRealDataset('spy_1d_yahoo'),
    ])
      .then(([qqq, spy]) => {
        if (cancelled) return;
        setDataset(qqq);
        setReferenceDataset(spy);
      })
      .catch(() => {
        if (!cancelled) {
          onShowToast('err', 'Bundled dataset endpoint unavailable — upload a CSV/JSON file manually.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingDs(false);
      });
    return () => {
      cancelled = true;
    };
  }, [onShowToast]);

  // Flush any brains spawned before the real dataset finished loading
  useEffect(() => {
    if (!dataset || pendingAutoStartRef.current.size === 0) return;
    const queuedIds = Array.from(pendingAutoStartRef.current);
    pendingAutoStartRef.current.clear();
    for (const id of queuedIds) {
      const target = brainsRef.current.find((b) => b.id === id);
      if (target && !target.isSimRunning && !target.isLockedInTraining) {
        void dispatchWorkerEval(target, dataset, { isRetrain: false });
      }
    }
  }, [dataset, dispatchWorkerEval]);

  const handleLoadBundled = async (datasetId: string) => {
    setLoadingDs(true);
    try {
      const ds = await loadBundledRealDataset(datasetId);
      setDataset(ds);
      onShowToast(
        'ok',
        `Loaded real ${ds.symbol} ${ds.interval} (${ds.barCount.toLocaleString()} bars, ${ds.startDate}→${ds.endDate}, SHA #${ds.sha256.slice(0, 8)}).`
      );
    } catch (err: unknown) {
      onShowToast('err', err instanceof Error ? err.message : 'Failed to load dataset.');
    } finally {
      setLoadingDs(false);
    }
  };

  const handleUploadFile = async (evt: React.ChangeEvent<HTMLInputElement>) => {
    const file = evt.target.files?.[0];
    if (!file) return;
    setLoadingDs(true);
    try {
      const ds = await loadUserUploadedFile(file);
      setDataset(ds);
      onShowToast(
        'ok',
        `Ingested ${ds.symbol} (${ds.barCount} bars, +${ds.customFactorNames.length} custom factors, sanitized ${ds.sanitizedCount}).`
      );
    } catch (err: unknown) {
      onShowToast('err', err instanceof Error ? err.message : 'Failed to parse uploaded dataset.');
    } finally {
      setLoadingDs(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  // Requirement 1: Auto-Start Real-Data Simulation Immediately on Spawn (isSimRunning = true)
  const handleSpawn = async () => {
    const nextIdx = brainsRef.current.reduce((max, b) => Math.max(max, b.brainIndex), 0) + 1;
    const spawned = spawnFactoryBrain({
      brainIndex: nextIdx,
      symbol: dataset?.symbol ?? 'UNLOADED',
      customFactorNames: dataset?.customFactorNames ?? [],
      activation: nextIdx % 2 === 0 ? 'tanh' : 'gelu',
    });

    if (dataset) {
      const autoStarted: FactoryBrainRecord = {
        ...spawned,
        stage: 'generating_sim',
        isSimRunning: true,
        isLockedInTraining: false,
        isExportable: false,
        simPhase: 'STARTING',
        simProgressPct: 1,
      };
      setBrains((prev) => [...prev, autoStarted]);
      await saveFactoryBrain(autoStarted);
      onShowToast(
        'ok',
        `Spawned ${formatCanonicalBrainName(autoStarted.brainIndex, 1)} — auto-started real-data sim on ${dataset.symbol} ${dataset.interval}.`
      );
      void dispatchWorkerEval(autoStarted, dataset, { isRetrain: false });
    } else {
      pendingAutoStartRef.current.add(spawned.id);
      setBrains((prev) => [...prev, spawned]);
      await saveFactoryBrain(spawned);
      onShowToast(
        'ok',
        `Spawned ${formatCanonicalBrainName(spawned.brainIndex, 1)} (0.0% / UNVERIFIED) — will auto-start as soon as real OHLCV data loads.`
      );
    }
  };

  const ensureDatasetLoaded = useCallback(async (): Promise<IngestedDataset | null> => {
    if (dataset) return dataset;
    setLoadingDs(true);
    try {
      const [qqq, spy] = await Promise.all([
        loadBundledRealDataset('qqq_1d_yahoo'),
        loadBundledRealDataset('spy_1d_yahoo'),
      ]);
      setDataset(qqq);
      setReferenceDataset(spy);
      return qqq;
    } catch (err: unknown) {
      onShowToast(
        'err',
        err instanceof Error
          ? err.message
          : 'Unable to load real OHLCV dataset — upload a CSV/JSON file manually.'
      );
      return null;
    } finally {
      setLoadingDs(false);
    }
  }, [dataset, onShowToast]);

  const handleRunSim = async (brain: FactoryBrainRecord) => {
    if (brain.isLockedInTraining || brain.stage === 'retraining') {
      onShowToast('err', 'Brain is locked in Retraining Vault.');
      return;
    }
    const activeDs = await ensureDatasetLoaded();
    if (!activeDs) return;
    await dispatchWorkerEval(brain, activeDs, { isRetrain: false });
  };

  // While running, vivid orange End Sim acts as live Stop & Finalize Sim
  const handleEndSim = (brain: FactoryBrainRecord) => {
    if (!brain.isSimRunning) return;
    const stopped = stopBrainOnOwnerPool(brain.id);
    if (stopped) {
      onShowToast(
        'ok',
        `Stopping ${formatCanonicalBrainName(brain.brainIndex, brain.xp.level)} — finalizing real OOS metrics...`
      );
    }
  };

  const handleSaveSnapshot = async (brain: FactoryBrainRecord) => {
    if (brain.isLockedInTraining || brain.stage === 'retraining') {
      onShowToast('err', 'Cannot save snapshot while locked in Retraining Vault.');
      return;
    }
    const saved: FactoryBrainRecord = {
      ...brain,
      stage: 'saved_vault',
      updatedAt: new Date().toISOString(),
    };
    saved.isExportable = computeIsExportable(saved);
    await updateAndPersist(saved);
    onShowToast('ok', `Saved ${formatCanonicalBrainName(saved.brainIndex, saved.xp.level)} snapshot to IndexedDB Vault.`);
  };

  const handlePromote = async (brain: FactoryBrainRecord) => {
    if (!computeIsExportable(brain)) {
      onShowToast('err', 'Promotion blocked: requires unlocked status, 75.0-95.0% eff, >50% surv, >=20 real trades, no drift, and Lv. >= 20.');
      return;
    }
    const promoted: FactoryBrainRecord = {
      ...brain,
      stage: 'saved_vault',
      isExportable: true,
      promotedAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    await updateAndPersist(promoted);
    onShowToast('ok', `Promoted ${formatCanonicalBrainName(promoted.brainIndex, promoted.xp.level)} into standalone Vault.`);
  };

  // Requirement 2: Immediately quarantine into Retraining Vault (Locked)
  const handleRetrain = async (brain: FactoryBrainRecord) => {
    if (brain.isLockedInTraining || brain.stage === 'retraining') return;
    const activeDs = await ensureDatasetLoaded();
    if (!activeDs) return;
    if (brain.isSimRunning) {
      stopBrainOnOwnerPool(brain.id);
    }
    await dispatchWorkerEval(brain, activeDs, { isRetrain: true, epochs: 3 });
  };

  const handlePrune = async (brain: FactoryBrainRecord) => {
    await pruneBrain(
      brain.id,
      formatCanonicalBrainName(brain.brainIndex, brain.xp.level),
      'Manually deleted from Factory & IndexedDB Vault.'
    );
  };

  const handleAssignChief = (brain: FactoryBrainRecord) => {
    if (!canBeChief(brain)) {
      onShowToast(
        'err',
        'CHIEF blocked: requires unlocked status, Level >= 20, 75.0-95.0% eff, >50% surv, >=20 real trades, and no drift.'
      );
      return;
    }
    setChiefBrainId(brain.id);
    onShowToast(
      'ok',
      `Assigned ${formatCanonicalBrainName(brain.brainIndex, brain.xp.level)} as Single-Brain CHIEF.`
    );
  };

  const handleClearChief = () => {
    setChiefBrainId(null);
    onShowToast('ok', 'Cleared active CHIEF slot.');
  };

  const filtered = useMemo(() => {
    if (stageFilter === 'all') return brains;
    return brains.filter((b) => b.stage === stageFilter);
  }, [brains, stageFilter]);

  const chiefBrain = useMemo(() => {
    if (!chiefBrainId) return null;
    const found = brains.find((b) => b.id === chiefBrainId) ?? null;
    return found && canBeChief(found) ? found : null;
  }, [brains, chiefBrainId]);

  const reportBrain = useMemo(
    () => (reportBrainId ? brains.find((b) => b.id === reportBrainId) ?? null : null),
    [brains, reportBrainId]
  );

  const verifiedCount = brains.filter((b) => b.metrics.verified).length;
  const promotableCount = brains.filter((b) => computeIsExportable(b)).length;
  const anyActive = brains.some((b) => b.isSimRunning || b.isLockedInTraining);
  const avgLatencyMs = useMemo(() => {
    const measured = brains.filter((b) => b.metrics.avgLatencyMs > 0);
    if (measured.length === 0) return 0;
    return measured.reduce((s, b) => s + b.metrics.avgLatencyMs, 0) / measured.length;
  }, [brains]);

  const maxSafeDesks = computeMaxSafeDesks(ramBudget.ramCeilingMb);
  const deskAllocation = useMemo(
    () =>
      evaluateDeskAllocation({
        requestedDesks,
        ramCeilingMb: ramBudget.ramCeilingMb,
        activeRail: wallet.activeRail,
        availableBalance: wallet.accounts[wallet.activeRail].balance,
        chiefBrain,
      }),
    [requestedDesks, ramBudget.ramCeilingMb, wallet, chiefBrain]
  );

  const handleRequestRailSwitch = (targetRail: WalletRail) => {
    const next = requestRailSwitch(wallet, targetRail, simulatedOpenTrades);
    setWallet(next);
    if (next.switchMode === 'DRAIN_AND_SWITCH') {
      onShowToast(
        'ok',
        `Queued DRAIN_AND_SWITCH (${next.activeRail} → ${next.pendingRail}) — ${simulatedOpenTrades} open trade(s) finishing naturally.`
      );
    } else if (targetRail !== wallet.activeRail) {
      onShowToast('ok', `Switched active paper rail to ${targetRail}.`);
    }
  };

  const handleSettleOpenTrades = () => {
    setSimulatedOpenTrades(0);
    const next = settleOpenTrades(wallet, 0);
    setWallet(next);
    onShowToast('ok', `All open trades settled — active rail is now ${next.activeRail}.`);
  };

  const handleDeposit = (rail: WalletRail, amount: number) => {
    try {
      const next = depositToRail(wallet, rail, amount);
      setWallet(next);
      onShowToast('ok', `Credited ${formatRailAmount(rail, amount)} to ${rail} Paper Vault.`);
    } catch (err: unknown) {
      onShowToast('err', err instanceof Error ? err.message : 'Invalid deposit amount.');
    }
  };

  const handleDoubleDesks = () => {
    const next = doubleDeskCount(requestedDesks, maxSafeDesks);
    setRequestedDesks(next);
    onShowToast('ok', `Doubled desk count to ${next} (RAM ceiling max ${maxSafeDesks}).`);
  };

  const handleSettleProfitableDay = () => {
    const sampleWin = wallet.activeRail === 'GBP' ? 250.0 : 0.0125;
    const { state: next, bonusCredited } = settleEndOfDayBonus(wallet, sampleWin);
    setWallet(next);
    onShowToast(
      'ok',
      `Settled profitable close (+${formatRailAmount(wallet.activeRail, sampleWin)}) + 2.0% bonus (+${formatRailAmount(wallet.activeRail, bonusCredited)}).`
    );
  };

  const macroGroups: MacroAssetGroup[] = ['equities', 'rates_vol', 'commodities', 'fx', 'crypto'];

  return (
    <div className="space-y-4">
      {/* Pinned Live Generation Ticker */}
      <LiveGenerationTicker
        totalBrains={brains.length}
        verifiedCount={verifiedCount}
        promotableCount={promotableCount}
        avgLatencyMs={avgLatencyMs}
        ramBudget={ramBudget}
        activeDatasetLabel={
          dataset ? `${dataset.symbol} ${dataset.interval} (${dataset.barCount})` : loadingDs ? 'Loading real data...' : 'None'
        }
        customFactorCount={dataset?.customFactorNames.length ?? 0}
        running={anyActive}
        windowSizeBars={windowSizeBars}
        activeRail={wallet.activeRail}
      />

      {/* 19-Asset Global Macro Real-Data Bundle + Custom CSV/JSON Upload + Spawn Brain */}
      <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl p-4 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="space-y-0.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              <span>19-Asset Global Macro Real-World OHLCV Bundle (Zero Synthetic Fallback)</span>
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              3 real Yahoo datasets bundled locally (`QQQ 1d`, `QQQ 5m`, `SPY 1d`) · 16 macro/FX/commodity/crypto slots accept real CSV/JSON upload.
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="min-h-[48px] px-3.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center gap-1.5"
            >
              <Upload className="w-4 h-4 text-sky-400" /> Upload CSV/JSON
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.json,text/csv,application/json"
              onChange={(e) => void handleUploadFile(e)}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => void handleSpawn()}
              className="min-h-[48px] px-4 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-bold text-white flex items-center gap-1.5"
            >
              <Plus className="w-4 h-4" /> Spawn Brain
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-2">
          {macroGroups.map((group) => {
            const entries =
              group === 'equities'
                ? [...MARKET_ASSET_CATALOG.filter((e) => e.group === group), ...BUNDLED_INTRADAY_FEEDS]
                : MARKET_ASSET_CATALOG.filter((e) => e.group === group);
            return (
              <div key={group} className="rounded-lg border border-slate-800/80 bg-slate-950/50 p-2 space-y-1.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  {MACRO_GROUP_LABELS[group]}
                </div>
                <div className="flex flex-wrap gap-1">
                  {entries.map((entry) => (
                    <button
                      key={entry.datasetId}
                      type="button"
                      disabled={loadingDs}
                      onClick={() => {
                        if (entry.bundled) {
                          void handleLoadBundled(entry.datasetId);
                        } else {
                          fileInputRef.current?.click();
                        }
                      }}
                      className={`min-h-[34px] px-2 py-0.5 rounded border text-[10px] font-mono transition-colors ${
                        dataset?.datasetId === entry.datasetId
                          ? 'border-emerald-500/80 bg-emerald-950/50 text-emerald-300 font-bold'
                          : entry.bundled
                          ? 'border-slate-700 bg-slate-900 text-slate-200 hover:border-emerald-500/60'
                          : 'border-slate-800 bg-slate-950 text-slate-500 hover:text-slate-300'
                      }`}
                      title={`${entry.name} — ${entry.note}`}
                    >
                      {entry.symbol} {entry.bundled ? entry.interval : '↑'}
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Dual-Rail Paper Vault (GBP £ / BTC ₿), DRAIN_AND_SWITCH, Deposit Tab & 2x Desk Doubling */}
      <PaperWalletPanel
        wallet={wallet}
        allocation={deskAllocation}
        simulatedOpenTrades={simulatedOpenTrades}
        onChangeSimulatedOpenTrades={setSimulatedOpenTrades}
        onRequestRailSwitch={handleRequestRailSwitch}
        onSettleOpenTrades={handleSettleOpenTrades}
        onDeposit={handleDeposit}
        onDoubleDesks={handleDoubleDesks}
        onResetDesks={() => setRequestedDesks(1)}
        onSettleProfitableDay={handleSettleProfitableDay}
      />

      {/* Window Horizon Toggle (260 | 500 Bars) + Single-Brain CHIEF Mandate (Lv. 20+ Gate) */}
      <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl px-4 py-3 flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
            Rolling Window Horizon
          </span>
          <div
            role="group"
            aria-label="Rolling simulation window size"
            className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-1"
          >
            {([260, 500] as SimWindowBars[]).map((size) => (
              <button
                key={size}
                type="button"
                onClick={() => setWindowSizeBars(size)}
                className={`min-h-[48px] px-4 rounded-md text-xs font-mono font-bold transition-colors ${
                  windowSizeBars === size
                    ? 'bg-orange-500 text-black'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                {size} Bars
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            className={`min-h-[48px] px-3.5 rounded-lg border flex items-center gap-2 text-xs font-mono ${
              chiefBrain
                ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-200'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            <Crown className={`w-4 h-4 shrink-0 ${chiefBrain ? 'text-amber-400' : 'text-slate-600'}`} />
            <span>
              {chiefBrain
                ? `CHIEF: ${formatCanonicalBrainName(chiefBrain.brainIndex, chiefBrain.xp.level)}`
                : 'CHIEF: NONE (Lv. 20+ Gate)'}
            </span>
          </div>
          {chiefBrain && (
            <button
              type="button"
              onClick={handleClearChief}
              className="min-h-[48px] px-3 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-300"
            >
              Clear CHIEF
            </button>
          )}
        </div>
      </div>

      {/* Stage Filter Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-900 border border-slate-800 rounded-xl">
        {STAGE_TABS.map((t) => {
          const count =
            t.id === 'all' ? brains.length : brains.filter((b) => b.stage === t.id).length;
          const isRetrainTab = t.id === 'retraining' && count > 0;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setStageFilter(t.id)}
              className={`min-h-[40px] px-3 rounded-lg text-xs font-medium transition-colors whitespace-nowrap flex items-center gap-1.5 ${
                stageFilter === t.id
                  ? isRetrainTab
                    ? 'bg-amber-500 text-black font-bold'
                    : 'bg-slate-800 text-white'
                  : isRetrainTab
                  ? 'text-amber-300 hover:bg-amber-950/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {isRetrainTab && <Lock className="w-3 h-3 shrink-0" />}
              <span>{t.label}</span>
              <span
                className={`font-mono ${
                  stageFilter === t.id && isRetrainTab ? 'text-black/80' : 'text-slate-500'
                }`}
              >
                {count}
              </span>
            </button>
          );
        })}
      </div>

      {/* Canonical Brain Cards */}
      <div className="space-y-3">
        {filtered.length === 0 ? (
          <div className="border border-slate-800/80 bg-slate-900/50 rounded-xl p-10 text-center text-xs text-slate-400">
            No brains in this stage. Click <strong className="text-emerald-400">Spawn Brain</strong> to auto-start a fresh real-data simulation (<span className="font-mono">0.0% / UNVERIFIED</span> until <span className="font-mono">&gt;= 20</span> real OOS trades).
          </div>
        ) : (
          filtered.map((brain) => {
            const isLocked = Boolean(brain.isLockedInTraining || brain.stage === 'retraining');
            const isRunning = Boolean(brain.isSimRunning && !isLocked);
            const statusStyle = isLocked
              ? 'border-amber-400 bg-amber-500 text-black font-bold'
              : brain.status === 'PROMOTABLE'
              ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300'
              : brain.status === 'DRIFT_DETECTED' || brain.status === 'BELOW_SURVIVAL'
              ? 'border-rose-500/40 bg-rose-950/40 text-rose-300'
              : brain.status === 'OVERFIT_SUSPECT'
              ? 'border-amber-500/50 bg-amber-950/40 text-amber-300'
              : 'border-slate-700 bg-slate-950 text-slate-300';

            const progressPct = Math.max(0, Math.min(100, brain.simProgressPct ?? 0));

            return (
              <div
                key={brain.id}
                className={`border rounded-xl p-4 space-y-3 transition-colors ${
                  isLocked
                    ? 'border-amber-500/70 bg-amber-950/20'
                    : isRunning
                    ? 'border-orange-500/60 bg-slate-900/80'
                    : 'border-slate-800/90 bg-slate-900/65'
                }`}
              >
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div className="space-y-1 min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm sm:text-base font-bold font-mono text-white">
                        {formatCanonicalBrainName(brain.brainIndex, brain.xp.level)}
                      </h3>
                      <span className={`px-2 py-0.5 rounded border text-[10px] font-mono uppercase ${statusStyle}`}>
                        {isLocked ? 'RETRAINING LOCKED' : brain.status}
                      </span>
                      {isRunning && (
                        <span className="px-2 py-0.5 rounded border border-orange-500/60 bg-orange-950/50 text-[10px] font-mono text-orange-300 animate-pulse">
                          CONTINUOUS SIM · Cycle #{brain.simCycle ?? 0} · {brain.windowSizeBars ?? windowSizeBars}b
                        </span>
                      )}
                      {isLocked && (
                        <span className="px-2 py-0.5 rounded border border-amber-400/70 bg-amber-950/60 text-[10px] font-mono text-amber-200">
                          RETRAIN SWEEP {brain.retrainCycle ?? 0}/{brain.maxRetrainCycles ?? DEFAULT_MAX_RETRAIN_CYCLES}
                          {typeof brain.baselineSurvivalPct === 'number' &&
                          typeof brain.targetSurvivalPct === 'number' &&
                          typeof brain.targetDeltaPct === 'number'
                            ? ` · Base ${brain.baselineSurvivalPct.toFixed(1)}% → Target ${brain.targetSurvivalPct.toFixed(1)}% (+${brain.targetDeltaPct.toFixed(1)}%)`
                            : ''}
                        </span>
                      )}
                      {chiefBrain?.id === brain.id && !isLocked && (
                        <span className="px-2 py-0.5 rounded border border-amber-400/70 bg-amber-950/50 text-[10px] font-mono text-amber-300 inline-flex items-center gap-1">
                          <Crown className="w-3 h-3" /> CHIEF
                        </span>
                      )}
                      {brain.promotedAt && !isLocked && (
                        <span className="px-2 py-0.5 rounded border border-emerald-500/50 bg-emerald-950/60 text-[10px] font-mono text-emerald-300">
                          PROMOTED
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-400 flex flex-wrap gap-x-4 gap-y-0.5">
                      <span className={brain.metrics.verified ? 'text-emerald-300' : 'text-amber-300'}>
                        {brain.metrics.evalLabel}
                      </span>
                      <span>Surv {brain.metrics.survivalPct.toFixed(1)}%</span>
                      <span>Trades {brain.metrics.tradeCount}</span>
                      <span>2× Sharpe {brain.metrics.sharpe2x.toFixed(2)}</span>
                      <span>Sortino {brain.metrics.sortino2x.toFixed(2)}</span>
                      <span>XP {brain.xp.totalXp.toLocaleString()}</span>
                      <span className="text-sky-300/90">0.25× {brain.xp.simXp.toLocaleString()}</span>
                      <span className="text-amber-300/90">0.50× {brain.xp.retrainXp.toLocaleString()}</span>
                      <span className="text-emerald-300/90">1.00× {(brain.xp.liveXp ?? 0).toLocaleString()}</span>
                      <span>#{brain.lineageHash}</span>
                      {canBeChief(brain) && chiefBrain?.id !== brain.id && (
                        <button
                          type="button"
                          onClick={() => handleAssignChief(brain)}
                          className="ml-auto px-2 py-0.5 rounded border border-amber-500/50 bg-amber-950/40 hover:bg-amber-900/60 text-[10px] font-mono text-amber-200 inline-flex items-center gap-1"
                        >
                          <Crown className="w-3 h-3" /> Slot as Chief
                        </button>
                      )}
                    </div>

                    {(isRunning || isLocked) && (
                      <div className="pt-1 max-w-md">
                        <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                          <div
                            className={`h-full transition-all duration-150 ${
                              isLocked ? 'bg-amber-400' : 'bg-orange-500'
                            }`}
                            style={{ width: `${Math.max(4, progressPct)}%` }}
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                <BrainActionBar
                  brain={brain}
                  onRunSim={(b) => void handleRunSim(b)}
                  onEndSim={handleEndSim}
                  onSaveSnapshot={(b) => void handleSaveSnapshot(b)}
                  onPromote={(b) => void handlePromote(b)}
                  onRetrain={(b) => void handleRetrain(b)}
                  onPrune={(b) => void handlePrune(b)}
                  onReport={(b) => setReportBrainId(b.id)}
                />
              </div>
            );
          })
        )}
      </div>

      <BrainReportModal
        brain={reportBrain}
        activeRail={wallet.activeRail}
        onClose={() => setReportBrainId(null)}
        onRetrain={(b) => void handleRetrain(b)}
        onPrune={(b) => void handlePrune(b)}
      />
    </div>
  );
};
