import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ActiveTab, Header } from './components/Header';
import { LockScreen } from './components/LockScreen';
import { WalkForwardVerifier } from './components/WalkForwardVerifier';
import { GenerationVault } from './components/GenerationVault';
import { MonthlyFiscalChart } from './components/MonthlyFiscalChart';
import { QaSourceDrawer } from './components/QaSourceDrawer';
import { ServerPortalModal } from './components/ServerPortalModal';
import { GeminiAssistantModal } from './components/GeminiAssistantModal';
import { HistoricalDataPanel } from './components/HistoricalDataPanel';
import { TTSkyDeskTab } from './components/TTSkyDeskTab';
import { FactoryBrainRecord } from './factory/BrainLifecycleStore';
import { FactoryPipelinePanel } from './ui/FactoryPipelinePanel';
import {
  ColinBrainRecord,
  LoadedHistoricalDataset,
  SimParams,
  WalkForwardSimulationResult,
} from './types';
import { PortalConfig, loadPortalConfig, savePortalConfig } from './utils/aiPortal';
import {
  TTSkyTransferBundle,
  buildQuantizedTransferBundle,
  dispatchBrainToTTSkyApp,
} from './utils/appPortal';
import { CapabilityOverride, evaluateCapabilityMode } from './utils/capabilityMode';
import { MemoryBudget, profileMemoryBudget } from './utils/memoryBudget';
import {
  OfflineStoreStats,
  enqueueOutboxDelta,
  getOfflineStoreStats,
  getPendingOutboxDeltas,
  markOutboxFlushed,
  saveShardCheckpoint,
} from './utils/offlineStore';
import { runWalkForwardOnRealBars, runWalkForwardSimulation } from './utils/quantVerifier';
import { buildBrainRecord, generateColinPool, profileBrowserHardware } from './utils/poolEngine';
import {
  EliteGenomeDelta,
  SwarmCoordinator,
  SwarmSnapshot,
  buildEliteDeltaFromBrain,
} from './utils/swarmCoordinator';
import { WakeLockController, WakeLockSnapshot } from './utils/wakeLock';
import { GenerationWorkerPool, WorkerPoolTelemetry } from './utils/workerPool';

function downloadJson(filename: string, payload: unknown) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [locked, setLocked] = useState(false);
  const [activeTab, setActiveTab] = useState<ActiveTab>('factory');
  const [poolSize, setPoolSize] = useState<number>(100);
  const [feeMode, setFeeMode] = useState<'1x' | '2x'>('2x');
  const [simParams, setSimParams] = useState<SimParams>({
    commissionBps: 1.0,
    slippageBps: 1.5,
    maxHoldBars: 24,
    entryThresholdBps: 2.0,
    seed: 42,
  });

  const [fiscalBrain, setFiscalBrain] = useState<ColinBrainRecord | null>(null);
  const [qaDrawerOpen, setQaDrawerOpen] = useState(false);
  const [portalConfig, setPortalConfig] = useState<PortalConfig>(() => loadPortalConfig());
  const [portalOpen, setPortalOpen] = useState(false);
  const [portalInitialTab, setPortalInitialTab] = useState<'settings' | 'swarm' | 'code'>('settings');
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [loadedDataset, setLoadedDataset] = useState<LoadedHistoricalDataset | null>(null);
  const [downloadingBundle, setDownloadingBundle] = useState(false);
  const [burstRunning, setBurstRunning] = useState(false);
  const [capabilityOverride, setCapabilityOverride] = useState<CapabilityOverride>('auto');
  const [activeTTSkyBundle, setActiveTTSkyBundle] = useState<TTSkyTransferBundle | null>(null);
  const [offlineStats, setOfflineStats] = useState<OfflineStoreStats>({
    backend: 'indexeddb',
    checkpointCount: 0,
    outboxPendingCount: 0,
    lastCheckpointAt: null,
  });
  const [toast, setToast] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [factoryBrains, setFactoryBrains] = useState<FactoryBrainRecord[]>([]);

  // Module 1: Per-device RAM profiler & adaptive ceiling
  const [memoryBudget, setMemoryBudget] = useState<MemoryBudget>(() => profileMemoryBudget());
  const [workerTelemetry, setWorkerTelemetry] = useState<WorkerPoolTelemetry>({
    activeWorkers: 0,
    generationsPerSec: 0,
    lastBatchMs: 0,
    bufferedBytes: 0,
    watermarkState: 'nominal',
    throttled: false,
    usingWorkers: false,
  });

  // Module 3 & 4: Swarm coordinator & Android Wake-Lock state
  const [remoteBrains, setRemoteBrains] = useState<ColinBrainRecord[]>([]);
  const [swarmSnapshot, setSwarmSnapshot] = useState<SwarmSnapshot>(() => ({
    mode: 'standalone',
    status: 'offline',
    roomId: 'colin-lan-1',
    wsUrl: '',
    localPeerId: 'node_init',
    peer: null,
    allocation: {
      localRamMb: 1536,
      peerRamMb: 0,
      localPct: 100,
      peerPct: 0,
      localPopulationCount: poolSize,
      peerPopulationCount: 0,
      localBarRange: [0, 2400],
      peerBarRange: [0, 0],
    },
    deltasSent: 0,
    deltasReceived: 0,
    deltasMerged: 0,
    lastError: null,
    localToken: '',
  }));
  const [wakeLockSnapshot, setWakeLockSnapshot] = useState<WakeLockSnapshot>({
    supported: false,
    enabled: false,
    active: false,
    nativeForegroundActive: false,
    batteryPct: null,
    batteryCharging: null,
    safetyPaused: false,
    reason: null,
  });

  const workerPoolRef = useRef<GenerationWorkerPool | null>(null);
  const swarmRef = useRef<SwarmCoordinator | null>(null);
  const wakeLockRef = useRef<WakeLockController | null>(null);
  const shardStepRef = useRef(1);
  const toastTimerRef = useRef<number | null>(null);
  const seenRemoteLineagesRef = useRef<Set<string>>(new Set());

  const showToast = useCallback((kind: 'ok' | 'err', text: string) => {
    setToast({ kind, text });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4000);
  }, []);

  const mergeRemoteDelta = useCallback(
    (delta: EliteGenomeDelta): boolean => {
      if (seenRemoteLineagesRef.current.has(delta.lineageHash)) return false;
      seenRemoteLineagesRef.current.add(delta.lineageHash);
      setRemoteBrains((prev) => {
        if (prev.some((b) => b.lineageHash === delta.lineageHash)) return prev;
        const nextIndex = 2000 + prev.length + 1;
        const record = buildBrainRecord({
          brainIndex: nextIndex,
          artifactId: delta.artifactId || `swarm_${delta.lineageHash}`,
          symbol: delta.symbol || 'QQQ',
          backend: delta.backend || 'torch_mlp',
          effectivenessPct: delta.effectivenessPct,
          sharpe1x: delta.sharpe1x,
          sharpe2x: delta.sharpe2x,
          maxDrawdown2x: delta.maxDrawdown2x,
          profitFactor2x: delta.profitFactor2x,
          tradeCount: delta.tradeCount,
          stressGatePassed: delta.stressGatePassed,
          integrityVerified: true,
          sourceMode: 'simulation',
          consecutivePasses: delta.effectivenessPct > 50 ? 2 : 0,
          createdAt: `swarm · ${delta.fromPeerId}`,
        });
        return [{ ...record, lineageHash: delta.lineageHash }, ...prev].slice(0, 64);
      });
      showToast(
        'ok',
        `Merged elite ${delta.weightFormat.toUpperCase()} delta from ${delta.fromPeerId} (${delta.effectivenessPct.toFixed(1)}%).`
      );
      return true;
    },
    [showToast]
  );

  // Lifecycle: instantiate Web Worker pool, SwarmCoordinator, and WakeLockController
  useEffect(() => {
    const initialMem = profileMemoryBudget();
    setMemoryBudget(initialMem);

    const pool = new GenerationWorkerPool(initialMem);
    workerPoolRef.current = pool;
    setWorkerTelemetry(pool.getTelemetry());

    const swarm = new SwarmCoordinator(initialMem, {
      onSnapshot: (snap) => setSwarmSnapshot(snap),
      onRemoteDelta: (delta) => mergeRemoteDelta(delta),
    });
    swarmRef.current = swarm;
    setSwarmSnapshot(swarm.getSnapshot());

    const wake = new WakeLockController((snap) => setWakeLockSnapshot(snap));
    wakeLockRef.current = wake;
    setWakeLockSnapshot(wake.getSnapshot());

    return () => {
      pool.terminate();
      workerPoolRef.current = null;
      swarm.disconnect(true);
      swarmRef.current = null;
      wake.destroy();
      wakeLockRef.current = null;
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, [mergeRemoteDelta]);

  // Keep swarm shard budget synced with pool size / dataset slice / RAM ceiling
  useEffect(() => {
    const totalBars = loadedDataset?.metadata.bar_count ?? 2400;
    swarmRef.current?.updateLocalBudget(memoryBudget, poolSize, totalBars);
  }, [memoryBudget, poolSize, loadedDataset]);

  // Initial IndexedDB stats & browser online/offline reconnection awareness
  const refreshOfflineStats = useCallback(async () => {
    const stats = await getOfflineStoreStats();
    setOfflineStats(stats);
  }, []);

  useEffect(() => {
    void refreshOfflineStats();
    const onOffline = () => {
      showToast('ok', 'Network offline — CNB continues locally & queues deltas to IndexedDB Outbox.');
    };
    const onOnline = () => {
      showToast('ok', 'Network restored — ready to flush queued IndexedDB deltas to peers.');
    };
    window.addEventListener('offline', onOffline);
    window.addEventListener('online', onOnline);
    return () => {
      window.removeEventListener('offline', onOffline);
      window.removeEventListener('online', onOnline);
    };
  }, [refreshOfflineStats, showToast]);

  // Auto-flush IndexedDB Outbox when swarm peer connects or reconnects
  useEffect(() => {
    if (swarmSnapshot.status !== 'connected' || !swarmRef.current) return;
    let cancelled = false;
    void (async () => {
      const pending = await getPendingOutboxDeltas();
      if (cancelled || pending.length === 0 || !swarmRef.current) return;
      const flushed: string[] = [];
      for (const entry of pending) {
        if (swarmRef.current.broadcastEliteDelta(entry.delta)) {
          flushed.push(entry.lineageHash);
        }
      }
      if (flushed.length > 0) {
        await markOutboxFlushed(flushed);
        await refreshOfflineStats();
        if (!cancelled) {
          showToast('ok', `Synced ${flushed.length} offline Outbox brain delta(s) after reconnect.`);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [swarmSnapshot.status, refreshOfflineStats, showToast]);

  const capability = useMemo(
    () =>
      evaluateCapabilityMode({
        memoryBudget,
        override: capabilityOverride,
        externalPeerConnected: swarmSnapshot.status === 'connected',
        externalPythonConnected: portalConfig.mode === 'custom_colin',
      }),
    [memoryBudget, capabilityOverride, swarmSnapshot.status, portalConfig.mode]
  );

  const handleCycleCapabilityOverride = () => {
    setCapabilityOverride((prev) => {
      const next: CapabilityOverride = prev === 'auto' ? 'cnb' : prev === 'cnb' ? 'trader' : 'auto';
      showToast(
        'ok',
        next === 'auto'
          ? 'Capability mode set to Auto (RAM/CPU/SIMD benchmark).'
          : next === 'cnb'
          ? 'Forced Colin Network Brainstorm (CNB Factory) mode.'
          : 'Forced Colin Neural Network Trader (low-RAM inference) mode.'
      );
      return next;
    });
  };

  const budget = useMemo(() => profileBrowserHardware(poolSize), [poolSize]);
  const syncBrains = useMemo(
    () => generateColinPool(poolSize, simParams.seed, budget),
    [poolSize, simParams.seed, budget]
  );
  const [workerBrains, setWorkerBrains] = useState<ColinBrainRecord[] | null>(null);
  const [workerSim, setWorkerSim] = useState<WalkForwardSimulationResult | null>(null);

  // Off-thread pool evaluation via Web Worker (keeps UI thread free)
  useEffect(() => {
    const pool = workerPoolRef.current;
    if (!pool) return;
    let cancelled = false;
    void pool
      .generatePool(poolSize, simParams.seed, budget)
      .then((res) => {
        if (cancelled) return;
        setWorkerBrains(res);
        setWorkerTelemetry(pool.getTelemetry());
      })
      .catch(() => {
        if (!cancelled) setWorkerBrains(null);
      });
    return () => {
      cancelled = true;
    };
  }, [poolSize, simParams.seed, budget]);

  const syncSimulation = useMemo(
    () =>
      loadedDataset
        ? runWalkForwardOnRealBars(loadedDataset.bars, loadedDataset.metadata, simParams)
        : runWalkForwardSimulation(simParams),
    [loadedDataset, simParams]
  );

  // Off-thread walk-forward verification via Web Worker
  useEffect(() => {
    const pool = workerPoolRef.current;
    if (!pool) return;
    let cancelled = false;
    void pool
      .runWalkForward(
        simParams,
        loadedDataset ? loadedDataset.bars : undefined,
        loadedDataset ? loadedDataset.metadata : undefined
      )
      .then((res) => {
        if (cancelled) return;
        setWorkerSim(res);
        setWorkerTelemetry(pool.getTelemetry());
      })
      .catch(() => {
        if (!cancelled) setWorkerSim(null);
      });
    return () => {
      cancelled = true;
    };
  }, [loadedDataset, simParams]);

  // Merge local + remote swarm brains idempotently by lineageHash
  const brains = useMemo(() => {
    const base = workerBrains ?? syncBrains;
    if (remoteBrains.length === 0) return base;
    const seen = new Set(base.map((b) => b.lineageHash));
    const extras = remoteBrains.filter((b) => !seen.has(b.lineageHash));
    return extras.length > 0 ? [...base, ...extras] : base;
  }, [workerBrains, syncBrains, remoteBrains]);

  const simulation = workerSim ?? syncSimulation;
  const activeDataLabel = loadedDataset
    ? `REAL ${loadedDataset.metadata.symbol} ${loadedDataset.metadata.interval}`
    : 'Synthetic Demo';

  const deskReadyBrains = useMemo(
    () => brains.filter((b) => b.deskExport.eligible),
    [brains]
  );

  const quarantinedFactoryBrains = useMemo(
    () => factoryBrains.filter((b) => b.isLockedInTraining || b.stage === 'retraining'),
    [factoryBrains]
  );

  // Readiness matrix highlights desk-eligible candidates plus any >95% suspect warnings
  const readinessCandidates = useMemo(() => {
    const eligible = brains.filter((b) => b.deskExport.eligible).slice(0, 4);
    const suspects = brains.filter((b) => b.deskExport.status === 'OVERFIT_SUSPECT').slice(0, 2);
    return [...eligible, ...suspects];
  }, [brains]);

  const handleExportToDesk = (brain: ColinBrainRecord) => {
    if (!brain.deskExport.eligible) {
      showToast('err', `${brain.displayName} blocked: ${brain.deskExport.reason}`);
      return;
    }
    const generationId = brain.displayName.toLowerCase().replace(/\s+#/, '_');
    downloadJson(`${generationId}_desk_manifest.json`, {
      // Exact top-level keys expected by TTSky (vanilla HTML/JS) setColinManifest()
      generationId,
      version: `${brain.brainIndex}.0.0`,
      modelFile: `${generationId}.onnx`,
      trainingEra: `${brain.dataStartYm.slice(0, 4)}-${brain.dataEndYm.slice(0, 4)}`,
      validationScore: Number(brain.effectivenessPct.toFixed(1)),
      expectedAssets: [brain.symbol],
      timeframeRules: ['5m', '15m', '1h', '1d'],
      bridgeContract: 'ttsky-v1.2-colin',
      format: 'colin-desk-manifest-v3',
      colinMeta: brain,
    });
    showToast('ok', `Exported ${brain.displayName} (#${brain.lineageHash}) in TTSky-ready manifest format.`);
  };

  const handleSavePortal = (next: PortalConfig) => {
    setPortalConfig(next);
    savePortalConfig(next);
  };

  const handleDownloadAppBundle = async () => {
    setDownloadingBundle(true);
    try {
      const res = await fetch('/api/quant/bundle?scope=app&includeData=0');
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body?.error || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'colin_full_app.zip';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast('ok', 'Downloaded colin_full_app.zip (portable app + Python pipeline, no secrets).');
    } catch (err: unknown) {
      showToast('err', err instanceof Error ? err.message : 'Unable to download portable bundle.');
    } finally {
      setDownloadingBundle(false);
    }
  };

  const handleToggleWakeLock = async () => {
    const wake = wakeLockRef.current;
    if (!wake) return;
    const next = await wake.setEnabled(!wakeLockSnapshot.enabled);
    setWakeLockSnapshot(next);
    if (next.safetyPaused) {
      showToast('err', next.reason || 'Battery below 15% safety floor.');
    } else if (next.enabled) {
      showToast(
        'ok',
        next.nativeForegroundActive
          ? 'Wake-Lock & Android ForegroundService enabled.'
          : next.active
          ? 'Screen Wake-Lock active for uninterrupted generation.'
          : 'Keep Awake requested (browser Wake-Lock will retry on visibility).'
      );
    } else {
      showToast('ok', 'Wake-Lock released.');
    }
  };

  const handleOpenSwarmModal = () => {
    setPortalInitialTab('swarm');
    setPortalOpen(true);
  };

  const handleRunShardBurst = async () => {
    if (wakeLockSnapshot.safetyPaused) {
      showToast('err', wakeLockSnapshot.reason || 'Paused by battery safety guard (<15%).');
      return;
    }
    const pool = workerPoolRef.current;
    if (!pool) return;
    setBurstRunning(true);
    try {
      const freshBudget = profileMemoryBudget();
      const targetShard = Math.min(
        freshBudget.maxPopulationShardSize,
        Math.max(16, swarmSnapshot.allocation.localPopulationCount || freshBudget.maxPopulationShardSize)
      );
      const step = shardStepRef.current++;
      const res = await pool.evolveShard(targetShard, simParams.seed, step, freshBudget);
      const updatedMem = profileMemoryBudget();
      setMemoryBudget(updatedMem);
      setWorkerTelemetry(pool.getTelemetry());

      const eliteSource = deskReadyBrains[0] || brains[0];
      const deltaLineage = eliteSource
        ? `${eliteSource.lineageHash}_s${step}`
        : `shard_${simParams.seed}_${step}`;

      // Directive 4: Auto-checkpoint every generation shard to IndexedDB
      await saveShardCheckpoint({
        id: `cp_${simParams.seed}_${step}`,
        step,
        seed: simParams.seed,
        evaluatedCount: res.evaluatedCount,
        generationsPerSec: res.generationsPerSec,
        eliteLineageHash: deltaLineage,
        eliteScore: res.eliteSample.score,
        deviceClass: updatedMem.deviceClass,
        createdAt: new Date().toISOString(),
      });

      // Broadcast compact Int8 quantized elite delta if connected, otherwise queue to IndexedDB Outbox
      if (eliteSource) {
        const delta = buildEliteDeltaFromBrain(
          {
            ...eliteSource,
            lineageHash: deltaLineage,
          },
          swarmSnapshot.localPeerId,
          res.eliteSample.quantizedInt8Delta,
          res.eliteSample.scale
        );
        const sent =
          swarmRef.current && swarmSnapshot.status === 'connected'
            ? swarmRef.current.broadcastEliteDelta(delta)
            : false;
        if (!sent) {
          await enqueueOutboxDelta(delta);
        }
      }
      await refreshOfflineStats();

      showToast(
        'ok',
        `Shard #${step}: ${res.evaluatedCount} eval @ ${res.generationsPerSec.toLocaleString()} gen/s · checkpointed${
          res.throttled ? ' (RAM throttled)' : ''
        }.`
      );
    } catch (err: unknown) {
      showToast('err', err instanceof Error ? err.message : 'Shard burst failed.');
    } finally {
      setBurstRunning(false);
    }
  };

  const handleSendBrainToTTSky = (brain: ColinBrainRecord) => {
    if (!brain.deskExport.eligible) {
      showToast('err', `${brain.displayName} blocked: ${brain.deskExport.reason}`);
      return;
    }
    const bundle = buildQuantizedTransferBundle(brain, {
      sourceDevice: swarmSnapshot.localPeerId,
    });
    setActiveTTSkyBundle(bundle);
    const res = dispatchBrainToTTSkyApp(bundle, { triggerProtocolLink: true });

    // Multi-device tandem auto-sync over Wi-Fi/hotspot or IndexedDB outbox if offline
    const delta = buildEliteDeltaFromBrain(
      { ...brain, lineageHash: `${brain.lineageHash}_ttsky_${Date.now().toString(36)}` },
      swarmSnapshot.localPeerId
    );
    const synced =
      swarmRef.current && swarmSnapshot.status === 'connected'
        ? swarmRef.current.broadcastEliteDelta(delta)
        : false;
    if (!synced) {
      void enqueueOutboxDelta(delta).then(() => refreshOfflineStats());
    }

    setActiveTab('ttsky');
    showToast(
      'ok',
      `Sent ${brain.displayName} (${res.payloadBytes.toLocaleString()}B Int8) to TTSky${
        synced ? ' + peer auto-sync' : ' (queued offline)'
      }.`
    );
  };

  const handleSendBundleToExternalApp = (bundle: TTSkyTransferBundle) => {
    const matched = deskReadyBrains.find((b) => b.lineageHash === bundle.lineageHash);
    if (matched && swarmRef.current && swarmSnapshot.status === 'connected') {
      const delta = buildEliteDeltaFromBrain(
        { ...matched, lineageHash: `${matched.lineageHash}_ext_${Date.now().toString(36)}` },
        swarmSnapshot.localPeerId
      );
      swarmRef.current.broadcastEliteDelta(delta);
    }
    showToast(
      'ok',
      `Dispatched ttsky://portal-brain for ${bundle.displayName} (BroadcastChannel + deep-link).`
    );
  };

  const handleBroadcastEliteDelta = () => {
    const swarm = swarmRef.current;
    if (!swarm || swarmSnapshot.mode === 'standalone') {
      showToast('err', 'Pair with a peer first via LAN WebSocket or Direct P2P.');
      return;
    }
    const best = deskReadyBrains[0] || [...brains].sort((a, b) => b.effectivenessPct - a.effectivenessPct)[0];
    if (!best) {
      showToast('err', 'No candidate brain available to broadcast.');
      return;
    }
    const delta = buildEliteDeltaFromBrain(
      { ...best, lineageHash: `${best.lineageHash}_m${Date.now().toString(36)}` },
      swarmSnapshot.localPeerId
    );
    const sent = swarm.broadcastEliteDelta(delta);
    showToast(
      sent ? 'ok' : 'err',
      sent
        ? `Broadcast compact Int8 delta for ${best.displayName} (${best.effectivenessPct.toFixed(1)}%).`
        : 'Delta queued until peer channel opens.'
    );
  };

  if (locked) {
    return <LockScreen onUnlock={() => setLocked(false)} />;
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <Header
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        poolSize={poolSize}
        budget={budget}
        seed={simParams.seed}
        feeMode={feeMode}
        deskReadyCount={deskReadyBrains.length}
        activeDataLabel={activeDataLabel}
        portalMode={portalConfig.mode}
        capabilityMode={capability.mode}
        onOpenQaDrawer={() => setQaDrawerOpen(true)}
        onOpenPortal={() => {
          setPortalInitialTab('settings');
          setPortalOpen(true);
        }}
        onOpenAssistant={() => setAssistantOpen(true)}
        onDownloadBundle={handleDownloadAppBundle}
        downloadingBundle={downloadingBundle}
        onLock={() => setLocked(true)}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 space-y-4 cnb-safe-main">
        {toast && (
          <div
            className={`px-4 py-2.5 rounded-lg border text-xs font-mono ${
              toast.kind === 'ok'
                ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
                : 'bg-rose-950/40 border-rose-500/40 text-rose-300'
            }`}
          >
            {toast.text}
          </div>
        )}

        {activeTab === 'factory' && (
          <FactoryPipelinePanel
            ramBudget={memoryBudget}
            workerPool={workerPoolRef.current}
            onFactoryBrainsChange={setFactoryBrains}
            onShowToast={showToast}
          />
        )}

        {activeTab === 'gate' && (
          <WalkForwardVerifier
            params={simParams}
            feeMode={feeMode}
            simulation={simulation}
            deskCandidates={readinessCandidates}
            totalDeskReady={deskReadyBrains.length}
            onChangeParams={setSimParams}
            onChangeFeeMode={setFeeMode}
            onOpenQaDrawer={() => setQaDrawerOpen(true)}
            onOpenVault={() => setActiveTab('vault')}
            onOpenFiscalGraph={setFiscalBrain}
            onExportToDesk={handleExportToDesk}
            onRevertToSynthetic={loadedDataset ? () => setLoadedDataset(null) : undefined}
          />
        )}

        {activeTab === 'vault' && (
          <GenerationVault
            brains={brains}
            budget={budget}
            poolSize={poolSize}
            onChangePoolSize={setPoolSize}
            onOpenFiscalGraph={setFiscalBrain}
            onExportToDesk={handleExportToDesk}
            onSendToTTSky={handleSendBrainToTTSky}
            memoryBudget={memoryBudget}
            workerTelemetry={workerTelemetry}
            swarm={swarmSnapshot}
            wakeLock={wakeLockSnapshot}
            onToggleWakeLock={() => void handleToggleWakeLock()}
            onOpenSwarmModal={handleOpenSwarmModal}
            onRunShardBurst={() => void handleRunShardBurst()}
            burstRunning={burstRunning}
            capability={capability}
            onCycleCapabilityOverride={handleCycleCapabilityOverride}
            offlineStats={offlineStats}
            quarantinedBrains={quarantinedFactoryBrains}
          />
        )}

        {activeTab === 'ttsky' && (
          <TTSkyDeskTab
            deskReadyBrains={deskReadyBrains}
            activeBundle={activeTTSkyBundle}
            onSelectBundle={setActiveTTSkyBundle}
            onSendToExternalApp={handleSendBundleToExternalApp}
            capability={capability}
            offlineStats={offlineStats}
            swarmConnected={swarmSnapshot.status === 'connected'}
            onShowToast={showToast}
          />
        )}

        {activeTab === 'data' && (
          <HistoricalDataPanel
            activeDatasetId={loadedDataset?.metadata.dataset_id ?? null}
            onLoadDataset={(ds) => {
              setLoadedDataset(ds);
              setActiveTab('gate');
              showToast(
                'ok',
                `Loaded REAL ${ds.metadata.symbol} (${ds.metadata.interval}, ${ds.metadata.bar_count.toLocaleString()} bars, ${ds.metadata.start_date}→${ds.metadata.end_date}).`
              );
            }}
            onClearToSynthetic={() => {
              setLoadedDataset(null);
              showToast('ok', 'Reverted Walk-Forward & 2× Gate to synthetic demo bars.');
            }}
          />
        )}
      </main>

      <footer className="border-t border-slate-800/80 py-4 px-4 sm:px-6 text-xs text-slate-500 cnb-safe-footer">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>Colin Network Brainstorm (CNB) · &gt;50% Survival · 75–95% Desk Export Band · 2001–2026</span>
          <span className="font-mono">python3 tests/test_colin_qa.py</span>
        </div>
      </footer>

      <MonthlyFiscalChart
        brain={fiscalBrain}
        realDataset={loadedDataset}
        onClose={() => setFiscalBrain(null)}
        onExportToDesk={handleExportToDesk}
      />

      <QaSourceDrawer
        isOpen={qaDrawerOpen}
        onClose={() => setQaDrawerOpen(false)}
        simulation={simulation}
      />

      <ServerPortalModal
        isOpen={portalOpen}
        onClose={() => setPortalOpen(false)}
        config={portalConfig}
        onSaveConfig={handleSavePortal}
        initialTab={portalInitialTab}
        memoryBudget={memoryBudget}
        workerTelemetry={workerTelemetry}
        swarm={swarmSnapshot}
        wakeLock={wakeLockSnapshot}
        onToggleWakeLock={() => void handleToggleWakeLock()}
        onConnectLanSwarm={(wsUrl, roomId) => swarmRef.current?.connectLanWebSocket(wsUrl, roomId)}
        onCreateP2POffer={async () => {
          if (!swarmRef.current) throw new Error('Swarm coordinator not ready.');
          return swarmRef.current.createP2POfferToken();
        }}
        onAcceptP2POffer={async (token) => {
          if (!swarmRef.current) throw new Error('Swarm coordinator not ready.');
          return swarmRef.current.acceptP2POfferToken(token);
        }}
        onCompleteP2PAnswer={async (token) => {
          if (!swarmRef.current) throw new Error('Swarm coordinator not ready.');
          return swarmRef.current.completeP2PAnswerToken(token);
        }}
        onDisconnectSwarm={() => swarmRef.current?.disconnect(true)}
        onBroadcastEliteDelta={handleBroadcastEliteDelta}
      />

      <GeminiAssistantModal
        isOpen={assistantOpen}
        onClose={() => setAssistantOpen(false)}
        initialPrompt=""
        mode="audit"
        portalConfig={portalConfig}
        onOpenPortalSettings={() => {
          setAssistantOpen(false);
          setPortalInitialTab('settings');
          setPortalOpen(true);
        }}
      />
    </div>
  );
}
