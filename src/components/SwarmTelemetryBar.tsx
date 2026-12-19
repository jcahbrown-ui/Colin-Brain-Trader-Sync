import React from 'react';
import {
  Activity,
  BatteryCharging,
  BatteryLow,
  Cpu,
  Database,
  HardDrive,
  Radio,
  Sun,
  Wifi,
  WifiOff,
  Zap,
} from 'lucide-react';
import { CapabilityBenchmark, CapabilityOverride } from '../utils/capabilityMode';
import { MemoryBudget } from '../utils/memoryBudget';
import { OfflineStoreStats } from '../utils/offlineStore';
import { SwarmSnapshot } from '../utils/swarmCoordinator';
import { WakeLockSnapshot } from '../utils/wakeLock';
import { WorkerPoolTelemetry } from '../utils/workerPool';

interface SwarmTelemetryBarProps {
  memoryBudget: MemoryBudget;
  workerTelemetry: WorkerPoolTelemetry;
  swarm: SwarmSnapshot;
  wakeLock: WakeLockSnapshot;
  onToggleWakeLock: () => void;
  onOpenSwarmModal: () => void;
  onRunShardBurst?: () => void;
  burstRunning?: boolean;
  compact?: boolean;
  capability?: CapabilityBenchmark;
  onCycleCapabilityOverride?: () => void;
  offlineStats?: OfflineStoreStats;
}

export const SwarmTelemetryBar: React.FC<SwarmTelemetryBarProps> = ({
  memoryBudget,
  workerTelemetry,
  swarm,
  wakeLock,
  onToggleWakeLock,
  onOpenSwarmModal,
  onRunShardBurst,
  burstRunning = false,
  compact = false,
  capability,
  onCycleCapabilityOverride,
  offlineStats,
}) => {
  const heapPct = Math.min(100, Math.max(2, memoryBudget.heapUtilizationPct));
  const barColor =
    memoryBudget.watermarkState === 'critical'
      ? 'bg-rose-500'
      : memoryBudget.watermarkState === 'throttle'
      ? 'bg-amber-400'
      : 'bg-emerald-500';

  const statusColor =
    swarm.status === 'connected'
      ? 'text-emerald-400 border-emerald-500/40 bg-emerald-950/40'
      : swarm.status === 'waiting_peer' || swarm.status === 'connecting'
      ? 'text-amber-300 border-amber-500/40 bg-amber-950/30'
      : swarm.status === 'error'
      ? 'text-rose-400 border-rose-500/40 bg-rose-950/30'
      : 'text-slate-400 border-slate-800 bg-slate-950';

  const connLabel =
    swarm.mode === 'lan_ws'
      ? swarm.status === 'connected'
        ? 'LAN Server'
        : `LAN (${swarm.status})`
      : swarm.mode === 'p2p_webrtc'
      ? swarm.status === 'connected'
        ? 'Direct P2P'
        : `P2P (${swarm.status})`
      : 'Offline';

  const overrideLabel = (ov: CapabilityOverride) =>
    ov === 'auto' ? 'Auto' : ov === 'cnb' ? 'CNB' : 'Trader';

  return (
    <div
      className={`border border-slate-800/90 bg-slate-900/75 rounded-xl ${
        compact ? 'p-3' : 'p-3.5'
      } space-y-2.5`}
    >
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-[11px] font-mono tabular-nums">
        {/* RAM Ceiling vs Active Heap */}
        <div className="flex items-center gap-2.5 min-w-[190px]">
          <HardDrive className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          <div className="flex-1 space-y-1">
            <div className="flex items-center justify-between gap-2 text-slate-300">
              <span>
                RAM {memoryBudget.activeHeapMb.toFixed(0)}/{memoryBudget.ramCeilingMb} MB
              </span>
              <span
                className={
                  memoryBudget.watermarkState === 'critical'
                    ? 'text-rose-400 uppercase'
                    : memoryBudget.watermarkState === 'throttle'
                    ? 'text-amber-300 uppercase'
                    : 'text-emerald-400 uppercase'
                }
              >
                {memoryBudget.watermarkState}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
              <div className={`h-full ${barColor} transition-all`} style={{ width: `${heapPct}%` }} />
            </div>
          </div>
        </div>

        {/* Adaptive Capability Mode Toggle (CNB Factory vs NN Trader) */}
        {capability && onCycleCapabilityOverride && (
          <button
            type="button"
            onClick={onCycleCapabilityOverride}
            className={`px-2.5 py-1 rounded-lg border inline-flex items-center gap-1.5 transition-colors ${
              capability.mode === 'trader'
                ? 'border-amber-500/50 bg-amber-950/40 text-amber-200'
                : 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200'
            }`}
            title={`${capability.reason} Click to cycle Auto → CNB → Trader.`}
          >
            <Cpu className="w-3.5 h-3.5 shrink-0" />
            <span>
              {capability.shortTitle}
              <span className="text-slate-400 ml-1">({overrideLabel(capability.override)})</span>
            </span>
          </button>
        )}

        {/* Partition Ratio */}
        <div className="flex items-center gap-1.5 text-slate-300">
          <span>
            Local: <strong className="text-slate-100">{swarm.allocation.localPct}%</strong> | Peer:{' '}
            <strong className="text-slate-100">{swarm.allocation.peerPct}%</strong>
          </span>
        </div>

        {/* Generations / sec */}
        <div className="flex items-center gap-1.5 text-slate-300">
          <Activity className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
          <span>
            {workerTelemetry.generationsPerSec > 0
              ? `${workerTelemetry.generationsPerSec.toLocaleString()} gen/s`
              : 'Idle'}
            <span className="text-slate-500 ml-1">
              ({workerTelemetry.usingWorkers ? `${workerTelemetry.activeWorkers}w` : 'main'})
            </span>
          </span>
        </div>

        {/* IndexedDB Offline Outbox / Checkpoints */}
        {offlineStats && (
          <div
            className="flex items-center gap-1.5 text-slate-300"
            title={`Offline store: ${offlineStats.backend} (${offlineStats.checkpointCount} checkpoints, ${offlineStats.outboxPendingCount} queued deltas)`}
          >
            <Database className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
            <span>
              CP {offlineStats.checkpointCount}
              {offlineStats.outboxPendingCount > 0 ? (
                <span className="text-amber-300 ml-1">· Q:{offlineStats.outboxPendingCount}</span>
              ) : null}
            </span>
          </div>
        )}

        {/* Wake-Lock & Battery */}
        <button
          type="button"
          onClick={onToggleWakeLock}
          className={`px-2.5 py-1 rounded-lg border inline-flex items-center gap-1.5 transition-colors ${
            wakeLock.safetyPaused
              ? 'border-rose-500/50 bg-rose-950/40 text-rose-300'
              : wakeLock.enabled
              ? 'border-emerald-500/50 bg-emerald-950/40 text-emerald-300'
              : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
          }`}
          title={
            wakeLock.reason ||
            'Keep screen awake & protect Android WebView background generation threads'
          }
        >
          {wakeLock.safetyPaused ? (
            <BatteryLow className="w-3.5 h-3.5" />
          ) : wakeLock.batteryCharging ? (
            <BatteryCharging className="w-3.5 h-3.5" />
          ) : (
            <Sun className="w-3.5 h-3.5" />
          )}
          <span>
            {wakeLock.safetyPaused
              ? 'Paused (<15%)'
              : wakeLock.enabled
              ? wakeLock.active
                ? 'Wake-Lock ON'
                : 'Awake Req'
              : 'Keep Awake'}
          </span>
          {wakeLock.batteryPct !== null && (
            <span className="text-slate-400">{wakeLock.batteryPct}%</span>
          )}
        </button>

        {/* Peer Connection Health */}
        <button
          type="button"
          onClick={onOpenSwarmModal}
          className={`px-2.5 py-1 rounded-lg border inline-flex items-center gap-1.5 transition-colors hover:brightness-110 ${statusColor}`}
          title="Configure LAN WebSocket or Direct P2P WebRTC pairing"
        >
          {swarm.status === 'connected' ? (
            swarm.mode === 'p2p_webrtc' ? (
              <Radio className="w-3.5 h-3.5" />
            ) : (
              <Wifi className="w-3.5 h-3.5" />
            )
          ) : (
            <WifiOff className="w-3.5 h-3.5" />
          )}
          <span>{connLabel}</span>
        </button>

        {/* Optional Shard Burst Button */}
        {onRunShardBurst && (
          <button
            type="button"
            onClick={onRunShardBurst}
            disabled={burstRunning || wakeLock.safetyPaused}
            className="px-2.5 py-1 rounded-lg border border-sky-500/40 bg-sky-950/40 hover:border-sky-400 text-sky-200 inline-flex items-center gap-1.5 disabled:opacity-50"
            title="Run an off-thread Web Worker evolutionary shard inside RAM ceiling & checkpoint to IndexedDB"
          >
            <Zap className="w-3.5 h-3.5" />
            <span>{burstRunning ? 'Running...' : 'Run Shard'}</span>
          </button>
        )}
      </div>

      {(wakeLock.safetyPaused || memoryBudget.watermarkState !== 'nominal' || workerTelemetry.throttled) && (
        <div className="text-[11px] font-mono text-amber-300 border-t border-slate-800/80 pt-2">
          {wakeLock.safetyPaused
            ? wakeLock.reason
            : `Adaptive memory guard active: shard capped to ${memoryBudget.maxPopulationShardSize} candidates, flush every ${memoryBudget.gcFlushInterval} steps.`}
        </div>
      )}
    </div>
  );
};
