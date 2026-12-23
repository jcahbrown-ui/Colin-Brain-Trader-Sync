import React, { useMemo, useState } from 'react';
import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  Lock,
  Search,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { FactoryBrainRecord, formatCanonicalBrainName } from '../factory/BrainLifecycleStore';
import { ColinBrainRecord, HardwareBudget } from '../types';
import { CapabilityBenchmark } from '../utils/capabilityMode';
import { MemoryBudget } from '../utils/memoryBudget';
import { OfflineStoreStats } from '../utils/offlineStore';
import { SwarmSnapshot } from '../utils/swarmCoordinator';
import { WakeLockSnapshot } from '../utils/wakeLock';
import { WorkerPoolTelemetry } from '../utils/workerPool';
import { SwarmTelemetryBar } from './SwarmTelemetryBar';

type RosterFilter =
  | 'all'
  | 'active'
  | 'retraining'
  | 'survivors'
  | 'desk_ready'
  | 'benchmark'
  | 'pruned';

type SortKey = 'index_asc' | 'eff_desc' | 'sharpe2x_desc' | 'dd_asc';

interface GenerationVaultProps {
  brains: ColinBrainRecord[];
  budget: HardwareBudget;
  poolSize: number;
  onChangePoolSize: (next: number) => void;
  onOpenFiscalGraph: (brain: ColinBrainRecord) => void;
  onExportToDesk: (brain: ColinBrainRecord) => void;
  onSendToTTSky?: (brain: ColinBrainRecord) => void;
  memoryBudget?: MemoryBudget;
  workerTelemetry?: WorkerPoolTelemetry;
  swarm?: SwarmSnapshot;
  wakeLock?: WakeLockSnapshot;
  onToggleWakeLock?: () => void;
  onOpenSwarmModal?: () => void;
  onRunShardBurst?: () => void;
  burstRunning?: boolean;
  capability?: CapabilityBenchmark;
  onCycleCapabilityOverride?: () => void;
  offlineStats?: OfflineStoreStats;
  quarantinedBrains?: FactoryBrainRecord[];
}

const FILTER_OPTIONS: Array<{ id: RosterFilter; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'active', label: 'Active' },
  { id: 'retraining', label: 'Retraining' },
  { id: 'survivors', label: '>50% Survivors' },
  { id: 'desk_ready', label: 'Desk-Ready' },
  { id: 'benchmark', label: 'Benchmark' },
  { id: 'pruned', label: 'Pruned' },
];

const POOL_PRESETS = [0, 25, 100, 250, 1000];
const PAGE_SIZE = 25;

export const GenerationVault: React.FC<GenerationVaultProps> = ({
  brains,
  budget,
  poolSize,
  onChangePoolSize,
  onOpenFiscalGraph,
  onExportToDesk,
  onSendToTTSky,
  memoryBudget,
  workerTelemetry,
  swarm,
  wakeLock,
  onToggleWakeLock,
  onOpenSwarmModal,
  onRunShardBurst,
  burstRunning = false,
  capability,
  onCycleCapabilityOverride,
  offlineStats,
  quarantinedBrains = [],
}) => {
  const [filter, setFilter] = useState<RosterFilter>('all');
  const [sortBy, setSortBy] = useState<SortKey>('index_asc');
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);

  const counts = useMemo(() => {
    let active = 0;
    let resident = 0;
    let vaulted = 0;
    let survivors = 0;
    let deskReady = 0;
    let pruned = 0;
    for (const b of brains) {
      if (b.residency === 'active') active += 1;
      else if (b.residency === 'resident') resident += 1;
      else vaulted += 1;
      if (b.survival.survived) survivors += 1;
      else pruned += 1;
      if (b.deskExport.eligible) deskReady += 1;
    }
    return { active, resident, vaulted, survivors, deskReady, pruned };
  }, [brains]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = brains.filter((b) => {
      if (filter === 'retraining') return false;
      if (filter === 'active' && b.residency !== 'active') return false;
      if (filter === 'survivors' && !b.survival.survived) return false;
      if (filter === 'desk_ready' && !b.deskExport.eligible) return false;
      if (filter === 'benchmark' && !b.pinnedBenchmark) return false;
      if (filter === 'pruned' && b.survival.survived) return false;
      if (!q) return true;
      return (
        b.displayName.toLowerCase().includes(q) ||
        b.lineageHash.toLowerCase().includes(q) ||
        b.symbol.toLowerCase().includes(q) ||
        b.gateStatus.toLowerCase().includes(q)
      );
    });

    const sorted = [...out];
    sorted.sort((a, b) => {
      if (sortBy === 'eff_desc') return b.effectivenessPct - a.effectivenessPct;
      if (sortBy === 'sharpe2x_desc') return b.sharpe2x - a.sharpe2x;
      if (sortBy === 'dd_asc') return b.maxDrawdown2x - a.maxDrawdown2x;
      return a.brainIndex - b.brainIndex;
    });
    return sorted;
  }, [brains, filter, query, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  return (
    <div className="space-y-5">
      {memoryBudget &&
        workerTelemetry &&
        swarm &&
        wakeLock &&
        onToggleWakeLock &&
        onOpenSwarmModal && (
          <SwarmTelemetryBar
            memoryBudget={memoryBudget}
            workerTelemetry={workerTelemetry}
            swarm={swarm}
            wakeLock={wakeLock}
            onToggleWakeLock={onToggleWakeLock}
            onOpenSwarmModal={onOpenSwarmModal}
            onRunShardBurst={onRunShardBurst}
            burstRunning={burstRunning}
            capability={capability}
            onCycleCapabilityOverride={onCycleCapabilityOverride}
            offlineStats={offlineStats}
          />
        )}

      {/* Hardware Residency Bar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border border-slate-800/90 bg-slate-900/60 rounded-xl p-4">
        <div className="space-y-1">
          <div className="text-sm font-semibold text-slate-100">
            Virtualized Brain Roster · {brains.length.toLocaleString()} Registered
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-400 flex flex-wrap gap-x-4 gap-y-0.5">
            <span>Active {counts.active}</span>
            <span>Resident {counts.resident}</span>
            <span>Vaulted {counts.vaulted}</span>
            <span className="text-emerald-400">&gt;50% Survivors {counts.survivors}</span>
            <span className="text-amber-300">Retraining {quarantinedBrains.length}</span>
            <span className="text-emerald-300">Desk-Ready {counts.deskReady}</span>
            <span className="text-rose-400">Pruned {counts.pruned}</span>
          </div>
          <div className="text-[11px] text-slate-500">
            Host profile: {budget.deviceClass} ({budget.cpuCores} cores · {budget.totalRamGb} GB RAM
            {budget.vramGb > 0 ? ` · ~${budget.vramGb} GB VRAM` : ''} · {budget.freeStorageGb} GB disk) —
            ceiling {budget.hardwareCeiling} active ({budget.limitSource === 'physical' ? 'physical hardware cap' : 'user-configured'}).
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap shrink-0">
          <span className="text-[11px] text-slate-400 mr-1">Pool scale:</span>
          {POOL_PRESETS.map((n) => (
            <button
              key={n}
              type="button"
              onClick={() => {
                onChangePoolSize(n);
                setPage(0);
              }}
              className={`px-2.5 py-1 rounded-md text-xs font-mono border transition-colors ${
                poolSize === n
                  ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-300'
                  : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
              }`}
            >
              {n.toLocaleString()}
            </button>
          ))}
        </div>
      </div>

      {/* Search, Sort & Filter Controls */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-900 border border-slate-800 rounded-lg">
          {FILTER_OPTIONS.map((f) => {
            const isRetrainTab = f.id === 'retraining' && quarantinedBrains.length > 0;
            return (
              <button
                key={f.id}
                type="button"
                onClick={() => {
                  setFilter(f.id);
                  setPage(0);
                }}
                className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap flex items-center gap-1 ${
                  filter === f.id
                    ? isRetrainTab
                      ? 'bg-amber-500 text-black font-bold'
                      : 'bg-slate-800 text-white'
                    : isRetrainTab
                    ? 'text-amber-300 hover:bg-amber-950/50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {isRetrainTab && <Lock className="w-3 h-3 shrink-0" />}
                <span>{f.label}</span>
                {f.id === 'retraining' && (
                  <span
                    className={`font-mono ml-0.5 ${
                      filter === f.id && isRetrainTab ? 'text-black/80' : 'text-slate-500'
                    }`}
                  >
                    {quarantinedBrains.length}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <div className="relative flex-1 sm:w-52">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(0);
              }}
              placeholder="Search Colin #N or hash..."
              className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
            />
          </div>
          <select
            value={sortBy}
            onChange={(e) => {
              setSortBy(e.target.value as SortKey);
              setPage(0);
            }}
            className="px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-200 focus:outline-none"
            aria-label="Sort brains"
          >
            <option value="index_asc">Colin # (asc)</option>
            <option value="eff_desc">Effectiveness (high)</option>
            <option value="sharpe2x_desc">2× Sharpe (high)</option>
            <option value="dd_asc">Max DD (best)</option>
          </select>
        </div>
      </div>

      {/* Quarantined Retraining Vault Cards (Factory Brains Locked in Active Retrain) */}
      {(filter === 'retraining' || (filter === 'all' && quarantinedBrains.length > 0)) &&
        quarantinedBrains.length > 0 && (
          <div className="border border-amber-500/60 bg-amber-950/20 rounded-xl divide-y divide-amber-500/30">
            {quarantinedBrains.map((fb) => (
              <div
                key={fb.id}
                className="p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-bold font-mono text-white">
                      {formatCanonicalBrainName(fb.brainIndex, fb.xp.level)}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-amber-500 text-black text-[10px] font-mono font-bold uppercase">
                      QUARANTINED · RETRAINING
                    </span>
                    <span className="text-[11px] font-mono text-amber-200/80">
                      #{fb.lineageHash} · {fb.metrics.symbol} · {fb.simProgressPct ?? 0}%
                    </span>
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-300 flex flex-wrap gap-x-4 gap-y-0.5">
                    <span>{fb.metrics.evalLabel}</span>
                    <span>Surv {fb.metrics.survivalPct.toFixed(1)}%</span>
                    <span>Trades {fb.metrics.tradeCount}</span>
                    <span>XP {fb.xp.totalXp.toLocaleString()}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0 flex-wrap">
                  <button
                    type="button"
                    disabled
                    style={{ backgroundColor: '#F59E0B', color: '#000000' }}
                    className="min-h-[48px] px-4 rounded-lg text-xs font-extrabold flex items-center gap-1.5 cursor-not-allowed"
                  >
                    <Lock className="w-4 h-4 shrink-0" />
                    <span>Retraining (Locked)</span>
                  </button>
                  <button
                    type="button"
                    disabled
                    className="min-h-[48px] px-3 rounded-lg border border-slate-800 bg-slate-950/60 text-xs font-medium text-slate-500 cursor-not-allowed"
                    title="Export / Promote disabled until Retraining completes"
                  >
                    Export Locked
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

      {/* Virtualized / Paginated Roster */}
      {filter === 'retraining' && quarantinedBrains.length === 0 && (
        <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl p-10 text-center text-xs text-slate-400">
          No brains currently quarantined in <strong className="text-amber-300">Retraining</strong>.
        </div>
      )}

      {filter !== 'retraining' && (
      <div className="border border-slate-800/90 bg-slate-900/60 rounded-xl divide-y divide-slate-800/75">
        {pageRows.length === 0 ? (
          <div className="p-10 text-center text-xs text-slate-400">
            {brains.length === 0
              ? 'Pool is empty (0 brains registered). Select a pool scale preset above to populate Colin #1..#N.'
              : 'No brains match the current search or filter.'}
          </div>
        ) : (
          pageRows.map((b) => {
            const statusColor =
              b.gateStatus === 'DESK-ELIGIBLE'
                ? 'text-emerald-400'
                : b.gateStatus === 'PRUNED'
                ? 'text-rose-400'
                : b.gateStatus === 'SURVIVING'
                ? 'text-amber-300'
                : 'text-slate-300';

            const effColor =
              b.effectivenessPct > 95
                ? 'text-amber-400'
                : b.effectivenessPct >= 75
                ? 'text-emerald-400'
                : b.effectivenessPct > 50
                ? 'text-slate-200'
                : 'text-rose-400';

            return (
              <div
                key={b.artifactId}
                className="p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3 hover:bg-slate-800/25 transition-colors"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-baseline gap-2.5">
                    <span className="text-sm font-bold text-slate-100">{b.displayName}</span>
                    <span className={`text-[11px] font-semibold uppercase tracking-wide ${statusColor}`}>
                      {b.gateStatus}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500">
                      #{b.lineageHash} · {b.sourceMode.toUpperCase()} · {b.residency}
                    </span>
                  </div>

                  <div className="text-xs font-mono tabular-nums text-slate-300 flex flex-wrap gap-x-4 gap-y-0.5">
                    <span className={effColor}>
                      Eff {b.effectivenessPct.toFixed(1)}%
                    </span>
                    <span>
                      {b.survival.tenureStage} {b.survival.currentIncrement}×
                      {b.survival.nextIncrement ? ` → ${b.survival.nextIncrement}×` : ''}
                    </span>
                    <span>2× Sharpe {b.sharpe2x.toFixed(2)}</span>
                    <span>DD {(b.maxDrawdown2x * 100).toFixed(1)}%</span>
                    <span>{b.symbol}</span>
                  </div>

                  <div className="text-[11px] text-slate-400 flex items-start gap-1.5">
                    {b.deskExport.eligible ? (
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                    ) : (
                      <ShieldAlert className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                    )}
                    <span>{b.deskExport.reason}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0 flex-wrap">
                  <button
                    type="button"
                    onClick={() => onOpenFiscalGraph(b)}
                    disabled={!b.survival.survived && !b.pinnedBenchmark}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 transition-colors ${
                      b.survival.survived || b.pinnedBenchmark
                        ? 'border-slate-700 bg-slate-950 hover:border-slate-500 text-slate-200'
                        : 'border-slate-800/80 bg-slate-950/60 text-slate-600 cursor-not-allowed'
                    }`}
                    title={
                      b.survival.survived || b.pinnedBenchmark
                        ? 'Open month-by-month 2001–2026 fiscal performance graph'
                        : 'Only >50% survivors publish fiscal graphs'
                    }
                  >
                    <BarChart3 className="w-3.5 h-3.5" /> Fiscal 2001–26
                  </button>

                  <button
                    type="button"
                    onClick={() => onExportToDesk(b)}
                    disabled={!b.deskExport.eligible}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 transition-colors ${
                      b.deskExport.eligible
                        ? 'border-emerald-500/50 bg-emerald-950/40 hover:bg-emerald-900/50 text-emerald-300'
                        : 'border-slate-800 bg-slate-950 text-slate-500 cursor-not-allowed'
                    }`}
                    title={b.deskExport.reason}
                  >
                    <Download className="w-3.5 h-3.5" />
                    {b.deskExport.eligible
                      ? 'Export to Desk'
                      : b.deskExport.status === 'OVERFIT_SUSPECT'
                      ? '>95% Suspect'
                      : 'Locked'}
                  </button>

                  {b.deskExport.eligible && onSendToTTSky && (
                    <button
                      type="button"
                      onClick={() => onSendToTTSky(b)}
                      className="px-3 py-1.5 rounded-lg text-xs font-medium border border-sky-500/50 bg-sky-950/40 hover:bg-sky-900/50 text-sky-200 flex items-center gap-1.5 transition-colors"
                      title="Package ttsky-v1.2-colin quantized Int8 bundle and send via ttsky:// deep-link, BroadcastChannel, and tandem swarm sync"
                    >
                      <ExternalLink className="w-3.5 h-3.5" /> Send Brain to TTSky App
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
      )}

      {/* Pagination Bar */}
      {filter !== 'retraining' && (
      <div className="flex items-center justify-between text-xs text-slate-400 font-mono tabular-nums">
        <span>
          Showing {filtered.length === 0 ? 0 : safePage * PAGE_SIZE + 1}–
          {Math.min(filtered.length, (safePage + 1) * PAGE_SIZE)} of {filtered.length.toLocaleString()}
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={safePage === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            className="p-1.5 rounded-md border border-slate-800 bg-slate-900 text-slate-300 disabled:opacity-40"
            aria-label="Previous page"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <span className="px-2">
            {safePage + 1} / {totalPages}
          </span>
          <button
            type="button"
            disabled={safePage >= totalPages - 1}
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            className="p-1.5 rounded-md border border-slate-800 bg-slate-900 text-slate-300 disabled:opacity-40"
            aria-label="Next page"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>
      )}
    </div>
  );
};
