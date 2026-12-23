import React from 'react';
import { Activity, Cpu, HardDrive, ShieldCheck } from 'lucide-react';
import { SimWindowBars } from '../factory/BrainLifecycleStore';
import { MemoryBudget } from '../utils/memoryBudget';
import { WalletRail } from '../wallet/DualRailPaperWallet';

interface LiveGenerationTickerProps {
  totalBrains: number;
  verifiedCount: number;
  promotableCount: number;
  avgLatencyMs: number;
  ramBudget: MemoryBudget;
  activeDatasetLabel: string;
  customFactorCount: number;
  running: boolean;
  windowSizeBars?: SimWindowBars;
  activeRail?: WalletRail;
}

export const LiveGenerationTicker: React.FC<LiveGenerationTickerProps> = ({
  totalBrains,
  verifiedCount,
  promotableCount,
  avgLatencyMs,
  ramBudget,
  activeDatasetLabel,
  customFactorCount,
  running,
  windowSizeBars = 260,
  activeRail = 'GBP',
}) => {
  const passRate = verifiedCount > 0 ? ((promotableCount / verifiedCount) * 100).toFixed(1) : '0.0';
  const latencyOk = avgLatencyMs === 0 || avgLatencyMs < 4.0;

  return (
    <div className="border border-slate-800/90 bg-slate-900/80 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-x-5 gap-y-2 text-[11px] font-mono tabular-nums">
      <div className="flex items-center gap-2 text-slate-200">
        <Activity className={`w-3.5 h-3.5 ${running ? 'text-orange-400 animate-pulse' : 'text-emerald-400'}`} />
        <span>
          Gen Pool: <strong className="text-white">{totalBrains}</strong>
          <span className="text-slate-500 ml-1.5">({verifiedCount} verified)</span>
        </span>
      </div>

      <div className="flex items-center gap-1.5 text-slate-300">
        <HardDrive className="w-3.5 h-3.5 text-sky-400" />
        <span>
          RAM Ceil: <strong className="text-white">{ramBudget.ramCeilingMb} MB</strong>
          <span className="text-slate-500 ml-1">(32 KB ring)</span>
        </span>
      </div>

      <div className="flex items-center gap-1.5 text-slate-300">
        <Cpu className="w-3.5 h-3.5 text-emerald-400" />
        <span>
          Latency:{' '}
          <strong className={latencyOk ? 'text-emerald-400' : 'text-amber-300'}>
            {avgLatencyMs > 0 ? `${avgLatencyMs.toFixed(3)} ms/bar` : '< 4.5 ms target'}
          </strong>
        </span>
      </div>

      <div className="flex items-center gap-1.5 text-slate-300">
        <ShieldCheck className="w-3.5 h-3.5 text-indigo-400" />
        <span>
          24/24 Engines{customFactorCount > 0 ? ` +${customFactorCount}cf` : ''} · Rail{' '}
          <strong className="text-amber-300">{activeRail === 'GBP' ? 'GBP £' : 'BTC ₿'}</strong> · Pass{' '}
          <strong className="text-emerald-300">{passRate}%</strong>
        </span>
      </div>

      <div className="text-slate-400 truncate max-w-[300px]">
        Data: <strong className="text-slate-200">{activeDatasetLabel}</strong>
        <span className="text-orange-300 ml-1.5">{windowSizeBars}b</span>
      </div>
    </div>
  );
};
