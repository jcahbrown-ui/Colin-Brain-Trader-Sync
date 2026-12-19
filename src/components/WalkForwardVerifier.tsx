import React from 'react';
import { BarChart3, Code2, Download, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react';
import {
  ColinBrainRecord,
  EquitySeries,
  SimParams,
  WalkForwardSimulationResult,
} from '../types';

interface WalkForwardVerifierProps {
  params: SimParams;
  feeMode: '1x' | '2x';
  simulation: WalkForwardSimulationResult;
  deskCandidates: ColinBrainRecord[];
  totalDeskReady: number;
  onChangeParams: (next: SimParams) => void;
  onChangeFeeMode: (mode: '1x' | '2x') => void;
  onOpenQaDrawer: () => void;
  onOpenVault: () => void;
  onOpenFiscalGraph: (brain: ColinBrainRecord) => void;
  onExportToDesk: (brain: ColinBrainRecord) => void;
  onRevertToSynthetic?: () => void;
}

function PrimaryEquitySvg({
  seriesList,
  feeMode,
}: {
  seriesList: Array<{ data: EquitySeries; color: string }>;
  feeMode: '1x' | '2x';
}) {
  const width = 760;
  const height = 225;
  const padX = 48;
  const padY = 20;

  const allVals = seriesList.flatMap((s) => (feeMode === '1x' ? s.data.curve1x : s.data.curve2x));
  const minVal = Math.min(0.6, ...allVals);
  const maxVal = Math.max(1.1, ...allVals);
  const span = Math.max(0.05, maxVal - minVal);
  const maxLen = Math.max(
    2,
    ...seriesList.map((s) => (feeMode === '1x' ? s.data.curve1x.length : s.data.curve2x.length))
  );

  const xOf = (idx: number) => padX + (idx / (maxLen - 1)) * (width - padX - 16);
  const yOf = (val: number) => height - padY - ((val - minVal) / span) * (height - padY * 2);
  const baselineY = yOf(1.0);
  const ticks = [minVal, (minVal + maxVal) / 2, maxVal];

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-56 select-none" role="img" aria-label="Out-of-sample cumulative equity curve">
      {ticks.map((t, i) => {
        const y = yOf(t);
        return (
          <g key={i}>
            <line x1={padX} y1={y} x2={width - 16} y2={y} stroke="#1e293b" strokeWidth="1" />
            <text x={padX - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b" fontFamily="monospace">
              {((t - 1) * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
      <line x1={padX} y1={baselineY} x2={width - 16} y2={baselineY} stroke="#475569" strokeDasharray="4 4" strokeWidth="1" />
      {seriesList.map(({ data, color }) => {
        const pts = feeMode === '1x' ? data.curve1x : data.curve2x;
        const d = pts.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
        return <path key={data.label} d={d} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" />;
      })}
    </svg>
  );
}

export const WalkForwardVerifier: React.FC<WalkForwardVerifierProps> = ({
  params,
  feeMode,
  simulation,
  deskCandidates,
  totalDeskReady,
  onChangeParams,
  onChangeFeeMode,
  onOpenQaDrawer,
  onOpenVault,
  onOpenFiscalGraph,
  onExportToDesk,
  onRevertToSynthetic,
}) => {
  const series = [
    { data: simulation.baseline, color: '#f59e0b' },
    { data: simulation.gen2RegimeAware, color: '#10b981' },
    { data: simulation.gen1Churn, color: '#f43f5e' },
  ];

  return (
    <div className="space-y-5">
      {/* Primary Out-of-Sample Cumulative Curve */}
      <div className="bg-slate-900/60 border border-slate-800/90 rounded-xl p-4 sm:p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-100">
              Out-of-Sample Cumulative Curve ({feeMode === '1x' ? '1× Normal Friction' : '2× Stress Friction'})
            </h2>
            <p className="text-xs text-slate-400 font-mono mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5">
              <span className={simulation.dataSourceLabel?.startsWith('REAL') ? 'text-emerald-400 font-semibold' : 'text-slate-300'}>
                {simulation.dataSourceLabel || 'SYNTHETIC'}
              </span>
              <span>
                · {simulation.oosBars} OOS bars · {simulation.folds.length} purged folds · purge {simulation.purgeGapBars} · embargo {simulation.embargoBars}
              </span>
              {onRevertToSynthetic && (
                <button
                  type="button"
                  onClick={onRevertToSynthetic}
                  className="text-[11px] font-sans text-amber-300 hover:text-amber-200 underline"
                >
                  Use Synthetic
                </button>
              )}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex items-center p-1 bg-slate-950 border border-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => onChangeFeeMode('1x')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                  feeMode === '1x' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                1× Fees
              </button>
              <button
                type="button"
                onClick={() => onChangeFeeMode('2x')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                  feeMode === '2x' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                2× Fees
              </button>
            </div>
            <button
              type="button"
              onClick={() => onChangeParams({ ...params, seed: params.seed + 7 })}
              className="px-2.5 py-1.5 rounded-lg border border-slate-800 bg-slate-950 hover:border-slate-600 text-xs text-slate-200 flex items-center gap-1"
            >
              <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
              <span className="hidden sm:inline">Seed</span>
            </button>
          </div>
        </div>

        <PrimaryEquitySvg seriesList={series} feeMode={feeMode} />

        <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
          <div className="flex flex-wrap items-center gap-4">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-amber-500 inline-block" /> Colin #1 Floor
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-emerald-500 inline-block" /> Colin #3 Regime-Aware
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-rose-500 inline-block" /> Colin #2 Churn
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenQaDrawer}
            className="text-xs text-emerald-400 hover:text-emerald-300 font-medium inline-flex items-center gap-1"
          >
            <Code2 className="w-3.5 h-3.5" /> Inspect QA &amp; Source
          </button>
        </div>

        {/* Live numerical readout updated directly by execution sliders */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-2 border-t border-slate-800/70 text-[11px] font-mono tabular-nums">
          {[
            { name: 'Colin #1 Floor', data: simulation.baseline, dot: 'bg-amber-500' },
            { name: 'Colin #2 Churn', data: simulation.gen1Churn, dot: 'bg-rose-500' },
            { name: 'Colin #3 Regime-Aware', data: simulation.gen2RegimeAware, dot: 'bg-emerald-500' },
          ].map(({ name, data, dot }) => {
            const m = feeMode === '1x' ? data.metrics1x : data.metrics2x;
            const statusText =
              data.stage === 'promoted'
                ? 'PASS'
                : data.stage === 'rejected'
                ? 'FAIL'
                : 'FLOOR';
            const statusClass =
              data.stage === 'promoted'
                ? 'text-emerald-400'
                : data.stage === 'rejected'
                ? 'text-rose-400'
                : 'text-amber-400';
            return (
              <div
                key={name}
                className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-slate-950/70 border border-slate-800/80"
              >
                <span className="flex items-center gap-1.5 text-slate-300 font-sans truncate">
                  <span className={`w-2 h-2 rounded-full shrink-0 ${dot}`} />
                  {name}
                </span>
                <span className="flex items-center gap-2 shrink-0 text-slate-400">
                  <span>1× {data.metrics1x.sharpe.toFixed(1)}</span>
                  <span className="text-slate-200">2× {data.metrics2x.sharpe.toFixed(1)}</span>
                  <span>{m.tradeCount}t</span>
                  <span className={`font-semibold ${statusClass}`}>{statusText}</span>
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Key Execution Sliders */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 bg-slate-900/60 border border-slate-800/90 rounded-xl p-4">
        <label className="space-y-1.5 block">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Commission</span>
            <span className="font-mono tabular-nums text-slate-200">{params.commissionBps.toFixed(1)} bps</span>
          </div>
          <input
            type="range"
            min={0}
            max={5}
            step={0.5}
            value={params.commissionBps}
            onChange={(e) => onChangeParams({ ...params, commissionBps: Number(e.target.value) })}
            className="w-full accent-emerald-500"
          />
        </label>

        <label className="space-y-1.5 block">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Slippage</span>
            <span className="font-mono tabular-nums text-slate-200">{params.slippageBps.toFixed(1)} bps</span>
          </div>
          <input
            type="range"
            min={0}
            max={6}
            step={0.5}
            value={params.slippageBps}
            onChange={(e) => onChangeParams({ ...params, slippageBps: Number(e.target.value) })}
            className="w-full accent-emerald-500"
          />
        </label>

        <label className="space-y-1.5 block">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Max Hold</span>
            <span className="font-mono tabular-nums text-slate-200">{params.maxHoldBars} bars</span>
          </div>
          <input
            type="range"
            min={6}
            max={36}
            step={2}
            value={params.maxHoldBars}
            onChange={(e) => onChangeParams({ ...params, maxHoldBars: Number(e.target.value) })}
            className="w-full accent-emerald-500"
          />
        </label>

        <label className="space-y-1.5 block">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Entry Hurdle</span>
            <span className="font-mono tabular-nums text-slate-200">{params.entryThresholdBps.toFixed(1)} bps</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={6}
            step={0.5}
            value={params.entryThresholdBps}
            onChange={(e) => onChangeParams({ ...params, entryThresholdBps: Number(e.target.value) })}
            className="w-full accent-emerald-500"
          />
        </label>
      </div>

      {/* Trading Desk Export Readiness Matrix (Mobile-friendly stacked cards) */}
      <div className="bg-slate-900/60 border border-slate-800/90 rounded-xl divide-y divide-slate-800/80">
        <div className="px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">Trading Desk Export Readiness Matrix</h3>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Showing {Math.min(6, deskCandidates.filter((c) => c.deskExport.eligible).length)} eligible +{' '}
              {deskCandidates.filter((c) => c.deskExport.status === 'OVERFIT_SUSPECT').length} suspects ·{' '}
              <span className="font-mono text-emerald-400">{totalDeskReady}</span> total desk-ready (75.0%–95.0%, 2× pass, SHA-256)
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenVault}
            className="text-xs font-medium text-emerald-400 hover:text-emerald-300 self-start sm:self-center shrink-0"
          >
            View all in Vault &rarr;
          </button>
        </div>

        {deskCandidates.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-400">
            No candidates currently clear the 75–95% Trading Desk band. Open the Vault or adjust pool scale to inspect survivors.
          </div>
        ) : (
          deskCandidates.slice(0, 6).map((b) => (
            <div key={b.artifactId} className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="space-y-1 min-w-0">
                <div className="flex flex-wrap items-baseline gap-2">
                  <span className="text-sm font-bold text-slate-100">{b.displayName}</span>
                  <span
                    className={`text-[11px] font-semibold uppercase ${
                      b.deskExport.eligible ? 'text-emerald-400' : 'text-amber-400'
                    }`}
                  >
                    {b.deskExport.status === 'OVERFIT_SUSPECT' ? 'OVERFIT >95%' : b.gateStatus}
                  </span>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-300 flex flex-wrap gap-x-4 gap-y-0.5">
                  <span>Eff {b.effectivenessPct.toFixed(1)}%</span>
                  <span>2× Sharpe {b.sharpe2x.toFixed(2)}</span>
                  <span>DD {(b.maxDrawdown2x * 100).toFixed(1)}%</span>
                  <span>PF {b.profitFactor2x.toFixed(2)}</span>
                </div>
                <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
                  {b.deskExport.eligible ? (
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  ) : (
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                  )}
                  <span>{b.deskExport.reason}</span>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => onOpenFiscalGraph(b)}
                  className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs text-slate-200 inline-flex items-center gap-1"
                >
                  <BarChart3 className="w-3.5 h-3.5" /> 2001–26
                </button>
                <button
                  type="button"
                  onClick={() => onExportToDesk(b)}
                  disabled={!b.deskExport.eligible}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border inline-flex items-center gap-1 ${
                    b.deskExport.eligible
                      ? 'border-emerald-500/50 bg-emerald-600 hover:bg-emerald-500 text-white'
                      : 'border-slate-800 bg-slate-950 text-slate-500 cursor-not-allowed'
                  }`}
                >
                  <Download className="w-3.5 h-3.5" />{' '}
                  {b.deskExport.eligible
                    ? 'Export'
                    : b.deskExport.status === 'OVERFIT_SUSPECT'
                    ? '>95% Locked'
                    : 'Locked'}
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
