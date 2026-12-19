import React, { useEffect, useMemo, useState } from 'react';
import { Calendar, ShieldAlert, ShieldCheck, X } from 'lucide-react';
import { ColinBrainRecord, LoadedHistoricalDataset, MonthlyFiscalPoint } from '../types';
import {
  MAX_FISCAL_YM,
  MIN_FISCAL_YM,
  getLazyMonthlyFiscalSeries,
} from '../utils/poolEngine';

interface MonthlyFiscalChartProps {
  brain: ColinBrainRecord | null;
  realDataset?: LoadedHistoricalDataset | null;
  onClose: () => void;
  onExportToDesk: (brain: ColinBrainRecord) => void;
}

function buildRealMonthlyPoints(
  dataset: LoadedHistoricalDataset,
  startYm: string,
  endYm: string
): MonthlyFiscalPoint[] {
  const byMonth = new Map<string, { first: number; last: number; count: number; up: number }>();
  let prevClose = 0;
  for (const bar of dataset.bars) {
    const ym = bar.timestamp.slice(0, 7);
    if (!/^\d{4}-\d{2}$/.test(ym)) continue;
    const entry = byMonth.get(ym);
    const isUp = prevClose > 0 && bar.close >= prevClose ? 1 : 0;
    if (!entry) {
      byMonth.set(ym, { first: prevClose > 0 ? prevClose : bar.open || bar.close, last: bar.close, count: 1, up: isUp });
    } else {
      entry.last = bar.close;
      entry.count += 1;
      entry.up += isUp;
    }
    prevClose = bar.close;
  }

  const keys = Array.from(byMonth.keys())
    .filter((ym) => ym >= startYm && ym <= endYm)
    .sort();
  let equity = 1.0;
  let peak = 1.0;
  return keys.map((ym) => {
    const e = byMonth.get(ym)!;
    const pnl = e.first > 0 ? e.last / e.first - 1 : 0;
    equity *= Math.max(0.05, 1 + pnl);
    if (equity > peak) peak = equity;
    return {
      ym,
      pnl: Number(pnl.toFixed(4)),
      cumReturn: Number((equity - 1).toFixed(4)),
      drawdown: Number((equity / peak - 1).toFixed(4)),
      winRate: e.count > 0 ? Number((e.up / e.count).toFixed(4)) : 0,
      trades: e.count,
      sourceMode: 'demo',
    };
  });
}

const PRESETS: Array<{ label: string; start: string; end: string }> = [
  { label: '2001–2026', start: '2001-01', end: '2026-12' },
  { label: '2008 Crisis', start: '2007-07', end: '2009-06' },
  { label: '2020–2021', start: '2020-01', end: '2021-12' },
  { label: '2022–2026', start: '2022-01', end: '2026-12' },
  { label: 'Last 24M', start: '2025-01', end: '2026-12' },
];

export const MonthlyFiscalChart: React.FC<MonthlyFiscalChartProps> = ({
  brain,
  realDataset,
  onClose,
  onExportToDesk,
}) => {
  const [startYm, setStartYm] = useState('2022-01');
  const [endYm, setEndYm] = useState('2026-12');
  const [viewMode, setViewMode] = useState<'brain' | 'real'>('brain');

  useEffect(() => {
    if (!realDataset && viewMode === 'real') setViewMode('brain');
  }, [realDataset, viewMode]);

  useEffect(() => {
    if (!brain) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [brain, onClose]);

  const handleStartChange = (raw: string) => {
    const val = raw && /^\d{4}-\d{2}$/.test(raw) ? raw : MIN_FISCAL_YM;
    const clamped = val < MIN_FISCAL_YM ? MIN_FISCAL_YM : val > MAX_FISCAL_YM ? MAX_FISCAL_YM : val;
    setStartYm(clamped);
    if (clamped > endYm) setEndYm(clamped);
  };

  const handleEndChange = (raw: string) => {
    const val = raw && /^\d{4}-\d{2}$/.test(raw) ? raw : MAX_FISCAL_YM;
    const clamped = val > MAX_FISCAL_YM ? MAX_FISCAL_YM : val < MIN_FISCAL_YM ? MIN_FISCAL_YM : val;
    setEndYm(clamped);
    if (clamped < startYm) setStartYm(clamped);
  };

  const points = useMemo(() => {
    if (!brain) return [];
    if (viewMode === 'real' && realDataset) {
      return buildRealMonthlyPoints(realDataset, startYm, endYm);
    }
    return getLazyMonthlyFiscalSeries(brain, startYm, endYm);
  }, [brain, viewMode, realDataset, startYm, endYm]);

  if (!brain) return null;

  const totalTrades = points.reduce((acc, p) => acc + p.trades, 0);
  const posMonths = points.filter((p) => p.pnl > 0).length;
  const maxDd = points.reduce((min, p) => Math.min(min, p.drawdown), 0);
  const finalCum = points.length > 0 ? points[points.length - 1].cumReturn : 0;

  // SVG dimensions
  const width = 820;
  const height = 250;
  const padL = 52;
  const padR = 52;
  const padT = 18;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxAbsPnl = Math.max(0.05, ...points.map((p) => Math.abs(p.pnl)));
  const minCum = Math.min(-0.05, ...points.map((p) => p.cumReturn));
  const maxCum = Math.max(0.05, ...points.map((p) => p.cumReturn));
  const cumSpan = Math.max(0.05, maxCum - minCum);

  const barStep = points.length > 0 ? plotW / points.length : plotW;
  const barW = Math.max(1.5, Math.min(12, barStep * 0.72));
  const zeroPnlY = padT + plotH * 0.55;
  const pnlScale = (plotH * 0.35) / maxAbsPnl;

  const xCenter = (idx: number) => padL + (idx + 0.5) * barStep;
  const yCum = (val: number) => padT + plotH - ((val - minCum) / cumSpan) * plotH;

  const cumPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${xCenter(i).toFixed(1)},${yCum(p.cumReturn).toFixed(1)}`)
    .join(' ');

  const sourceLabel =
    viewMode === 'real' && realDataset
      ? `REAL · ${realDataset.metadata.symbol} ${realDataset.metadata.interval}`
      : brain.sourceMode.toUpperCase();
  const labelStride = Math.max(1, Math.ceil(points.length / 7));

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-3 sm:p-6"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`Monthly fiscal graph for ${brain.displayName}`}
    >
      <div
        className="w-full max-w-4xl max-h-[92vh] overflow-y-auto bg-slate-900 border border-slate-700/90 rounded-2xl shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-800 flex items-start justify-between gap-4 sticky top-0 bg-slate-900/95 backdrop-blur-sm z-10">
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline gap-2.5">
              <h2 className="text-lg font-bold text-slate-100">{brain.displayName}</h2>
              <span className="text-xs font-mono text-slate-400">#{brain.lineageHash}</span>
              <span
                className={`text-xs font-mono font-semibold ${
                  viewMode === 'real' && realDataset ? 'text-emerald-400' : 'text-amber-300'
                }`}
              >
                {sourceLabel}
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Effectiveness {brain.effectivenessPct.toFixed(1)}% · Tenure {brain.survival.tenureStage} ({brain.survival.currentIncrement}×
              {brain.survival.nextIncrement ? ` → ${brain.survival.nextIncrement}×` : ' max'}) · {brain.gateStatus}
            </p>
            {realDataset && (
              <div className="mt-2 inline-flex items-center p-0.5 bg-slate-950 border border-slate-800 rounded-lg text-[11px]">
                <button
                  type="button"
                  onClick={() => setViewMode('brain')}
                  className={`px-2.5 py-1 rounded-md font-medium ${
                    viewMode === 'brain' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Brain Roster Sim
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode('real')}
                  className={`px-2.5 py-1 rounded-md font-medium ${
                    viewMode === 'real' ? 'bg-emerald-900/60 text-emerald-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Real {realDataset.metadata.symbol} ({realDataset.metadata.interval})
                </button>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg border border-slate-800 hover:border-slate-600 text-slate-400 hover:text-white"
            aria-label="Close fiscal graph"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-5">
          {/* Date slicing controls inside 2001–2026 */}
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {PRESETS.map((p) => {
                const active = startYm === p.start && endYm === p.end;
                return (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setStartYm(p.start);
                      setEndYm(p.end);
                    }}
                    className={`px-2.5 py-1.5 rounded-md text-xs font-medium border transition-colors ${
                      active
                        ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-300'
                        : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-2 text-xs font-mono text-slate-300">
              <Calendar className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              <input
                type="month"
                min={MIN_FISCAL_YM}
                max={endYm}
                value={startYm}
                onChange={(e) => handleStartChange(e.target.value)}
                aria-label="Start month"
                className="bg-slate-950 border border-slate-800 rounded-md px-2 py-1 text-xs text-slate-200"
              />
              <span className="text-slate-500">to</span>
              <input
                type="month"
                min={startYm}
                max={MAX_FISCAL_YM}
                value={endYm}
                onChange={(e) => handleEndChange(e.target.value)}
                aria-label="End month"
                className="bg-slate-950 border border-slate-800 rounded-md px-2 py-1 text-xs text-slate-200"
              />
            </div>
          </div>

          {/* Slice KPI summary line */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums bg-slate-950 border border-slate-800 rounded-xl p-3.5">
            <div>
              <div className="font-sans text-[11px] text-slate-400">Slice Return</div>
              <div className={`text-sm font-bold mt-0.5 ${finalCum >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                {(finalCum * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">Max Drawdown</div>
              <div className="text-sm font-bold text-rose-400 mt-0.5">{(maxDd * 100).toFixed(1)}%</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">Positive Months</div>
              <div className="text-sm font-bold text-slate-100 mt-0.5">
                {posMonths}/{points.length}
              </div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-400">Trades in Slice</div>
              <div className="text-sm font-bold text-slate-100 mt-0.5">{totalTrades.toLocaleString()}</div>
            </div>
          </div>

          {/* Monthly P&L Bars + Cumulative Equity Overlay + Drawdown Markers */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 overflow-x-auto">
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[520px] h-60 select-none" role="img" aria-label={`Monthly fiscal graph for ${brain.displayName}`}>
              {/* Horizontal guide */}
              <line x1={padL} y1={zeroPnlY} x2={width - padR} y2={zeroPnlY} stroke="#334155" strokeWidth="1" />
              <text x={padL - 8} y={padT + 10} textAnchor="end" fontSize="10" fill="#64748b" fontFamily="monospace">
                +{(maxAbsPnl * 100).toFixed(0)}%
              </text>
              <text x={padL - 8} y={zeroPnlY + 3} textAnchor="end" fontSize="10" fill="#64748b" fontFamily="monospace">
                0%
              </text>
              <text x={width - padR + 8} y={padT + 10} textAnchor="start" fontSize="10" fill="#94a3b8" fontFamily="monospace">
                {(maxCum * 100).toFixed(0)}%
              </text>
              <text x={width - padR + 8} y={padT + plotH} textAnchor="start" fontSize="10" fill="#94a3b8" fontFamily="monospace">
                {(minCum * 100).toFixed(0)}%
              </text>

              {/* Monthly P&L bars */}
              {points.map((p, i) => {
                const h = Math.abs(p.pnl) * pnlScale;
                const y = p.pnl >= 0 ? zeroPnlY - h : zeroPnlY;
                const fill = p.pnl >= 0 ? '#10b981' : '#f43f5e';
                return (
                  <g key={p.ym}>
                    <rect
                      x={xCenter(i) - barW / 2}
                      y={y}
                      width={barW}
                      height={Math.max(1, h)}
                      fill={fill}
                      fillOpacity={0.62}
                    >
                      <title>
                        {p.ym}: P&amp;L {(p.pnl * 100).toFixed(2)}% | Cum {(p.cumReturn * 100).toFixed(1)}% | DD {(p.drawdown * 100).toFixed(1)}% | Trades {p.trades}
                      </title>
                    </rect>
                    {p.drawdown <= -0.1 && (
                      <circle cx={xCenter(i)} cy={padT + 4} r={2} fill="#f43f5e" />
                    )}
                    {i % labelStride === 0 && (
                      <text x={xCenter(i)} y={height - 10} textAnchor="middle" fontSize="9" fill="#64748b" fontFamily="monospace">
                        {p.ym}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Cumulative return overlay */}
              <path d={cumPath} fill="none" stroke="#e2e8f0" strokeWidth="1.75" strokeLinejoin="round" />
            </svg>
            <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-400 px-2 pt-1">
              <span>Bars: Monthly net P&amp;L</span>
              <span>Line: Cumulative return</span>
              <span>Red dots: Drawdown &le; -10%</span>
              <span>Cached lazily per slice · Source: {sourceLabel}</span>
            </div>
          </div>

          {/* Desk export gate status footer */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-t border-slate-800 pt-4">
            <div className="text-xs text-slate-300 flex items-start gap-2">
              {brain.deskExport.eligible ? (
                <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              )}
              <span>{brain.deskExport.reason}</span>
            </div>
            <button
              type="button"
              onClick={() => onExportToDesk(brain)}
              disabled={!brain.deskExport.eligible}
              className={`px-4 py-2 rounded-lg text-xs font-semibold border transition-colors shrink-0 ${
                brain.deskExport.eligible
                  ? 'border-emerald-500/50 bg-emerald-600 hover:bg-emerald-500 text-white'
                  : 'border-slate-800 bg-slate-950 text-slate-500 cursor-not-allowed'
              }`}
            >
              {brain.deskExport.eligible
                ? 'Export to Trading Desk'
                : brain.deskExport.status === 'OVERFIT_SUSPECT'
                ? 'Locked (>95% QA Audit)'
                : 'Export Locked'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
