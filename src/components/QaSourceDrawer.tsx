import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { RegimeName, WalkForwardSimulationResult } from '../types';
import { QuantFileInspector } from './QuantFileInspector';

interface QaSourceDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  simulation: WalkForwardSimulationResult;
}

const REGIME_LABELS: Record<RegimeName, string> = {
  low_vol_trend: 'Low-Vol Trend',
  high_vol_chop: 'High-Vol Chop',
  crisis_spike: 'Crisis Spike',
};

export const QaSourceDrawer: React.FC<QaSourceDrawerProps> = ({
  isOpen,
  onClose,
  simulation,
}) => {
  const [section, setSection] = useState<'qa' | 'source'>('qa');

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex justify-end"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="QA and Pipeline Source Drawer"
    >
      <div
        className="w-full max-w-4xl h-full bg-slate-950 border-l border-slate-800 flex flex-col shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <h2 className="text-sm font-bold text-slate-100">QA &amp; Pipeline Source</h2>
            <div className="flex items-center gap-1 p-1 bg-slate-900 border border-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => setSection('qa')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                  section === 'qa' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Fold &amp; Regime Tables
              </button>
              <button
                type="button"
                onClick={() => setSection('source')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                  section === 'source' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Python Source
              </button>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg border border-slate-800 hover:border-slate-600 text-slate-400 hover:text-white"
            aria-label="Close QA drawer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-6">
          {section === 'qa' ? (
            <>
              <div className="border border-slate-800 bg-slate-900/60 rounded-xl p-5 space-y-3">
                <div className="flex items-baseline justify-between flex-wrap gap-2">
                  <h3 className="text-sm font-semibold text-slate-100">2× Fee Sharpe by Volatility Regime</h3>
                  <span className="text-xs font-mono text-slate-400">
                    purge={simulation.purgeGapBars} bars · embargo={simulation.embargoBars} bars
                  </span>
                </div>
                <div className="divide-y divide-slate-800/70 text-xs font-mono tabular-nums">
                  {(['low_vol_trend', 'high_vol_chop', 'crisis_spike'] as RegimeName[]).map((reg) => {
                    const b = simulation.baseline.regimeMetrics2x[reg].sharpe;
                    const g1 = simulation.gen1Churn.regimeMetrics2x[reg].sharpe;
                    const g2 = simulation.gen2RegimeAware.regimeMetrics2x[reg].sharpe;
                    return (
                      <div key={reg} className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                        <span className="font-sans text-slate-200 font-medium">{REGIME_LABELS[reg]}</span>
                        <div className="flex items-center gap-4">
                          <span className="text-amber-400">Floor {b.toFixed(2)}</span>
                          <span className="text-rose-400">Gen 1 {g1.toFixed(2)}</span>
                          <span className={g2 > b ? 'text-emerald-400 font-semibold' : 'text-slate-300'}>
                            Gen 2 {g2.toFixed(2)}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="border border-slate-800 bg-slate-900/60 rounded-xl p-5 space-y-3">
                <h3 className="text-sm font-semibold text-slate-100">Purged Walk-Forward Fold Windows</h3>
                <div className="divide-y divide-slate-800/70 text-xs font-mono tabular-nums">
                  {simulation.folds.map((f) => (
                    <div key={f.foldId} className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <span className="font-sans text-slate-200 font-medium">
                        Fold {f.foldId} · {f.trainCount} train / {simulation.purgeGapBars} purge / {f.valCount} val
                      </span>
                      <span className="text-slate-400">
                        LV {f.regimes.low_vol_trend} · HV {f.regimes.high_vol_chop} · CR {f.regimes.crisis_spike}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="border border-slate-800 bg-slate-900/60 rounded-xl p-5 space-y-2">
                <h3 className="text-sm font-semibold text-slate-100">Full Out-of-Sample Gate Scorecard</h3>
                <div className="divide-y divide-slate-800/70 text-xs font-mono tabular-nums">
                  {[simulation.baseline, simulation.gen1Churn, simulation.gen2RegimeAware].map((s) => (
                    <div key={s.label} className="py-3 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-sans font-semibold text-slate-200">{s.label}</span>
                        <span
                          className={`uppercase text-[11px] font-semibold ${
                            s.stage === 'promoted'
                              ? 'text-emerald-400'
                              : s.stage === 'rejected'
                              ? 'text-rose-400'
                              : 'text-amber-400'
                          }`}
                        >
                          {s.stage.replace('_', ' ')}
                        </span>
                      </div>
                      <div className="text-slate-400 flex flex-wrap gap-x-4 gap-y-0.5">
                        <span>1× Sharpe {s.metrics1x.sharpe.toFixed(2)}</span>
                        <span>2× Sharpe {s.metrics2x.sharpe.toFixed(2)}</span>
                        <span>DD {(s.metrics2x.maxDrawdown * 100).toFixed(1)}%</span>
                        <span>PF {s.metrics2x.profitFactor.toFixed(2)}</span>
                        <span>Win {(s.metrics2x.winRate * 100).toFixed(1)}%</span>
                        <span>{s.metrics2x.tradeCount} trades</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <QuantFileInspector />
          )}
        </div>
      </div>
    </div>
  );
};
