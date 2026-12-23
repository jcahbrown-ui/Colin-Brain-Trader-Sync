import React from 'react';
import { AlertTriangle, Download, Lock, ShieldCheck, X } from 'lucide-react';
import {
  FactoryBrainRecord,
  computeRecommendedAction,
  formatCanonicalBrainName,
} from '../factory/BrainLifecycleStore';
import { downloadStandaloneBrainJson } from '../factory/PortableExporter';

import { WalletRail } from '../wallet/DualRailPaperWallet';

interface BrainReportModalProps {
  brain: FactoryBrainRecord | null;
  activeRail?: WalletRail;
  onClose: () => void;
  onRetrain: (brain: FactoryBrainRecord) => void;
  onPrune: (brain: FactoryBrainRecord) => void;
}

export const BrainReportModal: React.FC<BrainReportModalProps> = ({
  brain,
  activeRail = 'GBP',
  onClose,
  onRetrain,
  onPrune,
}) => {
  if (!brain) return null;

  const isLocked = Boolean(brain.isLockedInTraining || brain.stage === 'retraining');
  const rec = computeRecommendedAction(brain);
  const s = brain.lastSnapshot;
  const m = brain.metrics;
  const bannerColor =
    rec.action === 'PROMOTE'
      ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-200'
      : rec.action === 'RETRAIN ON DRIFT'
      ? 'border-amber-500/60 bg-amber-950/40 text-amber-200'
      : rec.action === 'PRUNE'
      ? 'border-rose-500/60 bg-rose-950/40 text-rose-200'
      : 'border-sky-500/50 bg-sky-950/35 text-sky-200';

  const row = (label: string, value: string, accent = 'text-slate-100') => (
    <div className="flex items-center justify-between gap-2 py-1.5 border-b border-slate-800/60 text-xs font-mono">
      <span className="text-slate-400 font-sans">{label}</span>
      <span className={accent}>{value}</span>
    </div>
  );

  return (
    <div className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-sm flex items-center justify-center p-3 sm:p-6">
      <div className="max-w-3xl w-full max-h-[90vh] overflow-y-auto rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl p-5 sm:p-6 space-y-5">
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="text-[11px] font-mono text-slate-400 uppercase">
              Standalone Quantitative Diagnostic Report
            </div>
            <h2 className="text-lg sm:text-xl font-bold text-white">
              {formatCanonicalBrainName(brain.brainIndex, brain.xp.level)}
            </h2>
            <div className="text-[11px] font-mono text-slate-500">
              Lineage #{brain.lineageHash} · Schema #{brain.featureSchemaHash} ·{' '}
              {brain.engineCoverage}/24 Engines · Rail {activeRail === 'GBP' ? 'GBP £' : 'BTC ₿'}
              {brain.customFactorNames.length > 0 ? ` + ${brain.customFactorNames.length} custom factors` : ''}
            </div>
            <div className="text-[10px] font-mono text-emerald-400/90 mt-0.5">
              Real Data Provenance (19 Global Macro/Crypto Assets — Zero Synthetic)
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="min-h-[44px] min-w-[44px] rounded-lg border border-slate-800 bg-slate-950 hover:border-slate-600 text-slate-300 flex items-center justify-center"
            aria-label="Close Report"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Deterministic Recommended Action Banner */}
        <div className={`rounded-xl border p-3.5 flex items-start gap-3 ${bannerColor}`}>
          {brain.drift.status === 'DRIFT_DETECTED' || rec.action === 'PRUNE' ? (
            <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
          ) : (
            <ShieldCheck className="w-5 h-5 shrink-0 mt-0.5" />
          )}
          <div className="space-y-0.5 text-xs">
            <div className="font-mono font-bold uppercase tracking-wide">
              Recommended Action: {rec.action}
            </div>
            <div className="opacity-90">{rec.reason}</div>
          </div>
        </div>

        {/* Empirical & Leveling Metrics */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <div className="text-xs font-semibold text-white mb-2">
              Empirical Out-of-Sample Evaluation
            </div>
            {row('Status / Label', m.evalLabel, m.verified ? 'text-emerald-400' : 'text-amber-300')}
            {row('Dataset / Era', `${m.symbol} (${m.dateRange})`)}
            {row('Real OOS Trade Count', `${m.tradeCount} (min 20)`)}
            {row('Window / Sim Cycles', `${brain.windowSizeBars ?? 260}b · ${brain.simCycle ?? 0} cycle(s)`)}
            {typeof brain.baselineSurvivalPct === 'number' &&
              typeof brain.targetSurvivalPct === 'number' &&
              row(
                'Retrain Recovery Target',
                `${brain.baselineSurvivalPct.toFixed(1)}% → ${brain.targetSurvivalPct.toFixed(1)}% (+${(brain.targetDeltaPct ?? 0).toFixed(1)}%, sweep ${brain.retrainCycle ?? 0}/${brain.maxRetrainCycles ?? 24})`,
                'text-amber-300'
              )}
            {row('1× / 2× Post-Fee Efficiency', `${m.efficiency1xPct.toFixed(1)}% / ${m.efficiency2xPct.toFixed(1)}%`, m.efficiency2xPct >= 75 && m.efficiency2xPct <= 95 ? 'text-emerald-400' : 'text-slate-200')}
            {row('Survival % (>50.0% floor)', `${m.survivalPct.toFixed(1)}%`, m.survivalPct > 50 ? 'text-emerald-400' : 'text-rose-400')}
            {row('Sharpe 1× / 2×', `${m.sharpe1x.toFixed(2)} / ${m.sharpe2x.toFixed(2)}`)}
            {row('Sortino 2× / Profit Factor', `${m.sortino2x.toFixed(2)} / ${m.profitFactor2x.toFixed(2)}`)}
            {row('Max Drawdown 2×', `${m.maxDrawdown2xPct.toFixed(2)}%`)}
            {row('Meta-Label Approval %', `${m.metaApprovalPct.toFixed(1)}% (${m.metaApprovedTrades} ok / ${m.metaVetoedSignals} veto)`)}
            {row('Page-Hinkley Drift Status', brain.drift.status === 'DRIFT_DETECTED' ? 'DRIFT DETECTED — RETRAIN OR PRUNE' : `NOMINAL (PH ${brain.drift.phStat.toFixed(2)}/${brain.drift.threshold.toFixed(2)})`, brain.drift.status === 'DRIFT_DETECTED' ? 'text-rose-400' : 'text-emerald-400')}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <div className="text-xs font-semibold text-white mb-2">
              Uncapped Level &amp; Tiered XP Breakdown
            </div>
            {row('Current Level (Uncapped)', `Level ${brain.xp.level.toLocaleString()} (floor 20)`, 'text-emerald-300')}
            {row('Total Verified XP', brain.xp.totalXp.toLocaleString())}
            {row('0.25× Sim XP (Real Slices)', brain.xp.simXp.toLocaleString(), 'text-sky-300')}
            {row('0.50× Retrain XP (Recovery)', brain.xp.retrainXp.toLocaleString(), 'text-amber-300')}
            {row('1.00× Live Desk XP (CHIEF)', (brain.xp.liveXp ?? 0).toLocaleString(), 'text-emerald-300')}
            {row('Multi-Era / OOS XP (0.25×)', `${brain.xp.multiEraXp.toLocaleString()} / ${brain.xp.oosXp.toLocaleString()}`)}
            {row('Avg Bar Latency', `${m.avgLatencyMs.toFixed(4)} ms`, m.avgLatencyMs < 4.5 ? 'text-emerald-400' : 'text-amber-300')}
            {row('Regime Win (Trend/Chop/Crisis)', `${m.regimeWinPct.lowVolTrend}% / ${m.regimeWinPct.highVolChop}% / ${m.regimeWinPct.crisisSpike}%`)}
            {brain.xp.xpFrozenReason && (
              <div className="mt-2 text-[11px] font-mono text-amber-300">{brain.xp.xpFrozenReason}</div>
            )}
          </div>
        </div>

        {/* Full 24-Engine Diagnostic Telemetry */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div className="text-xs font-semibold text-white mb-2">
            24-Engine Quantitative Telemetry Snapshot
          </div>
          {!s ? (
            <div className="text-xs text-slate-400 py-3">
              No matrix evaluation snapshot recorded yet. Run <strong className="text-orange-400">Run Sim</strong> to populate all 24 engine diagnostics.
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6">
              {row('Kalman SNR / Innov Z', `${s.kalmanSnr.toFixed(2)} / ${s.kalmanInnovationZ.toFixed(2)}`)}
              {row('Savitzky-Golay Slope / Z', `${(s.sgSlope ?? 0).toFixed(4)} / ${(s.sgBreakoutZ ?? 0).toFixed(2)}`)}
              {row('OFI / Amihud Illiq', `${s.ofi.toFixed(3)} / ${s.amihudIlliquidity.toFixed(3)}`)}
              {row('VPIN Toxicity / Roll Spread', `${s.vpin.toFixed(3)} / ${s.rollEffectiveSpreadBps.toFixed(2)} bps`)}
              {row("Kyle's Lambda / Sqrt Impact", `${(s.kyleLambda ?? 0).toFixed(4)} / ${(s.sqrtImpactBps ?? 0).toFixed(2)} bps`)}
              {row('HAR-RV Vol (Intraday/Weekly)', `${((s.harRvVol ?? s.garchVol) * 100).toFixed(2)}%`)}
              {row('Markov State & Mean Stay', `${s.clusterLabel.replace('CLUSTER_', 'C')} (${s.meanStayBars.toFixed(1)}b)`)}
              {row('Bayesian Change-Point Prob', `${((s.changePointProb ?? 0) * 100).toFixed(1)}% (r=${s.runLengthMode ?? 0})`, (s.changePointProb ?? 0) > 0.45 ? 'text-amber-300' : 'text-slate-100')}
              {row('GARCH Vol / Jump Flag', `${(s.garchVol * 100).toFixed(2)}% / ${s.jumpDetected ? 'JUMP' : 'CONT'}`, s.jumpDetected ? 'text-amber-300' : 'text-slate-100')}
              {row('Hawkes Intensity', `${s.hawkesIntensity.toFixed(2)} ${s.hawkesCascadeAlert ? 'ALERT' : ''}`, s.hawkesCascadeAlert ? 'text-rose-400' : 'text-slate-100')}
              {row('Hurst H / OU Half-Life', `${s.hurstExponent.toFixed(3)} / ${s.ouHalfLifeBars.toFixed(1)}b`)}
              {row('Fractal Dim / MTF Confl.', `${(s.fractalDimension ?? 1.35).toFixed(3)} / ${(s.mtfConfluence ?? 0).toFixed(2)}`)}
              {row('Shannon / Perm Entropy', `${s.shannonEntropy.toFixed(3)} / ${s.permutationEntropy.toFixed(3)}`)}
              {row('DCC / Cointegration Z', `${s.dccCorrelation.toFixed(3)} / ${s.cointegrationSpreadZ.toFixed(2)}`)}
              {row('Transfer Entropy Leader', `${s.transferLeader ?? 'SELF'} (${(s.transferEntropy ?? 0).toFixed(3)})`, 'text-sky-300')}
              {row('Omega Tail Ratio', `${(s.omegaRatio ?? 1).toFixed(2)}`, (s.omegaRatio ?? 1) >= 1.2 ? 'text-emerald-400' : 'text-slate-100')}
              {row('Skew / Excess Kurtosis', `${s.skewness.toFixed(2)} / ${s.excessKurtosis.toFixed(2)}`)}
              {row('Cornish-Fisher CVaR %', `${m.cornishFisherCvarPct.toFixed(2)}% (0.25× Kelly ${m.quarterKellyPos.toFixed(2)})`)}
              {row('Session Phase / Spectral', `${s.sessionPhase} (${s.spectralCyclePower.toFixed(2)})`)}
            </div>
          )}
        </div>

        {/* Footer Actions: Binary Fate + Standalone Portable Export */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-800">
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={isLocked}
              onClick={() => downloadStandaloneBrainJson(brain, 'i8')}
              className="min-h-[48px] px-3.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Download className="w-4 h-4 text-emerald-400" /> Export Int8 JSON
            </button>
            <button
              type="button"
              disabled={isLocked}
              onClick={() => downloadStandaloneBrainJson(brain, 'f16')}
              className="min-h-[48px] px-3.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-medium text-slate-200 flex items-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Download className="w-4 h-4 text-sky-400" /> Export Float16 JSON
            </button>
          </div>

          <div className="flex flex-wrap gap-2">
            {isLocked ? (
              <button
                type="button"
                disabled
                style={{ backgroundColor: '#F59E0B', color: '#000000' }}
                className="min-h-[48px] px-4 rounded-lg text-xs font-extrabold flex items-center gap-1.5 cursor-not-allowed"
              >
                <Lock className="w-4 h-4 shrink-0" />
                <span>Retraining (Locked)</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onRetrain(brain);
                }}
                style={{ backgroundColor: '#F59E0B', color: '#000000' }}
                className="min-h-[48px] px-4 rounded-lg text-xs font-bold hover:brightness-110"
              >
                Retrain
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                onClose();
                onPrune(brain);
              }}
              className="min-h-[48px] px-4 rounded-lg border border-rose-500/50 bg-rose-950/40 hover:bg-rose-900/60 text-xs font-semibold text-rose-300"
            >
              Prune
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
