import React from 'react';
import {
  Award,
  FileText,
  Lock,
  Play,
  RefreshCw,
  Save,
  Square,
  Trash2,
} from 'lucide-react';
import { PROMOTION_LEVEL_FLOOR } from '../factory/BrainLevelingEngine';
import { FactoryBrainRecord, computeIsExportable } from '../factory/BrainLifecycleStore';

interface BrainActionBarProps {
  brain: FactoryBrainRecord;
  busy?: boolean;
  onRunSim: (brain: FactoryBrainRecord) => void;
  onEndSim: (brain: FactoryBrainRecord) => void;
  onSaveSnapshot: (brain: FactoryBrainRecord) => void;
  onPromote: (brain: FactoryBrainRecord) => void;
  onRetrain: (brain: FactoryBrainRecord) => void;
  onPrune: (brain: FactoryBrainRecord) => void;
  onReport: (brain: FactoryBrainRecord) => void;
}

/**
 * Uniform 6-Action Bar with >= 48px touch targets on every
 * `(Colin ; Brain #<index> ; Level <level>)` card:
 *   - Run Sim / End Sim     (vivid orange #F97316; End Sim ONLY active while worker runs)
 *   - Save Snapshot         (disabled while running or quarantined)
 *   - Promote               (75.0%-95.0% + >50% surv + >=20 trades + Lv. >= 20; disabled while locked/running)
 *   - Retrain / Retraining (Locked) (solid amber #F59E0B, #000000 text, lock icon during quarantine)
 *   - Prune
 *   - Report
 */
export const BrainActionBar: React.FC<BrainActionBarProps> = ({
  brain,
  busy = false,
  onRunSim,
  onEndSim,
  onSaveSnapshot,
  onPromote,
  onRetrain,
  onPrune,
  onReport,
}) => {
  const isLocked = Boolean(brain.isLockedInTraining || brain.stage === 'retraining');
  const isRunning = Boolean(brain.isSimRunning && !isLocked);
  const canPromote = !isLocked && !isRunning && computeIsExportable(brain);

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 pt-3 border-t border-slate-800/80">
      {isRunning ? (
        <button
          type="button"
          onClick={() => onEndSim(brain)}
          style={{ backgroundColor: '#F97316', color: '#000000' }}
          className="min-h-[48px] px-3 rounded-lg text-xs font-bold hover:brightness-110 active:scale-[0.99] transition-all flex items-center justify-center gap-1.5"
          title="Stop active real-data simulation worker and lock in empirical ratings"
        >
          <Square className="w-3.5 h-3.5 shrink-0 fill-current" />
          <span>End Sim</span>
        </button>
      ) : (
        <button
          type="button"
          disabled={isLocked || busy}
          onClick={() => onRunSim(brain)}
          style={{ backgroundColor: '#F97316', color: '#000000' }}
          className="min-h-[48px] px-3 rounded-lg text-xs font-bold hover:brightness-110 active:scale-[0.99] transition-all flex items-center justify-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
          title={
            isLocked
              ? 'Locked while brain is quarantined in active Retraining'
              : 'Dispatch real-data 16-engine curriculum simulation to Web Worker'
          }
        >
          <Play className="w-3.5 h-3.5 shrink-0 fill-current" />
          <span>Run Sim</span>
        </button>
      )}

      <button
        type="button"
        disabled={busy || isLocked || isRunning}
        onClick={() => onSaveSnapshot(brain)}
        className="min-h-[48px] px-3 rounded-lg border border-slate-700 bg-slate-950 hover:border-slate-500 text-xs font-semibold text-slate-200 flex items-center justify-center gap-1.5 transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
        title={
          isLocked
            ? 'Locked during active Retraining quarantine'
            : isRunning
            ? 'Stop simulation before saving snapshot'
            : 'Persist SHA-256 checkpoint snapshot to IndexedDB Vault'
        }
      >
        <Save className="w-4 h-4 shrink-0 text-sky-400" />
        <span>Save Snapshot</span>
      </button>

      <button
        type="button"
        disabled={busy || !canPromote}
        onClick={() => onPromote(brain)}
        className={`min-h-[48px] px-3 rounded-lg border text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
          canPromote
            ? 'border-emerald-500/70 bg-emerald-950/50 hover:bg-emerald-900/60 text-emerald-300'
            : 'border-slate-800 bg-slate-950/60 text-slate-500 cursor-not-allowed'
        }`}
        title={
          isLocked
            ? 'Promote / Export disabled during Retraining quarantine'
            : isRunning
            ? 'Promote / Export disabled while simulation is running'
            : canPromote
            ? 'Promote verified brain (75-95% band + Lv. >= 20)'
            : `Requires 75.0-95.0% post-fee eff, >50% survival, >=20 real trades, no drift, and Lv. >= ${PROMOTION_LEVEL_FLOOR}`
        }
      >
        <Award className="w-4 h-4 shrink-0" />
        <span>{brain.promotedAt ? 'Promoted' : 'Promote'}</span>
      </button>

      {isLocked ? (
        <button
          type="button"
          disabled
          aria-label="Retraining (Locked)"
          style={{ backgroundColor: '#F59E0B', color: '#000000' }}
          className="min-h-[48px] px-3 rounded-lg text-xs font-extrabold flex items-center justify-center gap-1.5 cursor-not-allowed shadow-inner ring-1 ring-amber-300/60"
          title="Brain is quarantined in Retraining Vault until real-data re-education completes"
        >
          <Lock className="w-4 h-4 shrink-0" />
          <span className="truncate">Retraining (Locked)</span>
        </button>
      ) : (
        <button
          type="button"
          disabled={busy || isRunning}
          onClick={() => onRetrain(brain)}
          style={{ backgroundColor: '#F59E0B', color: '#000000' }}
          className="min-h-[48px] px-3 rounded-lg text-xs font-bold hover:brightness-110 active:scale-[0.99] transition-all flex items-center justify-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
          title="Quarantine brain into Retraining Vault and execute real-data Re-Education Retrain"
        >
          <RefreshCw className="w-4 h-4 shrink-0" />
          <span>Retrain</span>
        </button>
      )}

      <button
        type="button"
        disabled={busy && !isRunning && !isLocked}
        onClick={() => onPrune(brain)}
        className="min-h-[48px] px-3 rounded-lg border border-rose-500/40 bg-rose-950/30 hover:bg-rose-900/50 text-xs font-semibold text-rose-300 flex items-center justify-center gap-1.5 transition-colors disabled:opacity-45"
        title="Stop any active run and permanently delete brain from Factory and IndexedDB Vault"
      >
        <Trash2 className="w-4 h-4 shrink-0" />
        <span>Prune</span>
      </button>

      <button
        type="button"
        onClick={() => onReport(brain)}
        className="min-h-[48px] px-3 rounded-lg border border-indigo-500/40 bg-indigo-950/35 hover:bg-indigo-900/50 text-xs font-semibold text-indigo-200 flex items-center justify-center gap-1.5 transition-colors"
        title="Open full 16-engine telemetry, XP breakdown, drift status, and export report"
      >
        <FileText className="w-4 h-4 shrink-0" />
        <span>Report</span>
      </button>
    </div>
  );
};
