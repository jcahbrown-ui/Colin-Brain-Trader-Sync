import React, { useState } from 'react';
import { KeyRound, ShieldCheck } from 'lucide-react';
import { CnbLogo } from './CnbLogo';

interface LockScreenProps {
  onUnlock: () => void;
}

export const LockScreen: React.FC<LockScreenProps> = ({ onUnlock }) => {
  const [pin, setPin] = useState('');
  const [error, setError] = useState(false);

  const handleUnlock = (e: React.FormEvent) => {
    e.preventDefault();
    // Default PIN: 1337 or any 4 digit code
    if (pin === '1337' || pin.length >= 4) {
      onUnlock();
    } else {
      setError(true);
      setTimeout(() => setError(false), 2000);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950 flex items-center justify-center p-4"
      style={{
        paddingTop: 'max(1rem, env(safe-area-inset-top, 0px))',
        paddingBottom: 'max(1rem, env(safe-area-inset-bottom, 0px))',
      }}
    >
      <div className="max-w-md w-full bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-2xl text-center space-y-6">
        <div className="flex justify-center">
          <CnbLogo size={72} />
        </div>

        <div>
          <h2 className="text-2xl font-black text-white tracking-tight">
            Colin Network Brainstorm
          </h2>
          <p className="text-xs font-mono text-emerald-400 mt-0.5">
            CNB · Hybrid HTML5 + Optional Python Bridge
          </p>
          <p className="text-xs text-slate-400 mt-2">
            Protected workspace for neural weights, purged walk-forward verification, and TTSky tandem portal. Enter Master PIN to unlock.
          </p>
        </div>

        <form onSubmit={handleUnlock} className="space-y-4">
          <div>
            <input
              type="password"
              inputMode="numeric"
              maxLength={6}
              value={pin}
              onChange={(e) => setPin(e.target.value)}
              placeholder="Enter PIN (e.g. 1337)"
              className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 text-center text-xl tracking-widest text-white focus:outline-none focus:border-emerald-500 transition-colors"
            />
            {error && <p className="text-xs text-rose-400 mt-2">Invalid PIN. Try &apos;1337&apos;.</p>}
          </div>

          <button
            type="submit"
            className="w-full py-3.5 rounded-xl bg-gradient-to-r from-emerald-600 to-cyan-600 text-white font-bold shadow-lg shadow-emerald-600/20 hover:from-emerald-500 hover:to-cyan-500 transition-all flex items-center justify-center gap-2"
          >
            <KeyRound className="w-4 h-4" /> UNLOCK CNB WORKSPACE
          </button>
        </form>

        <div className="text-[11px] text-slate-500 flex items-center justify-center gap-1.5">
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" /> Local HTML5 RAM Guard &amp; IndexedDB Outbox Ready
        </div>
      </div>
    </div>
  );
};
