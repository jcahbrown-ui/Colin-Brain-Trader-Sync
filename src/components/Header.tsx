import React from 'react';
import { Activity, Code2, Download, Loader2, Lock, MessageSquare, Wifi } from 'lucide-react';
import { HardwareBudget } from '../types';
import { PortalMode } from '../utils/aiPortal';

export type ActiveTab = 'gate' | 'vault' | 'data';

interface HeaderProps {
  activeTab: ActiveTab;
  onChangeTab: (tab: ActiveTab) => void;
  poolSize: number;
  budget: HardwareBudget;
  seed: number;
  feeMode: '1x' | '2x';
  deskReadyCount: number;
  activeDataLabel: string;
  portalMode: PortalMode;
  onOpenQaDrawer: () => void;
  onOpenPortal: () => void;
  onOpenAssistant: () => void;
  onDownloadBundle: () => void;
  downloadingBundle?: boolean;
  onLock: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onChangeTab,
  poolSize,
  budget,
  seed,
  feeMode,
  deskReadyCount,
  activeDataLabel,
  portalMode,
  onOpenQaDrawer,
  onOpenPortal,
  onOpenAssistant,
  onDownloadBundle,
  downloadingBundle = false,
  onLock,
}) => {
  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'gate', label: 'Walk-Forward & 2× Gate' },
    { id: 'vault', label: 'Generations Vault' },
    { id: 'data', label: 'Historical Data' },
  ];

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/90 bg-slate-950/95 backdrop-blur-md">
      {/* Main row */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-slate-900 border border-slate-700 flex items-center justify-center shrink-0">
            <Activity className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="flex items-baseline gap-2 min-w-0">
            <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-100 whitespace-nowrap">COLIN</h1>
            <span className="text-xs text-slate-400 hidden lg:inline whitespace-nowrap">
              Trading Desk Console
            </span>
          </div>
        </div>

        <nav className="hidden md:flex items-center gap-6 h-full" aria-label="Workspace sections">
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onChangeTab(item.id)}
                className={`h-full px-1 text-xs font-medium border-b-2 transition-colors whitespace-nowrap ${
                  active
                    ? 'border-emerald-400 text-slate-100'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onDownloadBundle}
            disabled={downloadingBundle}
            className="px-2.5 py-1.5 rounded-lg border border-emerald-500/40 hover:border-emerald-400 bg-emerald-950/40 hover:bg-emerald-900/50 text-xs font-medium text-emerald-300 flex items-center gap-1.5 transition-colors disabled:opacity-60"
            title="Download portable Colin bundle (.zip)"
            aria-label="Download portable Colin bundle"
          >
            {downloadingBundle ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Download className="w-3.5 h-3.5" />
            )}
            <span className="hidden sm:inline">{downloadingBundle ? 'Packing...' : 'Export App'}</span>
          </button>
          <button
            type="button"
            onClick={onOpenQaDrawer}
            className="px-2.5 py-1.5 rounded-lg border border-slate-800 hover:border-slate-600 bg-slate-900 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition-colors"
            title="Inspect QA tables, regimes, and Python pipeline source"
          >
            <Code2 className="w-3.5 h-3.5 text-emerald-400" />
            <span className="hidden sm:inline">Inspect QA &amp; Source</span>
          </button>
          <button
            type="button"
            onClick={onOpenAssistant}
            className="p-2 rounded-lg border border-slate-800 hover:border-slate-600 bg-slate-900 text-slate-300 hover:text-white transition-colors"
            title="Audit Notes"
            aria-label="Open Audit Notes"
          >
            <MessageSquare className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onOpenPortal}
            className="p-2 rounded-lg border border-slate-800 hover:border-slate-600 bg-slate-900 text-slate-300 hover:text-white transition-colors"
            title={portalMode === 'hosted' ? 'Server Portal: Hosted' : 'Server Portal: Custom URL'}
            aria-label="Open Server Portal"
          >
            <Wifi className={`w-3.5 h-3.5 ${portalMode === 'hosted' ? 'text-slate-300' : 'text-emerald-400'}`} />
          </button>
          <button
            type="button"
            onClick={onLock}
            className="p-2 rounded-lg border border-slate-800 hover:border-slate-600 bg-slate-900 text-slate-400 hover:text-white transition-colors"
            title="Lock workspace"
            aria-label="Lock workspace"
          >
            <Lock className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Compact Single-Screen Command Strip */}
      <div className="border-t border-slate-800/70 bg-slate-900/60">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] font-mono tabular-nums text-slate-300">
          <span>
            <span className="text-slate-500 font-sans">Pool:</span>{' '}
            {poolSize > 0 ? `Colin #1..#${poolSize}` : 'Empty'}
          </span>
          <span>
            <span className="text-slate-500 font-sans">Active / Ceiling:</span>{' '}
            {budget.activeSlots} / {budget.hardwareCeiling}{' '}
            <span className="text-slate-500">({budget.limitSource === 'physical' ? 'hw cap' : budget.deviceClass})</span>
          </span>
          <span>
            <span className="text-slate-500 font-sans">Seed:</span> {seed}
          </span>
          <span>
            <span className="text-slate-500 font-sans">Friction:</span>{' '}
            <span className={feeMode === '2x' ? 'text-amber-300' : 'text-slate-200'}>{feeMode} Fees</span>
          </span>
          <span>
            <span className="text-slate-500 font-sans">Data:</span>{' '}
            <span className={activeDataLabel.startsWith('REAL') ? 'text-emerald-400 font-semibold' : 'text-slate-300'}>
              {activeDataLabel}
            </span>
          </span>
          <span>
            <span className="text-slate-500 font-sans">Desk-Ready:</span>{' '}
            <span className={deskReadyCount > 0 ? 'text-emerald-400 font-semibold' : 'text-slate-400'}>
              {deskReadyCount}
            </span>
          </span>
        </div>
      </div>

      {/* Mobile tab switcher */}
      <div className="md:hidden border-t border-slate-800/70 px-4 flex gap-5">
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onChangeTab(item.id)}
              className={`py-2 text-xs font-medium border-b-2 whitespace-nowrap ${
                active ? 'border-emerald-400 text-slate-100' : 'border-transparent text-slate-400'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </div>
    </header>
  );
};
