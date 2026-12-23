import React, { useState } from 'react';
import { ArrowRightLeft, Layers, ShieldAlert, TrendingUp, Wallet } from 'lucide-react';
import {
  DeskAllocationSnapshot,
  MIN_COLLATERAL_PER_DESK,
} from '../desk/DeskManager';
import {
  DualRailWalletState,
  WalletRail,
  formatRailAmount,
} from '../wallet/DualRailPaperWallet';

interface PaperWalletPanelProps {
  wallet: DualRailWalletState;
  allocation: DeskAllocationSnapshot;
  simulatedOpenTrades: number;
  onChangeSimulatedOpenTrades: (n: number) => void;
  onRequestRailSwitch: (rail: WalletRail) => void;
  onSettleOpenTrades: () => void;
  onDeposit: (rail: WalletRail, amount: number) => void;
  onDoubleDesks: () => void;
  onResetDesks: () => void;
  onSettleProfitableDay: () => void;
}

export const PaperWalletPanel: React.FC<PaperWalletPanelProps> = ({
  wallet,
  allocation,
  simulatedOpenTrades,
  onChangeSimulatedOpenTrades,
  onRequestRailSwitch,
  onSettleOpenTrades,
  onDeposit,
  onDoubleDesks,
  onResetDesks,
  onSettleProfitableDay,
}) => {
  const [tab, setTab] = useState<'overview' | 'deposit'>('overview');
  const [depositRail, setDepositRail] = useState<WalletRail>('GBP');
  const [depositInput, setDepositInput] = useState<string>('2500');

  const gbp = wallet.accounts.GBP;
  const btc = wallet.accounts.BTC;
  const activeAcc = wallet.accounts[wallet.activeRail];
  const isDraining = wallet.switchMode === 'DRAIN_AND_SWITCH' && wallet.pendingRail !== null;

  const handleSubmitDeposit = (e: React.FormEvent) => {
    e.preventDefault();
    const val = Number(depositInput);
    if (!Number.isFinite(val) || val <= 0) return;
    onDeposit(depositRail, val);
    setDepositInput(depositRail === 'GBP' ? '2500' : '0.25');
  };

  return (
    <div className="border border-slate-800/90 bg-slate-900/65 rounded-xl p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-white">
          <Wallet className="w-4 h-4 text-emerald-400" />
          <span>Dual-Rail Paper Vault (GBP £ Base &amp; BTC ₿ Crypto)</span>
        </div>

        <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => setTab('overview')}
            className={`min-h-[36px] px-3 rounded-md text-[11px] font-mono font-semibold ${
              tab === 'overview' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Vault &amp; Desks
          </button>
          <button
            type="button"
            onClick={() => setTab('deposit')}
            className={`min-h-[36px] px-3 rounded-md text-[11px] font-mono font-semibold ${
              tab === 'deposit' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Deposit GBP / BTC
          </button>
        </div>
      </div>

      {isDraining && (
        <div className="rounded-lg border border-amber-500/60 bg-amber-950/40 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-amber-200">
          <span className="flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4 shrink-0 text-amber-400" />
            DRAIN_AND_SWITCH queued ({wallet.activeRail} → {wallet.pendingRail}): letting {wallet.openTradeCount} open trade(s) finish naturally (zero force-cancel).
          </span>
          <button
            type="button"
            onClick={onSettleOpenTrades}
            className="min-h-[36px] px-3 rounded bg-amber-500 text-black font-bold hover:brightness-110"
          >
            Settle Open Trades
          </button>
        </div>
      )}

      {tab === 'deposit' ? (
        <form onSubmit={handleSubmitDeposit} className="grid grid-cols-1 sm:grid-cols-4 gap-2.5 items-end">
          <div className="space-y-1">
            <label className="block text-[10px] font-mono uppercase text-slate-400">Rail</label>
            <div className="grid grid-cols-2 gap-1 rounded-lg border border-slate-700 bg-slate-950 p-1">
              {(['GBP', 'BTC'] as WalletRail[]).map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => {
                    setDepositRail(r);
                    setDepositInput(r === 'GBP' ? '2500' : '0.25');
                  }}
                  className={`min-h-[40px] rounded text-xs font-mono font-bold ${
                    depositRail === r ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {r === 'GBP' ? 'GBP £' : 'BTC ₿'}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1 sm:col-span-2">
            <label
              htmlFor="cnb-deposit-amount"
              className="block text-[10px] font-mono uppercase text-slate-400"
            >
              Paper Deposit Amount ({depositRail === 'GBP' ? '£' : '₿'})
            </label>
            <input
              id="cnb-deposit-amount"
              type="number"
              min="0"
              step={depositRail === 'GBP' ? '100' : '0.01'}
              value={depositInput}
              onChange={(e) => setDepositInput(e.target.value)}
              className="w-full min-h-[48px] px-3 rounded-lg border border-slate-700 bg-slate-950 text-xs font-mono text-white"
            />
          </div>

          <button
            type="submit"
            className="min-h-[48px] px-4 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-bold text-white"
          >
            Credit {depositRail} Vault
          </button>
        </form>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
          {/* Segregated Rail Balances + Graceful Switch */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span>Segregated Paper Balances</span>
              <ArrowRightLeft className="w-3.5 h-3.5 text-sky-400" />
            </div>
            <div className="grid grid-cols-2 gap-2">
              {(['GBP', 'BTC'] as WalletRail[]).map((r) => {
                const acc = r === 'GBP' ? gbp : btc;
                const active = wallet.activeRail === r;
                return (
                  <button
                    key={r}
                    type="button"
                    onClick={() => onRequestRailSwitch(r)}
                    className={`min-h-[48px] px-2.5 py-1.5 rounded-lg border text-left font-mono transition-colors ${
                      active
                        ? 'border-emerald-500/70 bg-emerald-950/40 text-emerald-200'
                        : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500'
                    }`}
                  >
                    <div className="text-[10px] uppercase opacity-80">
                      {r} {active ? '· ACTIVE' : '· SWITCH'}
                    </div>
                    <div className="text-xs font-bold tabular-nums">
                      {formatRailAmount(r, acc.balance)}
                    </div>
                  </button>
                );
              })}
            </div>
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 pt-0.5">
              <span>Open trades (for drain test):</span>
              <div className="flex items-center gap-1">
                {[0, 2].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => onChangeSimulatedOpenTrades(n)}
                    className={`px-2 py-0.5 rounded border ${
                      simulatedOpenTrades === n
                        ? 'border-sky-500/70 bg-sky-950/50 text-sky-300'
                        : 'border-slate-700 text-slate-400'
                    }`}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Lag-Free 2x Desk Doubling & Collateral Gate */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-indigo-400" />
                2× Desk Doubling (cap {allocation.maxSafeDesks})
              </span>
              <span className="text-slate-300">
                {allocation.fundedDesks}/{allocation.requestedDesks} funded
              </span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-300 space-y-0.5">
              <div>
                Min/desk: <strong>{formatRailAmount(wallet.activeRail, MIN_COLLATERAL_PER_DESK[wallet.activeRail])}</strong> · Per-desk:{' '}
                <strong className="text-emerald-300">{formatRailAmount(wallet.activeRail, allocation.perDeskCollateral)}</strong>
              </div>
              <div className={allocation.chiefEligible ? 'text-emerald-300' : 'text-amber-300'}>
                {allocation.chiefEligible
                  ? `RISK + CHIEF Active (${allocation.lockedUnfundedDesks} locked unfunded)`
                  : 'CHIEF Lock: slot Lv. 20+ eligible brain to fund desks'}
              </div>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={onDoubleDesks}
                disabled={allocation.requestedDesks >= allocation.maxSafeDesks}
                className="min-h-[40px] flex-1 px-3 rounded-lg border border-indigo-500/60 bg-indigo-950/40 hover:bg-indigo-900/60 text-xs font-mono font-bold text-indigo-200 disabled:opacity-40"
              >
                2× Desks ({allocation.requestedDesks} → {Math.min(allocation.maxSafeDesks, allocation.requestedDesks * 2)})
              </button>
              <button
                type="button"
                onClick={onResetDesks}
                className="min-h-[40px] px-2.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-slate-500 text-xs font-mono text-slate-300"
              >
                Reset
              </button>
            </div>
          </div>

          {/* +2.0% Next-Day Capital Bonus */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span className="flex items-center gap-1.5">
                <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
                Winning-Desk +2.0% Bonus
              </span>
              <span className="text-emerald-300">
                +{formatRailAmount(wallet.activeRail, activeAcc.lifetimeBonusEarned)}
              </span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-400">
              Last EOD PnL:{' '}
              <span className={activeAcc.realizedDailyPnl >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                {activeAcc.realizedDailyPnl >= 0 ? '+' : ''}
                {formatRailAmount(wallet.activeRail, activeAcc.realizedDailyPnl)}
              </span>
              {activeAcc.lastBonusAmount > 0 && (
                <span className="text-amber-300 ml-2">
                  (bonus +{formatRailAmount(wallet.activeRail, activeAcc.lastBonusAmount)})
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={onSettleProfitableDay}
              className="min-h-[40px] w-full px-3 rounded-lg border border-emerald-500/60 bg-emerald-950/40 hover:bg-emerald-900/60 text-xs font-mono font-bold text-emerald-200"
            >
              Settle Profitable Day (+2.0% Bonus)
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
