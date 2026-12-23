/**
 * Dual-Rail Paper Wallets — Segregated GBP (£ Base) & BTC (₿ Crypto) Vault.
 *
 * INVARIANTS:
 * - Graceful rail switching (`DRAIN_AND_SWITCH`): switching between GBP (£) and BTC (₿)
 *   NEVER force-cancels open trades. If `openTradeCount > 0`, the wallet enters
 *   `DRAIN_AND_SWITCH` state until all open trades close naturally under RiskGuard.
 * - Profitable desks earn a `+2.0%` next-day capital bonus credited from the Paper Vault.
 * - Internal `Deposit GBP / BTC` ledger supports safe positive-finite paper funding.
 */

export type WalletRail = 'GBP' | 'BTC';

export const NEXT_DAY_WIN_BONUS_RATE = 0.02; // +2.0% capital bonus on profitable close

export interface RailAccountState {
  rail: WalletRail;
  symbol: '£' | '₿';
  balance: number;
  lockedCollateral: number;
  realizedDailyPnl: number;
  lifetimeDeposited: number;
  lifetimeBonusEarned: number;
  lastBonusAmount: number;
}

export interface WalletLedgerEntry {
  id: string;
  timestampIso: string;
  rail: WalletRail;
  kind: 'DEPOSIT' | 'EOD_PNL' | 'WIN_BONUS_2PCT' | 'RAIL_SWITCH';
  amount: number;
  note: string;
}

export interface DualRailWalletState {
  activeRail: WalletRail;
  pendingRail: WalletRail | null;
  switchMode: 'IDLE' | 'DRAIN_AND_SWITCH';
  openTradeCount: number;
  accounts: Record<WalletRail, RailAccountState>;
  ledger: WalletLedgerEntry[];
}

const STORAGE_KEY = 'cnb_dual_rail_paper_wallet_v1';
let memoryFallback: DualRailWalletState | null = null;

export function formatRailAmount(rail: WalletRail, amount: number): string {
  const safe = Number.isFinite(amount) ? amount : 0;
  if (rail === 'GBP') {
    return `£${safe.toLocaleString('en-GB', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }
  return `₿${safe.toFixed(6)}`;
}

export function createInitialDualRailWallet(): DualRailWalletState {
  return {
    activeRail: 'GBP',
    pendingRail: null,
    switchMode: 'IDLE',
    openTradeCount: 0,
    accounts: {
      GBP: {
        rail: 'GBP',
        symbol: '£',
        balance: 10000.0,
        lockedCollateral: 0,
        realizedDailyPnl: 0,
        lifetimeDeposited: 10000.0,
        lifetimeBonusEarned: 0,
        lastBonusAmount: 0,
      },
      BTC: {
        rail: 'BTC',
        symbol: '₿',
        balance: 0.5,
        lockedCollateral: 0,
        realizedDailyPnl: 0,
        lifetimeDeposited: 0.5,
        lifetimeBonusEarned: 0,
        lastBonusAmount: 0,
      },
    },
    ledger: [],
  };
}

function appendEntry(
  ledger: WalletLedgerEntry[],
  entry: Omit<WalletLedgerEntry, 'id' | 'timestampIso'>
): WalletLedgerEntry[] {
  const next: WalletLedgerEntry = {
    ...entry,
    id: `wl_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    timestampIso: new Date().toISOString(),
  };
  return [next, ...ledger].slice(0, 60);
}

export function loadDualRailWallet(): DualRailWalletState {
  if (typeof localStorage === 'undefined') {
    return memoryFallback ?? createInitialDualRailWallet();
  }
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return createInitialDualRailWallet();
    const parsed = JSON.parse(raw) as DualRailWalletState;
    if (!parsed?.accounts?.GBP || !parsed?.accounts?.BTC) return createInitialDualRailWallet();
    return parsed;
  } catch {
    return createInitialDualRailWallet();
  }
}

export function saveDualRailWallet(state: DualRailWalletState): void {
  memoryFallback = state;
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // ignore quota errors
  }
}

export function depositToRail(
  state: DualRailWalletState,
  rail: WalletRail,
  amount: number
): DualRailWalletState {
  if (!Number.isFinite(amount) || amount <= 0) {
    throw new Error('Deposit amount must be a positive finite number.');
  }
  const acc = state.accounts[rail];
  const updatedAcc: RailAccountState = {
    ...acc,
    balance: Number((acc.balance + amount).toFixed(rail === 'GBP' ? 2 : 8)),
    lifetimeDeposited: Number((acc.lifetimeDeposited + amount).toFixed(rail === 'GBP' ? 2 : 8)),
  };
  const next: DualRailWalletState = {
    ...state,
    accounts: { ...state.accounts, [rail]: updatedAcc },
    ledger: appendEntry(state.ledger, {
      rail,
      kind: 'DEPOSIT',
      amount,
      note: `Internal paper vault deposit (${formatRailAmount(rail, amount)})`,
    }),
  };
  saveDualRailWallet(next);
  return next;
}

/**
 * Request graceful switch between GBP (£) and BTC (₿).
 * NEVER force-cancels open trades: if `openTradeCount > 0`, enters `DRAIN_AND_SWITCH`.
 */
export function requestRailSwitch(
  state: DualRailWalletState,
  targetRail: WalletRail,
  openTradeCount: number
): DualRailWalletState {
  const safeOpen = Math.max(0, Math.floor(openTradeCount));
  if (targetRail === state.activeRail && state.switchMode === 'IDLE') {
    return state;
  }
  if (targetRail === state.activeRail && state.switchMode === 'DRAIN_AND_SWITCH') {
    // Cancel pending switch back to current rail
    const cancelled: DualRailWalletState = {
      ...state,
      pendingRail: null,
      switchMode: 'IDLE',
      openTradeCount: safeOpen,
    };
    saveDualRailWallet(cancelled);
    return cancelled;
  }

  if (safeOpen > 0) {
    const draining: DualRailWalletState = {
      ...state,
      pendingRail: targetRail,
      switchMode: 'DRAIN_AND_SWITCH',
      openTradeCount: safeOpen,
      ledger: appendEntry(state.ledger, {
        rail: targetRail,
        kind: 'RAIL_SWITCH',
        amount: 0,
        note: `DRAIN_AND_SWITCH queued ${state.activeRail} → ${targetRail} (${safeOpen} open trade(s) finishing naturally)`,
      }),
    };
    saveDualRailWallet(draining);
    return draining;
  }

  const switched: DualRailWalletState = {
    ...state,
    activeRail: targetRail,
    pendingRail: null,
    switchMode: 'IDLE',
    openTradeCount: 0,
    ledger: appendEntry(state.ledger, {
      rail: targetRail,
      kind: 'RAIL_SWITCH',
      amount: 0,
      note: `Switched active rail ${state.activeRail} → ${targetRail} (0 open trades)`,
    }),
  };
  saveDualRailWallet(switched);
  return switched;
}

/**
 * Called as open trades settle naturally under RiskGuard. Completes a queued
 * `DRAIN_AND_SWITCH` automatically the instant `remainingOpenTrades === 0`.
 */
export function settleOpenTrades(
  state: DualRailWalletState,
  remainingOpenTrades: number
): DualRailWalletState {
  const safeOpen = Math.max(0, Math.floor(remainingOpenTrades));
  if (state.switchMode === 'DRAIN_AND_SWITCH' && state.pendingRail && safeOpen === 0) {
    const target = state.pendingRail;
    const completed: DualRailWalletState = {
      ...state,
      activeRail: target,
      pendingRail: null,
      switchMode: 'IDLE',
      openTradeCount: 0,
      ledger: appendEntry(state.ledger, {
        rail: target,
        kind: 'RAIL_SWITCH',
        amount: 0,
        note: `Completed DRAIN_AND_SWITCH ${state.activeRail} → ${target} after all open trades settled`,
      }),
    };
    saveDualRailWallet(completed);
    return completed;
  }
  const updated: DualRailWalletState = { ...state, openTradeCount: safeOpen };
  saveDualRailWallet(updated);
  return updated;
}

/**
 * End-of-day desk settlement: credits realized PnL and, when profitable (`dailyPnl > 0`),
 * awards the `+2.0%` next-day capital bonus from the Paper Vault.
 */
export function settleEndOfDayBonus(
  state: DualRailWalletState,
  dailyPnl: number
): { state: DualRailWalletState; bonusCredited: number } {
  const rail = state.activeRail;
  const acc = state.accounts[rail];
  const digits = rail === 'GBP' ? 2 : 8;
  const pnl = Number((Number.isFinite(dailyPnl) ? dailyPnl : 0).toFixed(digits));
  const afterPnl = Math.max(0, acc.balance + pnl);
  const bonusCredited = pnl > 0 ? Number((afterPnl * NEXT_DAY_WIN_BONUS_RATE).toFixed(digits)) : 0;
  const nextBalance = Number((afterPnl + bonusCredited).toFixed(digits));

  let ledger = appendEntry(state.ledger, {
    rail,
    kind: 'EOD_PNL',
    amount: pnl,
    note: `Desk EOD close PnL: ${pnl >= 0 ? '+' : ''}${formatRailAmount(rail, pnl)}`,
  });
  if (bonusCredited > 0) {
    ledger = appendEntry(ledger, {
      rail,
      kind: 'WIN_BONUS_2PCT',
      amount: bonusCredited,
      note: `+2.0% winning-desk next-day capital bonus (${formatRailAmount(rail, bonusCredited)})`,
    });
  }

  const next: DualRailWalletState = {
    ...state,
    accounts: {
      ...state.accounts,
      [rail]: {
        ...acc,
        balance: nextBalance,
        realizedDailyPnl: pnl,
        lifetimeBonusEarned: Number((acc.lifetimeBonusEarned + bonusCredited).toFixed(digits)),
        lastBonusAmount: bonusCredited,
      },
    },
    ledger,
  };
  saveDualRailWallet(next);
  return { state: next, bonusCredited };
}
