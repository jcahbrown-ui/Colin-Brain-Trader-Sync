/**
 * Single-Brain CHIEF Desk Manager & Lag-Free `2x` Desk Doubling (`1 -> 2 -> 4 -> 8 -> maxSafeDesks`).
 *
 * INVARIANTS:
 * - Strict Single-Brain CHIEF Mandate: at most 1 unlocked, Level >= 20, 75.0%-95.0% brain holds CHIEF.
 * - Zero Council voting and zero per-tick AI Portal calls.
 * - `2x` Desk Doubling respects device RAM ceiling (`maxSafeDesks`) and `RISK` + `CHIEF` collateral gating:
 *   unfunded desks are cleanly locked off rather than overspending collateral.
 */
import { FactoryBrainRecord, canBeChief } from '../factory/BrainLifecycleStore';
import { WalletRail } from '../wallet/DualRailPaperWallet';

export const MIN_COLLATERAL_PER_DESK: Readonly<Record<WalletRail, number>> = {
  GBP: 1000.0,
  BTC: 0.05,
};

export interface DeskAllocationSnapshot {
  requestedDesks: number;
  maxSafeDesks: number;
  fundedDesks: number;
  lockedUnfundedDesks: number;
  perDeskCollateral: number;
  chiefEligible: boolean;
  chiefBrainId: string | null;
  activeRail: WalletRail;
}

export function computeMaxSafeDesks(ramCeilingMb: number): number {
  // Conservative mobile-safe bound: 1 desk per ~192 MB ceiling, bounded [4, 32]
  return Math.max(4, Math.min(32, Math.floor(ramCeilingMb / 192) || 4));
}

/**
 * Lag-free `2x` Desk Doubling (`1 -> 2 -> 4 -> 8 -> maxSafeDesks`).
 */
export function doubleDeskCount(currentDesks: number, maxSafeDesks: number): number {
  const safeCurrent = Math.max(1, Math.floor(currentDesks));
  const cap = Math.max(1, Math.floor(maxSafeDesks));
  if (safeCurrent >= cap) return cap;
  return Math.min(cap, safeCurrent * 2);
}

/**
 * Evaluates `RISK` + `CHIEF` collateral gating across active desks.
 */
export function evaluateDeskAllocation(opts: {
  requestedDesks: number;
  ramCeilingMb: number;
  activeRail: WalletRail;
  availableBalance: number;
  chiefBrain: FactoryBrainRecord | null;
}): DeskAllocationSnapshot {
  const maxSafeDesks = computeMaxSafeDesks(opts.ramCeilingMb);
  const requestedDesks = Math.max(1, Math.min(maxSafeDesks, Math.floor(opts.requestedDesks)));
  const minPerDesk = MIN_COLLATERAL_PER_DESK[opts.activeRail];
  const chiefEligible = Boolean(opts.chiefBrain && canBeChief(opts.chiefBrain));

  const collateralCapDesks = Math.floor(Math.max(0, opts.availableBalance) / minPerDesk);
  // RISK locks unfunded desks; CHIEF must be eligible for desks to go live
  const fundedDesks = chiefEligible
    ? Math.max(0, Math.min(requestedDesks, collateralCapDesks))
    : 0;
  const lockedUnfundedDesks = Math.max(0, requestedDesks - fundedDesks);
  const digits = opts.activeRail === 'GBP' ? 2 : 6;
  const perDeskCollateral =
    fundedDesks > 0
      ? Number((Math.max(0, opts.availableBalance) / fundedDesks).toFixed(digits))
      : 0;

  return {
    requestedDesks,
    maxSafeDesks,
    fundedDesks,
    lockedUnfundedDesks,
    perDeskCollateral,
    chiefEligible,
    chiefBrainId: chiefEligible && opts.chiefBrain ? opts.chiefBrain.id : null,
    activeRail: opts.activeRail,
  };
}
