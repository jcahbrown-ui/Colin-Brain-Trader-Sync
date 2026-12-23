/**
 * Asymmetric Huber / Sortino Loss (2.5x downside & CRISIS_SPIKE penalty)
 * + Cornish-Fisher Quarter-Kelly (0.25x) Skew/Kurtosis-Adjusted CVaR Position Sizer.
 */
import { RegimeClusterId } from '../quant/types';

export const DOWNSIDE_CRISIS_MULTIPLIER = 2.5;
export const QUARTER_KELLY_FRACTION = 0.25;

/**
 * Returns { loss, dLogit } for one training sample where `targetReturn` is the
 * realized net post-fee forward return (sign/magnitude) and `predLogit` is the
 * MLP output logit. Downside drawdowns and CRISIS_SPIKE errors receive a 2.5x penalty.
 */
export function computeAsymmetricSortinoLoss(
  predLogit: number,
  targetReturn: number,
  regimeId: RegimeClusterId,
  huberDelta = 0.5
): { loss: number; dLogit: number } {
  // Scale return into [-2, +2] target logit band
  const targetScaled = Math.max(-2, Math.min(2, targetReturn * 85));
  const err = predLogit - targetScaled;
  const absErr = Math.abs(err);

  // Huber core
  let baseLoss: number;
  let baseGrad: number;
  if (absErr <= huberDelta) {
    baseLoss = 0.5 * err * err;
    baseGrad = err;
  } else {
    baseLoss = huberDelta * (absErr - 0.5 * huberDelta);
    baseGrad = huberDelta * (err >= 0 ? 1 : -1);
  }

  // Asymmetric Sortino/crisis weighting: 2.5x when wrong on downside or in CRISIS_SPIKE
  const isDownsideError =
    (targetReturn < 0 && predLogit > targetScaled) || (regimeId === 2 && absErr > 0.15);
  const weight = isDownsideError ? DOWNSIDE_CRISIS_MULTIPLIER : 1.0;

  return {
    loss: weight * baseLoss,
    dLogit: weight * baseGrad,
  };
}

export interface SizingResult {
  positionFraction: number;
  quarterKellyRaw: number;
  cornishFisherCvarPct: number;
}

/**
 * Quarter-Kelly (0.25x) position sizing tempered by Cornish-Fisher
 * skewness & excess-kurtosis adjusted CVaR at 95% confidence.
 */
export function computeCornishFisherQuarterKelly(opts: {
  winProb: number;
  payoffRatio: number;
  volPerBar: number;
  skewness: number;
  excessKurtosis: number;
  maxPosition?: number;
}): SizingResult {
  const p = Math.max(0.01, Math.min(0.99, opts.winProb));
  const b = Math.max(0.25, Math.min(5.0, opts.payoffRatio));
  const q = 1 - p;

  const fullKelly = (p * b - q) / b;
  const quarterKellyRaw = Math.max(0, fullKelly * QUARTER_KELLY_FRACTION);

  // Cornish-Fisher expansion at z_alpha = -1.64485 (5% left tail)
  const z = -1.64485;
  const s = Math.max(-4, Math.min(4, opts.skewness));
  const k = Math.max(-1, Math.min(15, opts.excessKurtosis));
  const zCf =
    z +
    ((z * z - 1) / 6) * s +
    ((z * z * z - 3 * z) / 24) * k -
    ((2 * z * z * z - 5 * z) / 36) * s * s;

  const sigma = Math.max(0.001, opts.volPerBar);
  // Tail CVaR estimate in % terms
  const cvarFrac = Math.min(0.35, Math.max(0.002, Math.abs(zCf) * sigma * 1.25));
  const cornishFisherCvarPct = Number((cvarFrac * 100).toFixed(2));

  // Temper Quarter-Kelly when tail CVaR exceeds 2.5%
  const tailDamp = Math.min(1.0, 0.025 / Math.max(cvarFrac, 0.005));
  const maxPos = opts.maxPosition ?? 1.0;
  const positionFraction = Number(
    Math.max(0, Math.min(maxPos, quarterKellyRaw * tailDamp)).toFixed(4)
  );

  return {
    positionFraction,
    quarterKellyRaw: Number(quarterKellyRaw.toFixed(4)),
    cornishFisherCvarPct,
  };
}
