/**
 * Two-Stage Meta-Labeling Veto Filter (`MetaLabelFilter`).
 *
 * Stage 1: Primary MLP calibrated sigmoid p = 1/(1+e^-z) determines directional edge.
 * Stage 2: Secondary co-trained Logistic Meta-Labeler predicts whether the trade finishes
 *          net-positive after 2x fees inside min(24 bars / 01:59:00, meanStayBars, ouHalfLifeBars)
 *          under live VPIN toxicity, Shannon entropy, Hawkes cascade, and spread conditions.
 *          Vetoes weak or toxic signals (`metaProbability < 0.55` -> FLAT).
 */
import { MatrixSnapshot } from '../quant/types';
import { sigmoid } from './ColinMlpEngine';

export const HARD_MAX_HOLD_BARS = 24; // 24 x 5m = 2h hard horizon (< 01:59:00)
export const META_APPROVAL_THRESHOLD = 0.55;

export interface MetaDecision {
  direction: 'LONG' | 'SHORT' | 'FLAT';
  primaryProb: number;
  metaProbability: number;
  effectiveHorizonBars: number;
  vetoed: boolean;
  vetoReason: string | null;
}

export interface SerializedMetaLabeler {
  weights: number[];
  bias: number;
}

export class MetaLabelFilter {
  // 8 meta-features: [|edge|, vpin, shannonEntropy, hawkesIntensity, jumpRatio, spreadBps/20, pCrisis, kalmanSnr/10]
  public readonly weights = new Float32Array([2.4, -1.25, -0.75, -0.55, -0.7, -0.6, -1.0, 0.65]);
  public bias = 1.05;
  private readonly x = new Float32Array(8);

  public evaluate(
    primaryProb: number,
    snap: MatrixSnapshot,
    spreadBps: number,
    roundTrip2xBps: number,
    edgeThreshold = 0.08
  ): MetaDecision {
    const absEdge = Math.abs(primaryProb - 0.5);
    const effectiveHorizonBars = Math.max(
      2,
      Math.min(
        HARD_MAX_HOLD_BARS,
        Math.round(Math.min(snap.meanStayBars || HARD_MAX_HOLD_BARS, snap.ouHalfLifeBars || HARD_MAX_HOLD_BARS))
      )
    );

    if (absEdge < edgeThreshold) {
      return {
        direction: 'FLAT',
        primaryProb,
        metaProbability: 0,
        effectiveHorizonBars,
        vetoed: true,
        vetoReason: 'Primary directional edge below entry threshold.',
      };
    }

    // Hard spread liquidity circuit breaker
    if (spreadBps > Math.max(25, roundTrip2xBps * 6)) {
      return {
        direction: 'FLAT',
        primaryProb,
        metaProbability: 0,
        effectiveHorizonBars,
        vetoed: true,
        vetoReason: `Spread circuit breaker (${spreadBps.toFixed(1)} bps).`,
      };
    }

    this.x[0] = Math.min(1, absEdge * 2);
    this.x[1] = snap.vpin;
    this.x[2] = snap.shannonEntropy;
    this.x[3] = Math.min(2, snap.hawkesIntensity / 2);
    this.x[4] = snap.jumpRatio;
    this.x[5] = Math.min(2, spreadBps / 20);
    this.x[6] = snap.pCrisis;
    this.x[7] = Math.min(2, snap.kalmanSnr / 10);

    let z = this.bias;
    for (let i = 0; i < 8; i++) z += this.weights[i] * this.x[i];
    const metaProbability = sigmoid(z);

    if (snap.hawkesCascadeAlert && metaProbability < 0.72) {
      return {
        direction: 'FLAT',
        primaryProb,
        metaProbability,
        effectiveHorizonBars,
        vetoed: true,
        vetoReason: 'HAWKES_CASCADE_ALERT veto.',
      };
    }

    if (metaProbability < META_APPROVAL_THRESHOLD) {
      return {
        direction: 'FLAT',
        primaryProb,
        metaProbability,
        effectiveHorizonBars,
        vetoed: true,
        vetoReason: `Meta-labeler veto (${(metaProbability * 100).toFixed(1)}% < 55.0%).`,
      };
    }

    return {
      direction: primaryProb >= 0.5 ? 'LONG' : 'SHORT',
      primaryProb,
      metaProbability,
      effectiveHorizonBars,
      vetoed: false,
      vetoReason: null,
    };
  }

  public trainStep(
    primaryProb: number,
    snap: MatrixSnapshot,
    spreadBps: number,
    wonAfter2xFees: boolean,
    lr = 0.015
  ): void {
    this.x[0] = Math.min(1, Math.abs(primaryProb - 0.5) * 2);
    this.x[1] = snap.vpin;
    this.x[2] = snap.shannonEntropy;
    this.x[3] = Math.min(2, snap.hawkesIntensity / 2);
    this.x[4] = snap.jumpRatio;
    this.x[5] = Math.min(2, spreadBps / 20);
    this.x[6] = snap.pCrisis;
    this.x[7] = Math.min(2, snap.kalmanSnr / 10);

    let z = this.bias;
    for (let i = 0; i < 8; i++) z += this.weights[i] * this.x[i];
    const pred = sigmoid(z);
    const y = wonAfter2xFees ? 1 : 0;
    const err = pred - y;
    for (let i = 0; i < 8; i++) {
      this.weights[i] -= lr * (err * this.x[i] + 1e-4 * this.weights[i]);
    }
    this.bias -= lr * err;
  }

  public serialize(): SerializedMetaLabeler {
    return { weights: Array.from(this.weights), bias: this.bias };
  }

  public static deserialize(s: SerializedMetaLabeler): MetaLabelFilter {
    const f = new MetaLabelFilter();
    f.weights.set(s.weights);
    f.bias = s.bias;
    return f;
  }
}
