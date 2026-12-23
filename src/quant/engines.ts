/**
 * Complete 16-Engine Custom Quantitative Mathematical Matrix.
 *
 * Every engine executes causally bar-by-bar against `CausalRingBuffer` in O(1) or
 * fixed-small-window time using pre-allocated typed arrays (zero heap allocation
 * per bar in hot loops).
 */
import { CausalRingBuffer } from '../buffer/CausalRingBuffer';
import { MatrixSnapshot, RegimeClusterId, RegimeClusterLabel, SessionPhaseLabel } from './types';

const EPS = 1e-12;
const LN2 = Math.LN2;
const TWO_PI = Math.PI * 2;

// ---------------------------------------------------------------------------
// Engine 1: 1D Kalman State-Space Filter (level, velocity, innovation Z, SNR)
// ---------------------------------------------------------------------------
export class KalmanDenoiser {
  public level = 0;
  public velocity = 0;
  public innovationZ = 0;
  public snr = 1;

  private initialized = false;
  private p00 = 1;
  private p01 = 0;
  private p10 = 0;
  private p11 = 1;
  private readonly qLevel = 1e-4;
  private readonly qVel = 1e-5;
  private readonly rMeas = 8e-4;
  private innovVarEma = 1e-6;
  private sigVarEma = 1e-6;

  public reset(): void {
    this.initialized = false;
    this.level = 0;
    this.velocity = 0;
    this.innovationZ = 0;
    this.snr = 1;
    this.p00 = 1;
    this.p01 = 0;
    this.p10 = 0;
    this.p11 = 1;
    this.innovVarEma = 1e-6;
    this.sigVarEma = 1e-6;
  }

  public update(buf: CausalRingBuffer): void {
    const price = buf.closeAt(0);
    if (price <= 0) return;
    if (!this.initialized) {
      this.level = price;
      this.velocity = 0;
      this.innovationZ = 0;
      this.snr = 1;
      this.initialized = true;
      return;
    }

    // Predict
    const predLevel = this.level + this.velocity;
    const predVel = this.velocity * 0.96;
    const pp00 = this.p00 + this.p01 + this.p10 + this.p11 + this.qLevel;
    const pp01 = this.p01 + this.p11;
    const pp10 = this.p10 + this.p11;
    const pp11 = this.p11 + this.qVel;

    // Update
    const innov = price - predLevel;
    const relR = this.rMeas * price * price * 0.01 + EPS;
    const s = pp00 + relR;
    const k0 = pp00 / s;
    const k1 = pp10 / s;

    this.level = predLevel + k0 * innov;
    this.velocity = predVel + k1 * innov;
    this.p00 = (1 - k0) * pp00;
    this.p01 = (1 - k0) * pp01;
    this.p10 = pp10 - k1 * pp00;
    this.p11 = pp11 - k1 * pp01;

    const normInnov = innov / Math.sqrt(Math.max(s, EPS));
    this.innovationZ = Math.max(-6, Math.min(6, normInnov));

    const sigSq = this.velocity * this.velocity;
    const noiSq = innov * innov;
    this.sigVarEma = 0.92 * this.sigVarEma + 0.08 * sigSq;
    this.innovVarEma = 0.92 * this.innovVarEma + 0.08 * noiSq;
    this.snr = Math.min(20, this.sigVarEma / Math.max(this.innovVarEma, EPS) * 10);
  }
}

// ---------------------------------------------------------------------------
// Engine 2: Gram-Schmidt Causal Orthogonalizer (ret_1, ret_3, ret_6, ret_12)
// ---------------------------------------------------------------------------
export class FeatureOrthogonalizer {
  public o1 = 0;
  public o3 = 0;
  public o6 = 0;
  public o12 = 0;

  // Exponential cross-covariances for online O(1) Gram-Schmidt projection
  private v1 = 1e-6;
  private v3 = 1e-6;
  private v6 = 1e-6;
  private c31 = 0;
  private c61 = 0;
  private c63 = 0;
  private c121 = 0;
  private c123 = 0;
  private c126 = 0;

  public reset(): void {
    this.o1 = 0;
    this.o3 = 0;
    this.o6 = 0;
    this.o12 = 0;
    this.v1 = 1e-6;
    this.v3 = 1e-6;
    this.v6 = 1e-6;
    this.c31 = 0;
    this.c61 = 0;
    this.c63 = 0;
    this.c121 = 0;
    this.c123 = 0;
    this.c126 = 0;
  }

  public update(buf: CausalRingBuffer): void {
    const c0 = buf.closeAt(0);
    if (c0 <= 0) return;
    const c1 = buf.closeAt(1) || c0;
    const c3 = buf.closeAt(3) || c0;
    const c6 = buf.closeAt(6) || c0;
    const c12 = buf.closeAt(12) || c0;

    const r1 = Math.log(c0 / c1);
    const r3 = Math.log(c0 / c3);
    const r6 = Math.log(c0 / c6);
    const r12 = Math.log(c0 / c12);

    const a = 0.04;
    const b = 1 - a;

    // Step 1: q1 = r1
    this.o1 = r1;
    this.v1 = b * this.v1 + a * r1 * r1;

    // Step 2: q3 = r3 - proj(r3, q1)
    const p31 = this.c31 / Math.max(this.v1, EPS);
    const q3 = r3 - p31 * this.o1;
    this.c31 = b * this.c31 + a * r3 * this.o1;
    this.v3 = b * this.v3 + a * q3 * q3;
    this.o3 = q3;

    // Step 3: q6 = r6 - proj(r6, q1) - proj(r6, q3)
    const p61 = this.c61 / Math.max(this.v1, EPS);
    const p63 = this.c63 / Math.max(this.v3, EPS);
    const q6 = r6 - p61 * this.o1 - p63 * q3;
    this.c61 = b * this.c61 + a * r6 * this.o1;
    this.c63 = b * this.c63 + a * r6 * q3;
    this.v6 = b * this.v6 + a * q6 * q6;
    this.o6 = q6;

    // Step 4: q12 = r12 - proj on q1, q3, q6
    const p121 = this.c121 / Math.max(this.v1, EPS);
    const p123 = this.c123 / Math.max(this.v3, EPS);
    const p126 = this.c126 / Math.max(this.v6, EPS);
    const q12 = r12 - p121 * this.o1 - p123 * q3 - p126 * q6;
    this.c121 = b * this.c121 + a * r12 * this.o1;
    this.c123 = b * this.c123 + a * r12 * q3;
    this.c126 = b * this.c126 + a * r12 * q6;
    this.o12 = q12;
  }
}

// ---------------------------------------------------------------------------
// Engine 3: Order-Flow Imbalance & Amihud Illiquidity
// ---------------------------------------------------------------------------
export class OrderFlowImbalanceEngine {
  public ofi = 0;
  public amihud = 0;
  private ofiEma = 0;
  private amihudEma = 0;
  private lastTickDir = 1;

  public reset(): void {
    this.ofi = 0;
    this.amihud = 0;
    this.ofiEma = 0;
    this.amihudEma = 0;
    this.lastTickDir = 1;
  }

  public update(buf: CausalRingBuffer): void {
    const c0 = buf.closeAt(0);
    const c1 = buf.closeAt(1) || c0;
    const h = buf.highAt(0);
    const l = buf.lowAt(0);
    const v = buf.volumeAt(0);
    const range = Math.max(h - l, c0 * 1e-6);

    const dc = c0 - c1;
    const dir = dc > 0 ? 1 : dc < 0 ? -1 : this.lastTickDir;
    this.lastTickDir = dir;

    const closeLoc = ((c0 - l) / range) * 2 - 1; // [-1, +1]
    const barOfi = Math.max(-1, Math.min(1, 0.55 * closeLoc + 0.45 * dir));
    this.ofiEma = 0.85 * this.ofiEma + 0.15 * barOfi;
    this.ofi = this.ofiEma;

    const absRet = Math.abs(c1 > 0 ? Math.log(c0 / c1) : 0);
    const dollarVol = Math.max(c0 * Math.max(v, 1), 1);
    const rawAmihud = (absRet / dollarVol) * 1e9; // scaled for float precision
    this.amihudEma = 0.9 * this.amihudEma + 0.1 * Math.min(100, rawAmihud);
    this.amihud = this.amihudEma;
  }
}

// ---------------------------------------------------------------------------
// Engine 4: VPIN Flow Toxicity & Roll Effective Spread
// ---------------------------------------------------------------------------
export class VpinToxicityEngine {
  public vpin = 0.25;
  public rollSpreadBps = 1.0;

  private buyVolEma = 1;
  private sellVolEma = 1;
  private covDp = 0;
  private prevDp = 0;
  private meanDp = 0;

  public reset(): void {
    this.vpin = 0.25;
    this.rollSpreadBps = 1.0;
    this.buyVolEma = 1;
    this.sellVolEma = 1;
    this.covDp = 0;
    this.prevDp = 0;
    this.meanDp = 0;
  }

  public update(buf: CausalRingBuffer): void {
    const c0 = buf.closeAt(0);
    const c1 = buf.closeAt(1) || c0;
    const h = buf.highAt(0);
    const l = buf.lowAt(0);
    const v = Math.max(buf.volumeAt(0), 1);
    const range = Math.max(h - l, c0 * 1e-6);

    const buyFrac = Math.max(0, Math.min(1, (c0 - l) / range));
    const buyV = v * buyFrac;
    const sellV = v * (1 - buyFrac);
    this.buyVolEma = 0.92 * this.buyVolEma + 0.08 * buyV;
    this.sellVolEma = 0.92 * this.sellVolEma + 0.08 * sellV;
    const denom = this.buyVolEma + this.sellVolEma;
    this.vpin = denom > EPS ? Math.abs(this.buyVolEma - this.sellVolEma) / denom : 0;

    // Roll serial-covariance effective spread: 2 * sqrt(max(0, -Cov(dp_t, dp_{t-1})))
    const dp = c0 - c1;
    this.meanDp = 0.95 * this.meanDp + 0.05 * dp;
    const d0 = dp - this.meanDp;
    this.covDp = 0.92 * this.covDp + 0.08 * (d0 * this.prevDp);
    this.prevDp = d0;
    const rollDollar = this.covDp < 0 ? 2 * Math.sqrt(-this.covDp) : 0;
    this.rollSpreadBps = Math.min(250, c0 > 0 ? (rollDollar / c0) * 10000 : 0);
  }
}

// ---------------------------------------------------------------------------
// Engine 5: K-Means (k = 3) Deterministic Regime Clusterer
// ---------------------------------------------------------------------------
export class RegimeClusterer {
  public clusterId: RegimeClusterId = 0;
  public clusterLabel: RegimeClusterLabel = 'CLUSTER_0_LOW_VOL_TREND';
  public vol12 = 0.005;
  public vol36 = 0.006;

  private readonly cVol12 = new Float32Array([0.003, 0.011, 0.028]);
  private readonly cVol36 = new Float32Array([0.004, 0.012, 0.024]);
  private readonly cKVel = new Float32Array([0.0008, 0.002, 0.006]);
  private readonly cSpread = new Float32Array([1.5, 4.5, 14.0]);

  public reset(): void {
    this.clusterId = 0;
    this.clusterLabel = 'CLUSTER_0_LOW_VOL_TREND';
    this.vol12 = 0.005;
    this.vol36 = 0.006;
    this.cVol12.set([0.003, 0.011, 0.028]);
    this.cVol36.set([0.004, 0.012, 0.024]);
    this.cKVel.set([0.0008, 0.002, 0.006]);
    this.cSpread.set([1.5, 4.5, 14.0]);
  }

  public update(buf: CausalRingBuffer, absKalmanVel: number): void {
    const n = buf.count;
    const w12 = Math.min(12, Math.max(2, n - 1));
    const w36 = Math.min(36, Math.max(2, n - 1));

    let s1 = 0;
    let s2 = 0;
    for (let i = 0; i < w36; i++) {
      const r = buf.logReturnAt(i);
      const r2 = r * r;
      if (i < w12) s1 += r2;
      s2 += r2;
    }
    this.vol12 = Math.sqrt(s1 / w12);
    this.vol36 = Math.sqrt(s2 / w36);
    const spread = buf.spreadBpsAt(0);
    const normVel = buf.closeAt(0) > 0 ? absKalmanVel / buf.closeAt(0) : 0;

    // 4-iteration deterministic assignment + soft online centroid update
    let bestK: RegimeClusterId = 0;
    for (let iter = 0; iter < 4; iter++) {
      let bestDist = Infinity;
      for (let k = 0; k < 3; k++) {
        const dv12 = (this.vol12 - this.cVol12[k]) * 120;
        const dv36 = (this.vol36 - this.cVol36[k]) * 120;
        const dvel = (normVel - this.cKVel[k]) * 250;
        const dsp = (spread - this.cSpread[k]) * 0.25;
        const dist = dv12 * dv12 + dv36 * dv36 + dvel * dvel + dsp * dsp;
        if (dist < bestDist) {
          bestDist = dist;
          bestK = k as RegimeClusterId;
        }
      }
      const lr = iter === 3 ? 0.012 : 0.004;
      this.cVol12[bestK] = (1 - lr) * this.cVol12[bestK] + lr * Math.min(0.15, this.vol12);
      this.cVol36[bestK] = (1 - lr) * this.cVol36[bestK] + lr * Math.min(0.15, this.vol36);
      this.cKVel[bestK] = (1 - lr) * this.cKVel[bestK] + lr * Math.min(0.05, normVel);
      this.cSpread[bestK] = (1 - lr) * this.cSpread[bestK] + lr * Math.min(60, spread);
    }

    // Keep centroid ordering monotonic by vol12 so cluster semantics never swap
    const order = [0, 1, 2].sort((a, b) => this.cVol12[a] - this.cVol12[b]);
    const semanticIdx = order.indexOf(bestK) as RegimeClusterId;
    this.clusterId = semanticIdx;
    this.clusterLabel =
      semanticIdx === 0
        ? 'CLUSTER_0_LOW_VOL_TREND'
        : semanticIdx === 1
        ? 'CLUSTER_1_HIGH_VOL_CHOP'
        : 'CLUSTER_2_CRISIS_SPIKE';
  }
}

// ---------------------------------------------------------------------------
// Engine 6: GARCH(1,1) & Yang-Zhang Volatility
// ---------------------------------------------------------------------------
export class GarchVolatilityEngine {
  public garchVol = 0.006;
  public yangZhangVol = 0.006;

  private sigma2 = 3.6e-5;
  private prevRet = 0;
  private readonly omega = 1e-6;
  private readonly alpha = 0.09;
  private readonly beta = 0.88;
  private parkinsonEma = 3.6e-5;
  private ocEma = 1e-6;
  private rsEma = 3.6e-5;

  public reset(): void {
    this.garchVol = 0.006;
    this.yangZhangVol = 0.006;
    this.sigma2 = 3.6e-5;
    this.prevRet = 0;
    this.parkinsonEma = 3.6e-5;
    this.ocEma = 1e-6;
    this.rsEma = 3.6e-5;
  }

  public update(buf: CausalRingBuffer): void {
    const r = buf.logReturnAt(0);
    this.sigma2 = Math.min(
      0.04,
      Math.max(1e-8, this.omega + this.alpha * this.prevRet * this.prevRet + this.beta * this.sigma2)
    );
    this.prevRet = r;
    this.garchVol = Math.sqrt(this.sigma2);

    // Yang-Zhang OHLC range estimator (EMA smoothed, zero allocation)
    const o = buf.openAt(0);
    const h = buf.highAt(0);
    const l = buf.lowAt(0);
    const c = buf.closeAt(0);
    const prevC = buf.closeAt(1) || o;
    if (o > 0 && h >= l && l > 0 && c > 0 && prevC > 0) {
      const u = Math.log(h / o);
      const d = Math.log(l / o);
      const co = Math.log(c / o);
      const oc = Math.log(o / prevC);
      const rs = Math.max(0, u * (u - co) + d * (d - co));
      const hl = Math.log(h / l);
      const park = (hl * hl) / (4 * LN2);
      this.ocEma = 0.9 * this.ocEma + 0.1 * oc * oc;
      this.rsEma = 0.9 * this.rsEma + 0.1 * rs;
      this.parkinsonEma = 0.9 * this.parkinsonEma + 0.1 * park;
      const k = 0.34 / (1.34 + 21 / 19);
      const yzVar = this.ocEma + k * this.parkinsonEma + (1 - k) * this.rsEma;
      this.yangZhangVol = Math.sqrt(Math.max(1e-8, yzVar));
    }
  }
}

// ---------------------------------------------------------------------------
// Engine 7: 3x3 Markov Transition Matrix & Viterbi HMM
// ---------------------------------------------------------------------------
export class MarkovRegimeEngine {
  public pBull = 0.5;
  public pChop = 0.35;
  public pCrisis = 0.15;
  public meanStayBars = 6.0;

  // 3x3 smoothed transition counts
  private readonly counts = new Float32Array([
    8, 1.5, 0.5,
    1.5, 7, 1.5,
    0.5, 2.0, 5.5,
  ]);
  private prevState: RegimeClusterId = 0;

  public reset(): void {
    this.counts.set([8, 1.5, 0.5, 1.5, 7, 1.5, 0.5, 2.0, 5.5]);
    this.prevState = 0;
    this.pBull = 0.5;
    this.pChop = 0.35;
    this.pCrisis = 0.15;
    this.meanStayBars = 6.0;
  }

  public update(state: RegimeClusterId): void {
    const rowOff = this.prevState * 3;
    // Light decay keeps matrix responsive across eras
    for (let j = 0; j < 3; j++) this.counts[rowOff + j] *= 0.992;
    this.counts[rowOff + state] += 1.0;

    const rOff = state * 3;
    const sum = this.counts[rOff] + this.counts[rOff + 1] + this.counts[rOff + 2];
    const p0 = this.counts[rOff] / sum;
    const p1 = this.counts[rOff + 1] / sum;
    const p2 = this.counts[rOff + 2] / sum;

    // One-step Viterbi-smoothed belief propagation
    this.pBull = 0.65 * this.pBull + 0.35 * p0;
    this.pChop = 0.65 * this.pChop + 0.35 * p1;
    this.pCrisis = 0.65 * this.pCrisis + 0.35 * p2;
    const norm = this.pBull + this.pChop + this.pCrisis;
    this.pBull /= norm;
    this.pChop /= norm;
    this.pCrisis /= norm;

    const pii = Math.min(0.98, Math.max(0.05, this.counts[rOff + state] / sum));
    this.meanStayBars = Math.min(60, 1 / (1 - pii));
    this.prevState = state;
  }
}

// ---------------------------------------------------------------------------
// Engine 8: 1D Hawkes Self-Exciting Point Process
// ---------------------------------------------------------------------------
export class HawkesCascadeDetector {
  public intensity = 0.1;
  public alert = false;

  private readonly mu = 0.08;
  private readonly alpha = 0.65;
  private readonly decay = Math.exp(-0.28);
  private rState = 0;

  public reset(): void {
    this.intensity = this.mu;
    this.alert = false;
    this.rState = 0;
  }

  public update(buf: CausalRingBuffer, garchVol: number): void {
    const absR = Math.abs(buf.logReturnAt(0));
    const shock = absR > Math.max(0.004, garchVol * 2.1) ? 1.0 : 0.0;
    this.rState = this.decay * this.rState + shock;
    this.intensity = Math.min(10, this.mu + this.alpha * this.rState);
    this.alert = this.intensity >= 1.25;
  }
}

// ---------------------------------------------------------------------------
// Engine 9: Barndorff-Nielsen & Shephard Jump-Diffusion Detector
// ---------------------------------------------------------------------------
export class JumpDiffusionDetector {
  public realizedVariance = 0;
  public bipowerVariation = 0;
  public jumpRatio = 0;
  public jumpDetected = false;

  private static readonly MU1_INV2 = Math.PI * 0.5; // 1 / E[|Z|]^2

  public reset(): void {
    this.realizedVariance = 0;
    this.bipowerVariation = 0;
    this.jumpRatio = 0;
    this.jumpDetected = false;
  }

  public update(buf: CausalRingBuffer): void {
    const w = Math.min(20, buf.count - 2);
    if (w < 4) return;
    let rv = 0;
    let bv = 0;
    for (let i = 0; i < w; i++) {
      const r0 = buf.logReturnAt(i);
      const r1 = buf.logReturnAt(i + 1);
      rv += r0 * r0;
      bv += Math.abs(r0) * Math.abs(r1);
    }
    this.realizedVariance = rv;
    this.bipowerVariation = JumpDiffusionDetector.MU1_INV2 * bv;
    this.jumpRatio = rv > EPS ? Math.max(0, (rv - this.bipowerVariation) / rv) : 0;
    this.jumpDetected = this.jumpRatio > 0.35;
  }
}

// ---------------------------------------------------------------------------
// Engine 10: Hurst Exponent (R/S) & Ornstein-Uhlenbeck Half-Life
// ---------------------------------------------------------------------------
export class FractalPersistenceEngine {
  public hurst = 0.5;
  public ouHalfLifeBars = 12.0;
  private readonly devs = new Float32Array(64);

  public reset(): void {
    this.hurst = 0.5;
    this.ouHalfLifeBars = 12.0;
  }

  public update(buf: CausalRingBuffer): void {
    const w = Math.min(48, buf.count - 1);
    if (w < 16) return;

    let mean = 0;
    for (let i = 0; i < w; i++) mean += buf.logReturnAt(i);
    mean /= w;

    let cum = 0;
    let maxC = -Infinity;
    let minC = Infinity;
    let varSum = 0;
    for (let i = w - 1; i >= 0; i--) {
      const d = buf.logReturnAt(i) - mean;
      cum += d;
      if (cum > maxC) maxC = cum;
      if (cum < minC) minC = cum;
      varSum += d * d;
      this.devs[i] = buf.closeAt(i);
    }
    const std = Math.sqrt(varSum / w);
    const rs = std > EPS ? (maxC - minC) / std : 1;
    const rawH = rs > 1 ? Math.log(rs) / Math.log(w) : 0.45;
    this.hurst = Math.max(0.15, Math.min(0.92, rawH));

    // AR(1) / OU half-life estimate over close series: x_t = c + phi * x_{t-1}
    let sx = 0;
    let sy = 0;
    const n = w - 1;
    for (let i = 0; i < n; i++) {
      sy += this.devs[i];
      sx += this.devs[i + 1];
    }
    const mx = sx / n;
    const my = sy / n;
    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      const dx = this.devs[i + 1] - mx;
      num += dx * (this.devs[i] - my);
      den += dx * dx;
    }
    const phi = den > EPS ? Math.max(0.05, Math.min(0.985, num / den)) : 0.94;
    this.ouHalfLifeBars = Math.min(120, Math.max(1, -LN2 / Math.log(phi)));
  }
}

// ---------------------------------------------------------------------------
// Engine 11: Dominant-Cycle Spectral Analyzer (Causal Goertzel/DFT)
// ---------------------------------------------------------------------------
export class SpectralCycleEngine {
  public dominantPower = 0;
  public phase = 0;

  private static readonly PERIODS = [8, 12, 18, 24, 36];

  public reset(): void {
    this.dominantPower = 0;
    this.phase = 0;
  }

  public update(buf: CausalRingBuffer): void {
    const n = Math.min(48, buf.count - 1);
    if (n < 16) return;
    let totalEnergy = EPS;
    for (let i = 0; i < n; i++) {
      const r = buf.logReturnAt(i);
      totalEnergy += r * r;
    }

    let bestPwr = 0;
    let bestPhase = 0;
    for (let pIdx = 0; pIdx < SpectralCycleEngine.PERIODS.length; pIdx++) {
      const omega = TWO_PI / SpectralCycleEngine.PERIODS[pIdx];
      const coeff = 2 * Math.cos(omega);
      let sPrev = 0;
      let sPrev2 = 0;
      for (let i = n - 1; i >= 0; i--) {
        const s = buf.logReturnAt(i) + coeff * sPrev - sPrev2;
        sPrev2 = sPrev;
        sPrev = s;
      }
      const re = sPrev - sPrev2 * Math.cos(omega);
      const im = sPrev2 * Math.sin(omega);
      const power = (re * re + im * im) / (n * totalEnergy);
      if (power > bestPwr) {
        bestPwr = power;
        bestPhase = Math.atan2(im, re);
      }
    }
    this.dominantPower = Math.min(1, bestPwr);
    this.phase = bestPhase;
  }
}

// ---------------------------------------------------------------------------
// Engine 12: Rolling Shannon & Permutation Entropy
// ---------------------------------------------------------------------------
export class ShannonEntropyEngine {
  public shannonEntropy = 1.0;
  public permutationEntropy = 0.8;
  private readonly bins = new Int32Array(8);
  private readonly perm = new Int32Array(6);

  public reset(): void {
    this.shannonEntropy = 1.0;
    this.permutationEntropy = 0.8;
  }

  public update(buf: CausalRingBuffer): void {
    const w = Math.min(32, buf.count - 3);
    if (w < 8) return;
    this.bins.fill(0);
    this.perm.fill(0);

    for (let i = 0; i < w; i++) {
      const r = buf.logReturnAt(i);
      const b = Math.max(0, Math.min(7, Math.floor((r / 0.025 + 1) * 4)));
      this.bins[b] += 1;

      // 3-element ordinal pattern permutation entropy
      const a = buf.closeAt(i + 2);
      const m = buf.closeAt(i + 1);
      const c = buf.closeAt(i);
      let code = 0;
      if (a <= m && m <= c) code = 0;
      else if (a <= c && c <= m) code = 1;
      else if (m <= a && a <= c) code = 2;
      else if (m <= c && c <= a) code = 3;
      else if (c <= a && a <= m) code = 4;
      else code = 5;
      this.perm[code] += 1;
    }

    let h = 0;
    for (let b = 0; b < 8; b++) {
      if (this.bins[b] > 0) {
        const p = this.bins[b] / w;
        h -= p * Math.log2(p);
      }
    }
    this.shannonEntropy = h / 3; // normalized [0, 1]

    let hp = 0;
    for (let pIdx = 0; pIdx < 6; pIdx++) {
      if (this.perm[pIdx] > 0) {
        const p = this.perm[pIdx] / w;
        hp -= p * Math.log2(p);
      }
    }
    this.permutationEntropy = hp / Math.log2(6);
  }
}

// ---------------------------------------------------------------------------
// Engine 13: Cross-Asset Engle DCC Dynamic Conditional Correlation
// ---------------------------------------------------------------------------
export class CrossAssetDccEngine {
  public dcc = 0.0;
  public leadLagZ = 0.0;
  public tailContagionScore = 0.0;

  private vX = 1e-5;
  private vY = 1e-5;
  private qXX = 1;
  private qYY = 1;
  private qXY = 0;
  private prevRefRet = 0;
  private leadCov = 0;

  public reset(): void {
    this.dcc = 0;
    this.leadLagZ = 0;
    this.tailContagionScore = 0;
    this.vX = 1e-5;
    this.vY = 1e-5;
    this.qXX = 1;
    this.qYY = 1;
    this.qXY = 0;
    this.prevRefRet = 0;
    this.leadCov = 0;
  }

  public update(primaryRet: number, referenceRet: number): void {
    this.vX = 0.94 * this.vX + 0.06 * primaryRet * primaryRet;
    this.vY = 0.94 * this.vY + 0.06 * referenceRet * referenceRet;
    const zX = Math.max(-5, Math.min(5, primaryRet / Math.sqrt(Math.max(this.vX, EPS))));
    const zY = Math.max(-5, Math.min(5, referenceRet / Math.sqrt(Math.max(this.vY, EPS))));

    const a = 0.05;
    const b = 0.92;
    this.qXX = (1 - a - b) + a * zX * zX + b * this.qXX;
    this.qYY = (1 - a - b) + a * zY * zY + b * this.qYY;
    this.qXY = a * zX * zY + b * this.qXY;
    const corr = this.qXY / Math.sqrt(Math.max(this.qXX * this.qYY, EPS));
    this.dcc = Math.max(-1, Math.min(1, corr));

    this.leadCov = 0.92 * this.leadCov + 0.08 * (zX * this.prevRefRet);
    this.leadLagZ = Math.max(-4, Math.min(4, this.leadCov * 2));
    this.prevRefRet = zY;

    const jointTail = zX < -1.5 && zY < -1.5 ? Math.min(1, (Math.abs(zX) + Math.abs(zY)) / 8) : 0;
    this.tailContagionScore = Math.max(0, Math.min(1, 0.85 * this.tailContagionScore + 0.15 * jointTail));
  }
}

// ---------------------------------------------------------------------------
// Engine 14: Kalman Dynamic Cointegration Spread Z-Score
// ---------------------------------------------------------------------------
export class CointegrationSpreadEngine {
  public hedgeRatio = 1.0;
  public spreadZ = 0.0;

  private pBeta = 1.0;
  private meanSpread = 0;
  private varSpread = 1e-4;

  public reset(): void {
    this.hedgeRatio = 1.0;
    this.spreadZ = 0.0;
    this.pBeta = 1.0;
    this.meanSpread = 0;
    this.varSpread = 1e-4;
  }

  public update(primaryClose: number, referenceClose: number): void {
    if (primaryClose <= 0 || referenceClose <= 0) return;
    const y = Math.log(primaryClose);
    const x = Math.log(referenceClose);
    const predErr = y - this.hedgeRatio * x;
    const pPred = this.pBeta + 1e-4;
    const s = x * x * pPred + 1e-2;
    const k = (pPred * x) / s;
    this.hedgeRatio = Math.max(0.1, Math.min(5.0, this.hedgeRatio + k * predErr));
    this.pBeta = (1 - k * x) * pPred;

    const spread = y - this.hedgeRatio * x;
    this.meanSpread = 0.95 * this.meanSpread + 0.05 * spread;
    const diff = spread - this.meanSpread;
    this.varSpread = 0.95 * this.varSpread + 0.05 * diff * diff;
    this.spreadZ = Math.max(-5, Math.min(5, diff / Math.sqrt(Math.max(this.varSpread, EPS))));
  }
}

// ---------------------------------------------------------------------------
// Engine 15: O(1) Recursive Skewness & Excess Kurtosis
// ---------------------------------------------------------------------------
export class HigherMomentEngine {
  public skewness = 0;
  public excessKurtosis = 0;

  private mean = 0;
  private m2 = 1e-5;
  private m3 = 0;
  private m4 = 3e-10;

  public reset(): void {
    this.skewness = 0;
    this.excessKurtosis = 0;
    this.mean = 0;
    this.m2 = 1e-5;
    this.m3 = 0;
    this.m4 = 3e-10;
  }

  public update(buf: CausalRingBuffer): void {
    const r = buf.logReturnAt(0);
    const a = 0.04;
    const b = 1 - a;
    const d = r - this.mean;
    this.mean += a * d;
    const d2 = d * d;
    this.m2 = b * this.m2 + a * d2;
    this.m3 = b * this.m3 + a * d2 * d;
    this.m4 = b * this.m4 + a * d2 * d2;

    const std = Math.sqrt(Math.max(this.m2, EPS));
    const s3 = std * std * std;
    const s4 = this.m2 * this.m2;
    this.skewness = Math.max(-5, Math.min(5, this.m3 / Math.max(s3, EPS)));
    this.excessKurtosis = Math.max(-2, Math.min(20, this.m4 / Math.max(s4, EPS) - 3));
  }
}

// ---------------------------------------------------------------------------
// Engine 16: Intraday Session & 24/7 Crypto Microstructure Encoder
// ---------------------------------------------------------------------------
export class SessionMicrostructureEngine {
  public sin = 0;
  public cos = 1;
  public phase: SessionPhaseLabel = 'MIDDAY_LULL';

  public reset(): void {
    this.sin = 0;
    this.cos = 1;
    this.phase = 'MIDDAY_LULL';
  }

  public update(timestampMs: number, isCrypto: boolean): void {
    if (!Number.isFinite(timestampMs) || timestampMs <= 0) return;
    const secOfDay = ((timestampMs / 1000) % 86400 + 86400) % 86400;
    const angle = (secOfDay / 86400) * TWO_PI;
    this.sin = Math.sin(angle);
    this.cos = Math.cos(angle);
    const utcHour = secOfDay / 3600;

    if (isCrypto) {
      // Peak global crypto overlap (EU + US) vs Asian quiet window
      this.phase = utcHour >= 12 && utcHour <= 22 ? 'CRYPTO_24_7_ACTIVE' : 'CRYPTO_24_7_QUIET';
      return;
    }

    // Approximate NY equity session (UTC-5 standard offset mapped cleanly)
    const nyHour = (utcHour - 5 + 24) % 24;
    if (nyHour >= 9.5 && nyHour < 10.5) this.phase = 'OPEN_AUCTION';
    else if (nyHour >= 10.5 && nyHour < 14.5) this.phase = 'MIDDAY_LULL';
    else if (nyHour >= 14.5 && nyHour < 15.75) this.phase = 'POWER_HOUR';
    else this.phase = 'CLOSE_CUTOFF';
  }
}

// ---------------------------------------------------------------------------
// Engine 17: Savitzky-Golay Causal Quadratic Smoother (7-bar backward stencil)
// ---------------------------------------------------------------------------
export class SavitzkyGolayDenoiser {
  public filtered = 0;
  public slope = 0;
  public breakoutZ = 0;

  // Causal 7-point quadratic endpoint weights (value & 1st derivative at lag 0)
  // Derived via ordinary least squares fit p(t) = a + b*t + c*t^2 over t in [-6..0]
  private static readonly W_VAL = new Float64Array([
    0.76190476, 0.35714286, 0.07142857, -0.09523810, -0.14285714, -0.07142857, 0.11904762,
  ]);
  private static readonly W_SLP = new Float64Array([
    0.42857143, 0.17857143, -0.01190476, -0.14285714, -0.21428571, -0.22619048, -0.17857143,
  ]);
  private residVar = 1e-6;

  public reset(): void {
    this.filtered = 0;
    this.slope = 0;
    this.breakoutZ = 0;
    this.residVar = 1e-6;
  }

  public update(buf: CausalRingBuffer): void {
    const c0 = buf.closeAt(0);
    if (c0 <= 0) return;
    if (buf.count < 7) {
      this.filtered = c0;
      this.slope = 0;
      this.breakoutZ = 0;
      return;
    }
    let val = 0;
    let slp = 0;
    for (let k = 0; k < 7; k++) {
      const ck = buf.closeAt(k);
      val += SavitzkyGolayDenoiser.W_VAL[k] * ck;
      slp += SavitzkyGolayDenoiser.W_SLP[k] * ck;
    }
    this.filtered = val;
    this.slope = slp / c0;
    const resid = (c0 - val) / c0;
    this.residVar = 0.92 * this.residVar + 0.08 * resid * resid;
    this.breakoutZ = Math.max(-6, Math.min(6, resid / Math.sqrt(Math.max(this.residVar, EPS))));
  }
}

// ---------------------------------------------------------------------------
// Engine 18: Recursive O(1) Kyle's Lambda & Square-Root Execution Impact
// ---------------------------------------------------------------------------
export class KyleLambdaEngine {
  public lambda = 0;
  public sqrtImpactBps = 0;

  private sxy = 0;
  private sxx = 1;
  private advEma = 1;

  public reset(): void {
    this.lambda = 0;
    this.sqrtImpactBps = 0;
    this.sxy = 0;
    this.sxx = 1;
    this.advEma = 1;
  }

  public update(buf: CausalRingBuffer, garchVol: number): void {
    const c0 = buf.closeAt(0);
    const c1 = buf.closeAt(1) || c0;
    const v = Math.max(buf.volumeAt(0), 1);
    const dp = c0 - c1;
    const ret = c1 > 0 ? Math.log(c0 / c1) : 0;
    const sign = dp > 0 ? 1 : dp < 0 ? -1 : 0;
    const signedVol = sign * Math.sqrt(v);

    this.sxy = 0.94 * this.sxy + 0.06 * (ret * signedVol);
    this.sxx = 0.94 * this.sxx + 0.06 * (signedVol * signedVol);
    const rawLam = this.sxy / Math.max(this.sxx, EPS);
    this.lambda = Math.max(-10, Math.min(10, rawLam * 1e4));

    this.advEma = 0.95 * this.advEma + 0.05 * v;
    const participation = Math.min(0.25, v / Math.max(this.advEma * 50, 1));
    // Square-root law: impact ≈ k * sigma * sqrt(Q / ADV)
    this.sqrtImpactBps = Math.min(250, 0.75 * garchVol * Math.sqrt(participation) * 10000);
  }
}

// ---------------------------------------------------------------------------
// Engine 19: HAR-RV Heterogeneous Autoregressive Realized Volatility (Corsi)
// ---------------------------------------------------------------------------
export class HarVolatilityEngine {
  public harRvVol = 0.006;
  public intradayVar = 3.6e-5;
  public weeklyVar = 3.6e-5;
  public monthlyVar = 3.6e-5;

  public reset(): void {
    this.harRvVol = 0.006;
    this.intradayVar = 3.6e-5;
    this.weeklyVar = 3.6e-5;
    this.monthlyVar = 3.6e-5;
  }

  public update(buf: CausalRingBuffer): void {
    const r = buf.logReturnAt(0);
    const r2 = r * r;
    // Intraday (~5 bar half-life), Weekly (~25 bar), Monthly (~100 bar) EMA cascade
    this.intradayVar = 0.80 * this.intradayVar + 0.20 * r2;
    this.weeklyVar = 0.96 * this.weeklyVar + 0.04 * r2;
    this.monthlyVar = 0.99 * this.monthlyVar + 0.01 * r2;
    const forecastVar =
      1e-7 + 0.42 * this.intradayVar + 0.35 * this.weeklyVar + 0.23 * this.monthlyVar;
    this.harRvVol = Math.sqrt(Math.max(1e-8, Math.min(0.04, forecastVar)));
  }
}

// ---------------------------------------------------------------------------
// Engine 20: Adams & MacKay Online Bayesian Change-Point Detector (bounded K=24)
// ---------------------------------------------------------------------------
export class BayesianChangePointEngine {
  public changePointProb = 0.05;
  public runLengthMode = 1;

  private static readonly MAX_R = 24;
  private readonly logRun = new Float64Array(BayesianChangePointEngine.MAX_R + 1);
  private readonly nextLogRun = new Float64Array(BayesianChangePointEngine.MAX_R + 1);
  private mu = 0;
  private sigma2 = 1e-4;
  private readonly hazard = 1 / 48;

  public reset(): void {
    this.logRun.fill(-30);
    this.logRun[0] = 0;
    this.changePointProb = 0.05;
    this.runLengthMode = 1;
    this.mu = 0;
    this.sigma2 = 1e-4;
  }

  public update(buf: CausalRingBuffer): void {
    const r = buf.logReturnAt(0);
    const z2 = ((r - this.mu) * (r - this.mu)) / Math.max(this.sigma2, EPS);
    // Predictive likelihood: higher surprise sharply boosts changepoint reset mass
    const pStay = Math.exp(-0.5 * Math.min(30, z2));
    const pReset = Math.min(0.99, Math.max(this.hazard, 1 - Math.exp(-0.22 * z2)));

    this.nextLogRun.fill(0);
    let total = 0;
    let resetMass = 0;
    for (let rl = 0; rl <= BayesianChangePointEngine.MAX_R; rl++) {
      const prev = Math.max(0, this.logRun[rl] === -30 ? 0 : this.logRun[rl]);
      const growth = prev * (1 - pReset) * pStay;
      const cp = prev * pReset;
      const targetRl = Math.min(BayesianChangePointEngine.MAX_R, rl + 1);
      this.nextLogRun[targetRl] += growth;
      resetMass += cp;
      total += growth + cp;
    }
    this.nextLogRun[0] = Math.max(resetMass, this.hazard * Math.max(total, EPS));
    total = 0;
    for (let rl = 0; rl <= BayesianChangePointEngine.MAX_R; rl++) total += this.nextLogRun[rl];
    if (total <= EPS) {
      this.reset();
      return;
    }
    let bestRl = 0;
    let bestP = -1;
    for (let rl = 0; rl <= BayesianChangePointEngine.MAX_R; rl++) {
      const p = this.nextLogRun[rl] / total;
      this.logRun[rl] = p;
      if (p > bestP) {
        bestP = p;
        bestRl = rl;
      }
    }
    this.changePointProb = Math.max(0, Math.min(1, this.logRun[0]));
    this.runLengthMode = bestRl;
    this.mu = 0.96 * this.mu + 0.04 * r;
    const dr = r - this.mu;
    this.sigma2 = Math.max(1e-7, 0.95 * this.sigma2 + 0.05 * dr * dr);
  }
}

// ---------------------------------------------------------------------------
// Engine 21: Katz Path Fractal Roughness Dimension D ∈ [1.0, 2.0]
// ---------------------------------------------------------------------------
export class FractalRoughnessEngine {
  public dimension = 1.35;

  public reset(): void {
    this.dimension = 1.35;
  }

  public update(buf: CausalRingBuffer): void {
    const w = Math.min(32, buf.count - 1);
    if (w < 8) return;
    const cStart = buf.closeAt(w - 1);
    let totalLen = 0;
    let maxDist = EPS;
    for (let i = w - 2; i >= 0; i--) {
      const cA = buf.closeAt(i + 1);
      const cB = buf.closeAt(i);
      const dy = (cB - cA) / Math.max(cStart, EPS);
      totalLen += Math.sqrt(dy * dy + 1e-6);
      const dx = (w - 1 - i) * 1e-3;
      const d = Math.sqrt(dx * dx + ((cB - cStart) / Math.max(cStart, EPS)) ** 2);
      if (d > maxDist) maxDist = d;
    }
    const n = w - 1;
    const ratio = totalLen / Math.max(maxDist, EPS);
    const num = Math.log10(n);
    const den = Math.log10(n) + Math.log10(Math.max(ratio, 1e-6));
    const rawD = den > EPS ? num / den : 1.5;
    this.dimension = Math.max(1.0, Math.min(2.0, rawD));
  }
}

// ---------------------------------------------------------------------------
// Engine 22: Causal Multi-Timeframe (5m / 1h / 1d) Confluence Aligner
// ---------------------------------------------------------------------------
export class MultiTimeframeEngine {
  public trend1h = 0;
  public trend1d = 0;
  public confluence = 0;

  private fastEma = 0;
  private midEma = 0;
  private slowEma = 0;
  private volEma = 1e-4;
  private initialized = false;

  public reset(): void {
    this.trend1h = 0;
    this.trend1d = 0;
    this.confluence = 0;
    this.fastEma = 0;
    this.midEma = 0;
    this.slowEma = 0;
    this.volEma = 1e-4;
    this.initialized = false;
  }

  public update(buf: CausalRingBuffer): void {
    const c = buf.closeAt(0);
    if (c <= 0) return;
    if (!this.initialized) {
      this.fastEma = c;
      this.midEma = c;
      this.slowEma = c;
      this.initialized = true;
      return;
    }
    // 5m fast (~6b), ~1h mid (~12b), ~1d slow (~78b) causal EMAs
    this.fastEma = 0.72 * this.fastEma + 0.28 * c;
    this.midEma = 0.85 * this.midEma + 0.15 * c;
    this.slowEma = 0.974 * this.slowEma + 0.026 * c;
    const r = Math.abs(buf.logReturnAt(0));
    this.volEma = Math.max(1e-5, 0.92 * this.volEma + 0.08 * r);

    const t5m = Math.max(-1, Math.min(1, ((c - this.fastEma) / c) / (this.volEma * 2)));
    this.trend1h = Math.max(-1, Math.min(1, ((this.fastEma - this.midEma) / c) / (this.volEma * 2.5)));
    this.trend1d = Math.max(-1, Math.min(1, ((this.midEma - this.slowEma) / c) / (this.volEma * 5)));
    this.confluence = Math.max(-1, Math.min(1, (t5m + this.trend1h + this.trend1d) / 3));
  }
}

// ---------------------------------------------------------------------------
// Engine 23: Directional Transfer Entropy & Rolling Omega Tail Ratio
// ---------------------------------------------------------------------------
export class TransferEntropyOmegaEngine {
  public transferEntropy = 0;
  public leader = 'SELF';
  public omegaRatio = 1.0;

  // 2x2x2 discrete symbolic transition histogram for T(ref -> primary)
  private readonly counts = new Float32Array(8);
  private readonly revCounts = new Float32Array(8);
  private prevPrim = 0;
  private prevRef = 0;
  private posSum = 1e-4;
  private negSum = 1e-4;

  public reset(): void {
    this.transferEntropy = 0;
    this.leader = 'SELF';
    this.omegaRatio = 1.0;
    this.counts.fill(0.5);
    this.revCounts.fill(0.5);
    this.prevPrim = 0;
    this.prevRef = 0;
    this.posSum = 1e-4;
    this.negSum = 1e-4;
  }

  public update(primRet: number, refRet: number, refSymbol = 'REF'): void {
    const pBit = primRet >= 0 ? 1 : 0;
    const rBit = refRet >= 0 ? 1 : 0;

    for (let i = 0; i < 8; i++) {
      this.counts[i] *= 0.985;
      this.revCounts[i] *= 0.985;
    }
    this.counts[(this.prevPrim << 2) | (this.prevRef << 1) | pBit] += 1;
    this.revCounts[(this.prevRef << 2) | (this.prevPrim << 1) | rBit] += 1;
    this.prevPrim = pBit;
    this.prevRef = rBit;

    const computeTe = (tab: Float32Array): number => {
      let total = 0;
      for (let i = 0; i < 8; i++) total += tab[i];
      if (total <= EPS) return 0;
      let te = 0;
      for (let yp = 0; yp < 2; yp++) {
        for (let xp = 0; xp < 2; xp++) {
          const pYp = (tab[(yp << 2)] + tab[(yp << 2) | 1] + tab[(yp << 2) | 2] + tab[(yp << 2) | 3]) / total;
          const pYpXp = (tab[(yp << 2) | (xp << 1)] + tab[(yp << 2) | (xp << 1) | 1]) / total;
          for (let y = 0; y < 2; y++) {
            const pJoint = tab[(yp << 2) | (xp << 1) | y] / total;
            const pYYp = (tab[(yp << 2) | y] + tab[(yp << 2) | 2 | y]) / total;
            if (pJoint > EPS && pYp > EPS && pYpXp > EPS && pYYp > EPS) {
              const condFull = pJoint / pYpXp;
              const condBase = pYYp / pYp;
              te += pJoint * Math.log2(condFull / condBase);
            }
          }
        }
      }
      return Math.max(0, Math.min(1, te));
    };

    const teRefToPrim = computeTe(this.counts);
    const tePrimToRef = computeTe(this.revCounts);
    this.transferEntropy = teRefToPrim;
    this.leader = teRefToPrim > tePrimToRef + 0.015 ? refSymbol : tePrimToRef > teRefToPrim + 0.015 ? 'PRIMARY' : 'BALANCED';

    // Rolling Omega tail ratio = sum(max(0, r)) / sum(max(0, -r))
    if (primRet >= 0) {
      this.posSum = 0.94 * this.posSum + 0.06 * primRet;
      this.negSum = 0.94 * this.negSum;
    } else {
      this.posSum = 0.94 * this.posSum;
      this.negSum = 0.94 * this.negSum + 0.06 * (-primRet);
    }
    this.omegaRatio = Math.min(20, Math.max(0.05, this.posSum / Math.max(this.negSum, 1e-6)));
  }
}

/**
 * Container holding all 22 bar-step causal engines (fused with MetaLabelFilter #23
 * and CornishFisherSizer/DriftDetector #24 for the complete 24-Engine Matrix)
 * plus a single reusable snapshot object for ZERO per-bar heap allocations.
 */
export class QuantMatrix24 {
  public readonly kalman = new KalmanDenoiser();
  public readonly sg = new SavitzkyGolayDenoiser();
  public readonly ortho = new FeatureOrthogonalizer();
  public readonly ofi = new OrderFlowImbalanceEngine();
  public readonly vpin = new VpinToxicityEngine();
  public readonly kyle = new KyleLambdaEngine();
  public readonly cluster = new RegimeClusterer();
  public readonly garch = new GarchVolatilityEngine();
  public readonly har = new HarVolatilityEngine();
  public readonly markov = new MarkovRegimeEngine();
  public readonly bcp = new BayesianChangePointEngine();
  public readonly hawkes = new HawkesCascadeDetector();
  public readonly jump = new JumpDiffusionDetector();
  public readonly fractal = new FractalPersistenceEngine();
  public readonly roughness = new FractalRoughnessEngine();
  public readonly mtf = new MultiTimeframeEngine();
  public readonly spectral = new SpectralCycleEngine();
  public readonly entropy = new ShannonEntropyEngine();
  public readonly dcc = new CrossAssetDccEngine();
  public readonly coint = new CointegrationSpreadEngine();
  public readonly transfer = new TransferEntropyOmegaEngine();
  public readonly moments = new HigherMomentEngine();
  public readonly session = new SessionMicrostructureEngine();

  public readonly snapshot: MatrixSnapshot = {
    kalmanLevel: 0,
    kalmanVelocity: 0,
    kalmanInnovationZ: 0,
    kalmanSnr: 1,
    sgFiltered: 0,
    sgSlope: 0,
    sgBreakoutZ: 0,
    orthoRet1: 0,
    orthoRet3: 0,
    orthoRet6: 0,
    orthoRet12: 0,
    ofi: 0,
    amihudIlliquidity: 0,
    vpin: 0.25,
    rollEffectiveSpreadBps: 1,
    kyleLambda: 0,
    sqrtImpactBps: 0,
    clusterId: 0,
    clusterLabel: 'CLUSTER_0_LOW_VOL_TREND',
    vol12: 0.005,
    vol36: 0.006,
    garchVol: 0.006,
    yangZhangVol: 0.006,
    harRvVol: 0.006,
    harIntradayVar: 3.6e-5,
    harWeeklyVar: 3.6e-5,
    harMonthlyVar: 3.6e-5,
    pBull: 0.5,
    pChop: 0.35,
    pCrisis: 0.15,
    meanStayBars: 6,
    changePointProb: 0.05,
    runLengthMode: 1,
    hawkesIntensity: 0.08,
    hawkesCascadeAlert: false,
    realizedVariance: 0,
    bipowerVariation: 0,
    jumpRatio: 0,
    jumpDetected: false,
    hurstExponent: 0.5,
    ouHalfLifeBars: 12,
    fractalDimension: 1.35,
    mtfConfluence: 0,
    mtfTrend1h: 0,
    mtfTrend1d: 0,
    spectralCyclePower: 0,
    spectralCyclePhase: 0,
    shannonEntropy: 1,
    permutationEntropy: 0.8,
    dccCorrelation: 0,
    crossAssetLeadLagZ: 0,
    tailContagionScore: 0,
    cointegrationSpreadZ: 0,
    hedgeRatio: 1,
    transferEntropy: 0,
    transferLeader: 'SELF',
    omegaRatio: 1,
    skewness: 0,
    excessKurtosis: 0,
    sessionSin: 0,
    sessionCos: 1,
    sessionPhase: 'MIDDAY_LULL',
  };

  public reset(): void {
    this.kalman.reset();
    this.sg.reset();
    this.ortho.reset();
    this.ofi.reset();
    this.vpin.reset();
    this.kyle.reset();
    this.cluster.reset();
    this.garch.reset();
    this.har.reset();
    this.markov.reset();
    this.bcp.reset();
    this.hawkes.reset();
    this.jump.reset();
    this.fractal.reset();
    this.roughness.reset();
    this.mtf.reset();
    this.spectral.reset();
    this.entropy.reset();
    this.dcc.reset();
    this.coint.reset();
    this.transfer.reset();
    this.moments.reset();
    this.session.reset();
  }

  public step(
    buf: CausalRingBuffer,
    isCrypto: boolean,
    refRet = 0,
    refClose = 0,
    refSymbol = 'SPY'
  ): MatrixSnapshot {
    this.kalman.update(buf);
    this.sg.update(buf);
    this.ortho.update(buf);
    this.ofi.update(buf);
    this.vpin.update(buf);
    this.garch.update(buf);
    this.kyle.update(buf, this.garch.garchVol);
    this.cluster.update(buf, Math.abs(this.kalman.velocity));
    this.har.update(buf);
    this.markov.update(this.cluster.clusterId);
    this.bcp.update(buf);
    this.hawkes.update(buf, this.garch.garchVol);
    this.jump.update(buf);
    this.fractal.update(buf);
    this.roughness.update(buf);
    this.mtf.update(buf);
    this.spectral.update(buf);
    this.entropy.update(buf);
    const primRet = buf.logReturnAt(0);
    const primClose = buf.closeAt(0);
    const effectiveRefRet = refClose > 0 ? refRet : primRet * 0.85;
    this.dcc.update(primRet, effectiveRefRet);
    this.coint.update(primClose, refClose > 0 ? refClose : primClose);
    this.transfer.update(primRet, effectiveRefRet, refClose > 0 ? refSymbol : 'SELF');
    this.moments.update(buf);
    this.session.update(buf.timestampAt(0), isCrypto);

    const s = this.snapshot;
    s.kalmanLevel = this.kalman.level;
    s.kalmanVelocity = this.kalman.velocity;
    s.kalmanInnovationZ = this.kalman.innovationZ;
    s.kalmanSnr = this.kalman.snr;
    s.sgFiltered = this.sg.filtered;
    s.sgSlope = this.sg.slope;
    s.sgBreakoutZ = this.sg.breakoutZ;
    s.orthoRet1 = this.ortho.o1;
    s.orthoRet3 = this.ortho.o3;
    s.orthoRet6 = this.ortho.o6;
    s.orthoRet12 = this.ortho.o12;
    s.ofi = this.ofi.ofi;
    s.amihudIlliquidity = this.ofi.amihud;
    s.vpin = this.vpin.vpin;
    s.rollEffectiveSpreadBps = this.vpin.rollSpreadBps;
    s.kyleLambda = this.kyle.lambda;
    s.sqrtImpactBps = this.kyle.sqrtImpactBps;
    s.clusterId = this.cluster.clusterId;
    s.clusterLabel = this.cluster.clusterLabel;
    s.vol12 = this.cluster.vol12;
    s.vol36 = this.cluster.vol36;
    s.garchVol = this.garch.garchVol;
    s.yangZhangVol = this.garch.yangZhangVol;
    s.harRvVol = this.har.harRvVol;
    s.harIntradayVar = this.har.intradayVar;
    s.harWeeklyVar = this.har.weeklyVar;
    s.harMonthlyVar = this.har.monthlyVar;
    s.pBull = this.markov.pBull;
    s.pChop = this.markov.pChop;
    s.pCrisis = this.markov.pCrisis;
    s.meanStayBars = this.markov.meanStayBars;
    s.changePointProb = this.bcp.changePointProb;
    s.runLengthMode = this.bcp.runLengthMode;
    s.hawkesIntensity = this.hawkes.intensity;
    s.hawkesCascadeAlert = this.hawkes.alert;
    s.realizedVariance = this.jump.realizedVariance;
    s.bipowerVariation = this.jump.bipowerVariation;
    s.jumpRatio = this.jump.jumpRatio;
    s.jumpDetected = this.jump.jumpDetected;
    s.hurstExponent = this.fractal.hurst;
    s.ouHalfLifeBars = this.fractal.ouHalfLifeBars;
    s.fractalDimension = this.roughness.dimension;
    s.mtfConfluence = this.mtf.confluence;
    s.mtfTrend1h = this.mtf.trend1h;
    s.mtfTrend1d = this.mtf.trend1d;
    s.spectralCyclePower = this.spectral.dominantPower;
    s.spectralCyclePhase = this.spectral.phase;
    s.shannonEntropy = this.entropy.shannonEntropy;
    s.permutationEntropy = this.entropy.permutationEntropy;
    s.dccCorrelation = this.dcc.dcc;
    s.crossAssetLeadLagZ = this.dcc.leadLagZ;
    s.tailContagionScore = this.dcc.tailContagionScore;
    s.cointegrationSpreadZ = this.coint.spreadZ;
    s.hedgeRatio = this.coint.hedgeRatio;
    s.transferEntropy = this.transfer.transferEntropy;
    s.transferLeader = this.transfer.leader;
    s.omegaRatio = this.transfer.omegaRatio;
    s.skewness = this.moments.skewness;
    s.excessKurtosis = this.moments.excessKurtosis;
    s.sessionSin = this.session.sin;
    s.sessionCos = this.session.cos;
    s.sessionPhase = this.session.phase;
    return s;
  }
}

/** Backwards-compatible alias pointing to the upgraded 24-engine container. */
export const QuantMatrix16 = QuantMatrix24;
