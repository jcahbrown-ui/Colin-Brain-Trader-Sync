/**
 * ColinMlpEngine — Standalone quantized-ready MLP (`in -> hidden1 -> hidden2 -> 1`)
 * with LayerNorm and exact GELU / Tanh activations.
 *
 * Uses pre-allocated Float32Array scratch buffers for ZERO per-bar heap allocations
 * during real-time inference, and supports exact Float16 / Int8 quantization export.
 */

export type MlpActivation = 'gelu' | 'tanh';

export interface QuantizedLayerJson {
  weight: {
    format: 'i8' | 'f16';
    scale: number;
    shape: [number, number];
    data: number[];
  };
  bias: number[];
  layernorm: {
    gamma: number[];
    beta: number[];
    eps: number;
  } | null;
  activation: MlpActivation | 'identity';
}

export interface SerializedMlpState {
  inputDim: number;
  hidden1: number;
  hidden2: number;
  activation: MlpActivation;
  featureSchemaHash: string;
  w1: number[];
  b1: number[];
  ln1Gamma: number[];
  ln1Beta: number[];
  w2: number[];
  b2: number[];
  w3: number[];
  b3: number;
}

const LN_EPS = 1e-5;

function erfApprox(x: number): number {
  const sign = x >= 0 ? 1 : -1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export function gelu(x: number): number {
  return 0.5 * x * (1 + erfApprox(x * Math.SQRT1_2));
}

export function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

/** Deterministic PRNG (Mulberry32) used ONLY for reproducible Xavier weight initialization. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantizeFloat32ToInt8(arr: Float32Array, rows: number, cols: number): QuantizedLayerJson['weight'] {
  let maxAbs = 0;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 1e-12 ? maxAbs / 127 : 1;
  const data = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    data[i] = Math.max(-127, Math.min(127, Math.round(arr[i] / scale)));
  }
  return { format: 'i8', scale: Number(scale.toFixed(7)), shape: [rows, cols], data };
}

function encodeFloat16(val: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >> 16) & 0x8000;
  const exp = ((x >> 23) & 0xff) - 127 + 15;
  const mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    return sign | (((mant | 0x00800000) >> (1 - exp)) >> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >> 13);
}

function quantizeFloat32ToFloat16(arr: Float32Array, rows: number, cols: number): QuantizedLayerJson['weight'] {
  const data = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) data[i] = encodeFloat16(arr[i]);
  return { format: 'f16', scale: 1, shape: [rows, cols], data };
}

export class ColinMlpEngine {
  public readonly inputDim: number;
  public readonly hidden1: number;
  public readonly hidden2: number;
  public readonly activation: MlpActivation;
  public featureSchemaHash: string;

  public readonly w1: Float32Array;
  public readonly b1: Float32Array;
  public readonly ln1Gamma: Float32Array;
  public readonly ln1Beta: Float32Array;
  public readonly w2: Float32Array;
  public readonly b2: Float32Array;
  public readonly w3: Float32Array;
  public b3: number;

  // Pre-allocated forward/backprop scratch buffers (zero heap churn)
  private readonly h1Pre: Float32Array;
  private readonly h1Norm: Float32Array;
  private readonly h1Act: Float32Array;
  private readonly h2Pre: Float32Array;
  private readonly h2Act: Float32Array;
  private readonly dH2: Float32Array;
  private readonly dH1: Float32Array;

  constructor(
    inputDim: number,
    featureSchemaHash: string,
    seed = 42,
    hidden1 = 24,
    hidden2 = 12,
    activation: MlpActivation = 'gelu'
  ) {
    this.inputDim = inputDim;
    this.hidden1 = hidden1;
    this.hidden2 = hidden2;
    this.activation = activation;
    this.featureSchemaHash = featureSchemaHash;

    this.w1 = new Float32Array(hidden1 * inputDim);
    this.b1 = new Float32Array(hidden1);
    this.ln1Gamma = new Float32Array(hidden1);
    this.ln1Beta = new Float32Array(hidden1);
    this.w2 = new Float32Array(hidden2 * hidden1);
    this.b2 = new Float32Array(hidden2);
    this.w3 = new Float32Array(hidden2);
    this.b3 = 0;

    this.h1Pre = new Float32Array(hidden1);
    this.h1Norm = new Float32Array(hidden1);
    this.h1Act = new Float32Array(hidden1);
    this.h2Pre = new Float32Array(hidden2);
    this.h2Act = new Float32Array(hidden2);
    this.dH2 = new Float32Array(hidden2);
    this.dH1 = new Float32Array(hidden1);

    this.initXavier(seed);
  }

  private initXavier(seed: number): void {
    const rng = mulberry32(seed);
    const s1 = Math.sqrt(2 / (this.inputDim + this.hidden1));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * s1;
    this.b1.fill(0);
    this.ln1Gamma.fill(1);
    this.ln1Beta.fill(0);

    const s2 = Math.sqrt(2 / (this.hidden1 + this.hidden2));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * s2;
    this.b2.fill(0);

    const s3 = Math.sqrt(2 / (this.hidden2 + 1));
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = (rng() * 2 - 1) * s3;
    this.b3 = 0;
  }

  /** Zero-allocation causal forward pass returning raw logit. */
  public forward(features: Float32Array): number {
    const inDim = this.inputDim;
    const h1 = this.hidden1;
    const h2 = this.hidden2;

    // Layer 1 affine
    let sum = 0;
    for (let r = 0; r < h1; r++) {
      let acc = this.b1[r];
      const off = r * inDim;
      for (let c = 0; c < inDim; c++) acc += this.w1[off + c] * features[c];
      this.h1Pre[r] = acc;
      sum += acc;
    }

    // LayerNorm 1
    const mean = sum / h1;
    let varSum = 0;
    for (let r = 0; r < h1; r++) {
      const d = this.h1Pre[r] - mean;
      varSum += d * d;
    }
    const invStd = 1 / Math.sqrt(varSum / h1 + LN_EPS);
    for (let r = 0; r < h1; r++) {
      const n = (this.h1Pre[r] - mean) * invStd;
      this.h1Norm[r] = n;
      const z = n * this.ln1Gamma[r] + this.ln1Beta[r];
      this.h1Act[r] = this.activation === 'gelu' ? gelu(z) : Math.tanh(z);
    }

    // Layer 2 affine + activation
    for (let r = 0; r < h2; r++) {
      let acc = this.b2[r];
      const off = r * h1;
      for (let c = 0; c < h1; c++) acc += this.w2[off + c] * this.h1Act[c];
      this.h2Pre[r] = acc;
      this.h2Act[r] = this.activation === 'gelu' ? gelu(acc) : Math.tanh(acc);
    }

    // Output logit
    let logit = this.b3;
    for (let c = 0; c < h2; c++) logit += this.w3[c] * this.h2Act[c];
    return Number.isFinite(logit) ? Math.max(-8, Math.min(8, logit)) : 0;
  }

  /** Calibrated probability p = sigmoid(logit). */
  public predictProbability(features: Float32Array): number {
    return sigmoid(this.forward(features));
  }

  /** One SGD step given upstream gradient dLoss/dLogit (supports AsymmetricSortinoLoss). */
  public trainStep(features: Float32Array, dLogit: number, lr: number, weightDecay = 1e-4): void {
    const g = Math.max(-2.5, Math.min(2.5, dLogit));
    const h1 = this.hidden1;
    const h2 = this.hidden2;
    const inDim = this.inputDim;

    // Backprop through output layer
    for (let c = 0; c < h2; c++) {
      this.dH2[c] = g * this.w3[c];
      const gradW3 = g * this.h2Act[c] + weightDecay * this.w3[c];
      this.w3[c] -= lr * gradW3;
    }
    this.b3 -= lr * g;

    // Backprop through Layer 2
    this.dH1.fill(0);
    for (let r = 0; r < h2; r++) {
      const z = this.h2Pre[r];
      const actDeriv =
        this.activation === 'tanh'
          ? 1 - this.h2Act[r] * this.h2Act[r]
          : sigmoid(1.702 * z) + z * 1.702 * sigmoid(1.702 * z) * (1 - sigmoid(1.702 * z));
      const dz2 = this.dH2[r] * actDeriv;
      const off = r * h1;
      for (let c = 0; c < h1; c++) {
        this.dH1[c] += dz2 * this.w2[off + c];
        this.w2[off + c] -= lr * (dz2 * this.h1Act[c] + weightDecay * this.w2[off + c]);
      }
      this.b2[r] -= lr * dz2;
    }

    // Backprop through Layer 1 (scaled straight-through LayerNorm approximation for stability)
    for (let r = 0; r < h1; r++) {
      const z = this.h1Norm[r] * this.ln1Gamma[r] + this.ln1Beta[r];
      const actDeriv =
        this.activation === 'tanh'
          ? 1 - this.h1Act[r] * this.h1Act[r]
          : sigmoid(1.702 * z) + z * 1.702 * sigmoid(1.702 * z) * (1 - sigmoid(1.702 * z));
      const dz1 = this.dH1[r] * actDeriv * this.ln1Gamma[r];
      this.ln1Gamma[r] = Math.max(0.2, Math.min(3.0, this.ln1Gamma[r] - lr * 0.2 * this.dH1[r] * actDeriv * this.h1Norm[r]));
      this.ln1Beta[r] = Math.max(-2.0, Math.min(2.0, this.ln1Beta[r] - lr * 0.2 * this.dH1[r] * actDeriv));
      const off = r * inDim;
      for (let c = 0; c < inDim; c++) {
        this.w1[off + c] -= lr * (dz1 * features[c] + weightDecay * this.w1[off + c]);
      }
      this.b1[r] -= lr * dz1;
    }
  }

  public serialize(): SerializedMlpState {
    return {
      inputDim: this.inputDim,
      hidden1: this.hidden1,
      hidden2: this.hidden2,
      activation: this.activation,
      featureSchemaHash: this.featureSchemaHash,
      w1: Array.from(this.w1),
      b1: Array.from(this.b1),
      ln1Gamma: Array.from(this.ln1Gamma),
      ln1Beta: Array.from(this.ln1Beta),
      w2: Array.from(this.w2),
      b2: Array.from(this.b2),
      w3: Array.from(this.w3),
      b3: this.b3,
    };
  }

  public static deserialize(state: SerializedMlpState): ColinMlpEngine {
    const net = new ColinMlpEngine(
      state.inputDim,
      state.featureSchemaHash,
      1,
      state.hidden1,
      state.hidden2,
      state.activation
    );
    net.w1.set(state.w1);
    net.b1.set(state.b1);
    net.ln1Gamma.set(state.ln1Gamma);
    net.ln1Beta.set(state.ln1Beta);
    net.w2.set(state.w2);
    net.b2.set(state.b2);
    net.w3.set(state.w3);
    net.b3 = state.b3;
    return net;
  }

  /** Export quantized Int8 or Float16 layer payloads compatible with colin_ttsky_client.js v1.1.0. */
  public exportQuantizedLayers(format: 'i8' | 'f16' = 'i8'): QuantizedLayerJson[] {
    const q = format === 'f16' ? quantizeFloat32ToFloat16 : quantizeFloat32ToInt8;
    return [
      {
        weight: q(this.w1, this.hidden1, this.inputDim),
        bias: Array.from(this.b1, (v) => Number(v.toFixed(6))),
        layernorm: {
          gamma: Array.from(this.ln1Gamma, (v) => Number(v.toFixed(6))),
          beta: Array.from(this.ln1Beta, (v) => Number(v.toFixed(6))),
          eps: LN_EPS,
        },
        activation: this.activation,
      },
      {
        weight: q(this.w2, this.hidden2, this.hidden1),
        bias: Array.from(this.b2, (v) => Number(v.toFixed(6))),
        layernorm: null,
        activation: this.activation,
      },
      {
        weight: q(this.w3, 1, this.hidden2),
        bias: [Number(this.b3.toFixed(6))],
        layernorm: null,
        activation: 'identity',
      },
    ];
  }
}
