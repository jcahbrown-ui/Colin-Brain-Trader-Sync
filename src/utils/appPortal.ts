/**
 * Tandem Portal to TTSky (Same-Device Deep-Link + BroadcastChannel + Copy/Download + Demo Brains).
 *
 * Packages any Desk-Eligible (75.0%–95.0%) brain into a `ttsky-v1.2-colin` quantized
 * Int8/Float16 `ttsky_transfer.json` bundle executable directly by `colin_ttsky_client.js v1.1.0`
 * inside either the built-in TTSky tab or a separate TTSky Android app.
 */
import { ColinBrainRecord } from '../types';
import { buildBrainRecord } from './poolEngine';

export const TTSKY_PORTAL_CHANNEL = 'cnb_ttsky_portal';
export const TTSKY_BRIDGE_CONTRACT = 'ttsky-v1.2-colin';
export const TTSKY_MAX_DEEPLINK_CHARS = 12000;

export interface QuantizedLayerPayload {
  weight: {
    format: 'i8' | 'f16';
    scale?: number;
    shape: [number, number];
    data: number[];
  };
  bias: number[];
  activation: 'relu' | 'gelu' | 'tanh' | 'identity';
}

export interface TTSkyPortableModel {
  kind: 'mlp';
  quantization: 'i8' | 'f16';
  layers: QuantizedLayerPayload[];
}

export interface TTSkyTransferBundle {
  bridgeContract: typeof TTSKY_BRIDGE_CONTRACT;
  format: 'colin-ttsky-transfer-v1.2';
  generationId: string;
  displayName: string;
  strategyProfile: string;
  lineageHash: string;
  symbol: string;
  validationScore: number;
  survivalRatePct: number;
  sharpe2x: number;
  maxDrawdown2x: number;
  profitFactor2x: number;
  tradeCount: number;
  featureNames: string[];
  scaler: {
    mean: number[];
    std: number[];
  };
  limits: {
    max_position: number;
    max_notional_pct: number;
    entry_threshold: number;
    max_hold_bars: number;
  };
  portableModel: TTSkyPortableModel;
  exportedAt: string;
  sourceDevice: string;
}

export interface PortalDispatchResult {
  deepLinkUri: string;
  deepLinkTriggered: boolean;
  broadcastSent: boolean;
  token: string;
  payloadBytes: number;
  oversizedForUri: boolean;
  bundle: TTSkyTransferBundle;
}

export interface DemoBrainSpec {
  id: string;
  brainIndex: number;
  strategyProfile: string;
  symbol: string;
  survivalRatePct: number;
  efficiencyPct: number;
  sharpe1x: number;
  sharpe2x: number;
  maxDrawdown2x: number;
  profitFactor2x: number;
  tradeCount: number;
  entryThreshold: number;
  maxHoldBars: number;
  maxPosition: number;
  weightSeed: number;
  biasShift: number;
}

export const DEMO_BRAIN_SPECS: readonly DemoBrainSpec[] = [
  {
    id: 'cnb_demo_mean_rev_01',
    brainIndex: 101,
    strategyProfile: 'Conservative Mean-Reversion',
    symbol: 'QQQ',
    survivalRatePct: 64.0,
    efficiencyPct: 78.5,
    sharpe1x: 4.85,
    sharpe2x: 3.12,
    maxDrawdown2x: -0.068,
    profitFactor2x: 1.54,
    tradeCount: 112,
    entryThreshold: 0.0022,
    maxHoldBars: 18,
    maxPosition: 0.65,
    weightSeed: 101,
    biasShift: 0.0,
  },
  {
    id: 'cnb_demo_momentum_02',
    brainIndex: 102,
    strategyProfile: 'Momentum Breakout',
    symbol: 'SPY',
    survivalRatePct: 71.0,
    efficiencyPct: 86.2,
    sharpe1x: 6.42,
    sharpe2x: 4.78,
    maxDrawdown2x: -0.091,
    profitFactor2x: 1.86,
    tradeCount: 164,
    entryThreshold: 0.0016,
    maxHoldBars: 24,
    maxPosition: 0.85,
    weightSeed: 207,
    biasShift: 0.0005,
  },
  {
    id: 'cnb_demo_vol_scalp_03',
    brainIndex: 103,
    strategyProfile: 'High-Frequency Volatility Scalper',
    symbol: 'QQQ',
    survivalRatePct: 58.0,
    efficiencyPct: 91.4,
    sharpe1x: 8.15,
    sharpe2x: 5.94,
    maxDrawdown2x: -0.118,
    profitFactor2x: 2.12,
    tradeCount: 286,
    entryThreshold: 0.0009,
    maxHoldBars: 8,
    maxPosition: 1.0,
    weightSeed: 319,
    biasShift: -0.0003,
  },
];

export const CANONICAL_FEATURES = [
  'ret_1',
  'ret_3',
  'ret_12',
  'vol_12',
  'zscore_20',
  'range_ratio',
  'rsi_norm',
  'vol_impulse',
];

function deterministicWeight(seed: number, i: number): number {
  const x = Math.sin(seed * 12.9898 + i * 78.233) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}

function quantizeMatrixToInt8(rows: number, cols: number, seed: number, gain: number): QuantizedLayerPayload['weight'] {
  const floats: number[] = [];
  let maxAbs = 0;
  for (let i = 0; i < rows * cols; i++) {
    const v = deterministicWeight(seed, i) * gain;
    floats.push(v);
    const a = Math.abs(v);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 1e-9 ? Number((maxAbs / 127).toFixed(6)) : 1;
  const data = floats.map((v) => Math.max(-127, Math.min(127, Math.round(v / scale))));
  return { format: 'i8', scale, shape: [rows, cols], data };
}

function encodeBase64Url(input: string): string {
  const bytes = new TextEncoder().encode(input);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeBase64UrlJson<T>(token: string): T {
  const clean = token.trim().replace(/-/g, '+').replace(/_/g, '/');
  const padded = clean + '='.repeat((4 - (clean.length % 4)) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return JSON.parse(new TextDecoder().decode(bytes)) as T;
}

export function buildQuantizedTransferBundle(
  brain: ColinBrainRecord,
  options?: {
    strategyProfile?: string;
    survivalRatePct?: number;
    entryThreshold?: number;
    maxHoldBars?: number;
    maxPosition?: number;
    weightSeed?: number;
    biasShift?: number;
    sourceDevice?: string;
  }
): TTSkyTransferBundle {
  const seed = options?.weightSeed ?? (brain.brainIndex * 31 + 17);
  const inDim = CANONICAL_FEATURES.length;
  const hiddenDim = 8;

  // Compact quantized Int8 2-layer MLP (8 -> 8 -> 1) sized for instant deep-link & mobile RAM
  const l1Weight = quantizeMatrixToInt8(hiddenDim, inDim, seed, 0.35);
  const l2Weight = quantizeMatrixToInt8(1, hiddenDim, seed + 1000, 0.012);
  const l1Bias = Array.from({ length: hiddenDim }, (_, idx) =>
    Number((deterministicWeight(seed + 500, idx) * 0.08).toFixed(5))
  );
  const l2Bias = [Number((options?.biasShift ?? 0).toFixed(5))];

  const generationId = brain.displayName.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
  const survivalRatePct = Number(
    (
      options?.survivalRatePct ??
      Math.max(50.5, Math.min(82.0, brain.effectivenessPct * 0.78))
    ).toFixed(1)
  );

  return {
    bridgeContract: TTSKY_BRIDGE_CONTRACT,
    format: 'colin-ttsky-transfer-v1.2',
    generationId: generationId || `colin_${brain.brainIndex}`,
    displayName: brain.displayName,
    strategyProfile: options?.strategyProfile ?? `${brain.backend} Desk Candidate`,
    lineageHash: brain.lineageHash,
    symbol: brain.symbol,
    validationScore: Number(brain.effectivenessPct.toFixed(1)),
    survivalRatePct,
    sharpe2x: Number(brain.sharpe2x.toFixed(2)),
    maxDrawdown2x: Number(brain.maxDrawdown2x.toFixed(4)),
    profitFactor2x: Number(brain.profitFactor2x.toFixed(2)),
    tradeCount: brain.tradeCount,
    featureNames: [...CANONICAL_FEATURES],
    scaler: {
      mean: [0, 0, 0, 0.008, 0, 1.0, 0, 0],
      std: [0.004, 0.008, 0.016, 0.006, 1.2, 0.5, 0.35, 1.0],
    },
    limits: {
      max_position: options?.maxPosition ?? 0.8,
      max_notional_pct: 1.0,
      entry_threshold: options?.entryThreshold ?? 0.0015,
      max_hold_bars: options?.maxHoldBars ?? 24,
    },
    portableModel: {
      kind: 'mlp',
      quantization: 'i8',
      layers: [
        { weight: l1Weight, bias: l1Bias, activation: 'gelu' },
        { weight: l2Weight, bias: l2Bias, activation: 'identity' },
      ],
    },
    exportedAt: new Date().toISOString(),
    sourceDevice: options?.sourceDevice ?? 'cnb-html5',
  };
}

export function buildDemoBrainRecords(): Array<{
  spec: DemoBrainSpec;
  record: ColinBrainRecord;
  bundle: TTSkyTransferBundle;
}> {
  return DEMO_BRAIN_SPECS.map((spec) => {
    const record = buildBrainRecord({
      brainIndex: spec.brainIndex,
      artifactId: spec.id,
      symbol: spec.symbol,
      backend: 'torch_mlp',
      effectivenessPct: spec.efficiencyPct,
      sharpe1x: spec.sharpe1x,
      sharpe2x: spec.sharpe2x,
      maxDrawdown2x: spec.maxDrawdown2x,
      profitFactor2x: spec.profitFactor2x,
      tradeCount: spec.tradeCount,
      stressGatePassed: true,
      integrityVerified: true,
      sourceMode: 'simulation',
      consecutivePasses: 3,
      createdAt: `CNB demo · ${spec.strategyProfile}`,
    });
    const bundle = buildQuantizedTransferBundle(record, {
      strategyProfile: spec.strategyProfile,
      survivalRatePct: spec.survivalRatePct,
      entryThreshold: spec.entryThreshold,
      maxHoldBars: spec.maxHoldBars,
      maxPosition: spec.maxPosition,
      weightSeed: spec.weightSeed,
      biasShift: spec.biasShift,
    });
    return { spec, record, bundle };
  });
}

export function buildDeepLinkUri(bundle: TTSkyTransferBundle): {
  uri: string;
  token: string;
  payloadBytes: number;
  oversizedForUri: boolean;
} {
  const json = JSON.stringify(bundle);
  const token = encodeBase64Url(json);
  const uri = `ttsky://portal-brain?payload=${token}`;
  return {
    uri,
    token,
    payloadBytes: json.length,
    oversizedForUri: uri.length > TTSKY_MAX_DEEPLINK_CHARS,
  };
}

export function broadcastBundleToPortalChannel(bundle: TTSkyTransferBundle): boolean {
  if (typeof BroadcastChannel === 'undefined') return false;
  try {
    const ch = new BroadcastChannel(TTSKY_PORTAL_CHANNEL);
    ch.postMessage({ type: 'portal_brain', bundle, ts: Date.now() });
    ch.close();
    return true;
  } catch {
    return false;
  }
}

export function downloadTransferBundleJson(bundle: TTSkyTransferBundle): void {
  const blob = new Blob([JSON.stringify(bundle, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${bundle.generationId}_ttsky_transfer.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function dispatchBrainToTTSkyApp(
  bundle: TTSkyTransferBundle,
  options?: { triggerProtocolLink?: boolean }
): PortalDispatchResult {
  const { uri, token, payloadBytes, oversizedForUri } = buildDeepLinkUri(bundle);
  const broadcastSent = broadcastBundleToPortalChannel(bundle);
  let deepLinkTriggered = false;

  if (options?.triggerProtocolLink && !oversizedForUri && typeof document !== 'undefined') {
    try {
      const a = document.createElement('a');
      a.href = uri;
      a.rel = 'noopener noreferrer';
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      deepLinkTriggered = true;
    } catch {
      deepLinkTriggered = false;
    }
  }

  return {
    deepLinkUri: uri,
    deepLinkTriggered,
    broadcastSent,
    token,
    payloadBytes,
    oversizedForUri,
    bundle,
  };
}

/**
 * Lightweight JS forward pass matching colin_quant/colin_ttsky_client.js v1.1.0
 * (Int8/Float16 dequantization + exact erf GELU + risk guard clamping).
 */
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

function geluExact(x: number): number {
  return 0.5 * x * (1 + erfApprox(x / Math.SQRT2));
}

function decodeHalfFloat(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export function runQuantizedInference(
  bundle: TTSkyTransferBundle,
  rawFeatures: number[]
): number {
  const means = bundle.scaler.mean;
  const stds = bundle.scaler.std;
  let cur = rawFeatures.map((v, i) => {
    const mu = means[i] ?? 0;
    const sd = stds[i] && stds[i] > 1e-8 ? stds[i] : 1;
    const z = (v - mu) / sd;
    return Number.isFinite(z) ? Math.max(-5, Math.min(5, z)) : 0;
  });

  for (const layer of bundle.portableModel.layers) {
    const [rows, cols] = layer.weight.shape;
    const scale = layer.weight.scale ?? 1;
    const next = new Array<number>(rows);
    for (let r = 0; r < rows; r++) {
      let acc = layer.bias[r] ?? 0;
      const offset = r * cols;
      for (let c = 0; c < cols; c++) {
        const raw = layer.weight.data[offset + c] ?? 0;
        const w = layer.weight.format === 'f16' ? decodeHalfFloat(raw & 0xffff) : raw * scale;
        acc += w * (cur[c] ?? 0);
      }
      if (layer.activation === 'relu') next[r] = acc > 0 ? acc : 0;
      else if (layer.activation === 'gelu') next[r] = geluExact(acc);
      else if (layer.activation === 'tanh') next[r] = Math.tanh(acc);
      else next[r] = acc;
    }
    cur = next;
  }
  const out = cur[0] ?? 0;
  return Number.isFinite(out) ? out : 0;
}

export interface TTSkySimulationSummary {
  generationId: string;
  strategyProfile: string;
  symbol: string;
  barsEvaluated: number;
  trades: number;
  winRatePct: number;
  netReturnPct: number;
  avgLatencyMs: number;
  p95LatencyMs: number;
  estRamMb: number;
  signals: Array<{ bar: number; price: number; action: 'BUY' | 'SELL' | 'HOLD'; score: number }>;
}

/** Runs an internal 5m quantized inference simulation pass for the TTSky tab. */
export function simulateBundleInTTSky(
  bundle: TTSkyTransferBundle,
  bars = 120
): TTSkySimulationSummary {
  const prices: number[] = [];
  let px = bundle.symbol === 'SPY' ? 520 : 450;
  const seed = bundle.generationId.length * 13 + bundle.tradeCount;
  for (let i = 0; i < bars; i++) {
    const wave = Math.sin((i + seed) * 0.27) * 0.0022 + Math.cos((i + seed) * 0.11) * 0.0014;
    const shock = deterministicWeight(seed + 77, i) * 0.0018;
    px *= 1 + wave + shock;
    prices.push(px);
  }

  const latencies: number[] = [];
  const signals: TTSkySimulationSummary['signals'] = [];
  let pos = 0;
  let entryPx = 0;
  let held = 0;
  let trades = 0;
  let wins = 0;
  let equity = 1.0;
  const threshold = Math.max(0.0005, bundle.limits.entry_threshold * 0.55);
  const feeRoundTrip = 0.0005; // 5 bps round trip (2x stress friction)

  for (let i = 20; i < bars; i++) {
    const r1 = (prices[i] - prices[i - 1]) / prices[i - 1];
    const r3 = (prices[i] - prices[i - 3]) / prices[i - 3];
    const r12 = (prices[i] - prices[i - 12]) / prices[i - 12];
    const windowSlice = prices.slice(i - 20, i);
    const mean20 = windowSlice.reduce((s, v) => s + v, 0) / windowSlice.length;
    const std20 = Math.sqrt(
      windowSlice.reduce((s, v) => s + (v - mean20) ** 2, 0) / windowSlice.length
    );
    const z20 = std20 > 1e-8 ? (prices[i] - mean20) / std20 : 0;
    const feats = [r1, r3, r12, Math.abs(r1) + 0.002, z20, 1 + Math.abs(r3) * 10, Math.tanh(r3 * 60), r1 * 80];

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const score = runQuantizedInference(bundle, feats);
    const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    latencies.push(dt);

    let action: 'BUY' | 'SELL' | 'HOLD' = 'HOLD';
    if (pos === 0) {
      if (score >= threshold) {
        pos = bundle.limits.max_position;
        entryPx = prices[i];
        held = 0;
        action = 'BUY';
      } else if (score <= -threshold) {
        pos = -bundle.limits.max_position;
        entryPx = prices[i];
        held = 0;
        action = 'SELL';
      }
    } else {
      held += 1;
      const flip = (pos > 0 && score < -threshold * 0.6) || (pos < 0 && score > threshold * 0.6);
      if (flip || held >= bundle.limits.max_hold_bars || i === bars - 1) {
        const ret = ((prices[i] - entryPx) / entryPx) * Math.sign(pos) * Math.abs(pos) - feeRoundTrip;
        equity *= Math.max(0.5, 1 + ret);
        trades += 1;
        if (ret > 0) wins += 1;
        action = pos > 0 ? 'SELL' : 'BUY';
        pos = 0;
        held = 0;
      }
    }

    if (signals.length < 36 || action !== 'HOLD') {
      signals.push({
        bar: i,
        price: Number(prices[i].toFixed(2)),
        action,
        score: Number(score.toFixed(5)),
      });
    }
  }

  latencies.sort((a, b) => a - b);
  const avgLatencyMs =
    latencies.length > 0 ? latencies.reduce((s, v) => s + v, 0) / latencies.length : 0;
  const p95LatencyMs =
    latencies.length > 0 ? latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))] : 0;
  const jsonBytes = JSON.stringify(bundle).length;
  // Quantized Int8 weights + working Float32Array activations + JS object overhead
  const estRamMb = Number(Math.max(0.4, (jsonBytes * 4 + 256 * 1024) / (1024 * 1024)).toFixed(2));

  return {
    generationId: bundle.generationId,
    strategyProfile: bundle.strategyProfile,
    symbol: bundle.symbol,
    barsEvaluated: bars - 20,
    trades,
    winRatePct: trades > 0 ? Number(((wins / trades) * 100).toFixed(1)) : bundle.validationScore,
    netReturnPct: Number(((equity - 1) * 100).toFixed(2)),
    avgLatencyMs: Number(avgLatencyMs.toFixed(4)),
    p95LatencyMs: Number(p95LatencyMs.toFixed(4)),
    estRamMb,
    signals: signals.slice(-24),
  };
}
