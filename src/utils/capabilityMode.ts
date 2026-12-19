/**
 * Adaptive Capability Mode Profiler:
 *   - 'cnb'    : "Colin Network Brainstorm (CNB)" — full off-thread generation + optional peer/Python offload
 *   - 'trader' : "Colin Neural Network Trader" — low-RAM inference & trading mode running quantized brains only
 *
 * Benchmarks navigator.deviceMemory, navigator.hardwareConcurrency, and WebAssembly SIMD v128.
 */
import { MemoryBudget } from './memoryBudget';

export type CapabilityMode = 'cnb' | 'trader';
export type CapabilityOverride = 'auto' | CapabilityMode;

export interface CapabilityBenchmark {
  mode: CapabilityMode;
  autoMode: CapabilityMode;
  override: CapabilityOverride;
  title: string;
  shortTitle: string;
  reason: string;
  deviceRamGb: number;
  cpuCores: number;
  wasmSimd: boolean;
  externalPeerConnected: boolean;
  externalPythonConnected: boolean;
  benchMs: number;
}

/** Minimal valid WASM module containing a v128.const SIMD instruction. */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x16, 0x01, 0x14, 0x00,
  0xfd, 0x0c,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x0b,
]);

let cachedSimdSupport: boolean | null = null;

export function detectWasmSimd(): boolean {
  if (cachedSimdSupport !== null) return cachedSimdSupport;
  try {
    if (typeof WebAssembly !== 'undefined' && typeof WebAssembly.validate === 'function') {
      cachedSimdSupport = WebAssembly.validate(WASM_SIMD_PROBE);
      return cachedSimdSupport;
    }
  } catch {
    // Restricted WebView without WASM validation
  }
  cachedSimdSupport = false;
  return false;
}

export function evaluateCapabilityMode(opts: {
  memoryBudget: MemoryBudget;
  override: CapabilityOverride;
  externalPeerConnected: boolean;
  externalPythonConnected: boolean;
}): CapabilityBenchmark {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const wasmSimd = detectWasmSimd();
  const deviceRamGb = opts.memoryBudget.totalRamGb;
  const cpuCores = opts.memoryBudget.cpuCores;
  const isExternalActive = opts.externalPeerConnected || opts.externalPythonConnected;

  // Capable hardware threshold for standalone CNB factory generation
  const capableLocally =
    deviceRamGb >= 4 &&
    cpuCores >= 4 &&
    (wasmSimd || deviceRamGb >= 6) &&
    opts.memoryBudget.watermarkState !== 'critical';

  const autoMode: CapabilityMode = capableLocally || isExternalActive ? 'cnb' : 'trader';
  const mode: CapabilityMode = opts.override === 'auto' ? autoMode : opts.override;

  let reason: string;
  if (opts.override !== 'auto') {
    reason = `Manual override: ${mode === 'cnb' ? 'Colin Network Brainstorm (CNB)' : 'Colin Neural Network Trader'}.`;
  } else if (isExternalActive) {
    reason = opts.externalPythonConnected
      ? 'External Python bridge connected — CNB factory active with desktop offload.'
      : 'Swarm RAM peer connected — CNB factory active with partitioned shards.';
  } else if (capableLocally) {
    reason = `Local hardware passed (${deviceRamGb} GB RAM · ${cpuCores}c · SIMD ${wasmSimd ? 'ON' : 'OFF'}).`;
  } else {
    reason = `Low-RAM/constrained device (${deviceRamGb} GB RAM · ${cpuCores}c · SIMD ${wasmSimd ? 'ON' : 'OFF'}) with no external peer — running lightweight quantized inference.`;
  }

  const benchMs = Number(
    Math.max(0, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)
  );

  return {
    mode,
    autoMode,
    override: opts.override,
    title: mode === 'cnb' ? 'Colin Network Brainstorm (CNB)' : 'Colin Neural Network Trader',
    shortTitle: mode === 'cnb' ? 'CNB Factory' : 'NN Trader',
    reason,
    deviceRamGb,
    cpuCores,
    wasmSimd,
    externalPeerConnected: opts.externalPeerConnected,
    externalPythonConnected: opts.externalPythonConnected,
    benchMs,
  };
}
