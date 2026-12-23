/**
 * Fixed 32 KB Causal Ring Buffer (exact byteLength = 32,768 bytes).
 *
 * Layout over a single pre-allocated 32 KB ArrayBuffer (8,192 Float32 slots):
 *   - [0    .. 2047] : close  (8,192 bytes)
 *   - [2048 .. 4095] : high   (8,192 bytes)
 *   - [4096 .. 6143] : low    (8,192 bytes)
 *   - [6144 .. 8191] : volume (8,192 bytes)
 *
 * Total core buffer size = EXACTLY 32,768 bytes (32 KB) for 2,048 bars.
 * Auxiliary typed arrays (pre-allocated once in constructor) hold open, bid, ask,
 * timestamp epoch, and up to 16 optional custom factor columns with ZERO per-bar
 * heap allocations on pushBar() or causal reads.
 */

export const RING_BUFFER_BYTES = 32 * 1024; // 32,768 bytes exact
export const RING_CAPACITY = 2048; // 2,048 bars x 4 channels x 4 bytes = 32 KB
export const MAX_CUSTOM_FACTORS = 16;

export interface OhlcvBarInput {
  timestampMs: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  bid: number;
  ask: number;
  customFactors?: ArrayLike<number>;
}

export class CausalRingBuffer {
  /** Single contiguous 32 KB pre-allocated backing buffer for OHLCV core. */
  public readonly coreBuffer: ArrayBuffer;
  public readonly closeRing: Float32Array;
  public readonly highRing: Float32Array;
  public readonly lowRing: Float32Array;
  public readonly volumeRing: Float32Array;

  /** Pre-allocated auxiliary flat typed arrays (zero per-bar allocations). */
  public readonly openRing: Float32Array;
  public readonly bidRing: Float32Array;
  public readonly askRing: Float32Array;
  public readonly timestampRing: Float64Array;
  public readonly customFactorRing: Float32Array;

  public readonly capacity = RING_CAPACITY;
  public readonly maxCustomFactors = MAX_CUSTOM_FACTORS;

  private writeHead = 0;
  private filled = 0;
  private totalPushed = 0;
  private activeCustomFactorCount = 0;

  constructor() {
    this.coreBuffer = new ArrayBuffer(RING_BUFFER_BYTES);
    this.closeRing = new Float32Array(this.coreBuffer, 0, RING_CAPACITY);
    this.highRing = new Float32Array(this.coreBuffer, RING_CAPACITY * 4, RING_CAPACITY);
    this.lowRing = new Float32Array(this.coreBuffer, RING_CAPACITY * 8, RING_CAPACITY);
    this.volumeRing = new Float32Array(this.coreBuffer, RING_CAPACITY * 12, RING_CAPACITY);

    this.openRing = new Float32Array(RING_CAPACITY);
    this.bidRing = new Float32Array(RING_CAPACITY);
    this.askRing = new Float32Array(RING_CAPACITY);
    this.timestampRing = new Float64Array(RING_CAPACITY);
    this.customFactorRing = new Float32Array(RING_CAPACITY * MAX_CUSTOM_FACTORS);
  }

  public get byteLength(): number {
    return this.coreBuffer.byteLength;
  }

  public get count(): number {
    return this.filled;
  }

  public get totalBarsSeen(): number {
    return this.totalPushed;
  }

  public get customFactorCount(): number {
    return this.activeCustomFactorCount;
  }

  public setCustomFactorCount(n: number): void {
    this.activeCustomFactorCount = Math.max(0, Math.min(MAX_CUSTOM_FACTORS, Math.floor(n)));
  }

  public reset(): void {
    this.closeRing.fill(0);
    this.highRing.fill(0);
    this.lowRing.fill(0);
    this.volumeRing.fill(0);
    this.openRing.fill(0);
    this.bidRing.fill(0);
    this.askRing.fill(0);
    this.timestampRing.fill(0);
    this.customFactorRing.fill(0);
    this.writeHead = 0;
    this.filled = 0;
    this.totalPushed = 0;
  }

  /** Zero-allocation causal bar push. Sanitizes non-finite values & inverted spreads. */
  public pushBar(bar: OhlcvBarInput): void {
    const idx = this.writeHead;
    const prevIdx = (idx + RING_CAPACITY - 1) & (RING_CAPACITY - 1);
    const fallbackClose = this.filled > 0 ? this.closeRing[prevIdx] : 1;

    const c = Number.isFinite(bar.close) && bar.close > 0 ? bar.close : fallbackClose;
    const o = Number.isFinite(bar.open) && bar.open > 0 ? bar.open : c;
    const rawH = Number.isFinite(bar.high) && bar.high > 0 ? bar.high : Math.max(o, c);
    const rawL = Number.isFinite(bar.low) && bar.low > 0 ? bar.low : Math.min(o, c);
    const h = Math.max(rawH, rawL, o, c);
    const l = Math.min(rawH, rawL, o, c);
    const v = Number.isFinite(bar.volume) && bar.volume >= 0 ? bar.volume : 0;

    let b = Number.isFinite(bar.bid) && bar.bid > 0 ? bar.bid : c;
    let a = Number.isFinite(bar.ask) && bar.ask > 0 ? bar.ask : c;
    if (a < b) {
      const mid = 0.5 * (a + b);
      b = mid;
      a = mid;
    }

    this.closeRing[idx] = c;
    this.highRing[idx] = h;
    this.lowRing[idx] = l;
    this.volumeRing[idx] = v;
    this.openRing[idx] = o;
    this.bidRing[idx] = b;
    this.askRing[idx] = a;
    this.timestampRing[idx] = Number.isFinite(bar.timestampMs) ? bar.timestampMs : 0;

    const base = idx * MAX_CUSTOM_FACTORS;
    const cf = bar.customFactors;
    const cfLen = cf ? Math.min(MAX_CUSTOM_FACTORS, cf.length) : 0;
    for (let j = 0; j < cfLen; j++) {
      const val = cf![j];
      this.customFactorRing[base + j] = Number.isFinite(val) ? val : 0;
    }
    for (let j = cfLen; j < MAX_CUSTOM_FACTORS; j++) {
      this.customFactorRing[base + j] = 0;
    }

    this.writeHead = (idx + 1) & (RING_CAPACITY - 1);
    if (this.filled < RING_CAPACITY) this.filled += 1;
    this.totalPushed += 1;
  }

  /** Fast raw push avoiding object creation inside tight loops. */
  public pushRaw(
    timestampMs: number,
    open: number,
    high: number,
    low: number,
    close: number,
    volume: number,
    bid: number,
    ask: number
  ): void {
    const idx = this.writeHead;
    const c = Number.isFinite(close) && close > 0 ? close : 1;
    const o = Number.isFinite(open) && open > 0 ? open : c;
    const h = Math.max(Number.isFinite(high) && high > 0 ? high : c, o, c);
    const l = Math.min(Number.isFinite(low) && low > 0 ? low : c, o, c);
    const v = Number.isFinite(volume) && volume >= 0 ? volume : 0;
    const b = Number.isFinite(bid) && bid > 0 ? bid : c;
    const a = Number.isFinite(ask) && ask >= b ? ask : b;

    this.closeRing[idx] = c;
    this.highRing[idx] = h;
    this.lowRing[idx] = l;
    this.volumeRing[idx] = v;
    this.openRing[idx] = o;
    this.bidRing[idx] = b;
    this.askRing[idx] = a;
    this.timestampRing[idx] = timestampMs;

    this.writeHead = (idx + 1) & (RING_CAPACITY - 1);
    if (this.filled < RING_CAPACITY) this.filled += 1;
    this.totalPushed += 1;
  }

  /** Map causal lag (`0` = latest bar, `1` = previous bar) to ring index. */
  public slotAtLag(lag: number): number {
    return (this.writeHead + RING_CAPACITY - 1 - lag) & (RING_CAPACITY - 1);
  }

  public closeAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.closeRing[this.slotAtLag(lag)];
  }

  public openAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.openRing[this.slotAtLag(lag)];
  }

  public highAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.highRing[this.slotAtLag(lag)];
  }

  public lowAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.lowRing[this.slotAtLag(lag)];
  }

  public volumeAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.volumeRing[this.slotAtLag(lag)];
  }

  public bidAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.bidRing[this.slotAtLag(lag)];
  }

  public askAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.askRing[this.slotAtLag(lag)];
  }

  public timestampAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    return this.timestampRing[this.slotAtLag(lag)];
  }

  public spreadBpsAt(lag: number): number {
    if (lag < 0 || lag >= this.filled) return 0;
    const slot = this.slotAtLag(lag);
    const mid = 0.5 * (this.askRing[slot] + this.bidRing[slot]);
    if (mid <= 0) return 0;
    return ((this.askRing[slot] - this.bidRing[slot]) / mid) * 10000;
  }

  public customFactorAt(lag: number, factorIndex: number): number {
    if (lag < 0 || lag >= this.filled || factorIndex < 0 || factorIndex >= MAX_CUSTOM_FACTORS) {
      return 0;
    }
    return this.customFactorRing[this.slotAtLag(lag) * MAX_CUSTOM_FACTORS + factorIndex];
  }

  public logReturnAt(lag: number): number {
    if (lag < 0 || lag + 1 >= this.filled) return 0;
    const c0 = this.closeRing[this.slotAtLag(lag)];
    const c1 = this.closeRing[this.slotAtLag(lag + 1)];
    if (c0 <= 0 || c1 <= 0) return 0;
    return Math.log(c0 / c1);
  }
}
