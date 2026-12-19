/**
 * Per-Device RAM Profiler, Adaptive Memory Ceiling & Typed Buffer Ring Pool.
 *
 * Caps Android/Pixel WebView tensor & population allocations at <= 25–30% of
 * detected device RAM (~1.5 GB hard ceiling on Pixel-class devices) to prevent
 * UI stalls, GC thrashing, and Android Low Memory Killer (LMK) WebView kills.
 */

export type WatermarkState = 'nominal' | 'throttle' | 'critical';

export interface MemoryBudget {
  deviceClass: 'workstation' | 'desktop' | 'tablet' | 'mobile';
  isAndroidWebView: boolean;
  totalRamGb: number;
  cpuCores: number;
  /** Fraction of total RAM permitted for active worker/tensor buffers (0.25–0.30 on mobile). */
  ramFraction: number;
  /** Hard ceiling in MB for active Colin buffers & population shards. */
  ramCeilingMb: number;
  /** Current reported JS heap or tracked buffer allocation in MB. */
  activeHeapMb: number;
  /** Source of activeHeapMb measurement. */
  heapSource: 'performance.memory' | 'tracked_buffers';
  /** Percentage of ramCeilingMb currently consumed [0..100+]. */
  heapUtilizationPct: number;
  watermarkState: WatermarkState;
  /** Adaptive shard hyperparameters derived strictly from ramCeilingMb & CPU cores. */
  maxPopulationShardSize: number;
  datasetChunkWindow: number;
  workerThreadCount: number;
  gcFlushInterval: number;
}

export interface ShardedAllocation {
  localRamMb: number;
  peerRamMb: number;
  localPct: number;
  peerPct: number;
  localPopulationCount: number;
  peerPopulationCount: number;
  localBarRange: [number, number];
  peerBarRange: [number, number];
}

interface PerformanceWithMemory extends Performance {
  memory?: {
    usedJSHeapSize: number;
    totalJSHeapSize: number;
    jsHeapSizeLimit: number;
  };
}

interface NavigatorWithMemory extends Navigator {
  deviceMemory?: number;
}

const MB = 1024 * 1024;
const PIXEL_WEBVIEW_HARD_CAP_MB = 1536; // ~1.5 GB hard safety cap on Android/Pixel WebView
const DESKTOP_DEFAULT_CAP_MB = 4096;
const WATERMARK_THROTTLE_RATIO = 0.75;
const WATERMARK_CRITICAL_RATIO = 0.88;

export function detectAndroidWebView(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  const hasCapacitor =
    typeof window !== 'undefined' &&
    Boolean(
      (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor?.isNativePlatform?.()
    );
  const isAndroid = /Android/i.test(ua);
  const isWebView = /;\s*wv\)|Version\/\d+\.\d+.*Chrome\/\d+.*Mobile/i.test(ua);
  return hasCapacitor || (isAndroid && isWebView);
}

export function sampleJsHeapMb(): { mb: number; source: 'performance.memory' | 'tracked_buffers' } | null {
  if (typeof performance === 'undefined') return null;
  const mem = (performance as PerformanceWithMemory).memory;
  if (mem && Number.isFinite(mem.usedJSHeapSize) && mem.usedJSHeapSize > 0) {
    return { mb: mem.usedJSHeapSize / MB, source: 'performance.memory' };
  }
  return null;
}

export function profileMemoryBudget(trackedBufferBytes = 0): MemoryBudget {
  const nav = typeof navigator !== 'undefined' ? (navigator as NavigatorWithMemory) : undefined;
  const ua = nav?.userAgent || '';
  const cpuCores = Math.max(1, Math.min(64, Number(nav?.hardwareConcurrency) || 4));
  const isAndroidWebView = detectAndroidWebView();
  const isMobileUa = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  const isSmallScreen = typeof window !== 'undefined' && window.innerWidth > 0 && window.innerWidth < 768;
  const isMobile = isAndroidWebView || isMobileUa || isSmallScreen;

  // navigator.deviceMemory is bucketed (e.g., 2, 4, 8 GB); default conservatively
  const reportedRam = nav?.deviceMemory;
  const totalRamGb = Math.max(
    1,
    typeof reportedRam === 'number' && Number.isFinite(reportedRam) && reportedRam > 0
      ? reportedRam
      : isMobile
      ? 6
      : cpuCores >= 12
      ? 16
      : 8
  );

  // Strict mobile cap: 25–30% of RAM, hard-capped at 1,536 MB (~1.5 GB) for Android/Pixel WebView
  const ramFraction = isMobile ? (totalRamGb <= 4 ? 0.25 : 0.28) : 0.35;
  const rawCeilingMb = totalRamGb * 1024 * ramFraction;
  const perfMem = typeof performance !== 'undefined' ? (performance as PerformanceWithMemory).memory : undefined;
  const jsLimitCapMb =
    perfMem && Number.isFinite(perfMem.jsHeapSizeLimit) && perfMem.jsHeapSizeLimit > 0
      ? (perfMem.jsHeapSizeLimit / MB) * 0.72
      : Infinity;

  const ramCeilingMb = Math.max(
    128,
    Math.round(Math.min(rawCeilingMb, isMobile ? PIXEL_WEBVIEW_HARD_CAP_MB : DESKTOP_DEFAULT_CAP_MB, jsLimitCapMb))
  );

  const trackedMb = Math.max(0, trackedBufferBytes) / MB;
  const heapSample = sampleJsHeapMb();
  const activeHeapMb = Number(
    (heapSample ? Math.max(heapSample.mb, trackedMb) : trackedMb).toFixed(1)
  );
  const heapSource = heapSample ? 'performance.memory' : 'tracked_buffers';
  const ratio = ramCeilingMb > 0 ? activeHeapMb / ramCeilingMb : 1;
  const heapUtilizationPct = Number(Math.min(150, ratio * 100).toFixed(1));
  const watermarkState: WatermarkState =
    ratio >= WATERMARK_CRITICAL_RATIO
      ? 'critical'
      : ratio >= WATERMARK_THROTTLE_RATIO
      ? 'throttle'
      : 'nominal';

  const deviceClass: MemoryBudget['deviceClass'] =
    !isMobile && totalRamGb >= 24 && cpuCores >= 12
      ? 'workstation'
      : !isMobile && totalRamGb >= 8 && cpuCores >= 6
      ? 'desktop'
      : isMobile && totalRamGb >= 6 && !isSmallScreen
      ? 'tablet'
      : 'mobile';

  // Adaptive hyperparameters scaled down dynamically when memory pressure rises
  const pressureScale = watermarkState === 'critical' ? 0.35 : watermarkState === 'throttle' ? 0.65 : 1.0;
  const basePopShard = Math.max(16, Math.min(2000, Math.floor((ramCeilingMb / 1.8) * pressureScale)));
  const maxPopulationShardSize = isMobile ? Math.min(512, basePopShard) : basePopShard;
  const datasetChunkWindow = Math.max(
    240,
    Math.min(isMobile ? 2400 : 12000, Math.floor((ramCeilingMb * 4) * pressureScale))
  );
  // Reserve at least 1 core for UI/compositor & WebRTC networking
  const workerThreadCount = isMobile
    ? Math.max(1, Math.min(2, cpuCores - 2))
    : Math.max(1, Math.min(4, cpuCores - 1));
  const gcFlushInterval =
    watermarkState === 'critical' ? 2 : watermarkState === 'throttle' ? 5 : isMobile ? 8 : 16;

  return {
    deviceClass,
    isAndroidWebView,
    totalRamGb,
    cpuCores,
    ramFraction,
    ramCeilingMb,
    activeHeapMb,
    heapSource,
    heapUtilizationPct,
    watermarkState,
    maxPopulationShardSize,
    datasetChunkWindow,
    workerThreadCount,
    gcFlushInterval,
  };
}

/**
 * Computes proportional shard allocations between two devices strictly from their
 * reported RAM ceilings so neither device ever loads the other's slice.
 */
export function computeShardedAllocation(
  totalPopulation: number,
  totalBars: number,
  localRamCeilingMb: number,
  peerRamCeilingMb: number | null
): ShardedAllocation {
  const safeLocal = Math.max(64, localRamCeilingMb);
  const safePeer = peerRamCeilingMb && Number.isFinite(peerRamCeilingMb) && peerRamCeilingMb > 0 ? peerRamCeilingMb : 0;
  const totalRam = safeLocal + safePeer;
  const localRatio = safePeer > 0 ? safeLocal / totalRam : 1;
  const localPct = Math.round(localRatio * 100);
  const peerPct = safePeer > 0 ? 100 - localPct : 0;

  const pop = Math.max(0, Math.round(totalPopulation));
  const localPopulationCount = safePeer > 0 ? Math.round(pop * localRatio) : pop;
  const peerPopulationCount = Math.max(0, pop - localPopulationCount);

  const bars = Math.max(0, Math.round(totalBars));
  const splitBar = safePeer > 0 ? Math.round(bars * localRatio) : bars;

  return {
    localRamMb: Math.round(safeLocal),
    peerRamMb: Math.round(safePeer),
    localPct,
    peerPct,
    localPopulationCount,
    peerPopulationCount,
    localBarRange: [0, splitBar],
    peerBarRange: [splitBar, bars],
  };
}

/**
 * Pre-allocated Float32Array / Int32Array ring buffer pool eliminating per-generation GC stalls.
 * Automatically flushes & throttles allocations when approaching the hard memory ceiling.
 */
export class TypedBufferPool {
  private floatPool = new Map<number, Float32Array[]>();
  private intPool = new Map<number, Int32Array[]>();
  private maxBytes: number;
  private allocatedBytes = 0;

  constructor(maxCeilingMb: number) {
    // Pool holds reusable scratch buffers capped strictly at 20% of the device RAM ceiling
    this.maxBytes = Math.max(2 * MB, Math.floor(maxCeilingMb * 0.2 * MB));
  }

  setCeilingMb(maxCeilingMb: number): void {
    this.maxBytes = Math.max(2 * MB, Math.floor(maxCeilingMb * 0.2 * MB));
    if (this.allocatedBytes > this.maxBytes) {
      this.flush();
    }
  }

  getAllocatedBytes(): number {
    return this.allocatedBytes;
  }

  getWatermarkState(): WatermarkState {
    const ratio = this.maxBytes > 0 ? this.allocatedBytes / this.maxBytes : 1;
    if (ratio >= WATERMARK_CRITICAL_RATIO) return 'critical';
    if (ratio >= WATERMARK_THROTTLE_RATIO) return 'throttle';
    return 'nominal';
  }

  acquireFloat32(length: number): Float32Array {
    const bucket = Math.max(64, 1 << Math.ceil(Math.log2(Math.max(1, length))));
    const list = this.floatPool.get(bucket);
    if (list && list.length > 0) {
      const buf = list.pop()!;
      buf.fill(0);
      return buf.subarray(0, length);
    }
    const bytes = bucket * 4;
    if (this.allocatedBytes + bytes > this.maxBytes) {
      this.flush();
    }
    this.allocatedBytes += bytes;
    return new Float32Array(bucket).subarray(0, length);
  }

  recycleFloat32(view: Float32Array): void {
    if (!view || view.buffer.byteLength === 0) return;
    const full = new Float32Array(view.buffer);
    const bucket = full.length;
    if (this.allocatedBytes > this.maxBytes) {
      this.allocatedBytes = Math.max(0, this.allocatedBytes - full.byteLength);
      return;
    }
    let list = this.floatPool.get(bucket);
    if (!list) {
      list = [];
      this.floatPool.set(bucket, list);
    }
    if (list.length < 8) {
      list.push(full);
    } else {
      this.allocatedBytes = Math.max(0, this.allocatedBytes - full.byteLength);
    }
  }

  acquireInt32(length: number): Int32Array {
    const bucket = Math.max(64, 1 << Math.ceil(Math.log2(Math.max(1, length))));
    const list = this.intPool.get(bucket);
    if (list && list.length > 0) {
      const buf = list.pop()!;
      buf.fill(0);
      return buf.subarray(0, length);
    }
    const bytes = bucket * 4;
    if (this.allocatedBytes + bytes > this.maxBytes) {
      this.flush();
    }
    this.allocatedBytes += bytes;
    return new Int32Array(bucket).subarray(0, length);
  }

  recycleInt32(view: Int32Array): void {
    if (!view || view.buffer.byteLength === 0) return;
    const full = new Int32Array(view.buffer);
    const bucket = full.length;
    if (this.allocatedBytes > this.maxBytes) {
      this.allocatedBytes = Math.max(0, this.allocatedBytes - full.byteLength);
      return;
    }
    let list = this.intPool.get(bucket);
    if (!list) {
      list = [];
      this.intPool.set(bucket, list);
    }
    if (list.length < 8) {
      list.push(full);
    } else {
      this.allocatedBytes = Math.max(0, this.allocatedBytes - full.byteLength);
    }
  }

  flush(): void {
    this.floatPool.clear();
    this.intPool.clear();
    this.allocatedBytes = 0;
  }
}
