import type { IngestedDataset } from '../buffer/CustomDatasetIngestor';
import type { FactoryBrainRecord, SimWindowBars } from '../factory/BrainLifecycleStore';
import {
  FactorySimProgress,
  FactorySimResult,
  runContinuousFactoryLoop,
} from '../factory/CurriculumTrainer';
import {
  ColinBrainRecord,
  HardwareBudget,
  HistoricalBar,
  HistoricalDatasetMeta,
  SimParams,
  WalkForwardSimulationResult,
} from '../types';
import { MemoryBudget, WatermarkState } from './memoryBudget';
import { generateColinPool } from './poolEngine';
import { runWalkForwardOnRealBars, runWalkForwardSimulation } from './quantVerifier';
import type { WorkerRequest, WorkerResponse } from '../workers/generation.worker';

export interface WorkerPoolTelemetry {
  activeWorkers: number;
  generationsPerSec: number;
  lastBatchMs: number;
  bufferedBytes: number;
  watermarkState: WatermarkState;
  throttled: boolean;
  usingWorkers: boolean;
}

type PendingEntry = {
  resolve: (resp: WorkerResponse) => void;
  reject: (err: Error) => void;
};

export class GenerationWorkerPool {
  private workers: Worker[] = [];
  private rrIndex = 0;
  private nextRequestId = 1;
  private pending = new Map<number, PendingEntry>();
  private progressHandlers = new Map<number, (progress: FactorySimProgress) => void>();
  private activeBrainWorkers = new Map<string, Worker>();
  private activeLocalStops = new Map<string, () => void>();
  private telemetry: WorkerPoolTelemetry = {
    activeWorkers: 0,
    generationsPerSec: 0,
    lastBatchMs: 0,
    bufferedBytes: 0,
    watermarkState: 'nominal',
    throttled: false,
    usingWorkers: false,
  };

  constructor(budget: MemoryBudget) {
    this.init(budget);
  }

  private init(budget: MemoryBudget): void {
    if (typeof Worker === 'undefined') return;
    const count = Math.max(1, Math.min(4, budget.workerThreadCount));
    try {
      for (let i = 0; i < count; i++) {
        const w = new Worker(new URL('../workers/generation.worker.ts', import.meta.url), {
          type: 'module',
        });
        w.onmessage = (evt: MessageEvent<WorkerResponse>) => this.handleMessage(evt.data);
        w.onerror = (err) => {
          console.error('Colin generation worker error:', err.message);
        };
        w.postMessage({
          type: 'INIT',
          ramCeilingMb: budget.ramCeilingMb,
          gcFlushInterval: budget.gcFlushInterval,
        } satisfies WorkerRequest);
        this.workers.push(w);
      }
      this.telemetry.activeWorkers = this.workers.length;
      this.telemetry.usingWorkers = this.workers.length > 0;
    } catch {
      this.terminate();
    }
  }

  private handleMessage(resp: WorkerResponse): void {
    if (resp.type === 'FACTORY_SIM_PROGRESS') {
      const cb = this.progressHandlers.get(resp.requestId);
      if (cb) cb(resp.progress);
      return;
    }
    if (resp.type === 'ERROR') {
      this.progressHandlers.delete(resp.requestId);
      const entry = this.pending.get(resp.requestId);
      if (entry) {
        this.pending.delete(resp.requestId);
        entry.reject(new Error(resp.message));
      }
      return;
    }
    if (resp.type === 'FACTORY_SIM_COMPLETE') {
      this.telemetry.lastBatchMs = resp.elapsedMs;
      this.progressHandlers.delete(resp.requestId);
      this.activeBrainWorkers.delete(resp.result.brain.id);
      const entry = this.pending.get(resp.requestId);
      if (entry) {
        this.pending.delete(resp.requestId);
        entry.resolve(resp);
      }
      return;
    }
    this.telemetry.lastBatchMs = resp.elapsedMs;
    this.telemetry.bufferedBytes = resp.bufferedBytes;
    this.telemetry.watermarkState = resp.watermarkState;
    if (resp.type === 'SHARD_RESULT') {
      this.telemetry.generationsPerSec = resp.generationsPerSec;
      this.telemetry.throttled = resp.throttled;
    } else if (resp.type === 'POOL_RESULT' && resp.elapsedMs > 0) {
      this.telemetry.generationsPerSec = Number(
        ((resp.brains.length / Math.max(0.1, resp.elapsedMs)) * 1000).toFixed(1)
      );
    }
    const entry = this.pending.get(resp.requestId);
    if (entry) {
      this.pending.delete(resp.requestId);
      entry.resolve(resp);
    }
  }

  private dispatch(msg: WorkerRequest): Promise<WorkerResponse> {
    if (this.workers.length === 0) {
      return Promise.reject(new Error('No Web Workers available.'));
    }
    const worker = this.workers[this.rrIndex % this.workers.length];
    this.rrIndex += 1;
    const reqId = 'requestId' in msg ? msg.requestId : this.nextRequestId++;
    return new Promise((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject });
      worker.postMessage(msg);
    });
  }

  getTelemetry(): WorkerPoolTelemetry {
    return { ...this.telemetry };
  }

  flushBuffers(): void {
    for (const w of this.workers) {
      w.postMessage({ type: 'FLUSH_BUFFERS' } satisfies WorkerRequest);
    }
    this.telemetry.bufferedBytes = 0;
  }

  async generatePool(
    poolSize: number,
    seed: number,
    budget: HardwareBudget
  ): Promise<ColinBrainRecord[]> {
    if (this.workers.length === 0) {
      const t0 = performance.now();
      const brains = generateColinPool(poolSize, seed, budget);
      this.telemetry.lastBatchMs = Number((performance.now() - t0).toFixed(2));
      this.telemetry.generationsPerSec = Number(
        ((brains.length / Math.max(0.1, this.telemetry.lastBatchMs)) * 1000).toFixed(1)
      );
      return brains;
    }
    const resp = await this.dispatch({
      type: 'GENERATE_POOL',
      requestId: this.nextRequestId++,
      poolSize,
      seed,
      budget,
    });
    if (resp.type !== 'POOL_RESULT') throw new Error('Unexpected worker response.');
    return resp.brains;
  }

  async runWalkForward(
    params: SimParams,
    realBars?: HistoricalBar[],
    realMeta?: HistoricalDatasetMeta
  ): Promise<WalkForwardSimulationResult> {
    if (this.workers.length === 0) {
      const t0 = performance.now();
      const result =
        realBars && realMeta
          ? runWalkForwardOnRealBars(realBars, realMeta, params)
          : runWalkForwardSimulation(params);
      this.telemetry.lastBatchMs = Number((performance.now() - t0).toFixed(2));
      return result;
    }
    const resp = await this.dispatch({
      type: 'WALK_FORWARD',
      requestId: this.nextRequestId++,
      params,
      realBars,
      realMeta,
    });
    if (resp.type !== 'WALK_FORWARD_RESULT') throw new Error('Unexpected worker response.');
    return resp.result;
  }

  async evolveShard(
    shardCount: number,
    seed: number,
    generationStep: number,
    budget: MemoryBudget
  ): Promise<{
    evaluatedCount: number;
    generationsPerSec: number;
    throttled: boolean;
    eliteSample: {
      index: number;
      score: number;
      quantizedInt8Delta: number[];
      scale: number;
    };
  }> {
    if (this.workers.length === 0) {
      return {
        evaluatedCount: Math.min(shardCount, 64),
        generationsPerSec: 0,
        throttled: false,
        eliteSample: { index: 1, score: 62.5, quantizedInt8Delta: [], scale: 1 },
      };
    }
    const resp = await this.dispatch({
      type: 'EVOLVE_SHARD',
      requestId: this.nextRequestId++,
      shardCount,
      seed,
      generationStep,
      ramCeilingMb: budget.ramCeilingMb,
      gcFlushInterval: budget.gcFlushInterval,
    });
    if (resp.type !== 'SHARD_RESULT') throw new Error('Unexpected worker response.');
    return {
      evaluatedCount: resp.evaluatedCount,
      generationsPerSec: resp.generationsPerSec,
      throttled: resp.throttled,
      eliteSample: resp.eliteSample,
    };
  }

  isBrainRunning(brainId: string): boolean {
    return this.activeBrainWorkers.has(brainId) || this.activeLocalStops.has(brainId);
  }

  stopFactorySim(brainId: string): boolean {
    const worker = this.activeBrainWorkers.get(brainId);
    if (worker) {
      worker.postMessage({ type: 'STOP_FACTORY_SIM', brainId } satisfies WorkerRequest);
      return true;
    }
    const localStop = this.activeLocalStops.get(brainId);
    if (localStop) {
      localStop();
      return true;
    }
    return false;
  }

  async runFactorySim(
    params: {
      brain: FactoryBrainRecord;
      dataset: IngestedDataset;
      referenceDataset?: IngestedDataset | null;
      isRetrain: boolean;
      epochs?: number;
      commissionBps?: number;
      slippageBps?: number;
      entryEdge?: number;
      windowSizeBars?: SimWindowBars;
      maxRetrainCycles?: number;
      targetDeltaPct?: number;
    },
    onProgress?: (progress: FactorySimProgress) => void
  ): Promise<FactorySimResult> {
    if (this.workers.length === 0) {
      let stopped = false;
      this.activeLocalStops.set(params.brain.id, () => {
        stopped = true;
      });
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      try {
        const result = await runContinuousFactoryLoop(
          params.brain,
          params.dataset,
          {
            isRetrain: params.isRetrain,
            epochs: params.epochs,
            commissionBps: params.commissionBps,
            slippageBps: params.slippageBps,
            entryEdge: params.entryEdge,
            referenceDataset: params.referenceDataset ?? null,
            windowSizeBars: params.windowSizeBars ?? 260,
            maxRetrainCycles: params.maxRetrainCycles,
            targetDeltaPct: params.targetDeltaPct,
          },
          {
            shouldStop: () => stopped,
            onProgress,
            yieldDelayMs: 8,
          }
        );
        this.telemetry.lastBatchMs = Number(
          ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)
        );
        return result;
      } finally {
        this.activeLocalStops.delete(params.brain.id);
      }
    }

    const reqId = this.nextRequestId++;
    const worker = this.workers[this.rrIndex % this.workers.length];
    this.rrIndex += 1;
    this.activeBrainWorkers.set(params.brain.id, worker);
    if (onProgress) {
      this.progressHandlers.set(reqId, onProgress);
    }

    try {
      const resp = await new Promise<WorkerResponse>((resolve, reject) => {
        this.pending.set(reqId, { resolve, reject });
        worker.postMessage({
          type: 'RUN_FACTORY_SIM',
          requestId: reqId,
          brain: params.brain,
          dataset: params.dataset,
          referenceDataset: params.referenceDataset ?? null,
          isRetrain: params.isRetrain,
          epochs: params.epochs,
          commissionBps: params.commissionBps,
          slippageBps: params.slippageBps,
          entryEdge: params.entryEdge,
          windowSizeBars: params.windowSizeBars ?? 260,
          maxRetrainCycles: params.maxRetrainCycles,
          targetDeltaPct: params.targetDeltaPct,
        } satisfies WorkerRequest);
      });
      if (resp.type !== 'FACTORY_SIM_COMPLETE') throw new Error('Unexpected worker response.');
      return resp.result;
    } finally {
      this.progressHandlers.delete(reqId);
      if (this.activeBrainWorkers.get(params.brain.id) === worker) {
        this.activeBrainWorkers.delete(params.brain.id);
      }
    }
  }

  terminate(): void {
    for (const stop of this.activeLocalStops.values()) {
      stop();
    }
    this.activeLocalStops.clear();
    this.activeBrainWorkers.clear();
    this.progressHandlers.clear();
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
    this.telemetry.activeWorkers = 0;
    this.telemetry.usingWorkers = false;
    for (const entry of this.pending.values()) {
      entry.reject(new Error('Worker pool terminated.'));
    }
    this.pending.clear();
  }
}
