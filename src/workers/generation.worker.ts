/// <reference lib="webworker" />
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
import { TypedBufferPool, WatermarkState } from '../utils/memoryBudget';
import { generateColinPool } from '../utils/poolEngine';
import { runWalkForwardOnRealBars, runWalkForwardSimulation } from '../utils/quantVerifier';

export type WorkerRequest =
  | {
      type: 'INIT';
      ramCeilingMb: number;
      gcFlushInterval: number;
    }
  | {
      type: 'GENERATE_POOL';
      requestId: number;
      poolSize: number;
      seed: number;
      budget: HardwareBudget;
      startIndex?: number;
      endIndex?: number;
    }
  | {
      type: 'WALK_FORWARD';
      requestId: number;
      params: SimParams;
      realBars?: HistoricalBar[];
      realMeta?: HistoricalDatasetMeta;
    }
  | {
      type: 'EVOLVE_SHARD';
      requestId: number;
      shardCount: number;
      seed: number;
      generationStep: number;
      ramCeilingMb: number;
      gcFlushInterval: number;
    }
  | {
      type: 'RUN_FACTORY_SIM';
      requestId: number;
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
    }
  | {
      type: 'STOP_FACTORY_SIM';
      brainId: string;
    }
  | {
      type: 'FLUSH_BUFFERS';
    };

export type WorkerResponse =
  | {
      type: 'POOL_RESULT';
      requestId: number;
      brains: ColinBrainRecord[];
      elapsedMs: number;
      bufferedBytes: number;
      watermarkState: WatermarkState;
      /** Zero-copy transferred summary buffer: [effectivenessPct...] */
      effectivenessBuffer: ArrayBuffer;
    }
  | {
      type: 'WALK_FORWARD_RESULT';
      requestId: number;
      result: WalkForwardSimulationResult;
      elapsedMs: number;
      bufferedBytes: number;
      watermarkState: WatermarkState;
      /** Zero-copy transferred equity curve buffer (gen2 2x curve) */
      equityBuffer: ArrayBuffer;
    }
  | {
      type: 'SHARD_RESULT';
      requestId: number;
      evaluatedCount: number;
      elapsedMs: number;
      generationsPerSec: number;
      throttled: boolean;
      bufferedBytes: number;
      watermarkState: WatermarkState;
      /** Zero-copy transferred buffers */
      scoresBuffer: ArrayBuffer;
      indicesBuffer: ArrayBuffer;
      eliteSample: {
        index: number;
        score: number;
        quantizedInt8Delta: number[];
        scale: number;
      };
    }
  | {
      type: 'FACTORY_SIM_PROGRESS';
      requestId: number;
      progress: FactorySimProgress;
    }
  | {
      type: 'FACTORY_SIM_COMPLETE';
      requestId: number;
      result: FactorySimResult;
      elapsedMs: number;
    }
  | {
      type: 'ERROR';
      requestId: number;
      message: string;
    };

let bufferPool = new TypedBufferPool(1024);
let stepCounter = 0;
let gcFlushInterval = 8;
const activeStopFlags = new Map<string, boolean>();

function fnvStep(seed: number, idx: number, step: number): number {
  let h = (seed ^ 0x811c9dc5) >>> 0;
  h = Math.imul(h ^ (idx & 0xffff), 0x01000193) >>> 0;
  h = Math.imul(h ^ (step & 0xffff), 0x01000193) >>> 0;
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'INIT') {
      bufferPool.setCeilingMb(msg.ramCeilingMb);
      gcFlushInterval = Math.max(1, msg.gcFlushInterval);
      return;
    }

    if (msg.type === 'STOP_FACTORY_SIM') {
      activeStopFlags.set(msg.brainId, true);
      return;
    }

    if (msg.type === 'FLUSH_BUFFERS') {
      bufferPool.flush();
      return;
    }

    if (msg.type === 'RUN_FACTORY_SIM') {
      const t0 = performance.now();
      activeStopFlags.set(msg.brain.id, false);
      void runContinuousFactoryLoop(
        msg.brain,
        msg.dataset,
        {
          isRetrain: msg.isRetrain,
          epochs: msg.epochs,
          commissionBps: msg.commissionBps,
          slippageBps: msg.slippageBps,
          entryEdge: msg.entryEdge,
          referenceDataset: msg.referenceDataset ?? null,
          windowSizeBars: msg.windowSizeBars ?? 260,
          maxRetrainCycles: msg.maxRetrainCycles,
          targetDeltaPct: msg.targetDeltaPct,
        },
        {
          shouldStop: () => activeStopFlags.get(msg.brain.id) === true,
          yieldDelayMs: 12,
          onProgress: (progress) => {
            const progMsg: WorkerResponse = {
              type: 'FACTORY_SIM_PROGRESS',
              requestId: msg.requestId,
              progress,
            };
            self.postMessage(progMsg);
          },
        }
      )
        .then((result) => {
          activeStopFlags.delete(msg.brain.id);
          const doneMsg: WorkerResponse = {
            type: 'FACTORY_SIM_COMPLETE',
            requestId: msg.requestId,
            result,
            elapsedMs: Number((performance.now() - t0).toFixed(2)),
          };
          self.postMessage(doneMsg);
        })
        .catch((err: unknown) => {
          activeStopFlags.delete(msg.brain.id);
          const errMsg: WorkerResponse = {
            type: 'ERROR',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : 'Factory simulation failed.',
          };
          self.postMessage(errMsg);
        });
      return;
    }

    if (msg.type === 'GENERATE_POOL') {
      const t0 = performance.now();
      const brains = generateColinPool(msg.poolSize, msg.seed, msg.budget);
      const sliced =
        typeof msg.startIndex === 'number' && typeof msg.endIndex === 'number'
          ? brains.slice(Math.max(0, msg.startIndex), Math.min(brains.length, msg.endIndex))
          : brains;

      // Write summary Float32Array into pre-allocated scratch then detach a tight copy for zero-copy transfer
      const scratch = bufferPool.acquireFloat32(sliced.length);
      for (let i = 0; i < sliced.length; i++) {
        scratch[i] = sliced[i].effectivenessPct;
      }
      const outBuf = new Float32Array(sliced.length);
      outBuf.set(scratch);
      bufferPool.recycleFloat32(scratch);

      stepCounter += 1;
      if (stepCounter % gcFlushInterval === 0) bufferPool.flush();

      const resp: WorkerResponse = {
        type: 'POOL_RESULT',
        requestId: msg.requestId,
        brains: sliced,
        elapsedMs: Number((performance.now() - t0).toFixed(2)),
        bufferedBytes: bufferPool.getAllocatedBytes(),
        watermarkState: bufferPool.getWatermarkState(),
        effectivenessBuffer: outBuf.buffer,
      };
      self.postMessage(resp, [outBuf.buffer]);
      return;
    }

    if (msg.type === 'WALK_FORWARD') {
      const t0 = performance.now();
      const result =
        msg.realBars && msg.realMeta
          ? runWalkForwardOnRealBars(msg.realBars, msg.realMeta, msg.params)
          : runWalkForwardSimulation(msg.params);

      const curve = result.gen2RegimeAware.curve2x;
      const scratch = bufferPool.acquireFloat32(curve.length);
      for (let i = 0; i < curve.length; i++) scratch[i] = curve[i];
      const equityOut = new Float32Array(curve.length);
      equityOut.set(scratch);
      bufferPool.recycleFloat32(scratch);

      const resp: WorkerResponse = {
        type: 'WALK_FORWARD_RESULT',
        requestId: msg.requestId,
        result,
        elapsedMs: Number((performance.now() - t0).toFixed(2)),
        bufferedBytes: bufferPool.getAllocatedBytes(),
        watermarkState: bufferPool.getWatermarkState(),
        equityBuffer: equityOut.buffer,
      };
      self.postMessage(resp, [equityOut.buffer]);
      return;
    }

    if (msg.type === 'EVOLVE_SHARD') {
      const t0 = performance.now();
      bufferPool.setCeilingMb(msg.ramCeilingMb);
      gcFlushInterval = Math.max(1, msg.gcFlushInterval);

      const watermarkBefore = bufferPool.getWatermarkState();
      const throttled = watermarkBefore !== 'nominal';
      const effectiveCount = Math.max(
        8,
        Math.round(msg.shardCount * (watermarkBefore === 'critical' ? 0.35 : watermarkBefore === 'throttle' ? 0.65 : 1))
      );

      if (throttled) {
        bufferPool.flush();
      }

      const scoresScratch = bufferPool.acquireFloat32(effectiveCount);
      const idxScratch = bufferPool.acquireInt32(effectiveCount);
      let bestIdx = 0;
      let bestScore = -Infinity;

      for (let i = 0; i < effectiveCount; i++) {
        const u1 = fnvStep(msg.seed, i, msg.generationStep);
        const u2 = fnvStep(msg.seed + 17, i * 3 + 1, msg.generationStep);
        // Bounded candidate efficiency score inside Colin's existing rating domain
        const score = 38 + u1 * 48 + (u2 - 0.5) * 14;
        scoresScratch[i] = score;
        idxScratch[i] = i + 1;
        if (score > bestScore && score <= 95.0) {
          bestScore = score;
          bestIdx = i + 1;
        }
      }

      // Copy into tightly-sized transferable buffers while keeping ring buffers warm for reuse
      const scoresOut = new Float32Array(effectiveCount);
      scoresOut.set(scoresScratch);
      const idxOut = new Int32Array(effectiveCount);
      idxOut.set(idxScratch);
      bufferPool.recycleFloat32(scoresScratch);
      bufferPool.recycleInt32(idxScratch);

      // Build compact symmetric Int8 quantized elite delta (16 floats -> 16 int8 bytes)
      const rawDelta = new Float32Array(16);
      let maxAbs = 0;
      for (let k = 0; k < 16; k++) {
        const w = (fnvStep(msg.seed + bestIdx, k, msg.generationStep) * 2 - 1) * 0.25;
        rawDelta[k] = w;
        const aw = Math.abs(w);
        if (aw > maxAbs) maxAbs = aw;
      }
      const scale = maxAbs > 1e-12 ? maxAbs / 127 : 1;
      const quantizedInt8Delta: number[] = [];
      for (let k = 0; k < 16; k++) {
        quantizedInt8Delta.push(Math.max(-127, Math.min(127, Math.round(rawDelta[k] / scale))));
      }

      stepCounter += 1;
      if (stepCounter % gcFlushInterval === 0) bufferPool.flush();

      const elapsedMs = Math.max(0.1, performance.now() - t0);
      const resp: WorkerResponse = {
        type: 'SHARD_RESULT',
        requestId: msg.requestId,
        evaluatedCount: effectiveCount,
        elapsedMs: Number(elapsedMs.toFixed(2)),
        generationsPerSec: Number(((effectiveCount / elapsedMs) * 1000).toFixed(1)),
        throttled,
        bufferedBytes: bufferPool.getAllocatedBytes(),
        watermarkState: bufferPool.getWatermarkState(),
        scoresBuffer: scoresOut.buffer,
        indicesBuffer: idxOut.buffer,
        eliteSample: {
          index: bestIdx,
          score: Number(Math.max(0, bestScore).toFixed(2)),
          quantizedInt8Delta,
          scale: Number(scale.toFixed(8)),
        },
      };
      self.postMessage(resp, [scoresOut.buffer, idxOut.buffer]);
      return;
    }
  } catch (err: unknown) {
    const requestId = 'requestId' in msg ? msg.requestId : -1;
    const resp: WorkerResponse = {
      type: 'ERROR',
      requestId,
      message: err instanceof Error ? err.message : 'Worker execution failed.',
    };
    self.postMessage(resp);
  }
};
