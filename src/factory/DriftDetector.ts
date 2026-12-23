/**
 * O(1) Page-Hinkley Concept Drift Detector (`DriftDetector`).
 *
 * Tracks cumulative prediction residual deviations in constant memory.
 * When drift triggers (`DRIFT_DETECTED`), signals halt and the brain enters
 * binary fate enforcement: Retrain (Re-Education) or Prune (Permanent Deletion).
 */

export interface DriftState {
  status: 'NOMINAL' | 'DRIFT_DETECTED';
  samples: number;
  phStat: number;
  threshold: number;
  meanResidual: number;
}

export class DriftDetector {
  public samples = 0;
  public meanResidual = 0;
  public cumSum = 0;
  public minCumSum = 0;
  public driftDetected = false;

  private readonly delta: number;
  private readonly threshold: number;

  constructor(delta = 0.015, threshold = 1.65) {
    this.delta = delta;
    this.threshold = threshold;
  }

  public reset(): void {
    this.samples = 0;
    this.meanResidual = 0;
    this.cumSum = 0;
    this.minCumSum = 0;
    this.driftDetected = false;
  }

  public update(absResidual: number): DriftState {
    if (!Number.isFinite(absResidual)) return this.getState();
    this.samples += 1;
    const x = Math.max(0, Math.min(5, absResidual));
    this.meanResidual += (x - this.meanResidual) / this.samples;
    this.cumSum += x - this.meanResidual - this.delta;
    if (this.cumSum < this.minCumSum) {
      this.minCumSum = this.cumSum;
    }
    const ph = this.cumSum - this.minCumSum;
    if (this.samples >= 12 && ph > this.threshold) {
      this.driftDetected = true;
    }
    return this.getState();
  }

  public getState(): DriftState {
    return {
      status: this.driftDetected ? 'DRIFT_DETECTED' : 'NOMINAL',
      samples: this.samples,
      phStat: Number((this.cumSum - this.minCumSum).toFixed(4)),
      threshold: this.threshold,
      meanResidual: Number(this.meanResidual.toFixed(4)),
    };
  }
}
