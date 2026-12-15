// Synchronized Welford/Chan RunningMeanStd normalizer for RL 2.0 factored observations
// Supports online single-sample updates, batch updates, and exact cross-worker merge()
// per Heess et al. (2017) Appendix A.1. Pure headless TypeScript (zero DOM/React/Three).

export interface RunningMeanStdJSON {
  dim: number;
  count: number;
  mean: number[];
  var: number[];
  clip: number;
}

export class RunningMeanStd {
  public readonly dim: number;
  public readonly clip: number;
  public count: number;
  public mean: Float64Array;
  public m2: Float64Array;

  constructor(dim: number, clip = 5.0, initialEpsilonCount = 1e-4) {
    this.dim = dim;
    this.clip = clip;
    this.count = initialEpsilonCount;
    this.mean = new Float64Array(dim);
    this.m2 = new Float64Array(dim);
    // Initialize variance to 1.0 scaled by initialEpsilonCount so early normalization is identity-like
    for (let i = 0; i < dim; i++) {
      this.m2[i] = initialEpsilonCount;
    }
  }

  public reset(initialEpsilonCount = 1e-4): void {
    this.count = initialEpsilonCount;
    this.mean.fill(0);
    for (let i = 0; i < this.dim; i++) {
      this.m2[i] = initialEpsilonCount;
    }
  }

  /**
   * Online Welford update with a single observation vector.
   */
  public update(x: Float32Array | Float64Array): void {
    this.count += 1;
    const invN = 1 / this.count;
    for (let i = 0; i < this.dim; i++) {
      const xi = Number.isFinite(x[i]) ? x[i] : 0;
      const delta = xi - this.mean[i];
      this.mean[i] += delta * invN;
      const delta2 = xi - this.mean[i];
      this.m2[i] += delta * delta2;
    }
  }

  /**
   * Chan's parallel batch update from flat packed Float32Array [batchSize * dim].
   */
  public updateBatch(flatBatch: Float32Array, batchSize: number): void {
    if (batchSize <= 0) return;
    const batchMean = new Float64Array(this.dim);
    const batchM2 = new Float64Array(this.dim);

    for (let b = 0; b < batchSize; b++) {
      const off = b * this.dim;
      for (let i = 0; i < this.dim; i++) {
        const xi = Number.isFinite(flatBatch[off + i]) ? flatBatch[off + i] : 0;
        batchMean[i] += xi;
      }
    }
    const invB = 1 / batchSize;
    for (let i = 0; i < this.dim; i++) {
      batchMean[i] *= invB;
    }
    for (let b = 0; b < batchSize; b++) {
      const off = b * this.dim;
      for (let i = 0; i < this.dim; i++) {
        const xi = Number.isFinite(flatBatch[off + i]) ? flatBatch[off + i] : 0;
        const d = xi - batchMean[i];
        batchM2[i] += d * d;
      }
    }

    this.mergeMoments(batchSize, batchMean, batchM2);
  }

  /**
   * Exact Chan's parallel variance merge with another RunningMeanStd instance (e.g. from a Web Worker).
   */
  public merge(other: RunningMeanStd): void {
    if (other.dim !== this.dim) {
      throw new Error(`RunningMeanStd.merge dim mismatch: ${this.dim} vs ${other.dim}`);
    }
    if (other.count <= 0) return;
    this.mergeMoments(other.count, other.mean, other.m2);
  }

  private mergeMoments(
    otherCount: number,
    otherMean: Float64Array,
    otherM2: Float64Array,
  ): void {
    const nA = this.count;
    const nB = otherCount;
    const total = nA + nB;
    if (total <= 0) return;

    const factor = (nA * nB) / total;
    for (let i = 0; i < this.dim; i++) {
      const delta = otherMean[i] - this.mean[i];
      this.mean[i] = this.mean[i] + delta * (nB / total);
      this.m2[i] = this.m2[i] + otherM2[i] + delta * delta * factor;
    }
    this.count = total;
  }

  public getVariance(i: number): number {
    if (this.count <= 1e-6) return 1.0;
    const v = this.m2[i] / this.count;
    return v > 1e-4 ? v : 1e-4;
  }

  /**
   * Normalizes `raw` into `out` (or a newly allocated Float32Array), clipped to [-clip, +clip].
   */
  public normalize(raw: Float32Array, out?: Float32Array): Float32Array {
    const dst = out ?? new Float32Array(this.dim);
    const c = this.clip;
    const invCount = this.count > 1e-6 ? 1 / this.count : 1;
    for (let i = 0; i < this.dim; i++) {
      const xi = Number.isFinite(raw[i]) ? raw[i] : 0;
      const v = this.m2[i] * invCount;
      const std = Math.sqrt(v > 1e-4 ? v : 1e-4);
      let z = (xi - this.mean[i]) / std;
      if (!Number.isFinite(z)) z = 0;
      else if (z > c) z = c;
      else if (z < -c) z = -c;
      dst[i] = z;
    }
    return dst;
  }

  public clone(): RunningMeanStd {
    const copy = new RunningMeanStd(this.dim, this.clip, 0);
    copy.count = this.count;
    copy.mean.set(this.mean);
    copy.m2.set(this.m2);
    return copy;
  }

  public copyFrom(other: RunningMeanStd): void {
    if (other.dim !== this.dim) {
      throw new Error(`RunningMeanStd.copyFrom dim mismatch: ${this.dim} vs ${other.dim}`);
    }
    this.count = other.count;
    this.mean.set(other.mean);
    this.m2.set(other.m2);
  }

  public toJSON(): RunningMeanStdJSON {
    const invCount = this.count > 1e-6 ? 1 / this.count : 1;
    const variance: number[] = new Array(this.dim);
    const meanArr: number[] = new Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      meanArr[i] = this.mean[i];
      const v = this.m2[i] * invCount;
      variance[i] = v > 1e-4 ? v : 1e-4;
    }
    return {
      dim: this.dim,
      count: this.count,
      mean: meanArr,
      var: variance,
      clip: this.clip,
    };
  }

  public static fromJSON(json: RunningMeanStdJSON): RunningMeanStd {
    const rms = new RunningMeanStd(json.dim, json.clip ?? 5.0, 0);
    rms.count = Math.max(1e-4, Number.isFinite(json.count) ? json.count : 1e-4);
    for (let i = 0; i < json.dim; i++) {
      rms.mean[i] = Number.isFinite(json.mean[i]) ? json.mean[i] : 0;
      const v = Number.isFinite(json.var[i]) && json.var[i] > 1e-4 ? json.var[i] : 1.0;
      rms.m2[i] = v * rms.count;
    }
    return rms;
  }
}
