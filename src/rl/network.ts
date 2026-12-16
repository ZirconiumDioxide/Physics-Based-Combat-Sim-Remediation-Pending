// Pure TypeScript Float32Array Recurrent MLP (tiny Elman hidden state + 2 hidden layers)
// Zero ML dependencies, microsecond forward pass, zero GC churn, full JSON serialization.

import {
  ACTION_DIM,
  mapLegacyActionIndex,
  YIELD_ACTION_INDEX,
  YIELD_INIT_BIAS,
} from './actionAdapter';
import { OBS_DIM } from './obsEncoder';
import { SeededRng } from './prng';

export interface PolicyArchitecture {
  obsDim: number;
  recurrentDim: number;
  hidden1: number;
  hidden2: number;
  actionDim: number;
}

export const DEFAULT_POLICY_ARCH: PolicyArchitecture = {
  obsDim: OBS_DIM, // 49
  recurrentDim: 12, // tiny Elman recurrent context
  hidden1: 32, // first 12 units carry recurrent memory to next tick
  hidden2: 24,
  actionDim: ACTION_DIM, // 22
};

export interface SerializedNeuralPolicy {
  version: 1;
  arch: PolicyArchitecture;
  metadata?: {
    name?: string;
    generation?: number;
    elo?: number;
    rulesetId?: string;
    loadout?: string;
    arenaId?: string;
    savedAt?: string;
  };
  params: number[];
}

export function computeParamCount(arch: PolicyArchitecture): number {
  const in1 = arch.obsDim + arch.recurrentDim;
  const w1 = in1 * arch.hidden1;
  const b1 = arch.hidden1;
  const w2 = arch.hidden1 * arch.hidden2;
  const b2 = arch.hidden2;
  const w3 = arch.hidden2 * arch.actionDim;
  const b3 = arch.actionDim;
  return w1 + b1 + w2 + b2 + w3 + b3;
}

export class NeuralPolicy {
  public readonly arch: PolicyArchitecture;
  public readonly paramCount: number;
  private params: Float32Array;

  // Pre-allocated scratch buffers (zero heap allocation inside forward())
  private inputConcat: Float32Array;
  private recurrentState: Float32Array;
  private h1: Float32Array;
  private h2: Float32Array;
  private out: Float32Array;

  // Parameter slice offsets
  private readonly offW1: number;
  private readonly offB1: number;
  private readonly offW2: number;
  private readonly offB2: number;
  private readonly offW3: number;
  private readonly offB3: number;

  constructor(
    arch: PolicyArchitecture = DEFAULT_POLICY_ARCH,
    initSeed = 42,
    initialParams?: Float32Array,
  ) {
    this.arch = { ...arch };
    this.paramCount = computeParamCount(this.arch);
    this.params = new Float32Array(this.paramCount);

    const in1 = arch.obsDim + arch.recurrentDim;
    this.offW1 = 0;
    this.offB1 = this.offW1 + in1 * arch.hidden1;
    this.offW2 = this.offB1 + arch.hidden1;
    this.offB2 = this.offW2 + arch.hidden1 * arch.hidden2;
    this.offW3 = this.offB2 + arch.hidden2;
    this.offB3 = this.offW3 + arch.hidden2 * arch.actionDim;

    this.inputConcat = new Float32Array(in1);
    this.recurrentState = new Float32Array(arch.recurrentDim);
    this.h1 = new Float32Array(arch.hidden1);
    this.h2 = new Float32Array(arch.hidden2);
    this.out = new Float32Array(arch.actionDim);

    if (initialParams) {
      this.setParams(initialParams);
    } else {
      this.initXavier(initSeed);
    }
  }

  private initXavier(seed: number): void {
    const rng = new SeededRng(seed);
    const { obsDim, recurrentDim, hidden1, hidden2, actionDim } = this.arch;
    const in1 = obsDim + recurrentDim;

    const scale1 = Math.sqrt(1.0 / in1) * 0.65;
    for (let i = 0; i < in1 * hidden1; i++) {
      this.params[this.offW1 + i] = rng.randn() * scale1;
    }
    const scale2 = Math.sqrt(1.0 / hidden1) * 0.65;
    for (let i = 0; i < hidden1 * hidden2; i++) {
      this.params[this.offW2 + i] = rng.randn() * scale2;
    }
    // Small output layer init so initial policies start near neutral athletic stance
    const scale3 = Math.sqrt(1.0 / hidden2) * 0.25;
    for (let i = 0; i < hidden2 * actionDim; i++) {
      this.params[this.offW3 + i] = rng.randn() * scale3;
    }
    // Anti-cowardice safeguard: bias 15th yieldIntent output to -1.2 (ReLU(tanh(-1.2)) === 0)
    if (actionDim > YIELD_ACTION_INDEX) {
      for (let i = 0; i < hidden2; i++) {
        this.params[this.offW3 + YIELD_ACTION_INDEX * hidden2 + i] *= 0.25;
      }
      this.params[this.offB3 + YIELD_ACTION_INDEX] = YIELD_INIT_BIAS;
    }
  }

  public getParams(): Float32Array {
    return this.params;
  }

  public setParams(next: Float32Array | number[]): void {
    if (next.length !== this.paramCount) {
      throw new Error(
        `NeuralPolicy.setParams length mismatch: expected ${this.paramCount}, got ${next.length}`,
      );
    }
    this.params.set(next);
  }

  public resetHiddenState(): void {
    this.recurrentState.fill(0);
  }

  public clone(): NeuralPolicy {
    const copy = new NeuralPolicy(this.arch, 1, this.params);
    return copy;
  }

  /**
   * Microsecond-level recurrent forward pass with zero heap allocations.
   * Returns a view into the internal action Float32Array (values in [-1, 1]).
   */
  public forward(obs: Float32Array): Float32Array {
    const { obsDim, recurrentDim, hidden1, hidden2, actionDim } = this.arch;
    const in1 = obsDim + recurrentDim;
    const p = this.params;
    const x = this.inputConcat;

    // Concatenate [obs, recurrentState]
    for (let i = 0; i < obsDim; i++) {
      x[i] = obs[i];
    }
    for (let i = 0; i < recurrentDim; i++) {
      x[obsDim + i] = this.recurrentState[i];
    }

    // Layer 1: h1 = tanh(W1 * x + b1)
    let wIdx = this.offW1;
    for (let j = 0; j < hidden1; j++) {
      let sum = p[this.offB1 + j];
      for (let i = 0; i < in1; i++) {
        sum += p[wIdx++] * x[i];
      }
      this.h1[j] = Math.tanh(sum);
    }

    // Update tiny Elman recurrent hidden state (first recurrentDim units of h1)
    for (let i = 0; i < recurrentDim; i++) {
      this.recurrentState[i] = this.h1[i];
    }

    // Layer 2: h2 = tanh(W2 * h1 + b2)
    wIdx = this.offW2;
    for (let j = 0; j < hidden2; j++) {
      let sum = p[this.offB2 + j];
      for (let i = 0; i < hidden1; i++) {
        sum += p[wIdx++] * this.h1[i];
      }
      this.h2[j] = Math.tanh(sum);
    }

    // Output layer: out = tanh(W3 * h2 + b3)
    wIdx = this.offW3;
    for (let j = 0; j < actionDim; j++) {
      let sum = p[this.offB3 + j];
      for (let i = 0; i < hidden2; i++) {
        sum += p[wIdx++] * this.h2[i];
      }
      this.out[j] = Math.tanh(sum);
    }

    return this.out;
  }

  public toJSON(metadata?: SerializedNeuralPolicy['metadata']): SerializedNeuralPolicy {
    return {
      version: 1,
      arch: { ...this.arch },
      metadata,
      params: Array.from(this.params),
    };
  }

  public static fromJSON(data: SerializedNeuralPolicy): NeuralPolicy {
    if (!data || data.version !== 1 || !data.arch || !Array.isArray(data.params)) {
      throw new Error('Invalid serialized NeuralPolicy JSON payload.');
    }
    const expected = computeParamCount(data.arch);
    if (data.params.length !== expected) {
      throw new Error(
        `Serialized policy param count mismatch: expected ${expected}, got ${data.params.length}`,
      );
    }
    // Backward compatibility: cleanly upgrade legacy 14D/15D saved JSON policies to 22D
    if (data.arch.actionDim < ACTION_DIM) {
      const oldADim = data.arch.actionDim;
      const upgradedArch: PolicyArchitecture = {
        ...data.arch,
        actionDim: ACTION_DIM,
      };
      const in1 = data.arch.obsDim + data.arch.recurrentDim;
      const oldW1 = in1 * data.arch.hidden1;
      const oldB1 = data.arch.hidden1;
      const oldW2 = data.arch.hidden1 * data.arch.hidden2;
      const oldB2 = data.arch.hidden2;
      const prefixLen = oldW1 + oldB1 + oldW2 + oldB2;
      const h2 = data.arch.hidden2;
      const oldW3Offset = prefixLen;
      const oldOffB3 = prefixLen + h2 * oldADim;

      const upgradedParams = new Float32Array(computeParamCount(upgradedArch));
      for (let i = 0; i < prefixLen; i++) {
        upgradedParams[i] = data.params[i];
      }
      const newW3Offset = prefixLen;
      const newOffB3 = prefixLen + h2 * ACTION_DIM;
      for (let r = 0; r < oldADim; r++) {
        const dstR = mapLegacyActionIndex(r, oldADim);
        if (dstR < 0 || dstR >= ACTION_DIM) continue;
        for (let c = 0; c < h2; c++) {
          upgradedParams[newW3Offset + dstR * h2 + c] =
            data.params[oldW3Offset + r * h2 + c];
        }
        upgradedParams[newOffB3 + dstR] = data.params[oldOffB3 + r];
      }
      if (oldADim <= 14 && ACTION_DIM > YIELD_ACTION_INDEX) {
        upgradedParams[newOffB3 + YIELD_ACTION_INDEX] = YIELD_INIT_BIAS;
      }
      return new NeuralPolicy(upgradedArch, 1, upgradedParams);
    }
    return new NeuralPolicy(data.arch, 1, new Float32Array(data.params));
  }
}
