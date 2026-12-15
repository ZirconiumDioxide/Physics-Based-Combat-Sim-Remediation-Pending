// AdA-Inspired Episodic Attention Memory for RL 2.0 (DeepMind AdA 2023, Sec. 2.4 & Fig. 10a)
// Maintains a compact ring buffer of up to M = 32 cached GRU activations (slotDim = 48),
// storing every stride = 8th GRU step plus automatic snapshots at trial/loop boundaries
// and major combat events (HIT, FRACTURE, TRIPPED, YIELDED).
// Computes lightweight scaled dot-product attention (W_q, W_k, W_v, W_out, residual gate)
// with exact analytical Float64 backpropagation and zero React/DOM/Three.js imports.

export const EPISODIC_MAX_SLOTS = 32;
export const EPISODIC_STRIDE = 8;
export const EPISODIC_ATTN_DIM = 16;

export type EpisodicMajorEvent =
  | 'HIT'
  | 'FRACTURE'
  | 'TRIPPED'
  | 'YIELDED'
  | 'TRIAL_END';

export type EpisodicResetMode = 'trial' | 'episode';

export interface EpisodicMemoryOffsets {
  epWq: number;
  epWk: number;
  epWv: number;
  epWout: number;
  epGate: number;
}

export interface EpisodicMemorySnapshot {
  slots: Float32Array;
  count: number;
  writeHead: number;
  stepCounter: number;
  trialCount: number;
}

export interface EpisodicAttentionTape {
  slotDim: number;
  attnDim: number;
  maxSlots: number;
  count: number;
  /** Input GRU hidden state h_t [slotDim] */
  hIn: Float64Array;
  /** Populated episodic slots [maxSlots * slotDim] */
  slots: Float64Array;
  /** Optional step index inside BPTT chunk that wrote each slot (-1 if external/pre-chunk) */
  slotSourceStep: Int32Array;
  /** Query q = W_q * h_t [attnDim] */
  q: Float64Array;
  /** Keys k_i = W_k * m_i [maxSlots * attnDim] */
  keys: Float64Array;
  /** Values v_i = W_v * m_i [maxSlots * attnDim] */
  values: Float64Array;
  /** Scaled dot-product logits [maxSlots] */
  scores: Float64Array;
  /** Attention weights softmax(scores) [maxSlots] */
  alphas: Float64Array;
  /** Weighted value sum ctx = sum_i alpha_i * v_i [attnDim] */
  ctx: Float64Array;
  /** Projected attention output attnOut = W_out * ctx [slotDim] */
  attnOut: Float64Array;
  /** Residual gate scalar tanh(epGate) */
  gateVal: number;
  /** Augmented hidden state hAug = h_t + gateVal * attnOut [slotDim] */
  hAug: Float64Array;
}

export interface EpisodicAttentionScratch {
  dAttnOut: Float64Array;
  dCtx: Float64Array;
  dAlpha: Float64Array;
  dScore: Float64Array;
  dQ: Float64Array;
  dHIn: Float64Array;
  dSlots: Float64Array;
}

/**
 * Stateful ring buffer holding up to `capacity` (default M = 32) episodic GRU snapshots
 * of dimension `slotDim` (default 48). Supports multi-trial Time-Loop persistence:
 *   - `reset('trial')` writes a trial-boundary summary and keeps all episodic slots intact.
 *   - `reset('episode')` clears the entire episodic ring buffer.
 */
export class EpisodicMemoryBuffer {
  public readonly capacity: number;
  public readonly slotDim: number;
  public readonly stride: number;

  public readonly slots: Float32Array;
  public readonly slotSourceSteps: Int32Array;
  private countVal = 0;
  private writeHead = 0;
  private stepCounter = 0;
  private trialCountVal = 0;
  private lastWrittenH: Float32Array;

  constructor(
    capacity = EPISODIC_MAX_SLOTS,
    slotDim = 48,
    stride = EPISODIC_STRIDE,
  ) {
    this.capacity = Math.max(1, Math.floor(capacity));
    this.slotDim = Math.max(1, Math.floor(slotDim));
    this.stride = Math.max(1, Math.floor(stride));
    this.slots = new Float32Array(this.capacity * this.slotDim);
    this.slotSourceSteps = new Int32Array(this.capacity);
    this.slotSourceSteps.fill(-1);
    this.lastWrittenH = new Float32Array(this.slotDim);
  }

  public get count(): number {
    return this.countVal;
  }

  public get trialCount(): number {
    return this.trialCountVal;
  }

  public get stepsRecorded(): number {
    return this.stepCounter;
  }

  /**
   * Unconditionally writes a GRU hidden activation vector into the ring buffer.
   */
  public write(vec: ArrayLike<number>, sourceStep = -1): void {
    const base = this.writeHead * this.slotDim;
    const len = Math.min(this.slotDim, vec.length);
    for (let i = 0; i < len; i++) {
      const v = vec[i];
      const clean = Number.isFinite(v) ? v : 0;
      this.slots[base + i] = clean;
      this.lastWrittenH[i] = clean;
    }
    for (let i = len; i < this.slotDim; i++) {
      this.slots[base + i] = 0;
      this.lastWrittenH[i] = 0;
    }
    this.slotSourceSteps[this.writeHead] = sourceStep;
    this.writeHead = (this.writeHead + 1) % this.capacity;
    if (this.countVal < this.capacity) {
      this.countVal += 1;
    }
  }

  /**
   * Called after each GRU step: writes to the episodic buffer every `stride` steps
   * OR immediately whenever `majorEvent` is truthy (`HIT`, `FRACTURE`, `TRIPPED`, `YIELDED`).
   */
  public maybeRecordStep(
    hVec: ArrayLike<number>,
    majorEvent?: EpisodicMajorEvent | boolean,
    sourceStep = -1,
  ): boolean {
    this.stepCounter += 1;
    const len = Math.min(this.slotDim, hVec.length);
    for (let i = 0; i < len; i++) {
      this.lastWrittenH[i] = Number.isFinite(hVec[i]) ? hVec[i] : 0;
    }
    const shouldWrite =
      Boolean(majorEvent) || this.stepCounter % this.stride === 0;
    if (shouldWrite) {
      this.write(hVec, sourceStep);
      return true;
    }
    return false;
  }

  /**
   * Resets episodic memory according to the boundary type:
   * - `'trial'`: keeps all populated episodic slots intact across Time-Loop resets and writes
   *   a compact end-of-trial summary snapshot (from `summaryVec` or last seen GRU state).
   * - `'episode'`: clears all slots for a brand-new encounter.
   */
  public reset(mode: EpisodicResetMode = 'episode', summaryVec?: ArrayLike<number>): void {
    if (mode === 'trial') {
      const src = summaryVec ?? (this.stepCounter > 0 ? this.lastWrittenH : undefined);
      if (src) {
        this.write(src, -1);
      }
      this.trialCountVal += 1;
      this.stepCounter = 0;
      return;
    }

    this.slots.fill(0);
    this.slotSourceSteps.fill(-1);
    this.lastWrittenH.fill(0);
    this.countVal = 0;
    this.writeHead = 0;
    this.stepCounter = 0;
    this.trialCountVal = 0;
  }

  public snapshot(): EpisodicMemorySnapshot {
    return {
      slots: new Float32Array(this.slots),
      count: this.countVal,
      writeHead: this.writeHead,
      stepCounter: this.stepCounter,
      trialCount: this.trialCountVal,
    };
  }

  public restore(snap: EpisodicMemorySnapshot): void {
    const copyLen = Math.min(this.slots.length, snap.slots.length);
    this.slots.fill(0);
    this.slotSourceSteps.fill(-1);
    for (let i = 0; i < copyLen; i++) {
      this.slots[i] = snap.slots[i];
    }
    this.countVal = Math.min(this.capacity, Math.max(0, snap.count));
    this.writeHead = snap.writeHead % this.capacity;
    this.stepCounter = Math.max(0, snap.stepCounter);
    this.trialCountVal = Math.max(0, snap.trialCount);
  }
}

export function createEpisodicAttentionTape(
  slotDim: number,
  attnDim = EPISODIC_ATTN_DIM,
  maxSlots = EPISODIC_MAX_SLOTS,
): EpisodicAttentionTape {
  const slotSourceStep = new Int32Array(maxSlots);
  slotSourceStep.fill(-1);
  return {
    slotDim,
    attnDim,
    maxSlots,
    count: 0,
    hIn: new Float64Array(slotDim),
    slots: new Float64Array(maxSlots * slotDim),
    slotSourceStep,
    q: new Float64Array(attnDim),
    keys: new Float64Array(maxSlots * attnDim),
    values: new Float64Array(maxSlots * attnDim),
    scores: new Float64Array(maxSlots),
    alphas: new Float64Array(maxSlots),
    ctx: new Float64Array(attnDim),
    attnOut: new Float64Array(slotDim),
    gateVal: 0,
    hAug: new Float64Array(slotDim),
  };
}

export function createEpisodicAttentionScratch(
  slotDim: number,
  attnDim = EPISODIC_ATTN_DIM,
  maxSlots = EPISODIC_MAX_SLOTS,
): EpisodicAttentionScratch {
  return {
    dAttnOut: new Float64Array(slotDim),
    dCtx: new Float64Array(attnDim),
    dAlpha: new Float64Array(maxSlots),
    dScore: new Float64Array(maxSlots),
    dQ: new Float64Array(attnDim),
    dHIn: new Float64Array(slotDim),
    dSlots: new Float64Array(maxSlots * slotDim),
  };
}

/**
 * Pure differentiable forward pass for GRU + Episodic Attention:
 *   q      = W_q * h_t
 *   k_i    = W_k * m_i
 *   v_i    = W_v * m_i
 *   alpha  = softmax((q · k_i) / sqrt(attnDim))
 *   ctx    = sum_i alpha_i * v_i
 *   attn   = W_out * ctx
 *   h_aug  = h_t + tanh(gate) * attn
 * When `slotCount === 0`, `h_aug === h_t` identically (zero distortion on step 0).
 */
export function forwardEpisodicAttention(
  params: Float32Array,
  offsets: EpisodicMemoryOffsets,
  hIn: ArrayLike<number>,
  slots: ArrayLike<number> | undefined,
  slotCount: number,
  tape: EpisodicAttentionTape,
  slotSourceSteps?: ArrayLike<number>,
): Float64Array {
  const D = tape.slotDim;
  const A = tape.attnDim;

  for (let i = 0; i < D; i++) {
    const hv = hIn[i] ?? 0;
    tape.hIn[i] = hv;
    tape.hAug[i] = hv;
  }

  const n =
    slots && slotCount > 0 ? Math.min(tape.maxSlots, Math.floor(slotCount)) : 0;
  tape.count = n;
  tape.gateVal = Math.tanh(params[offsets.epGate]);
  tape.attnOut.fill(0);

  if (n <= 0 || A <= 0) {
    return tape.hAug;
  }

  const totalSlotElems = n * D;
  for (let i = 0; i < totalSlotElems; i++) {
    tape.slots[i] = slots![i] ?? 0;
  }
  for (let i = 0; i < n; i++) {
    tape.slotSourceStep[i] = slotSourceSteps ? (slotSourceSteps[i] ?? -1) : -1;
  }

  // 1. Query: q = W_q * h_t   [A x D]
  const wqOff = offsets.epWq;
  for (let a = 0; a < A; a++) {
    let acc = 0;
    const row = wqOff + a * D;
    for (let d = 0; d < D; d++) {
      acc += params[row + d] * tape.hIn[d];
    }
    tape.q[a] = acc;
  }

  // 2. Keys, Values & Scaled Dot-Product Scores
  const wkOff = offsets.epWk;
  const wvOff = offsets.epWv;
  const invSqrtA = 1.0 / Math.sqrt(A);
  let maxScore = -Infinity;

  for (let i = 0; i < n; i++) {
    const sBase = i * D;
    const kvBase = i * A;
    let dotQK = 0;

    for (let a = 0; a < A; a++) {
      let kAcc = 0;
      let vAcc = 0;
      const kRow = wkOff + a * D;
      const vRow = wvOff + a * D;
      for (let d = 0; d < D; d++) {
        const mv = tape.slots[sBase + d];
        kAcc += params[kRow + d] * mv;
        vAcc += params[vRow + d] * mv;
      }
      tape.keys[kvBase + a] = kAcc;
      tape.values[kvBase + a] = vAcc;
      dotQK += tape.q[a] * kAcc;
    }

    const score = dotQK * invSqrtA;
    tape.scores[i] = score;
    if (score > maxScore) maxScore = score;
  }

  // 3. Softmax & weighted value context
  let expSum = 0;
  for (let i = 0; i < n; i++) {
    const ev = Math.exp(tape.scores[i] - maxScore);
    tape.alphas[i] = ev;
    expSum += ev;
  }
  const invExpSum = expSum > 1e-18 ? 1.0 / expSum : 1.0 / n;
  tape.ctx.fill(0);
  for (let i = 0; i < n; i++) {
    const alpha = tape.alphas[i] * invExpSum;
    tape.alphas[i] = alpha;
    const vBase = i * A;
    for (let a = 0; a < A; a++) {
      tape.ctx[a] += alpha * tape.values[vBase + a];
    }
  }

  // 4. Output projection & residual gated fusion: h_aug = h_t + tanh(gate) * (W_out * ctx)
  const woutOff = offsets.epWout;
  const gVal = tape.gateVal;
  for (let d = 0; d < D; d++) {
    let acc = 0;
    const row = woutOff + d * A;
    for (let a = 0; a < A; a++) {
      acc += params[row + a] * tape.ctx[a];
    }
    tape.attnOut[d] = acc;
    tape.hAug[d] = tape.hIn[d] + gVal * acc;
  }

  return tape.hAug;
}

/**
 * Exact analytical backward pass for GRU + Episodic Attention.
 * Given `dHAug` (`dL / d(h_aug)`), accumulates gradients into `grads` for
 * `epWq`, `epWk`, `epWv`, `epWout`, `epGate`, writes `dHIn` (`dL / d(h_t)`) into
 * `scratch.dHIn`, and writes `dSlots` (`dL / d(m_i)`) into `scratch.dSlots`.
 */
export function backwardEpisodicAttention(
  params: Float32Array,
  grads: Float64Array,
  offsets: EpisodicMemoryOffsets,
  tape: EpisodicAttentionTape,
  dHAug: ArrayLike<number>,
  scratch: EpisodicAttentionScratch,
): boolean {
  const D = tape.slotDim;
  const A = tape.attnDim;
  const n = tape.count;

  // Residual pass-through gradient always flows directly into dHIn
  for (let d = 0; d < D; d++) {
    scratch.dHIn[d] = dHAug[d] ?? 0;
  }

  if (n <= 0 || A <= 0) {
    return false;
  }

  const gVal = tape.gateVal;
  const woutOff = offsets.epWout;

  // 1. Residual gate & output projection backward
  let dGateVal = 0;
  for (let d = 0; d < D; d++) {
    const dh = dHAug[d] ?? 0;
    dGateVal += dh * tape.attnOut[d];
    scratch.dAttnOut[d] = dh * gVal;
  }
  grads[offsets.epGate] += dGateVal * (1.0 - gVal * gVal);

  scratch.dCtx.fill(0);
  for (let d = 0; d < D; d++) {
    const dao = scratch.dAttnOut[d];
    const row = woutOff + d * A;
    for (let a = 0; a < A; a++) {
      grads[row + a] += dao * tape.ctx[a];
      scratch.dCtx[a] += dao * params[row + a];
    }
  }

  // 2. Softmax & attention weights backward
  let dotAlpha = 0;
  for (let i = 0; i < n; i++) {
    const vBase = i * A;
    let da = 0;
    for (let a = 0; a < A; a++) {
      da += scratch.dCtx[a] * tape.values[vBase + a];
    }
    scratch.dAlpha[i] = da;
    dotAlpha += tape.alphas[i] * da;
  }
  for (let i = 0; i < n; i++) {
    scratch.dScore[i] = tape.alphas[i] * (scratch.dAlpha[i] - dotAlpha);
  }

  // 3. Keys, Values, Query & Slot gradients
  scratch.dQ.fill(0);
  const wkOff = offsets.epWk;
  const wvOff = offsets.epWv;
  const invSqrtA = 1.0 / Math.sqrt(A);

  for (let i = 0; i < n; i++) {
    const sBase = i * D;
    const kvBase = i * A;
    const alphaI = tape.alphas[i];
    const dScoreScaled = scratch.dScore[i] * invSqrtA;

    for (let d = 0; d < D; d++) {
      scratch.dSlots[sBase + d] = 0;
    }

    for (let a = 0; a < A; a++) {
      const dK = dScoreScaled * tape.q[a];
      const dV = alphaI * scratch.dCtx[a];
      scratch.dQ[a] += dScoreScaled * tape.keys[kvBase + a];

      const kRow = wkOff + a * D;
      const vRow = wvOff + a * D;
      for (let d = 0; d < D; d++) {
        const mv = tape.slots[sBase + d];
        grads[kRow + d] += dK * mv;
        grads[vRow + d] += dV * mv;
        scratch.dSlots[sBase + d] += dK * params[kRow + d] + dV * params[vRow + d];
      }
    }
  }

  // 4. Query projection backward -> grads[epWq] & scratch.dHIn
  const wqOff = offsets.epWq;
  for (let a = 0; a < A; a++) {
    const dq = scratch.dQ[a];
    const row = wqOff + a * D;
    for (let d = 0; d < D; d++) {
      grads[row + d] += dq * tape.hIn[d];
      scratch.dHIn[d] += dq * params[row + d];
    }
  }

  return true;
}
