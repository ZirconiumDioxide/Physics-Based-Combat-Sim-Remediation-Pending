// Order-Invariant Multi-Entity Attention Pooling for RL 2.0 (inspired by Liu et al. Fig. S7)
// Pure-TypeScript Float32/Float64 implementation with exact analytical backpropagation
// and zero React/DOM/Three.js dependencies.
//
// Given `N` co-player entity tokens `e_i` (14D each, N in 0..3) and a context+proprio query `queryIn`:
//   q   = W_q * queryIn + b_q                       (D = entityAttnDim, default 16)
//   h_i = tanh(W_e * e_i + b_e)                     (shared per-entity encoder -> key/embedding)
//   v_i = W_v * h_i + b_v                           (shared per-entity value projection)
//   s_i = (q · h_i) / sqrt(D)
//   a   = softmax(s_0 .. s_{N-1})
//   out = sum_{i=0}^{N-1} a_i * v_i                 (strictly invariant to entity permutation!)
// When N === 0 (e.g. solo / no co-player tokens provided), `out` is identically 0.

export const ENTITY_TOKEN_DIM = 14;
export const ENTITY_ATTN_DIM = 16;
export const MAX_CO_PLAYERS = 3;

export interface EntityAttentionOffsets {
  eaEncW: number;
  eaEncB: number;
  eaValW: number;
  eaValB: number;
  eaQueryW: number;
  eaQueryB: number;
}

export interface EntityAttentionTape {
  entityDim: number;
  queryInDim: number;
  attnDim: number;
  maxEntities: number;
  count: number;
  queryIn: Float64Array;
  entityTokens: Float64Array;
  q: Float64Array;
  hEntities: Float64Array;
  vEntities: Float64Array;
  scores: Float64Array;
  alphas: Float64Array;
  out: Float64Array;
}

export interface EntityAttentionScratch {
  dAlpha: Float64Array;
  dScore: Float64Array;
  dQ: Float64Array;
  dH: Float64Array;
  dQueryIn: Float64Array;
}

export function createEntityAttentionTape(
  entityDim: number,
  queryInDim: number,
  attnDim: number,
  maxEntities = MAX_CO_PLAYERS,
): EntityAttentionTape {
  return {
    entityDim,
    queryInDim,
    attnDim,
    maxEntities,
    count: 0,
    queryIn: new Float64Array(queryInDim),
    entityTokens: new Float64Array(maxEntities * entityDim),
    q: new Float64Array(attnDim),
    hEntities: new Float64Array(maxEntities * attnDim),
    vEntities: new Float64Array(maxEntities * attnDim),
    scores: new Float64Array(maxEntities),
    alphas: new Float64Array(maxEntities),
    out: new Float64Array(attnDim),
  };
}

export function createEntityAttentionScratch(
  queryInDim: number,
  attnDim: number,
  maxEntities = MAX_CO_PLAYERS,
): EntityAttentionScratch {
  return {
    dAlpha: new Float64Array(maxEntities),
    dScore: new Float64Array(maxEntities),
    dQ: new Float64Array(attnDim),
    dH: new Float64Array(attnDim),
    dQueryIn: new Float64Array(queryInDim),
  };
}

/**
 * Permutation-invariant scaled dot-product attention forward pass.
 * Writes pooled `attnDim` output into `tape.out` and caches intermediates for exact backprop.
 */
export function forwardEntityAttention(
  params: Float32Array,
  offsets: EntityAttentionOffsets,
  queryIn: ArrayLike<number>,
  entityTokens: ArrayLike<number> | undefined,
  entityCount: number,
  tape: EntityAttentionTape,
): Float64Array {
  const eDim = tape.entityDim;
  const qInDim = tape.queryInDim;
  const D = tape.attnDim;

  const n =
    entityTokens && entityCount > 0
      ? Math.min(tape.maxEntities, Math.floor(entityCount))
      : 0;
  tape.count = n;
  tape.out.fill(0);

  if (n <= 0 || D <= 0) {
    return tape.out;
  }

  for (let j = 0; j < qInDim; j++) {
    tape.queryIn[j] = queryIn[j] ?? 0;
  }
  const totalTok = n * eDim;
  for (let i = 0; i < totalTok; i++) {
    tape.entityTokens[i] = entityTokens![i] ?? 0;
  }

  // 1. Query projection: q = eaQueryW * queryIn + eaQueryB
  const qWOff = offsets.eaQueryW;
  const qBOff = offsets.eaQueryB;
  for (let d = 0; d < D; d++) {
    let acc = params[qBOff + d];
    const row = qWOff + d * qInDim;
    for (let j = 0; j < qInDim; j++) {
      acc += params[row + j] * tape.queryIn[j];
    }
    tape.q[d] = acc;
  }

  // 2. Per-entity shared encoder (key h_i) & value projection (v_i) + scaled dot-product logit
  const encWOff = offsets.eaEncW;
  const encBOff = offsets.eaEncB;
  const valWOff = offsets.eaValW;
  const valBOff = offsets.eaValB;
  const invSqrtD = 1.0 / Math.sqrt(D);

  let maxScore = -Infinity;
  for (let i = 0; i < n; i++) {
    const eBase = i * eDim;
    const hBase = i * D;

    let dotQH = 0;
    for (let d = 0; d < D; d++) {
      let acc = params[encBOff + d];
      const row = encWOff + d * eDim;
      for (let k = 0; k < eDim; k++) {
        acc += params[row + k] * tape.entityTokens[eBase + k];
      }
      const hd = Math.tanh(acc);
      tape.hEntities[hBase + d] = hd;
      dotQH += tape.q[d] * hd;
    }

    const score = dotQH * invSqrtD;
    tape.scores[i] = score;
    if (score > maxScore) maxScore = score;

    for (let r = 0; r < D; r++) {
      let acc = params[valBOff + r];
      const row = valWOff + r * D;
      for (let d = 0; d < D; d++) {
        acc += params[row + d] * tape.hEntities[hBase + d];
      }
      tape.vEntities[hBase + r] = acc;
    }
  }

  // 3. Softmax over entities & weighted sum pooling
  let expSum = 0;
  for (let i = 0; i < n; i++) {
    const ev = Math.exp(tape.scores[i] - maxScore);
    tape.alphas[i] = ev;
    expSum += ev;
  }
  const invExpSum = expSum > 1e-18 ? 1.0 / expSum : 1.0 / n;
  for (let i = 0; i < n; i++) {
    const a = tape.alphas[i] * invExpSum;
    tape.alphas[i] = a;
    const vBase = i * D;
    for (let r = 0; r < D; r++) {
      tape.out[r] += a * tape.vEntities[vBase + r];
    }
  }

  return tape.out;
}

/**
 * Exact analytical backward pass for EntityAttention.
 * Accumulates parameter gradients into `grads` and writes `dQueryIn` into `scratch.dQueryIn`.
 * Returns `true` if any entities were active (so caller knows whether `scratch.dQueryIn` is populated).
 */
export function backwardEntityAttention(
  params: Float32Array,
  grads: Float64Array,
  offsets: EntityAttentionOffsets,
  tape: EntityAttentionTape,
  dOut: ArrayLike<number>,
  scratch: EntityAttentionScratch,
): boolean {
  const n = tape.count;
  const D = tape.attnDim;
  if (n <= 0 || D <= 0) {
    return false;
  }

  const eDim = tape.entityDim;
  const qInDim = tape.queryInDim;
  const invSqrtD = 1.0 / Math.sqrt(D);

  // 1. dAlpha[i] = sum_r dOut[r] * v_i[r]
  let dotAlpha = 0;
  for (let i = 0; i < n; i++) {
    const vBase = i * D;
    let da = 0;
    for (let r = 0; r < D; r++) {
      da += dOut[r] * tape.vEntities[vBase + r];
    }
    scratch.dAlpha[i] = da;
    dotAlpha += tape.alphas[i] * da;
  }

  // 2. Softmax Jacobian: dScore[i] = alpha[i] * (dAlpha[i] - dotAlpha)
  for (let i = 0; i < n; i++) {
    scratch.dScore[i] = tape.alphas[i] * (scratch.dAlpha[i] - dotAlpha);
  }

  scratch.dQ.fill(0);

  const encWOff = offsets.eaEncW;
  const encBOff = offsets.eaEncB;
  const valWOff = offsets.eaValW;
  const valBOff = offsets.eaValB;

  // 3. Per-entity Value, Attention Score, and Encoder backward
  for (let i = 0; i < n; i++) {
    const eBase = i * eDim;
    const hBase = i * D;
    const alphaI = tape.alphas[i];
    const dScoreScaled = scratch.dScore[i] * invSqrtD;

    for (let d = 0; d < D; d++) {
      scratch.dQ[d] += dScoreScaled * tape.hEntities[hBase + d];
      scratch.dH[d] = dScoreScaled * tape.q[d];
    }

    // Value linear layer backward
    for (let r = 0; r < D; r++) {
      const dv = alphaI * dOut[r];
      grads[valBOff + r] += dv;
      const row = valWOff + r * D;
      for (let d = 0; d < D; d++) {
        grads[row + d] += dv * tape.hEntities[hBase + d];
        scratch.dH[d] += dv * params[row + d];
      }
    }

    // Entity encoder tanh + linear backward
    for (let d = 0; d < D; d++) {
      const hd = tape.hEntities[hBase + d];
      const dPre = scratch.dH[d] * (1.0 - hd * hd);
      grads[encBOff + d] += dPre;
      const row = encWOff + d * eDim;
      for (let k = 0; k < eDim; k++) {
        grads[row + k] += dPre * tape.entityTokens[eBase + k];
      }
    }
  }

  // 4. Query projection backward -> grads[eaQueryW/B] + scratch.dQueryIn
  scratch.dQueryIn.fill(0);
  const qWOff = offsets.eaQueryW;
  const qBOff = offsets.eaQueryB;
  for (let d = 0; d < D; d++) {
    const dq = scratch.dQ[d];
    grads[qBOff + d] += dq;
    const row = qWOff + d * qInDim;
    for (let j = 0; j < qInDim; j++) {
      grads[row + j] += dq * tape.queryIn[j];
      scratch.dQueryIn[j] += dq * params[row + j];
    }
  }

  return true;
}
