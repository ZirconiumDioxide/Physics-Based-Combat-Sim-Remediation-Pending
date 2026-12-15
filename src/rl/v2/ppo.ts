// Distributed PPO (DPPO) with Truncated BPTT (K=16), Multi-Channel GAE (4 Value Channels),
// Adaptive KL Penalty + Early Stopping, and Auxiliary Danger Prediction BCE.
// Inspired by Heess et al. (2017) Algorithms 2 & 3.
// 100% headless TypeScript (zero React/DOM/Three imports).

import { SeededPRNG } from '../prng';
import { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS } from './entityAttention';
import { EpisodicMemoryBuffer } from './episodicMemory';
import type { RewardChannelWeights } from './factoredObs';
import {
  AdamWOptimizer,
  createStepTape,
  RL2ActorCritic,
  type RL2PolicyJSON,
  type StepTape,
} from './network';
import { VALUE_CHANNELS } from './rewardChannels';

export interface RolloutTrajectory {
  numSteps: number;
  proprioDim: number;
  contextDim: number;
  hiddenDim: number;
  numExperts: number;
  actionDim: number;
  /** Packed [T * proprioDim] normalized proprioceptive observations */
  proprio: Float32Array;
  /** Packed [T * contextDim] normalized context observations */
  context: Float32Array;
  /** Packed [T * hiddenDim] GRU hidden state entering each step */
  hPrev: Float32Array;
  /** Packed [T * numExperts] autoregressive MoE gate state entering each step */
  wHatPrev: Float32Array;
  /** Packed [T * actionDim] sampled continuous actions */
  actions: Float32Array;
  /** Packed [T * actionDim] behavior policy mean mu */
  oldMu: Float32Array;
  /** Packed [T * actionDim] behavior policy logStd */
  oldLogStd: Float32Array;
  /** [T] behavior policy log-probabilities */
  oldLogProbs: Float32Array;
  /** Packed [T * 4] behavior critic 4-channel value predictions */
  oldValues: Float32Array;
  /** Packed [T * 4] per-step decomposed rewards [prize, injury, death, energy] */
  rewards: Float32Array;
  /** [T] 1 if episode terminated at step t, else 0 */
  dones: Uint8Array;
  /** [T] 1 if agent took damage on step t, else 0 (used to construct 15-step future danger targets) */
  tookDamage: Uint8Array;
  /** [4] bootstrap value estimate after the final step (0 if final step was terminal) */
  bootstrapValues: Float32Array;
  /** Optional packed [T * maxEntities * entityDim] co-player tokens for EntityAttention */
  coPlayerTokens?: Float32Array;
  /** Optional [T] count of active co-players at each step */
  coPlayerCounts?: Uint8Array;
  /** Optional packed [T * actionDim] scripted expert target actions for BC Kickstart (Fix B) */
  scriptedTargetActions?: Float32Array;
}

export function getTrajectoryTransferables(traj: RolloutTrajectory): ArrayBuffer[] {
  const buffers: ArrayBuffer[] = [
    traj.proprio.buffer as ArrayBuffer,
    traj.context.buffer as ArrayBuffer,
    traj.hPrev.buffer as ArrayBuffer,
    traj.wHatPrev.buffer as ArrayBuffer,
    traj.actions.buffer as ArrayBuffer,
    traj.oldMu.buffer as ArrayBuffer,
    traj.oldLogStd.buffer as ArrayBuffer,
    traj.oldLogProbs.buffer as ArrayBuffer,
    traj.oldValues.buffer as ArrayBuffer,
    traj.rewards.buffer as ArrayBuffer,
    traj.dones.buffer as ArrayBuffer,
    traj.tookDamage.buffer as ArrayBuffer,
    traj.bootstrapValues.buffer as ArrayBuffer,
  ];
  if (traj.coPlayerTokens) buffers.push(traj.coPlayerTokens.buffer as ArrayBuffer);
  if (traj.coPlayerCounts) buffers.push(traj.coPlayerCounts.buffer as ArrayBuffer);
  if (traj.scriptedTargetActions) {
    buffers.push(traj.scriptedTargetActions.buffer as ArrayBuffer);
  }
  return buffers;
}

export function concatTrajectories(trajs: RolloutTrajectory[]): RolloutTrajectory {
  if (trajs.length === 1) return trajs[0];
  const ref = trajs[0];
  let totalT = 0;
  for (const tr of trajs) totalT += tr.numSteps;

  const hasCoPlayers = trajs.some((tr) => tr.coPlayerTokens && tr.coPlayerCounts);
  const hasScriptedTargets = trajs.every(
    (tr) => tr.scriptedTargetActions && tr.scriptedTargetActions.length >= tr.numSteps * ref.actionDim,
  );
  const coStride = MAX_CO_PLAYERS * ENTITY_TOKEN_DIM;

  const out: RolloutTrajectory = {
    numSteps: totalT,
    proprioDim: ref.proprioDim,
    contextDim: ref.contextDim,
    hiddenDim: ref.hiddenDim,
    numExperts: ref.numExperts,
    actionDim: ref.actionDim,
    proprio: new Float32Array(totalT * ref.proprioDim),
    context: new Float32Array(totalT * ref.contextDim),
    hPrev: new Float32Array(totalT * ref.hiddenDim),
    wHatPrev: new Float32Array(totalT * ref.numExperts),
    actions: new Float32Array(totalT * ref.actionDim),
    oldMu: new Float32Array(totalT * ref.actionDim),
    oldLogStd: new Float32Array(totalT * ref.actionDim),
    oldLogProbs: new Float32Array(totalT),
    oldValues: new Float32Array(totalT * VALUE_CHANNELS),
    rewards: new Float32Array(totalT * VALUE_CHANNELS),
    dones: new Uint8Array(totalT),
    tookDamage: new Uint8Array(totalT),
    bootstrapValues: new Float32Array(trajs[trajs.length - 1].bootstrapValues),
    ...(hasCoPlayers
      ? {
          coPlayerTokens: new Float32Array(totalT * coStride),
          coPlayerCounts: new Uint8Array(totalT),
        }
      : {}),
    ...(hasScriptedTargets
      ? {
          scriptedTargetActions: new Float32Array(totalT * ref.actionDim),
        }
      : {}),
  };

  let cursor = 0;
  for (const tr of trajs) {
    const T = tr.numSteps;
    out.proprio.set(tr.proprio, cursor * ref.proprioDim);
    out.context.set(tr.context, cursor * ref.contextDim);
    out.hPrev.set(tr.hPrev, cursor * ref.hiddenDim);
    out.wHatPrev.set(tr.wHatPrev, cursor * ref.numExperts);
    out.actions.set(tr.actions, cursor * ref.actionDim);
    out.oldMu.set(tr.oldMu, cursor * ref.actionDim);
    out.oldLogStd.set(tr.oldLogStd, cursor * ref.actionDim);
    out.oldLogProbs.set(tr.oldLogProbs, cursor);
    out.oldValues.set(tr.oldValues, cursor * VALUE_CHANNELS);
    out.rewards.set(tr.rewards, cursor * VALUE_CHANNELS);
    out.dones.set(tr.dones, cursor);
    out.tookDamage.set(tr.tookDamage, cursor);
    if (out.coPlayerTokens && out.coPlayerCounts && tr.coPlayerTokens && tr.coPlayerCounts) {
      out.coPlayerTokens.set(tr.coPlayerTokens, cursor * coStride);
      out.coPlayerCounts.set(tr.coPlayerCounts, cursor);
    }
    if (out.scriptedTargetActions && tr.scriptedTargetActions) {
      out.scriptedTargetActions.set(tr.scriptedTargetActions, cursor * ref.actionDim);
    }
    // Ensure a boundary between concatenated worker trajectories so GAE/BPTT never leaks across workers!
    if (T > 0) {
      out.dones[cursor + T - 1] = 1;
    }
    cursor += T;
  }

  return out;
}

export interface MultiChannelGAEResult {
  /** Packed [T * 4] per-channel GAE advantages */
  channelAdvantages: Float32Array;
  /** Packed [T * 4] per-channel value targets (returns = oldValues + channelAdvantages) */
  channelReturns: Float32Array;
  /** [T] weighted & standardized scalar advantages for actor surrogate */
  scalarAdvantages: Float32Array;
  /** [T] binary target: 1 if damage occurs within next `dangerHorizon` steps before episode end */
  dangerTargets: Float32Array;
}

export function computeMultiChannelGAE(
  traj: RolloutTrajectory,
  rewardWeights: RewardChannelWeights,
  gamma = 0.99,
  gaeLambda = 0.95,
  dangerHorizon = 15,
): MultiChannelGAEResult {
  const T = traj.numSteps;
  const channelAdvantages = new Float32Array(T * VALUE_CHANNELS);
  const channelReturns = new Float32Array(T * VALUE_CHANNELS);
  const scalarAdvantages = new Float32Array(T);
  const dangerTargets = new Float32Array(T);

  const gae = new Float64Array(VALUE_CHANNELS);
  const wArr = [
    rewardWeights.prize,
    rewardWeights.injury,
    rewardWeights.death,
    rewardWeights.energy,
    rewardWeights.restraint ?? 1.0,
  ];

  // 1. Reverse pass for per-channel GAE(lambda)
  for (let t = T - 1; t >= 0; t--) {
    const nonTerminal = traj.dones[t] > 0 ? 0.0 : 1.0;
    const base = t * VALUE_CHANNELS;
    const nextBase = (t + 1) * VALUE_CHANNELS;

    let scalarAdv = 0;
    for (let c = 0; c < VALUE_CHANNELS; c++) {
      const nextV =
        t === T - 1 ? traj.bootstrapValues[c] : traj.oldValues[nextBase + c];
      const delta =
        traj.rewards[base + c] + gamma * nextV * nonTerminal - traj.oldValues[base + c];
      gae[c] = delta + gamma * gaeLambda * nonTerminal * gae[c];
      channelAdvantages[base + c] = gae[c];
      channelReturns[base + c] = gae[c] + traj.oldValues[base + c];
      scalarAdv += wArr[c] * gae[c];
    }
    scalarAdvantages[t] = scalarAdv;
  }

  // Standardize scalar advantages across rollout batch
  let mean = 0;
  for (let t = 0; t < T; t++) mean += scalarAdvantages[t];
  mean /= Math.max(1, T);
  let varSum = 0;
  for (let t = 0; t < T; t++) {
    const d = scalarAdvantages[t] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / Math.max(1, T)) + 1e-8;
  for (let t = 0; t < T; t++) {
    scalarAdvantages[t] = (scalarAdvantages[t] - mean) / std;
  }

  // 2. Construct auxiliary 15-step future danger targets respecting episode boundaries
  let stepsUntilDamage = 9999;
  for (let t = T - 1; t >= 0; t--) {
    if (traj.dones[t] > 0) {
      stepsUntilDamage = 9999;
    }
    if (traj.tookDamage[t] > 0) {
      stepsUntilDamage = 0;
    } else {
      stepsUntilDamage += 1;
    }
    dangerTargets[t] = stepsUntilDamage <= dangerHorizon ? 1.0 : 0.0;
  }

  return {
    channelAdvantages,
    channelReturns,
    scalarAdvantages,
    dangerTargets,
  };
}

export interface PPOHyperparams {
  learningRate: number;
  gamma: number;
  gaeLambda: number;
  clipEps: number;
  valueClipEps: number;
  valueCoef: number;
  entropyCoef: number;
  auxDangerCoef: number;
  klTarget: number;
  maxGradNorm: number;
  epochs: number;
  chunkLength: number; // K = 16 Truncated BPTT
  minibatchChunks: number;
  /** Optional frozen teacher policy for AdA-style Kickstarting Distillation */
  teacherPolicy?: RL2ActorCritic | RL2PolicyJSON | null;
  /** Initial KL(pi_teacher || pi_student) distillation coefficient (default 0.5) */
  distillCoef?: number;
  /** Linear decay horizon in iterations for distillation weight (default 100) */
  distillDecayIters?: number;
  /** Current training iteration used to linearly anneal distillCoef & kickstartWeight -> 0 */
  currentIteration?: number;
  /** Scripted Kickstart BC horizon in iterations (default 35, 0 disables BC kickstart) */
  scriptedKickstartIters?: number;
  /** Initial Gaussian Mean BC Kickstart loss weight w_bc (default 1.5, annealed to 0) */
  kickstartWeight?: number;
}

export type PPOConfig = PPOHyperparams;

export const DEFAULT_PPO_HYPERPARAMS: PPOHyperparams = {
  learningRate: 3e-4,
  gamma: 0.99,
  gaeLambda: 0.95,
  clipEps: 0.2,
  valueClipEps: 0.2,
  valueCoef: 0.5,
  entropyCoef: 0.008,
  auxDangerCoef: 0.1,
  klTarget: 0.015,
  maxGradNorm: 0.5,
  epochs: 4,
  chunkLength: 16,
  minibatchChunks: 8,
  distillCoef: 0.5,
  distillDecayIters: 100,
  currentIteration: 0,
  scriptedKickstartIters: 35,
  kickstartWeight: 1.5,
};

export interface PPOUpdateStats {
  policyLoss: number;
  valueLoss: number;
  auxLoss: number;
  distillLoss: number;
  effectiveDistillWeight: number;
  bcLoss: number;
  effectiveBcWeight: number;
  entropy: number;
  approxKl: number;
  clipFraction: number;
  gradNorm: number;
  klCoef: number;
  updateMs: number;
  earlyStopped: boolean;
  chunksProcessed: number;
}

const HALF_LOG_2PI = 0.9189385332046727;
const HALF_LOG_2PI_E = 1.4189385332046727;

/**
 * Computes linearly annealed kickstarting distillation weight:
 * w_dist = distillCoef * max(0, 1 - currentIteration / distillDecayIters)
 */
export function computeEffectiveDistillWeight(
  hasTeacher: boolean,
  distillCoef = 0.5,
  distillDecayIters = 100,
  currentIteration = 0,
): number {
  if (!hasTeacher || distillCoef <= 0) return 0;
  const decay = Math.max(1, distillDecayIters);
  const progress = Math.max(0, currentIteration) / decay;
  return distillCoef * Math.max(0, 1 - progress);
}

/**
 * Smooth half-cosine learning-rate decay across `targetIterations` to prevent late-training
 * policy overshooting and Elo collapse while maintaining a non-zero refinement floor (`minLrRatio`).
 */
export function computeCosineLearningRate(
  baseLr: number,
  currentIteration: number,
  targetIterations: number,
  minLrRatio = 0.15,
): number {
  const safeBase = Math.max(1e-6, Number.isFinite(baseLr) ? baseLr : 3e-4);
  const safeFloor = Math.max(0.02, Math.min(1.0, minLrRatio));
  const t = Math.max(
    0,
    Math.min(1, Math.max(0, currentIteration) / Math.max(1, targetIterations)),
  );
  const cosine = 0.5 * (1 + Math.cos(Math.PI * t));
  return safeBase * (safeFloor + (1 - safeFloor) * cosine);
}

/**
 * Computes linearly annealed Scripted Kickstart BC weight:
 * w_bc = kickstartWeight * max(0, 1 - currentIteration / scriptedKickstartIters)
 */
export function computeEffectiveBcWeight(
  hasScriptedTargets: boolean,
  kickstartWeight = 1.5,
  scriptedKickstartIters = 35,
  currentIteration = 0,
): number {
  if (!hasScriptedTargets || kickstartWeight <= 0 || scriptedKickstartIters <= 0) {
    return 0;
  }
  const progress = Math.max(0, currentIteration) / Math.max(1, scriptedKickstartIters);
  return kickstartWeight * Math.max(0, 1 - progress);
}

/**
 * Computes DAgger expert-action mixing probability beta decaying linearly from 0.7 -> 0.0
 * over the first `daggerMixIters` (default 10) iterations.
 */
export function computeDaggerBeta(
  currentIteration = 0,
  daggerMixIters = 10,
): number {
  if (daggerMixIters <= 0 || currentIteration >= daggerMixIters) return 0;
  return 0.7 * Math.max(0, 1 - Math.max(0, currentIteration) / daggerMixIters);
}

/**
 * Pure analytical Gaussian Mean BC Kickstart loss & backprop helper over a trajectory chunk:
 *   L_bc = (w_bc / (T * D)) * sum_{t,d} (mu_{t,d} - a_{t,d}^{scripted})^2
 *   dL_bc / d(mu_{t,d}) = (2 * w_bc / (T * D)) * (mu_{t,d} - a_{t,d}^{scripted})
 * Exported for exact central finite-difference gradient verification.
 */
export function computeBcLossAndGrad(
  network: RL2ActorCritic,
  traj: RolloutTrajectory,
  effectiveBcWeight: number,
  freezeMotorDecoder = network.freezeMotorDecoder,
): { loss: number; mse: number } {
  const T = traj.numSteps;
  const aDim = traj.actionDim;
  const pDim = traj.proprioDim;
  const cDim = traj.contextDim;
  const hDim = traj.hiddenDim;
  const nExp = traj.numExperts;
  const targets = traj.scriptedTargetActions;

  network.zeroGrads();
  if (!targets || effectiveBcWeight <= 0 || T <= 0) {
    return { loss: 0, mse: 0 };
  }

  const tapes: StepTape[] = Array.from({ length: T }, () => createStepTape(network.arch));
  const dMuSeq: Float64Array[] = Array.from({ length: T }, () => new Float64Array(aDim));
  const dLogStdSeq: Float64Array[] = Array.from({ length: T }, () => new Float64Array(aDim));
  const dValuesSeq: Float64Array[] = Array.from(
    { length: T },
    () => new Float64Array(network.arch.valueChannels),
  );
  const dDangerLogitSeq = new Float64Array(T);
  const chunkDones = new Uint8Array(T);

  const curH = new Float32Array(hDim);
  const curWHat = new Float32Array(nExp);
  curH.set(traj.hPrev.subarray(0, hDim));
  curWHat.set(traj.wHatPrev.subarray(0, nExp));

  const useEpisodic =
    (network.arch.episodicSlots ?? 0) > 0 && (network.arch.episodicAttnDim ?? 0) > 0;
  const epMem = useEpisodic
    ? new EpisodicMemoryBuffer(
        network.arch.episodicSlots,
        hDim,
        network.arch.episodicStride,
      )
    : null;
  if (epMem) {
    let hEnergy = 0;
    for (let i = 0; i < hDim; i++) hEnergy += Math.abs(curH[i]);
    if (hEnergy > 1e-6) epMem.write(curH, -1);
  }

  const coStride =
    (network.arch.maxEntities ?? MAX_CO_PLAYERS) *
    (network.arch.entityDim ?? ENTITY_TOKEN_DIM);
  const coSlice = new Float32Array(coStride);
  const pSlice = new Float32Array(pDim);
  const cSlice = new Float32Array(cDim);

  const invT = 1.0 / T;
  const invADim = 1.0 / aDim;
  let mseAcc = 0;

  for (let k = 0; k < T; k++) {
    if (k > 0 && traj.dones[k - 1] > 0) {
      curH.fill(0);
      curWHat.fill(1 / nExp);
      if (epMem) epMem.reset('episode');
    }
    pSlice.set(traj.proprio.subarray(k * pDim, (k + 1) * pDim));
    cSlice.set(traj.context.subarray(k * cDim, (k + 1) * cDim));

    let coCount = 0;
    if (traj.coPlayerTokens && traj.coPlayerCounts) {
      coCount = traj.coPlayerCounts[k] ?? 0;
      if (coCount > 0) {
        coSlice.set(traj.coPlayerTokens.subarray(k * coStride, (k + 1) * coStride));
      }
    }

    const out = network.forwardStep(
      pSlice,
      cSlice,
      curH,
      curWHat,
      tapes[k],
      coCount > 0 ? coSlice : undefined,
      coCount,
      epMem ? epMem.slots : undefined,
      epMem ? epMem.count : 0,
      epMem ? epMem.slotSourceSteps : undefined,
    );
    curH.set(out.hNext);
    curWHat.set(out.wHat);
    if (epMem) {
      epMem.maybeRecordStep(out.hNext, traj.tookDamage[k] > 0, k);
    }
    chunkDones[k] = traj.dones[k];

    const aOff = k * aDim;
    const dMu = dMuSeq[k];
    for (let d = 0; d < aDim; d++) {
      const diff = out.mu[d] - targets[aOff + d];
      mseAcc += diff * diff * invADim;
      dMu[d] = 2.0 * effectiveBcWeight * invADim * diff * invT;
    }
  }

  network.backwardSequence(
    tapes,
    dMuSeq,
    dLogStdSeq,
    dValuesSeq,
    dDangerLogitSeq,
    chunkDones,
    freezeMotorDecoder,
  );

  const mse = mseAcc * invT;
  return { loss: effectiveBcWeight * mse, mse };
}

export class PPOUpdater {
  public readonly network: RL2ActorCritic;
  public readonly optimizer: AdamWOptimizer;
  public klCoef: number;
  private rng: SeededPRNG;
  private tapePool: StepTape[] = [];

  constructor(network: RL2ActorCritic, seed = 777, initialKlCoef = 0.2) {
    this.network = network;
    this.optimizer = new AdamWOptimizer(network.layout, { weightDecay: 1e-4 });
    this.klCoef = initialKlCoef;
    this.rng = new SeededPRNG(seed);
  }

  public resetOptimizer(initialKlCoef = 0.2): void {
    this.optimizer.reset();
    this.klCoef = initialKlCoef;
  }

  private ensureTapePool(size: number): StepTape[] {
    while (this.tapePool.length < size) {
      this.tapePool.push(createStepTape(this.network.arch));
    }
    return this.tapePool;
  }

  /**
   * Executes a full multi-epoch Truncated-BPTT PPO update with Adaptive KL, Early Stopping,
   * AdA Episodic Memory attention BPTT, and optional Kickstarting Distillation KL(pi_teacher || pi_student).
   */
  public update(
    traj: RolloutTrajectory,
    rewardWeights: RewardChannelWeights,
    hyper: Partial<PPOHyperparams> = {},
    freezeMotorDecoder = this.network.freezeMotorDecoder,
  ): PPOUpdateStats {
    const startMs =
      typeof performance !== 'undefined' ? performance.now() : Date.now();
    const cfg: PPOHyperparams = { ...DEFAULT_PPO_HYPERPARAMS, ...hyper };
    const T = traj.numSteps;
    const K = Math.max(2, Math.min(cfg.chunkLength, T));

    // Resolve optional frozen teacher network for Kickstarting Distillation
    let teacherNet: RL2ActorCritic | null = null;
    if (cfg.teacherPolicy) {
      if (cfg.teacherPolicy instanceof RL2ActorCritic) {
        teacherNet = cfg.teacherPolicy;
      } else {
        const loaded = RL2ActorCritic.fromJSON(cfg.teacherPolicy);
        const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
          loaded.network,
          loaded.proprioRms,
          loaded.contextRms,
          this.network.arch,
        );
        teacherNet = upgraded.network;
      }
    }

    const effectiveDistillWeight = computeEffectiveDistillWeight(
      teacherNet !== null,
      cfg.distillCoef ?? 0.5,
      cfg.distillDecayIters ?? 100,
      cfg.currentIteration ?? 0,
    );

    const hasScriptedTargets = Boolean(
      traj.scriptedTargetActions &&
        traj.scriptedTargetActions.length >= T * traj.actionDim,
    );
    const effectiveBcWeight = computeEffectiveBcWeight(
      hasScriptedTargets,
      cfg.kickstartWeight ?? 1.5,
      cfg.scriptedKickstartIters ?? 35,
      cfg.currentIteration ?? 0,
    );

    const gae = computeMultiChannelGAE(
      traj,
      rewardWeights,
      cfg.gamma,
      cfg.gaeLambda,
      15,
    );

    // Partition rollout into K-step chunks
    const chunkStarts: number[] = [];
    for (let s = 0; s < T; s += K) {
      if (s < T) chunkStarts.push(s);
    }
    const numChunks = chunkStarts.length;
    const order = new Int32Array(numChunks);
    for (let i = 0; i < numChunks; i++) order[i] = i;

    const aDim = traj.actionDim;
    const pDim = traj.proprioDim;
    const cDim = traj.contextDim;
    const hDim = traj.hiddenDim;
    const nExp = traj.numExperts;

    const tapes = this.ensureTapePool(K);
    const dMuSeq: Float64Array[] = Array.from({ length: K }, () => new Float64Array(aDim));
    const dLogStdSeq: Float64Array[] = Array.from({ length: K }, () => new Float64Array(aDim));
    const netVCh = this.network.arch.valueChannels;
    const activeVCh = Math.min(VALUE_CHANNELS, netVCh);
    const dValuesSeq: Float64Array[] = Array.from(
      { length: K },
      () => new Float64Array(netVCh),
    );
    const dDangerLogitSeq = new Float64Array(K);
    const chunkDones = new Uint8Array(K);

    // Scratch views for recurrent rollout inside chunk
    const curH = new Float32Array(hDim);
    const curWHat = new Float32Array(nExp);
    const pSlice = new Float32Array(pDim);
    const cSlice = new Float32Array(cDim);
    const coStride =
      (this.network.arch.maxEntities ?? MAX_CO_PLAYERS) *
      (this.network.arch.entityDim ?? ENTITY_TOKEN_DIM);
    const coSlice = new Float32Array(coStride);

    // Per-chunk episodic memory buffer for exact intra-chunk episodic attention gradients
    const useEpisodic =
      (this.network.arch.episodicSlots ?? 0) > 0 &&
      (this.network.arch.episodicAttnDim ?? 0) > 0;
    const chunkEpMem = useEpisodic
      ? new EpisodicMemoryBuffer(
          this.network.arch.episodicSlots,
          hDim,
          this.network.arch.episodicStride,
        )
      : null;

    // Teacher scratch state when distillation is active
    const tH = teacherNet ? new Float32Array(teacherNet.arch.hiddenDim) : null;
    const tWHat = teacherNet ? new Float32Array(teacherNet.arch.numExperts) : null;
    const teacherP =
      teacherNet && teacherNet.arch.proprioDim !== pDim
        ? new Float32Array(teacherNet.arch.proprioDim)
        : null;
    const teacherC =
      teacherNet && teacherNet.arch.contextDim !== cDim
        ? new Float32Array(teacherNet.arch.contextDim)
        : null;

    let policyLossAcc = 0;
    let valueLossAcc = 0;
    let auxLossAcc = 0;
    let distillLossAcc = 0;
    let bcLossAcc = 0;
    let entropyAcc = 0;
    let klAcc = 0;
    let clipAcc = 0;
    let stepSamples = 0;
    let gradNormAcc = 0;
    let gradUpdates = 0;
    let chunksProcessed = 0;
    let earlyStopped = false;
    let lastEpochKl = 0;

    for (let epoch = 0; epoch < cfg.epochs; epoch++) {
      // Fisher-Yates shuffle chunk indices
      for (let i = numChunks - 1; i > 0; i--) {
        const j = Math.floor(this.rng.next() * (i + 1));
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }

      let epochKlSum = 0;
      let epochSteps = 0;

      for (let mbStart = 0; mbStart < numChunks; mbStart += cfg.minibatchChunks) {
        const mbEnd = Math.min(numChunks, mbStart + cfg.minibatchChunks);
        this.network.zeroGrads();

        let mbTotalSteps = 0;
        for (let ci = mbStart; ci < mbEnd; ci++) {
          const s0 = chunkStarts[order[ci]];
          mbTotalSteps += Math.min(K, T - s0);
        }
        const invMbSteps = 1.0 / Math.max(1, mbTotalSteps);

        for (let ci = mbStart; ci < mbEnd; ci++) {
          const s0 = chunkStarts[order[ci]];
          const len = Math.min(K, T - s0);
          chunksProcessed += 1;

          // Initialize chunk hidden state from stored rollout state at s0
          curH.set(traj.hPrev.subarray(s0 * hDim, (s0 + 1) * hDim));
          curWHat.set(traj.wHatPrev.subarray(s0 * nExp, (s0 + 1) * nExp));
          if (chunkEpMem) {
            chunkEpMem.reset('episode');
            // Seed initial chunk state into slot 0 if non-zero (pre-chunk context)
            let hEnergy = 0;
            for (let i = 0; i < hDim; i++) hEnergy += Math.abs(curH[i]);
            if (hEnergy > 1e-6) {
              chunkEpMem.write(curH, -1);
            }
          }
          if (teacherNet && tH && tWHat) {
            if (teacherNet.arch.hiddenDim === hDim && teacherNet.arch.numExperts === nExp) {
              tH.set(curH);
              tWHat.set(curWHat);
            } else {
              tH.fill(0);
              tWHat.fill(1 / teacherNet.arch.numExperts);
            }
          }

          const activeTapes: StepTape[] = [];

          for (let k = 0; k < len; k++) {
            const idx = s0 + k;
            if (k > 0 && traj.dones[idx - 1] > 0) {
              // Reset recurrent state cleanly across episode boundary inside chunk
              curH.fill(0);
              curWHat.fill(1 / nExp);
              if (chunkEpMem) {
                chunkEpMem.reset('episode');
              }
              if (teacherNet && tH && tWHat) {
                tH.fill(0);
                tWHat.fill(1 / teacherNet.arch.numExperts);
              }
            }

            pSlice.set(traj.proprio.subarray(idx * pDim, (idx + 1) * pDim));
            cSlice.set(traj.context.subarray(idx * cDim, (idx + 1) * cDim));

            let coCount = 0;
            if (traj.coPlayerTokens && traj.coPlayerCounts) {
              coCount = traj.coPlayerCounts[idx] ?? 0;
              if (coCount > 0) {
                coSlice.set(
                  traj.coPlayerTokens.subarray(idx * coStride, (idx + 1) * coStride),
                );
              }
            }

            const tape = tapes[k];
            const out = this.network.forwardStep(
              pSlice,
              cSlice,
              curH,
              curWHat,
              tape,
              coCount > 0 ? coSlice : undefined,
              coCount,
              chunkEpMem ? chunkEpMem.slots : undefined,
              chunkEpMem ? chunkEpMem.count : 0,
              chunkEpMem ? chunkEpMem.slotSourceSteps : undefined,
            );
            curH.set(out.hNext);
            curWHat.set(out.wHat);
            if (chunkEpMem) {
              chunkEpMem.maybeRecordStep(out.hNext, traj.tookDamage[idx] > 0, k);
            }
            activeTapes.push(tape);
            chunkDones[k] = traj.dones[idx];

            // Optional Kickstarting Teacher forward pass (no tape / frozen weights)
            let teacherMu: Float32Array | null = null;
            let teacherLogStd: Float32Array | null = null;
            if (teacherNet && tH && tWHat && effectiveDistillWeight > 0) {
              let tPIn = pSlice;
              if (teacherP) {
                teacherP.fill(0);
                const cp = Math.min(teacherP.length, pSlice.length);
                for (let i = 0; i < cp; i++) teacherP[i] = pSlice[i];
                tPIn = teacherP;
              }
              let tCIn = cSlice;
              if (teacherC) {
                teacherC.fill(0);
                const cc = Math.min(teacherC.length, cSlice.length);
                for (let i = 0; i < cc; i++) teacherC[i] = cSlice[i];
                tCIn = teacherC;
              }
              const tOut = teacherNet.forwardStep(
                tPIn,
                tCIn,
                tH,
                tWHat,
                undefined,
                coCount > 0 ? coSlice : undefined,
                coCount,
              );
              tH.set(tOut.hNext);
              tWHat.set(tOut.wHat);
              teacherMu = tOut.mu;
              teacherLogStd = tOut.logStd;
            }

            // Compute new logProb, entropy, and exact analytical Gaussian KL(old || new)
            const aOff = idx * aDim;
            const scriptedTargets = traj.scriptedTargetActions;
            let newLogProb = 0;
            let stepEntropy = 0;
            let stepKl = 0;
            let stepDistillKl = 0;
            let stepBcMse = 0;

            for (let d = 0; d < aDim; d++) {
              const act = traj.actions[aOff + d];
              const mu = out.mu[d];
              const ls = out.logStd[d];
              const std = Math.exp(ls);
              const invVar = 1.0 / (std * std);
              const diff = act - mu;
              newLogProb += -0.5 * diff * diff * invVar - ls - HALF_LOG_2PI;
              stepEntropy += ls + HALF_LOG_2PI_E;

              const oldMu = traj.oldMu[aOff + d];
              const oldLs = traj.oldLogStd[aOff + d];
              const oldVar = Math.exp(2 * oldLs);
              const muDiff = oldMu - mu;
              stepKl +=
                ls - oldLs + (oldVar + muDiff * muDiff) / (2 * std * std) - 0.5;

              if (teacherMu && teacherLogStd && d < teacherMu.length) {
                const tMu = teacherMu[d];
                const tLs = teacherLogStd[d];
                const tVar = Math.exp(2 * tLs);
                const tDiff = tMu - mu;
                stepDistillKl +=
                  ls - tLs + (tVar + tDiff * tDiff) / (2 * std * std) - 0.5;
              }

              if (scriptedTargets && effectiveBcWeight > 0) {
                const bcDiff = mu - scriptedTargets[aOff + d];
                stepBcMse += bcDiff * bcDiff;
              }
            }
            stepEntropy /= aDim;
            stepKl /= aDim;
            stepDistillKl /= aDim;
            stepBcMse /= aDim;

            const logRatio = Math.max(-10, Math.min(10, newLogProb - traj.oldLogProbs[idx]));
            const ratio = Math.exp(logRatio);
            const adv = gae.scalarAdvantages[idx];

            const unclipped = ratio * adv;
            const clippedRatio =
              ratio < 1 - cfg.clipEps
                ? 1 - cfg.clipEps
                : ratio > 1 + cfg.clipEps
                  ? 1 + cfg.clipEps
                  : ratio;
            const clipped = clippedRatio * adv;
            const isClipped = Math.abs(ratio - 1) > cfg.clipEps;

            // PPO surrogate gradient w.r.t. newLogProb:
            // L_pol = -min(ratio * A, clip(ratio) * A)
            const useUnclipped = unclipped <= clipped;
            const dLpol_dLogProb = useUnclipped ? -ratio * adv : 0.0;

            policyLossAcc += -Math.min(unclipped, clipped);
            distillLossAcc += stepDistillKl;
            bcLossAcc += stepBcMse;
            entropyAcc += stepEntropy;
            klAcc += stepKl;
            epochKlSum += stepKl;
            clipAcc += isClipped ? 1 : 0;
            stepSamples += 1;
            epochSteps += 1;

            const dMu = dMuSeq[k];
            const dLs = dLogStdSeq[k];
            const klScale = this.klCoef / aDim;
            const distScale = effectiveDistillWeight / aDim;
            // Match per-dimension gradient footing of summed logProb so BC Kickstart cleanly
            // guides mu during early iterations before annealing smoothly to 0.
            const bcScale = 2.0 * effectiveBcWeight;
            const entScale = cfg.entropyCoef / aDim;

            for (let d = 0; d < aDim; d++) {
              const act = traj.actions[aOff + d];
              const mu = out.mu[d];
              const ls = out.logStd[d];
              const varNew = Math.exp(2 * ls);
              const invVar = 1.0 / varNew;
              const diff = act - mu;

              // d(logProb)/d(mu) = (act - mu) / var
              // d(logProb)/d(logStd) = (act - mu)^2 / var - 1
              const dLogP_dMu = diff * invVar;
              const dLogP_dLs = diff * diff * invVar - 1.0;

              // Exact KL(old || new) derivatives:
              const oldMu = traj.oldMu[aOff + d];
              const oldVar = Math.exp(2 * traj.oldLogStd[aOff + d]);
              const muDiff = mu - oldMu;
              const dKl_dMu = muDiff * invVar;
              const dKl_dLs = 1.0 - (oldVar + muDiff * muDiff) * invVar;

              // Exact Kickstarting KL(pi_teacher || pi_student) derivatives:
              let dDist_dMu = 0;
              let dDist_dLs = 0;
              if (teacherMu && teacherLogStd && distScale > 0 && d < teacherMu.length) {
                const tMu = teacherMu[d];
                const tVar = Math.exp(2 * teacherLogStd[d]);
                const tDiff = mu - tMu;
                dDist_dMu = tDiff * invVar;
                dDist_dLs = 1.0 - (tVar + tDiff * tDiff) * invVar;
              }

              // Exact Gaussian Mean BC Kickstart derivative: d/dmu [w_bc/D * (mu - a_scripted)^2]
              const dBc_dMu =
                scriptedTargets && bcScale > 0
                  ? bcScale * (mu - scriptedTargets[aOff + d])
                  : 0;

              // Total loss = L_pol + klCoef * KL_old + w_dist * KL_teacher + w_bc * MSE_scripted - entropyCoef * H
              dMu[d] =
                (dLpol_dLogProb * dLogP_dMu +
                  klScale * dKl_dMu +
                  distScale * dDist_dMu +
                  dBc_dMu) *
                invMbSteps;
              dLs[d] =
                (dLpol_dLogProb * dLogP_dLs +
                  klScale * dKl_dLs +
                  distScale * dDist_dLs -
                  entScale) *
                invMbSteps;
            }

            // 5-Channel Clipped Value MSE loss (supports legacy 4-channel toy configs too)
            const vOff = idx * VALUE_CHANNELS;
            const dVal = dValuesSeq[k];
            dVal.fill(0);
            let stepVLoss = 0;
            const vWeight = cfg.valueCoef / activeVCh;
            for (let c = 0; c < activeVCh; c++) {
              const vPred = out.values[c];
              const vOld = traj.oldValues[vOff + c];
              const ret = gae.channelReturns[vOff + c];
              const vDiff = vPred - ret;
              const vClipped =
                vOld +
                Math.max(-cfg.valueClipEps, Math.min(cfg.valueClipEps, vPred - vOld));
              const vClipDiff = vClipped - ret;
              const lossUnclipped = 0.5 * vDiff * vDiff;
              const lossClipped = 0.5 * vClipDiff * vClipDiff;

              if (lossUnclipped >= lossClipped) {
                stepVLoss += lossUnclipped;
                dVal[c] = vWeight * vDiff * invMbSteps;
              } else {
                stepVLoss += lossClipped;
                const insideClip = Math.abs(vPred - vOld) <= cfg.valueClipEps;
                dVal[c] = insideClip ? vWeight * vClipDiff * invMbSteps : 0.0;
              }
            }
            valueLossAcc += stepVLoss / activeVCh;

            // Auxiliary Danger Prediction Binary Cross-Entropy
            const target = gae.dangerTargets[idx];
            const prob = Math.max(1e-6, Math.min(1 - 1e-6, out.pDanger));
            const bce = -(target * Math.log(prob) + (1 - target) * Math.log(1 - prob));
            auxLossAcc += bce;
            dDangerLogitSeq[k] = cfg.auxDangerCoef * (out.pDanger - target) * invMbSteps;
          }

          this.network.backwardSequence(
            activeTapes,
            dMuSeq.slice(0, len),
            dLogStdSeq.slice(0, len),
            dValuesSeq.slice(0, len),
            dDangerLogitSeq,
            chunkDones,
            freezeMotorDecoder,
          );
        }

        const gradNorm = this.network.clipGradients(cfg.maxGradNorm);
        this.optimizer.step(this.network, cfg.learningRate, freezeMotorDecoder);
        gradNormAcc += gradNorm;
        gradUpdates += 1;
      }

      lastEpochKl = epochKlSum / Math.max(1, epochSteps);
      if (lastEpochKl > 4.0 * cfg.klTarget) {
        earlyStopped = true;
        break;
      }
    }

    // Heess et al. Adaptive KL coefficient update
    if (lastEpochKl > 1.5 * cfg.klTarget) {
      this.klCoef = Math.min(20.0, this.klCoef * 1.5);
    } else if (lastEpochKl < cfg.klTarget / 1.5) {
      this.klCoef = Math.max(0.02, this.klCoef / 1.5);
    }

    const endMs =
      typeof performance !== 'undefined' ? performance.now() : Date.now();
    const denom = Math.max(1, stepSamples);

    return {
      policyLoss: policyLossAcc / denom,
      valueLoss: valueLossAcc / denom,
      auxLoss: auxLossAcc / denom,
      distillLoss: distillLossAcc / denom,
      effectiveDistillWeight,
      bcLoss: bcLossAcc / denom,
      effectiveBcWeight,
      entropy: entropyAcc / denom,
      approxKl: klAcc / denom,
      clipFraction: clipAcc / denom,
      gradNorm: gradNormAcc / Math.max(1, gradUpdates),
      klCoef: this.klCoef,
      updateMs: Math.max(0.1, endMs - startMs),
      earlyStopped,
      chunksProcessed,
    };
  }
}
