// Pure-TS Analytic Autograd & Factored GRU + MoE Actor-Critic (~33k params, Float32Array weights)
// Inspired by Heess et al. (2017) Fig. 2, Won et al. (2021) Fig. 4, & Liu et al. (2022) Section S1.3.
// Uses Float64 internal tape & backward accumulation for <1e-5 analytical gradient fidelity
// while keeping all serialized parameters, hidden states, and trajectories lean Float32Arrays.
// 100% headless TypeScript (zero React/DOM/Three imports).

import type { MorphologyProfile } from '../../sim/morphology';
import {
  ACTION_DIM,
  mapLegacyActionIndex,
  YIELD_ACTION_INDEX,
  YIELD_INIT_BIAS,
} from '../actionAdapter';
import { SeededPRNG } from '../prng';
import {
  backwardEntityAttention,
  createEntityAttentionScratch,
  createEntityAttentionTape,
  ENTITY_ATTN_DIM,
  ENTITY_TOKEN_DIM,
  forwardEntityAttention,
  MAX_CO_PLAYERS,
  type EntityAttentionOffsets,
  type EntityAttentionScratch,
  type EntityAttentionTape,
} from './entityAttention';
import {
  backwardEpisodicAttention,
  createEpisodicAttentionScratch,
  createEpisodicAttentionTape,
  EPISODIC_ATTN_DIM,
  EPISODIC_MAX_SLOTS,
  EPISODIC_STRIDE,
  EpisodicMemoryBuffer,
  forwardEpisodicAttention,
  type EpisodicAttentionScratch,
  type EpisodicAttentionTape,
  type EpisodicMajorEvent,
  type EpisodicMemoryOffsets,
  type EpisodicResetMode,
} from './episodicMemory';
import { CONTEXT_DIM, PROPRIO_DIM } from './factoredObs';
import { RunningMeanStd, type RunningMeanStdJSON } from './normalizer';
import { VALUE_CHANNELS } from './rewardChannels';

export interface RL2ArchConfig {
  proprioDim: number;
  contextDim: number;
  proprioProjDim: number;
  encDim: number;
  hiddenDim: number;
  numExperts: number;
  expertHiddenDim: number;
  actionDim: number;
  valueChannels: number;
  criticHiddenDim: number;
  gateAlpha: number;
  /** Co-player token dimension (14D). Optional for M4.0-4.2 1v1 checkpoints. */
  entityDim?: number;
  /** EntityAttention pooled embedding dimension (16D; 0/undefined disables attention for legacy 1v1 weights). */
  entityAttnDim?: number;
  /** Maximum number of co-player entities attended to simultaneously (default 3). */
  maxEntities?: number;
  /** Episodic memory ring-buffer capacity M (default 32; 0/undefined disables episodic attention for legacy checkpoints). */
  episodicSlots?: number;
  /** Episodic attention projection dimension (default 16). */
  episodicAttnDim?: number;
  /** Episodic memory write stride in GRU steps (default 8). */
  episodicStride?: number;
}

export const DEFAULT_RL2_ARCH: RL2ArchConfig = {
  proprioDim: PROPRIO_DIM,
  contextDim: CONTEXT_DIM,
  proprioProjDim: 24,
  encDim: 48,
  hiddenDim: 48,
  numExperts: 6,
  expertHiddenDim: 32,
  actionDim: ACTION_DIM,
  valueChannels: VALUE_CHANNELS,
  criticHiddenDim: 48,
  gateAlpha: 0.65,
  entityDim: ENTITY_TOKEN_DIM,
  entityAttnDim: ENTITY_ATTN_DIM,
  maxEntities: MAX_CO_PLAYERS,
  episodicSlots: EPISODIC_MAX_SLOTS,
  episodicAttnDim: EPISODIC_ATTN_DIM,
  episodicStride: EPISODIC_STRIDE,
};

export const LOG_STD_MIN = -2.2;
export const LOG_STD_MAX = 0.2;

export interface ParamSlice {
  name: string;
  offset: number;
  length: number;
  isMotorDecoder: boolean;
  decayable: boolean;
}

export interface RL2ParamLayout {
  totalParams: number;
  slices: Record<string, ParamSlice>;
  sliceList: ParamSlice[];
  expertW1: ParamSlice[];
  expertB1: ParamSlice[];
  expertW2: ParamSlice[];
  expertB2: ParamSlice[];
}

export function buildRL2ParamLayout(arch: RL2ArchConfig): RL2ParamLayout {
  const slices: Record<string, ParamSlice> = {};
  const sliceList: ParamSlice[] = [];
  let cursor = 0;

  const add = (
    name: string,
    length: number,
    isMotorDecoder: boolean,
    decayable: boolean,
  ): ParamSlice => {
    const s: ParamSlice = { name, offset: cursor, length, isMotorDecoder, decayable };
    slices[name] = s;
    sliceList.push(s);
    cursor += length;
    return s;
  };

  const pDim = arch.proprioDim;
  const cDim = arch.contextDim;
  const ppDim = arch.proprioProjDim;
  const eaDim = Math.max(0, arch.entityAttnDim ?? 0);
  const eDim = arch.entityDim ?? ENTITY_TOKEN_DIM;
  const encIn = cDim + ppDim + eaDim;
  const encDim = arch.encDim;
  const hDim = arch.hiddenDim;
  const nExp = arch.numExperts;
  const expH = arch.expertHiddenDim;
  const aDim = arch.actionDim;
  const vCh = arch.valueChannels;
  const critH = arch.criticHiddenDim;

  // 1. Compact Proprioception Projection: proprio -> ppDim (tanh)
  add('pProjW', ppDim * pDim, false, true);
  add('pProjB', ppDim, false, false);

  // 2. Context Encoder: [context, pProj, entityAttn?] -> Linear(encDim) -> LayerNorm -> Tanh
  add('encW', encDim * encIn, false, true);
  add('encB', encDim, false, false);
  add('encLnG', encDim, false, false);
  add('encLnB', encDim, false, false);

  // 3. Tactical GRUCell: encOut(encDim) + hPrev(hDim) -> hNext(hDim)
  // Gates order: r (reset), z (update), n (candidate)
  add('gruWih', 3 * hDim * encDim, false, true);
  add('gruBih', 3 * hDim, false, false);
  add('gruWhh', 3 * hDim * hDim, false, true);
  add('gruBhh', 3 * hDim, false, false);

  // 4. MoE Gating Head: h_t -> numExperts logits
  add('gateW', nExp * hDim, false, true);
  add('gateB', nExp, false, false);

  // 5. Proprioceptive Mixture-of-Experts Motor Decoder (N = 6 experts)
  const expertW1: ParamSlice[] = [];
  const expertB1: ParamSlice[] = [];
  const expertW2: ParamSlice[] = [];
  const expertB2: ParamSlice[] = [];
  for (let e = 0; e < nExp; e++) {
    expertW1.push(add(`exp${e}W1`, expH * pDim, true, true));
    expertB1.push(add(`exp${e}B1`, expH, true, false));
    expertW2.push(add(`exp${e}W2`, aDim * expH, true, true));
    expertB2.push(add(`exp${e}B2`, aDim, true, false));
  }

  // 6. Learnable diagonal logStd (clamped to [LOG_STD_MIN, LOG_STD_MAX])
  add('logStd', aDim, true, false);

  // 7. Multi-Channel Value Decomposition Critic: [h_t, pProj] -> critH (tanh) -> valueChannels (4)
  add('critW1', critH * (hDim + ppDim), false, true);
  add('critB1', critH, false, false);
  add('critW2', vCh * critH, false, true);
  add('critB2', vCh, false, false);

  // 8. Auxiliary Danger Prediction Head: h_t -> scalar logit -> sigmoid
  add('auxW', hDim, false, true);
  add('auxB', 1, false, false);

  // 9. Order-Invariant Multi-Entity Attention (optional; omitted when entityAttnDim === 0)
  if (eaDim > 0) {
    add('eaEncW', eaDim * eDim, false, true);
    add('eaEncB', eaDim, false, false);
    add('eaValW', eaDim * eaDim, false, true);
    add('eaValB', eaDim, false, false);
    add('eaQueryW', eaDim * (cDim + ppDim), false, true);
    add('eaQueryB', eaDim, false, false);
  }

  // 10. AdA-Inspired GRU + Episodic Attention (optional; omitted when episodicSlots === 0)
  const epSlots = Math.max(0, arch.episodicSlots ?? 0);
  const epAttnDim = epSlots > 0 ? Math.max(1, arch.episodicAttnDim ?? EPISODIC_ATTN_DIM) : 0;
  if (epSlots > 0 && epAttnDim > 0) {
    add('epWq', epAttnDim * hDim, false, true);
    add('epWk', epAttnDim * hDim, false, true);
    add('epWv', epAttnDim * hDim, false, true);
    add('epWout', hDim * epAttnDim, false, true);
    add('epGate', 1, false, false);
  }

  return {
    totalParams: cursor,
    slices,
    sliceList,
    expertW1,
    expertB1,
    expertW2,
    expertB2,
  };
}

export interface StepTape {
  proprio: Float64Array;
  context: Float64Array;
  hPrev: Float64Array;
  wHatPrev: Float64Array;
  pProj: Float64Array;
  encIn: Float64Array;
  encPreLn: Float64Array;
  encMean: number;
  encInvStd: number;
  encNorm: Float64Array;
  encOut: Float64Array;
  gruR: Float64Array;
  gruZ: Float64Array;
  gruNPre: Float64Array;
  gruN: Float64Array;
  gruWhhN: Float64Array;
  hNext: Float64Array;
  hAug: Float64Array;
  gateLogits: Float64Array;
  gateSoftmax: Float64Array;
  wHatNext: Float64Array;
  expH1: Float64Array[]; // [numExperts][expH]
  expOut: Float64Array[]; // [numExperts][aDim]
  mu: Float64Array;
  critIn: Float64Array;
  critH: Float64Array;
  values: Float64Array;
  dangerLogit: number;
  pDanger: number;
  entityAttn: EntityAttentionTape | null;
  episodicAttn: EpisodicAttentionTape | null;
}

export interface ForwardOutput {
  mu: Float32Array;
  logStd: Float32Array;
  values: Float32Array;
  pDanger: number;
  dangerLogit: number;
  wHat: Float32Array;
  hNext: Float32Array;
}

export interface RL2PolicyJSON {
  version: 2;
  engine: 'rl2';
  arch: RL2ArchConfig;
  paramCount: number;
  weights: number[];
  proprioRms: RunningMeanStdJSON;
  contextRms: RunningMeanStdJSON;
  freezeMotorDecoder: boolean;
  metadata?: {
    label?: string;
    generation?: number;
    elo?: number;
    loadout?: string;
    rulesetId?: string;
    morphology?: MorphologyProfile;
    morphGenes?: number[];
  };
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function createStepTape(arch: RL2ArchConfig): StepTape {
  const expH1: Float64Array[] = [];
  const expOut: Float64Array[] = [];
  for (let e = 0; e < arch.numExperts; e++) {
    expH1.push(new Float64Array(arch.expertHiddenDim));
    expOut.push(new Float64Array(arch.actionDim));
  }
  const eaDim = Math.max(0, arch.entityAttnDim ?? 0);
  const eDim = arch.entityDim ?? ENTITY_TOKEN_DIM;
  const maxEnt = arch.maxEntities ?? MAX_CO_PLAYERS;
  const epSlots = Math.max(0, arch.episodicSlots ?? 0);
  const epAttnDim = epSlots > 0 ? Math.max(1, arch.episodicAttnDim ?? EPISODIC_ATTN_DIM) : 0;
  return {
    proprio: new Float64Array(arch.proprioDim),
    context: new Float64Array(arch.contextDim),
    hPrev: new Float64Array(arch.hiddenDim),
    wHatPrev: new Float64Array(arch.numExperts),
    pProj: new Float64Array(arch.proprioProjDim),
    encIn: new Float64Array(arch.contextDim + arch.proprioProjDim + eaDim),
    encPreLn: new Float64Array(arch.encDim),
    encMean: 0,
    encInvStd: 1,
    encNorm: new Float64Array(arch.encDim),
    encOut: new Float64Array(arch.encDim),
    gruR: new Float64Array(arch.hiddenDim),
    gruZ: new Float64Array(arch.hiddenDim),
    gruNPre: new Float64Array(arch.hiddenDim),
    gruN: new Float64Array(arch.hiddenDim),
    gruWhhN: new Float64Array(arch.hiddenDim),
    hNext: new Float64Array(arch.hiddenDim),
    hAug: new Float64Array(arch.hiddenDim),
    gateLogits: new Float64Array(arch.numExperts),
    gateSoftmax: new Float64Array(arch.numExperts),
    wHatNext: new Float64Array(arch.numExperts),
    expH1,
    expOut,
    mu: new Float64Array(arch.actionDim),
    critIn: new Float64Array(arch.hiddenDim + arch.proprioProjDim),
    critH: new Float64Array(arch.criticHiddenDim),
    values: new Float64Array(arch.valueChannels),
    dangerLogit: 0,
    pDanger: 0.5,
    entityAttn:
      eaDim > 0
        ? createEntityAttentionTape(eDim, arch.contextDim + arch.proprioProjDim, eaDim, maxEnt)
        : null,
    episodicAttn:
      epSlots > 0 && epAttnDim > 0
        ? createEpisodicAttentionTape(arch.hiddenDim, epAttnDim, epSlots)
        : null,
  };
}

export class RL2ActorCritic {
  public readonly arch: RL2ArchConfig;
  public readonly layout: RL2ParamLayout;
  public readonly paramCount: number;
  public readonly params: Float32Array;
  public readonly grads: Float64Array;
  public freezeMotorDecoder = false;

  // Live rollout recurrent & episodic memory state
  public hState: Float32Array;
  public wHatState: Float32Array;
  public episodicMemory: EpisodicMemoryBuffer;

  // Reusable inference buffers (zero allocation during 30Hz stepping)
  private outMu: Float32Array;
  private outLogStd: Float32Array;
  private outValues: Float32Array;
  private inferenceTape: StepTape;

  // Reusable backward scratch buffers (Float64 for analytic precision)
  private dHNext: Float64Array;
  private dHAug: Float64Array;
  private dHPrev: Float64Array;
  private dWHatNext: Float64Array;
  private dWHatPrev: Float64Array;
  private dGateLogits: Float64Array;
  private dGateSoftmax: Float64Array;
  private dPProj: Float64Array;
  private dCritIn: Float64Array;
  private dCritH: Float64Array;
  private dEncOut: Float64Array;
  private dEncNorm: Float64Array;
  private dEncPreLn: Float64Array;
  private dEncIn: Float64Array;
  private dExpH1: Float64Array;
  private dExpOut: Float64Array;
  private eaOffsets: EntityAttentionOffsets | null;
  private eaScratch: EntityAttentionScratch | null;
  private epOffsets: EpisodicMemoryOffsets | null;
  private epScratch: EpisodicAttentionScratch | null;

  constructor(
    arch: RL2ArchConfig = DEFAULT_RL2_ARCH,
    seed = 42,
    initialParams?: Float32Array,
  ) {
    this.arch = { ...arch };
    this.layout = buildRL2ParamLayout(this.arch);
    this.paramCount = this.layout.totalParams;
    this.params = new Float32Array(this.paramCount);
    this.grads = new Float64Array(this.paramCount);

    const epSlots = Math.max(0, this.arch.episodicSlots ?? 0);
    const epAttnDim =
      epSlots > 0 ? Math.max(1, this.arch.episodicAttnDim ?? EPISODIC_ATTN_DIM) : 0;
    const epStride = Math.max(1, this.arch.episodicStride ?? EPISODIC_STRIDE);

    this.hState = new Float32Array(this.arch.hiddenDim);
    this.wHatState = new Float32Array(this.arch.numExperts);
    this.episodicMemory = new EpisodicMemoryBuffer(
      Math.max(1, epSlots || EPISODIC_MAX_SLOTS),
      this.arch.hiddenDim,
      epStride,
    );
    this.resetRecurrentState();

    this.outMu = new Float32Array(this.arch.actionDim);
    this.outLogStd = new Float32Array(this.arch.actionDim);
    this.outValues = new Float32Array(this.arch.valueChannels);
    this.inferenceTape = createStepTape(this.arch);

    const eaDim = Math.max(0, this.arch.entityAttnDim ?? 0);
    const maxEnt = this.arch.maxEntities ?? MAX_CO_PLAYERS;

    this.dHNext = new Float64Array(this.arch.hiddenDim);
    this.dHAug = new Float64Array(this.arch.hiddenDim);
    this.dHPrev = new Float64Array(this.arch.hiddenDim);
    this.dWHatNext = new Float64Array(this.arch.numExperts);
    this.dWHatPrev = new Float64Array(this.arch.numExperts);
    this.dGateLogits = new Float64Array(this.arch.numExperts);
    this.dGateSoftmax = new Float64Array(this.arch.numExperts);
    this.dPProj = new Float64Array(this.arch.proprioProjDim);
    this.dCritIn = new Float64Array(this.arch.hiddenDim + this.arch.proprioProjDim);
    this.dCritH = new Float64Array(this.arch.criticHiddenDim);
    this.dEncOut = new Float64Array(this.arch.encDim);
    this.dEncNorm = new Float64Array(this.arch.encDim);
    this.dEncPreLn = new Float64Array(this.arch.encDim);
    this.dEncIn = new Float64Array(this.arch.contextDim + this.arch.proprioProjDim + eaDim);
    this.dExpH1 = new Float64Array(this.arch.expertHiddenDim);
    this.dExpOut = new Float64Array(this.arch.actionDim);

    if (eaDim > 0) {
      const sl = this.layout.slices;
      this.eaOffsets = {
        eaEncW: sl.eaEncW.offset,
        eaEncB: sl.eaEncB.offset,
        eaValW: sl.eaValW.offset,
        eaValB: sl.eaValB.offset,
        eaQueryW: sl.eaQueryW.offset,
        eaQueryB: sl.eaQueryB.offset,
      };
      this.eaScratch = createEntityAttentionScratch(
        this.arch.contextDim + this.arch.proprioProjDim,
        eaDim,
        maxEnt,
      );
    } else {
      this.eaOffsets = null;
      this.eaScratch = null;
    }

    if (epSlots > 0 && epAttnDim > 0) {
      const sl = this.layout.slices;
      this.epOffsets = {
        epWq: sl.epWq.offset,
        epWk: sl.epWk.offset,
        epWv: sl.epWv.offset,
        epWout: sl.epWout.offset,
        epGate: sl.epGate.offset,
      };
      this.epScratch = createEpisodicAttentionScratch(
        this.arch.hiddenDim,
        epAttnDim,
        epSlots,
      );
    } else {
      this.epOffsets = null;
      this.epScratch = null;
    }

    if (initialParams) {
      this.setParams(initialParams);
    } else {
      this.initializeWeights(seed);
    }
  }

  public initializeWeights(seed: number): void {
    const rng = new SeededPRNG(seed);
    const s = this.layout.slices;
    const a = this.arch;

    const initMatrix = (slice: ParamSlice, fanIn: number, gain = 1.0) => {
      const scale = gain * Math.sqrt(1.0 / Math.max(1, fanIn));
      for (let i = 0; i < slice.length; i++) {
        this.params[slice.offset + i] = rng.nextGaussian() * scale;
      }
    };
    const initZero = (slice: ParamSlice) => {
      this.params.fill(0, slice.offset, slice.offset + slice.length);
    };

    const eaDim = Math.max(0, a.entityAttnDim ?? 0);
    const eDim = a.entityDim ?? ENTITY_TOKEN_DIM;

    initMatrix(s.pProjW, a.proprioDim, 1.0);
    initZero(s.pProjB);

    initMatrix(s.encW, a.contextDim + a.proprioProjDim + eaDim, 1.0);
    initZero(s.encB);
    this.params.fill(1.0, s.encLnG.offset, s.encLnG.offset + s.encLnG.length);
    initZero(s.encLnB);

    initMatrix(s.gruWih, a.encDim, 0.85);
    initZero(s.gruBih);
    initMatrix(s.gruWhh, a.hiddenDim, 0.7);
    initZero(s.gruBhh);
    // Slight negative bias on update gate z so GRU integrates smoothly early on
    for (let i = 0; i < a.hiddenDim; i++) {
      this.params[s.gruBih.offset + a.hiddenDim + i] = -0.35;
    }

    initMatrix(s.gateW, a.hiddenDim, 0.5);
    initZero(s.gateB);

    for (let e = 0; e < a.numExperts; e++) {
      initMatrix(this.layout.expertW1[e], a.proprioDim, 1.0);
      initZero(this.layout.expertB1[e]);
      // Small output head gain so initial actions start near calm neutral guard!
      initMatrix(this.layout.expertW2[e], a.expertHiddenDim, 0.12);
      initZero(this.layout.expertB2[e]);
      // Initialize yieldIntent output dimension (dim 14) with conservative bias (-1.2)
      // so untrained fighters do NOT randomly surrender on frame 1 (ReLU(tanh(-1.2)) === 0)
      if (a.actionDim > YIELD_ACTION_INDEX) {
        const w2Row =
          this.layout.expertW2[e].offset + YIELD_ACTION_INDEX * a.expertHiddenDim;
        for (let j = 0; j < a.expertHiddenDim; j++) {
          this.params[w2Row + j] *= 0.25;
        }
        this.params[this.layout.expertB2[e].offset + YIELD_ACTION_INDEX] = YIELD_INIT_BIAS;
      }
    }

    // Initial exploration std ~ exp(-0.7) ~= 0.50
    this.params.fill(-0.7, s.logStd.offset, s.logStd.offset + s.logStd.length);

    initMatrix(s.critW1, a.hiddenDim + a.proprioProjDim, 1.0);
    initZero(s.critB1);
    initMatrix(s.critW2, a.criticHiddenDim, 0.2);
    initZero(s.critB2);

    initMatrix(s.auxW, a.hiddenDim, 0.25);
    // Initial prior danger logit ~ -1.5 (pDanger ~ 18%)
    this.params[s.auxB.offset] = -1.5;

    if (eaDim > 0) {
      initMatrix(s.eaEncW, eDim, 0.9);
      initZero(s.eaEncB);
      initMatrix(s.eaValW, eaDim, 0.85);
      initZero(s.eaValB);
      initMatrix(s.eaQueryW, a.contextDim + a.proprioProjDim, 0.9);
      initZero(s.eaQueryB);
    }

    const epSlots = Math.max(0, a.episodicSlots ?? 0);
    const epAttnDim = epSlots > 0 ? Math.max(1, a.episodicAttnDim ?? EPISODIC_ATTN_DIM) : 0;
    if (epSlots > 0 && epAttnDim > 0) {
      initMatrix(s.epWq, a.hiddenDim, 0.8);
      initMatrix(s.epWk, a.hiddenDim, 0.8);
      initMatrix(s.epWv, a.hiddenDim, 0.8);
      initMatrix(s.epWout, epAttnDim, 0.35);
      // Small non-zero residual gate so episodic memory begins gentle & differentiable immediately
      this.params[s.epGate.offset] = 0.15;
    }
  }

  public setParams(src: Float32Array): void {
    if (src.length !== this.paramCount) {
      throw new Error(`RL2ActorCritic param mismatch: expected ${this.paramCount}, got ${src.length}`);
    }
    this.params.set(src);
    this.clampLogStd();
  }

  public clampLogStd(): void {
    const sl = this.layout.slices.logStd;
    for (let i = 0; i < sl.length; i++) {
      const idx = sl.offset + i;
      const v = this.params[idx];
      if (!Number.isFinite(v)) this.params[idx] = -0.7;
      else if (v < LOG_STD_MIN) this.params[idx] = LOG_STD_MIN;
      else if (v > LOG_STD_MAX) this.params[idx] = LOG_STD_MAX;
    }
  }

  public cloneParams(): Float32Array {
    return new Float32Array(this.params);
  }

  public resetMemory(mode: EpisodicResetMode = 'episode', summaryVec?: ArrayLike<number>): void {
    if (mode === 'trial') {
      // Time-Loop trial boundary: write summary into EpisodicMemory and KEEP ring buffer intact!
      this.episodicMemory.reset('trial', summaryVec ?? this.hState);
      this.hState.fill(0);
      const uniform = 1 / this.arch.numExperts;
      this.wHatState.fill(uniform);
      return;
    }
    this.hState.fill(0);
    const uniform = 1 / this.arch.numExperts;
    this.wHatState.fill(uniform);
    this.episodicMemory.reset('episode');
  }

  public resetRecurrentState(): void {
    this.resetMemory('episode');
  }

  public zeroGrads(): void {
    this.grads.fill(0);
  }

  /**
   * Single-step forward pass using explicit recurrent states `hPrev`, `wHatPrev`.
   * If `tape` is provided, stores all Float64 intermediates for exact analytic BPTT.
   */
  public forwardStep(
    proprio: Float32Array,
    context: Float32Array,
    hPrev: Float32Array,
    wHatPrev: Float32Array,
    tape?: StepTape,
    coPlayerTokens?: Float32Array,
    coPlayerCount = 0,
    episodicSlots?: ArrayLike<number>,
    episodicCount = 0,
    episodicSourceSteps?: ArrayLike<number>,
  ): ForwardOutput {
    const t = tape ?? this.inferenceTape;
    const p = this.params;
    const s = this.layout.slices;
    const a = this.arch;

    const pDim = a.proprioDim;
    const cDim = a.contextDim;
    const ppDim = a.proprioProjDim;
    const eaDim = Math.max(0, a.entityAttnDim ?? 0);
    const encInDim = cDim + ppDim + eaDim;
    const encDim = a.encDim;
    const hDim = a.hiddenDim;
    const nExp = a.numExperts;
    const expH = a.expertHiddenDim;
    const aDim = a.actionDim;
    const critH = a.criticHiddenDim;
    const vCh = a.valueChannels;

    // Copy inputs into tape (Float64), zero-padding if caller passed a shorter legacy buffer
    for (let i = 0; i < pDim; i++) t.proprio[i] = i < proprio.length ? proprio[i] : 0;
    for (let i = 0; i < cDim; i++) t.context[i] = i < context.length ? context[i] : 0;
    for (let i = 0; i < hDim; i++) t.hPrev[i] = hPrev[i];
    for (let i = 0; i < nExp; i++) t.wHatPrev[i] = wHatPrev[i];

    // 1. Proprioception projection: pProj = tanh(pProjW * proprio + pProjB)
    const ppWOff = s.pProjW.offset;
    const ppBOff = s.pProjB.offset;
    for (let j = 0; j < ppDim; j++) {
      let acc = p[ppBOff + j];
      const row = ppWOff + j * pDim;
      for (let i = 0; i < pDim; i++) {
        acc += p[row + i] * t.proprio[i];
      }
      t.pProj[j] = Math.tanh(acc);
    }

    // 2. Context Encoder: encIn = [context, pProj, entityAttn?] -> Linear -> LayerNorm -> Tanh
    for (let i = 0; i < cDim; i++) t.encIn[i] = t.context[i];
    for (let i = 0; i < ppDim; i++) t.encIn[cDim + i] = t.pProj[i];

    if (eaDim > 0 && this.eaOffsets && t.entityAttn) {
      const attnOut = forwardEntityAttention(
        p,
        this.eaOffsets,
        t.encIn,
        coPlayerTokens,
        coPlayerCount,
        t.entityAttn,
      );
      const attnBase = cDim + ppDim;
      for (let i = 0; i < eaDim; i++) {
        t.encIn[attnBase + i] = attnOut[i];
      }
    }

    const encWOff = s.encW.offset;
    const encBOff = s.encB.offset;
    let mean = 0;
    for (let j = 0; j < encDim; j++) {
      let acc = p[encBOff + j];
      const row = encWOff + j * encInDim;
      for (let i = 0; i < encInDim; i++) {
        acc += p[row + i] * t.encIn[i];
      }
      t.encPreLn[j] = acc;
      mean += acc;
    }
    mean /= encDim;
    t.encMean = mean;

    let varAcc = 0;
    for (let j = 0; j < encDim; j++) {
      const d = t.encPreLn[j] - mean;
      varAcc += d * d;
    }
    const invStd = 1.0 / Math.sqrt(varAcc / encDim + 1e-5);
    t.encInvStd = invStd;

    const lnGOff = s.encLnG.offset;
    const lnBOff = s.encLnB.offset;
    for (let j = 0; j < encDim; j++) {
      const norm = (t.encPreLn[j] - mean) * invStd;
      t.encNorm[j] = norm;
      t.encOut[j] = Math.tanh(p[lnGOff + j] * norm + p[lnBOff + j]);
    }

    // 3. Tactical GRUCell: (encOut, hPrev) -> hNext
    const wihOff = s.gruWih.offset;
    const bihOff = s.gruBih.offset;
    const whhOff = s.gruWhh.offset;
    const bhhOff = s.gruBhh.offset;

    for (let j = 0; j < hDim; j++) {
      // Reset gate r
      let rPre = p[bihOff + j] + p[bhhOff + j];
      const rWihRow = wihOff + j * encDim;
      for (let i = 0; i < encDim; i++) rPre += p[rWihRow + i] * t.encOut[i];
      const rWhhRow = whhOff + j * hDim;
      for (let i = 0; i < hDim; i++) rPre += p[rWhhRow + i] * t.hPrev[i];
      const r = sigmoid(rPre);
      t.gruR[j] = r;

      // Update gate z
      const zIdx = hDim + j;
      let zPre = p[bihOff + zIdx] + p[bhhOff + zIdx];
      const zWihRow = wihOff + zIdx * encDim;
      for (let i = 0; i < encDim; i++) zPre += p[zWihRow + i] * t.encOut[i];
      const zWhhRow = whhOff + zIdx * hDim;
      for (let i = 0; i < hDim; i++) zPre += p[zWhhRow + i] * t.hPrev[i];
      const z = sigmoid(zPre);
      t.gruZ[j] = z;

      // Candidate state n = tanh(W_in * x + b_in + r * (W_hn * hPrev + b_hn))
      const nIdx = 2 * hDim + j;
      let nInput = p[bihOff + nIdx];
      const nWihRow = wihOff + nIdx * encDim;
      for (let i = 0; i < encDim; i++) nInput += p[nWihRow + i] * t.encOut[i];

      let nHidden = p[bhhOff + nIdx];
      const nWhhRow = whhOff + nIdx * hDim;
      for (let i = 0; i < hDim; i++) nHidden += p[nWhhRow + i] * t.hPrev[i];
      t.gruWhhN[j] = nHidden;

      const nPre = nInput + r * nHidden;
      t.gruNPre[j] = nPre;
      const nVal = Math.tanh(nPre);
      t.gruN[j] = nVal;

      t.hNext[j] = (1 - z) * nVal + z * t.hPrev[j];
    }

    // 3b. AdA-Inspired Episodic Attention Residual Fusion: hAug = hNext + tanh(epGate) * attnOut
    if (this.epOffsets && t.episodicAttn) {
      const hAugVec = forwardEpisodicAttention(
        p,
        this.epOffsets,
        t.hNext,
        episodicSlots,
        episodicCount,
        t.episodicAttn,
        episodicSourceSteps,
      );
      for (let i = 0; i < hDim; i++) t.hAug[i] = hAugVec[i];
    } else {
      for (let i = 0; i < hDim; i++) t.hAug[i] = t.hNext[i];
    }

    // 4. MoE Gating Head + Autoregressive Smoothing: wHat = (1 - alpha) * softmax(logits) + alpha * wHatPrev
    const gateWOff = s.gateW.offset;
    const gateBOff = s.gateB.offset;
    let maxLogit = -Infinity;
    for (let e = 0; e < nExp; e++) {
      let acc = p[gateBOff + e];
      const row = gateWOff + e * hDim;
      for (let i = 0; i < hDim; i++) acc += p[row + i] * t.hAug[i];
      t.gateLogits[e] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }
    let expSum = 0;
    for (let e = 0; e < nExp; e++) {
      const ev = Math.exp(t.gateLogits[e] - maxLogit);
      t.gateSoftmax[e] = ev;
      expSum += ev;
    }
    const alpha = a.gateAlpha;
    const oneMinusAlpha = 1 - alpha;
    for (let e = 0; e < nExp; e++) {
      const sm = t.gateSoftmax[e] / expSum;
      t.gateSoftmax[e] = sm;
      t.wHatNext[e] = oneMinusAlpha * sm + alpha * t.wHatPrev[e];
    }

    // 5. Proprioceptive MoE Motor Experts (N = 6) -> mean action mu = sum_e wHat[e] * e_out[e]
    t.mu.fill(0);
    for (let e = 0; e < nExp; e++) {
      const w1Off = this.layout.expertW1[e].offset;
      const b1Off = this.layout.expertB1[e].offset;
      const w2Off = this.layout.expertW2[e].offset;
      const b2Off = this.layout.expertB2[e].offset;
      const h1 = t.expH1[e];
      const eo = t.expOut[e];

      for (let j = 0; j < expH; j++) {
        let acc = p[b1Off + j];
        const row = w1Off + j * pDim;
        for (let i = 0; i < pDim; i++) acc += p[row + i] * t.proprio[i];
        h1[j] = Math.tanh(acc);
      }

      const wWeight = t.wHatNext[e];
      for (let k = 0; k < aDim; k++) {
        let acc = p[b2Off + k];
        const row = w2Off + k * expH;
        for (let j = 0; j < expH; j++) acc += p[row + j] * h1[j];
        const val = Math.tanh(acc);
        eo[k] = val;
        t.mu[k] += wWeight * val;
      }
    }

    // 6. Multi-Channel Value Critic: [hAug, pProj] -> critH (tanh) -> 5 channels
    for (let i = 0; i < hDim; i++) t.critIn[i] = t.hAug[i];
    for (let i = 0; i < ppDim; i++) t.critIn[hDim + i] = t.pProj[i];

    const cInDim = hDim + ppDim;
    const cw1Off = s.critW1.offset;
    const cb1Off = s.critB1.offset;
    for (let j = 0; j < critH; j++) {
      let acc = p[cb1Off + j];
      const row = cw1Off + j * cInDim;
      for (let i = 0; i < cInDim; i++) acc += p[row + i] * t.critIn[i];
      t.critH[j] = Math.tanh(acc);
    }

    const cw2Off = s.critW2.offset;
    const cb2Off = s.critB2.offset;
    for (let c = 0; c < vCh; c++) {
      let acc = p[cb2Off + c];
      const row = cw2Off + c * critH;
      for (let j = 0; j < critH; j++) acc += p[row + j] * t.critH[j];
      t.values[c] = acc;
    }

    // 7. Auxiliary Danger Prediction Head: pDanger = sigmoid(auxW · hAug + auxB)
    const auxWOff = s.auxW.offset;
    let dLogit = p[s.auxB.offset];
    for (let i = 0; i < hDim; i++) dLogit += p[auxWOff + i] * t.hAug[i];
    t.dangerLogit = dLogit;
    t.pDanger = sigmoid(dLogit);

    // Pack Float32 outputs
    for (let i = 0; i < aDim; i++) {
      this.outMu[i] = t.mu[i];
      const ls = p[s.logStd.offset + i];
      this.outLogStd[i] = ls < LOG_STD_MIN ? LOG_STD_MIN : ls > LOG_STD_MAX ? LOG_STD_MAX : ls;
    }
    for (let c = 0; c < vCh; c++) this.outValues[c] = t.values[c];

    const hNextOut = new Float32Array(hDim);
    for (let i = 0; i < hDim; i++) hNextOut[i] = t.hNext[i];
    const wHatOut = new Float32Array(nExp);
    for (let e = 0; e < nExp; e++) wHatOut[e] = t.wHatNext[e];

    return {
      mu: this.outMu,
      logStd: this.outLogStd,
      values: this.outValues,
      pDanger: t.pDanger,
      dangerLogit: t.dangerLogit,
      wHat: wHatOut,
      hNext: hNextOut,
    };
  }

  /**
   * Stateful step helper for rollout collection & live 3D inference.
   * Mutates `this.hState` and `this.wHatState` in place.
   */
  public step(
    proprio: Float32Array,
    context: Float32Array,
    coPlayerTokens?: Float32Array,
    coPlayerCount = 0,
    majorEvent?: EpisodicMajorEvent | boolean,
  ): ForwardOutput {
    const useEp = this.epOffsets !== null && this.episodicMemory.count > 0;
    const out = this.forwardStep(
      proprio,
      context,
      this.hState,
      this.wHatState,
      undefined,
      coPlayerTokens,
      coPlayerCount,
      useEp ? this.episodicMemory.slots : undefined,
      useEp ? this.episodicMemory.count : 0,
    );
    this.hState.set(out.hNext);
    this.wHatState.set(out.wHat);
    if (this.epOffsets !== null) {
      this.episodicMemory.maybeRecordStep(out.hNext, majorEvent);
    }
    return out;
  }

  /**
   * Exact Analytic Truncated BPTT backward pass over a sequence of `T` forward `StepTape`s.
   * Accumulates gradients into `this.grads` (caller should `zeroGrads()` before a minibatch).
   * Respects episode `dones[t]` boundaries: if `dones[t] === 1`, recurrent gradients do NOT flow
   * from `t + 1` back into `t`.
   */
  public backwardSequence(
    tapes: StepTape[],
    dMuSeq: Float64Array[],
    dLogStdSeq: Float64Array[],
    dValuesSeq: Float64Array[],
    dDangerLogitSeq: Float64Array,
    dones: Uint8Array | Float32Array,
    freezeMotorDecoder = this.freezeMotorDecoder,
  ): void {
    const T = tapes.length;
    const p = this.params;
    const g = this.grads;
    const s = this.layout.slices;
    const a = this.arch;

    const pDim = a.proprioDim;
    const cDim = a.contextDim;
    const ppDim = a.proprioProjDim;
    const eaDim = Math.max(0, a.entityAttnDim ?? 0);
    const encInDim = cDim + ppDim + eaDim;
    const encDim = a.encDim;
    const hDim = a.hiddenDim;
    const nExp = a.numExperts;
    const expH = a.expertHiddenDim;
    const aDim = a.actionDim;
    const critH = a.criticHiddenDim;
    const vCh = a.valueChannels;
    const alpha = a.gateAlpha;
    const oneMinusAlpha = 1 - alpha;

    this.dHNext.fill(0);
    this.dWHatNext.fill(0);
    // Optional intra-chunk slot gradient accumulator when a step within this chunk wrote to EpisodicMemory
    const dHFromMem: Float64Array[] | null =
      this.epOffsets !== null
        ? Array.from({ length: T }, () => new Float64Array(hDim))
        : null;

    for (let step = T - 1; step >= 0; step--) {
      const t = tapes[step];
      const dMu = dMuSeq[step];
      const dLogStd = dLogStdSeq[step];
      const dVal = dValuesSeq[step];
      const dDangerLogit = dDangerLogitSeq[step];

      // Cut recurrent gradient across episode termination boundary
      if (step < T - 1 && dones[step] > 0.5) {
        this.dHNext.fill(0);
        this.dWHatNext.fill(0);
      }

      // Accumulate logStd gradient (clamped straight-through within valid range)
      if (!freezeMotorDecoder) {
        const lsOff = s.logStd.offset;
        for (let i = 0; i < aDim; i++) {
          const val = p[lsOff + i];
          if (
            (val > LOG_STD_MIN && val < LOG_STD_MAX) ||
            (val <= LOG_STD_MIN && dLogStd[i] < 0) ||
            (val >= LOG_STD_MAX && dLogStd[i] > 0)
          ) {
            g[lsOff + i] += dLogStd[i];
          }
        }
      }

      this.dHAug.fill(0);

      // --- 1. Auxiliary Danger Head backward (reads t.hAug) ---
      const auxWOff = s.auxW.offset;
      g[s.auxB.offset] += dDangerLogit;
      for (let i = 0; i < hDim; i++) {
        g[auxWOff + i] += dDangerLogit * t.hAug[i];
        this.dHAug[i] += dDangerLogit * p[auxWOff + i];
      }

      // --- 2. Multi-Channel Value Critic backward (reads [t.hAug, t.pProj]) ---
      this.dCritH.fill(0);
      const cw2Off = s.critW2.offset;
      const cb2Off = s.critB2.offset;
      for (let c = 0; c < vCh; c++) {
        const dv = dVal[c];
        g[cb2Off + c] += dv;
        const row = cw2Off + c * critH;
        for (let j = 0; j < critH; j++) {
          g[row + j] += dv * t.critH[j];
          this.dCritH[j] += dv * p[row + j];
        }
      }

      this.dCritIn.fill(0);
      const cInDim = hDim + ppDim;
      const cw1Off = s.critW1.offset;
      const cb1Off = s.critB1.offset;
      for (let j = 0; j < critH; j++) {
        const ch = t.critH[j];
        const dPre = this.dCritH[j] * (1 - ch * ch);
        g[cb1Off + j] += dPre;
        const row = cw1Off + j * cInDim;
        for (let i = 0; i < cInDim; i++) {
          g[row + i] += dPre * t.critIn[i];
          this.dCritIn[i] += dPre * p[row + i];
        }
      }

      for (let i = 0; i < hDim; i++) this.dHAug[i] += this.dCritIn[i];
      this.dPProj.fill(0);
      for (let i = 0; i < ppDim; i++) this.dPProj[i] += this.dCritIn[hDim + i];

      // --- 3. MoE Decoder backward (mu = sum_e wHat[e] * expOut[e]) ---
      for (let e = 0; e < nExp; e++) {
        const eo = t.expOut[e];
        let dW = 0;
        for (let k = 0; k < aDim; k++) {
          dW += dMu[k] * eo[k];
        }
        this.dWHatNext[e] += dW;

        if (!freezeMotorDecoder) {
          const wWeight = t.wHatNext[e];
          const h1 = t.expH1[e];
          const w2Off = this.layout.expertW2[e].offset;
          const b2Off = this.layout.expertB2[e].offset;
          const w1Off = this.layout.expertW1[e].offset;
          const b1Off = this.layout.expertB1[e].offset;

          this.dExpH1.fill(0);
          for (let k = 0; k < aDim; k++) {
            const y = eo[k];
            const dPre2 = dMu[k] * wWeight * (1 - y * y);
            this.dExpOut[k] = dPre2;
            g[b2Off + k] += dPre2;
            const row = w2Off + k * expH;
            for (let j = 0; j < expH; j++) {
              g[row + j] += dPre2 * h1[j];
              this.dExpH1[j] += dPre2 * p[row + j];
            }
          }

          for (let j = 0; j < expH; j++) {
            const hVal = h1[j];
            const dPre1 = this.dExpH1[j] * (1 - hVal * hVal);
            g[b1Off + j] += dPre1;
            const row = w1Off + j * pDim;
            for (let i = 0; i < pDim; i++) {
              g[row + i] += dPre1 * t.proprio[i];
            }
          }
        }
      }

      // --- 4. Autoregressive Gating & Softmax backward (reads t.hAug) ---
      let dotSm = 0;
      for (let e = 0; e < nExp; e++) {
        this.dGateSoftmax[e] = this.dWHatNext[e] * oneMinusAlpha;
        this.dWHatPrev[e] = this.dWHatNext[e] * alpha;
        dotSm += this.dGateSoftmax[e] * t.gateSoftmax[e];
      }
      const gateWOff = s.gateW.offset;
      const gateBOff = s.gateB.offset;
      for (let e = 0; e < nExp; e++) {
        const dLogit = t.gateSoftmax[e] * (this.dGateSoftmax[e] - dotSm);
        this.dGateLogits[e] = dLogit;
        g[gateBOff + e] += dLogit;
        const row = gateWOff + e * hDim;
        for (let i = 0; i < hDim; i++) {
          g[row + i] += dLogit * t.hAug[i];
          this.dHAug[i] += dLogit * p[row + i];
        }
      }
      this.dWHatNext.set(this.dWHatPrev);

      // --- 4b. Episodic Attention backward (dHAug -> epWq/Wk/Wv/Wout/Gate + dHNext + intra-chunk dSlots) ---
      if (this.epOffsets && this.epScratch && t.episodicAttn) {
        const activeEp = backwardEpisodicAttention(
          p,
          g,
          this.epOffsets,
          t.episodicAttn,
          this.dHAug,
          this.epScratch,
        );
        for (let i = 0; i < hDim; i++) {
          this.dHNext[i] += this.epScratch.dHIn[i];
        }
        if (activeEp && dHFromMem) {
          const nSlots = t.episodicAttn.count;
          for (let si = 0; si < nSlots; si++) {
            const srcStep = t.episodicAttn.slotSourceStep[si];
            if (srcStep >= 0 && srcStep < step) {
              const dstBuf = dHFromMem[srcStep];
              const sBase = si * hDim;
              for (let i = 0; i < hDim; i++) {
                dstBuf[i] += this.epScratch.dSlots[sBase + i];
              }
            }
          }
        }
      } else {
        for (let i = 0; i < hDim; i++) {
          this.dHNext[i] += this.dHAug[i];
        }
      }

      if (dHFromMem) {
        const memGrad = dHFromMem[step];
        for (let i = 0; i < hDim; i++) {
          this.dHNext[i] += memGrad[i];
        }
      }

      // --- 5. GRUCell backward ---
      this.dEncOut.fill(0);
      this.dHPrev.fill(0);
      const wihOff = s.gruWih.offset;
      const bihOff = s.gruBih.offset;
      const whhOff = s.gruWhh.offset;
      const bhhOff = s.gruBhh.offset;

      for (let j = 0; j < hDim; j++) {
        const dH = this.dHNext[j];
        const r = t.gruR[j];
        const z = t.gruZ[j];
        const nVal = t.gruN[j];
        const hPrevJ = t.hPrev[j];

        // hNext = (1 - z) * n + z * hPrev
        this.dHPrev[j] += dH * z;
        const dZ = dH * (hPrevJ - nVal);
        const dZPre = dZ * z * (1 - z);

        const dN = dH * (1 - z);
        const dNPre = dN * (1 - nVal * nVal);
        const dR = dNPre * t.gruWhhN[j];
        const dRPre = dR * r * (1 - r);
        const dNHidden = dNPre * r;

        // Reset gate r weights
        g[bihOff + j] += dRPre;
        g[bhhOff + j] += dRPre;
        const rWihRow = wihOff + j * encDim;
        for (let i = 0; i < encDim; i++) {
          g[rWihRow + i] += dRPre * t.encOut[i];
          this.dEncOut[i] += dRPre * p[rWihRow + i];
        }
        const rWhhRow = whhOff + j * hDim;
        for (let i = 0; i < hDim; i++) {
          g[rWhhRow + i] += dRPre * t.hPrev[i];
          this.dHPrev[i] += dRPre * p[rWhhRow + i];
        }

        // Update gate z weights
        const zIdx = hDim + j;
        g[bihOff + zIdx] += dZPre;
        g[bhhOff + zIdx] += dZPre;
        const zWihRow = wihOff + zIdx * encDim;
        for (let i = 0; i < encDim; i++) {
          g[zWihRow + i] += dZPre * t.encOut[i];
          this.dEncOut[i] += dZPre * p[zWihRow + i];
        }
        const zWhhRow = whhOff + zIdx * hDim;
        for (let i = 0; i < hDim; i++) {
          g[zWhhRow + i] += dZPre * t.hPrev[i];
          this.dHPrev[i] += dZPre * p[zWhhRow + i];
        }

        // Candidate gate n weights
        const nIdx = 2 * hDim + j;
        g[bihOff + nIdx] += dNPre;
        g[bhhOff + nIdx] += dNHidden;
        const nWihRow = wihOff + nIdx * encDim;
        for (let i = 0; i < encDim; i++) {
          g[nWihRow + i] += dNPre * t.encOut[i];
          this.dEncOut[i] += dNPre * p[nWihRow + i];
        }
        const nWhhRow = whhOff + nIdx * hDim;
        for (let i = 0; i < hDim; i++) {
          g[nWhhRow + i] += dNHidden * t.hPrev[i];
          this.dHPrev[i] += dNHidden * p[nWhhRow + i];
        }
      }
      this.dHNext.set(this.dHPrev);

      // --- 6. Context Encoder LayerNorm + Linear backward ---
      const lnGOff = s.encLnG.offset;
      const lnBOff = s.encLnB.offset;
      let sumDNorm = 0;
      let sumDNormXNorm = 0;
      for (let j = 0; j < encDim; j++) {
        const y = t.encOut[j];
        const dPreTanh = this.dEncOut[j] * (1 - y * y);
        g[lnBOff + j] += dPreTanh;
        g[lnGOff + j] += dPreTanh * t.encNorm[j];
        const dn = dPreTanh * p[lnGOff + j];
        this.dEncNorm[j] = dn;
        sumDNorm += dn;
        sumDNormXNorm += dn * t.encNorm[j];
      }

      const invN = 1.0 / encDim;
      const invStd = t.encInvStd;
      for (let j = 0; j < encDim; j++) {
        this.dEncPreLn[j] =
          invStd * (this.dEncNorm[j] - invN * sumDNorm - invN * t.encNorm[j] * sumDNormXNorm);
      }

      this.dEncIn.fill(0);
      const encWOff = s.encW.offset;
      const encBOff = s.encB.offset;
      for (let j = 0; j < encDim; j++) {
        const dPre = this.dEncPreLn[j];
        g[encBOff + j] += dPre;
        const row = encWOff + j * encInDim;
        for (let i = 0; i < encInDim; i++) {
          g[row + i] += dPre * t.encIn[i];
          this.dEncIn[i] += dPre * p[row + i];
        }
      }

      for (let i = 0; i < ppDim; i++) {
        this.dPProj[i] += this.dEncIn[cDim + i];
      }

      // --- 6b. Multi-Entity Attention backward ---
      if (eaDim > 0 && this.eaOffsets && this.eaScratch && t.entityAttn && t.entityAttn.count > 0) {
        const dAttnOut = this.dEncIn.subarray(cDim + ppDim, cDim + ppDim + eaDim);
        if (
          backwardEntityAttention(
            p,
            g,
            this.eaOffsets,
            t.entityAttn,
            dAttnOut,
            this.eaScratch,
          )
        ) {
          // Query input is [context (0..cDim-1), pProj (cDim..cDim+ppDim-1)]
          for (let i = 0; i < ppDim; i++) {
            this.dPProj[i] += this.eaScratch.dQueryIn[cDim + i];
          }
        }
      }

      // --- 7. Proprioception Projection backward ---
      const ppWOff = s.pProjW.offset;
      const ppBOff = s.pProjB.offset;
      for (let j = 0; j < ppDim; j++) {
        const y = t.pProj[j];
        const dPre = this.dPProj[j] * (1 - y * y);
        g[ppBOff + j] += dPre;
        const row = ppWOff + j * pDim;
        for (let i = 0; i < pDim; i++) {
          g[row + i] += dPre * t.proprio[i];
        }
      }
    }
  }

  /**
   * Computes L2 gradient norm and clips `this.grads` in-place to `maxGradNorm`.
   */
  public clipGradients(maxGradNorm = 0.5): number {
    let sumSq = 0;
    const g = this.grads;
    for (let i = 0; i < this.paramCount; i++) {
      const v = g[i];
      if (!Number.isFinite(v)) {
        g[i] = 0;
      } else {
        sumSq += v * v;
      }
    }
    const norm = Math.sqrt(sumSq);
    if (norm > maxGradNorm && norm > 1e-12) {
      const scale = maxGradNorm / norm;
      for (let i = 0; i < this.paramCount; i++) {
        g[i] *= scale;
      }
    }
    return norm;
  }

  public toJSON(
    proprioRms: RunningMeanStd,
    contextRms: RunningMeanStd,
    metadata?: RL2PolicyJSON['metadata'],
  ): RL2PolicyJSON {
    return {
      version: 2,
      engine: 'rl2',
      arch: { ...this.arch },
      paramCount: this.paramCount,
      weights: Array.from(this.params),
      proprioRms: proprioRms.toJSON(),
      contextRms: contextRms.toJSON(),
      freezeMotorDecoder: this.freezeMotorDecoder,
      metadata,
    };
  }

  public static fromJSON(json: RL2PolicyJSON): {
    network: RL2ActorCritic;
    proprioRms: RunningMeanStd;
    contextRms: RunningMeanStd;
  } {
    if (json.version !== 2 || json.engine !== 'rl2') {
      throw new Error('Invalid RL2PolicyJSON header');
    }
    const rawNet = new RL2ActorCritic(json.arch, 1, new Float32Array(json.weights));
    rawNet.freezeMotorDecoder = Boolean(json.freezeMotorDecoder);
    const proprioRms = RunningMeanStd.fromJSON(json.proprioRms);
    const contextRms = RunningMeanStd.fromJSON(json.contextRms);

    // Transparently upgrade legacy 14D/15D-action and 4-channel-critic checkpoints to 22D / 5-channel
    // while keeping proprioDim / contextDim / entityAttnDim intact for exact legacy compatibility.
    const needsActionUpgrade = json.arch.actionDim < ACTION_DIM;
    const needsCriticUpgrade = json.arch.valueChannels < VALUE_CHANNELS;
    if (needsActionUpgrade || needsCriticUpgrade) {
      const targetArch: RL2ArchConfig = {
        ...json.arch,
        actionDim: needsActionUpgrade ? ACTION_DIM : json.arch.actionDim,
        valueChannels: needsCriticUpgrade ? VALUE_CHANNELS : json.arch.valueChannels,
      };
      return RL2ActorCritic.upgradeCheckpointToArch(
        rawNet,
        proprioRms,
        contextRms,
        targetArch,
      );
    }

    return { network: rawNet, proprioRms, contextRms };
  }

  /**
   * Seamlessly upgrades a legacy checkpoint (e.g., proprioDim 46/51, contextDim 45/48/51/54,
   * entityAttnDim 0, actionDim 14/15, valueChannels 4) to a wider target architecture
   * (including 97D proprio, 87D context, 16D EntityAttention, 22D symmetric action, 5 value channels).
   * Preserves exact learned motor outputs & neutral initial yield bias (-1.2).
   */
  public static upgradeCheckpointToArch(
    srcNet: RL2ActorCritic,
    srcProprioRms: RunningMeanStd,
    srcContextRms: RunningMeanStd,
    targetArch: RL2ArchConfig = DEFAULT_RL2_ARCH,
  ): {
    network: RL2ActorCritic;
    proprioRms: RunningMeanStd;
    contextRms: RunningMeanStd;
  } {
    const oldEaDim = Math.max(0, srcNet.arch.entityAttnDim ?? 0);
    const newEaDim = Math.max(0, targetArch.entityAttnDim ?? 0);
    const oldEpSlots = Math.max(0, srcNet.arch.episodicSlots ?? 0);
    const newEpSlots = Math.max(0, targetArch.episodicSlots ?? 0);

    if (
      srcNet.arch.proprioDim === targetArch.proprioDim &&
      srcNet.arch.contextDim === targetArch.contextDim &&
      srcNet.arch.actionDim === targetArch.actionDim &&
      srcNet.arch.valueChannels === targetArch.valueChannels &&
      oldEaDim === newEaDim &&
      oldEpSlots === newEpSlots &&
      srcNet.paramCount === buildRL2ParamLayout(targetArch).totalParams
    ) {
      return {
        network: srcNet,
        proprioRms: srcProprioRms,
        contextRms: srcContextRms,
      };
    }

    if (
      srcNet.arch.proprioDim > targetArch.proprioDim ||
      srcNet.arch.contextDim > targetArch.contextDim ||
      srcNet.arch.actionDim > targetArch.actionDim ||
      srcNet.arch.valueChannels > targetArch.valueChannels ||
      (oldEaDim !== 0 && oldEaDim !== newEaDim) ||
      (oldEpSlots !== 0 && oldEpSlots !== newEpSlots) ||
      srcNet.arch.proprioProjDim !== targetArch.proprioProjDim ||
      srcNet.arch.encDim !== targetArch.encDim ||
      srcNet.arch.hiddenDim !== targetArch.hiddenDim ||
      srcNet.arch.numExperts !== targetArch.numExperts ||
      srcNet.arch.expertHiddenDim !== targetArch.expertHiddenDim ||
      srcNet.arch.criticHiddenDim !== targetArch.criticHiddenDim
    ) {
      throw new Error(
        `Incompatible RL 2.0 checkpoint architecture (proprio=${srcNet.arch.proprioDim}, context=${srcNet.arch.contextDim}, action=${srcNet.arch.actionDim}, vCh=${srcNet.arch.valueChannels}, entityAttn=${oldEaDim}, episodicSlots=${oldEpSlots})`,
      );
    }

    const dstNet = new RL2ActorCritic(targetArch, 1);
    dstNet.freezeMotorDecoder = srcNet.freezeMotorDecoder;

    // When upgrading a legacy M4.0-4.4 checkpoint (no episodic memory) into an episodic-enabled
    // target architecture, strictly zero the residual output weights (epWout & epGate) so
    // h_aug === h_t identically and existing champions exhibit ZERO behavioral regression!
    if (oldEpSlots === 0 && newEpSlots > 0) {
      const epWoutSl = dstNet.layout.slices.epWout;
      const epGateSl = dstNet.layout.slices.epGate;
      if (epWoutSl) {
        dstNet.params.fill(0, epWoutSl.offset, epWoutSl.offset + epWoutSl.length);
      }
      if (epGateSl) {
        dstNet.params.fill(0, epGateSl.offset, epGateSl.offset + epGateSl.length);
      }
    }

    const oldPDim = srcNet.arch.proprioDim;
    const newPDim = targetArch.proprioDim;
    const oldCDim = srcNet.arch.contextDim;
    const newCDim = targetArch.contextDim;
    const oldADim = srcNet.arch.actionDim;
    const newADim = targetArch.actionDim;
    const oldVCh = srcNet.arch.valueChannels;
    const newVCh = targetArch.valueChannels;
    const ppDim = targetArch.proprioProjDim;
    const expH = targetArch.expertHiddenDim;
    const critH = targetArch.criticHiddenDim;
    const oldEncIn = oldCDim + ppDim + oldEaDim;
    const newEncIn = newCDim + ppDim + newEaDim;

    for (const dstSlice of dstNet.layout.sliceList) {
      const srcSlice = srcNet.layout.slices[dstSlice.name];
      if (!srcSlice) continue;
      if (dstSlice.name === 'pProjW') {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < ppDim; r++) {
          const srcRow = srcSlice.offset + r * oldPDim;
          const dstRow = dstSlice.offset + r * newPDim;
          for (let c = 0; c < oldPDim; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
        }
      } else if (dstSlice.name.startsWith('exp') && dstSlice.name.endsWith('W1')) {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < expH; r++) {
          const srcRow = srcSlice.offset + r * oldPDim;
          const dstRow = dstSlice.offset + r * newPDim;
          for (let c = 0; c < oldPDim; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
        }
      } else if (dstSlice.name.startsWith('exp') && dstSlice.name.endsWith('W2')) {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < oldADim; r++) {
          const dstR = newADim > oldADim ? mapLegacyActionIndex(r, oldADim) : r;
          if (dstR < 0 || dstR >= newADim) continue;
          const srcRow = srcSlice.offset + r * expH;
          const dstRow = dstSlice.offset + dstR * expH;
          for (let c = 0; c < expH; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
        }
      } else if (dstSlice.name.startsWith('exp') && dstSlice.name.endsWith('B2')) {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < oldADim; r++) {
          const dstR = newADim > oldADim ? mapLegacyActionIndex(r, oldADim) : r;
          if (dstR < 0 || dstR >= newADim) continue;
          dstNet.params[dstSlice.offset + dstR] = srcNet.params[srcSlice.offset + r];
        }
        if (oldADim <= 14 && newADim > YIELD_ACTION_INDEX) {
          dstNet.params[dstSlice.offset + YIELD_ACTION_INDEX] = YIELD_INIT_BIAS;
        }
      } else if (dstSlice.name === 'logStd') {
        dstNet.params.fill(-0.7, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < oldADim; r++) {
          const dstR = newADim > oldADim ? mapLegacyActionIndex(r, oldADim) : r;
          if (dstR < 0 || dstR >= newADim) continue;
          dstNet.params[dstSlice.offset + dstR] = srcNet.params[srcSlice.offset + r];
        }
      } else if (dstSlice.name === 'critW2') {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < oldVCh; r++) {
          const srcRow = srcSlice.offset + r * critH;
          const dstRow = dstSlice.offset + r * critH;
          for (let c = 0; c < critH; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
        }
      } else if (dstSlice.name === 'critB2') {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < oldVCh; r++) {
          dstNet.params[dstSlice.offset + r] = srcNet.params[srcSlice.offset + r];
        }
      } else if (dstSlice.name === 'encW') {
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < targetArch.encDim; r++) {
          const srcRow = srcSlice.offset + r * oldEncIn;
          const dstRow = dstSlice.offset + r * newEncIn;
          // Copy context weights [0..oldCDim-1]
          for (let c = 0; c < oldCDim; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
          // Copy proprioProj weights shifted to [newCDim..newCDim+ppDim-1]
          for (let pIdx = 0; pIdx < ppDim; pIdx++) {
            dstNet.params[dstRow + newCDim + pIdx] = srcNet.params[srcRow + oldCDim + pIdx];
          }
          // Copy entityAttn weights if source already had them; else leave strictly zero
          // so upgraded 1v1 Milestone 4.0-4.2 checkpoints preserve exact learned behavior!
          for (let aIdx = 0; aIdx < oldEaDim; aIdx++) {
            dstNet.params[dstRow + newCDim + ppDim + aIdx] =
              srcNet.params[srcRow + oldCDim + ppDim + aIdx];
          }
        }
      } else if (dstSlice.name === 'eaQueryW') {
        const oldQIn = oldCDim + ppDim;
        const newQIn = newCDim + ppDim;
        dstNet.params.fill(0, dstSlice.offset, dstSlice.offset + dstSlice.length);
        for (let r = 0; r < newEaDim; r++) {
          const srcRow = srcSlice.offset + r * oldQIn;
          const dstRow = dstSlice.offset + r * newQIn;
          for (let c = 0; c < oldCDim; c++) {
            dstNet.params[dstRow + c] = srcNet.params[srcRow + c];
          }
          for (let pIdx = 0; pIdx < ppDim; pIdx++) {
            dstNet.params[dstRow + newCDim + pIdx] = srcNet.params[srcRow + oldCDim + pIdx];
          }
        }
      } else if (srcSlice.length === dstSlice.length) {
        dstNet.params.set(
          srcNet.params.subarray(srcSlice.offset, srcSlice.offset + srcSlice.length),
          dstSlice.offset,
        );
      }
    }

    const dstProprioRms = new RunningMeanStd(newPDim, srcProprioRms.clip, 0);
    dstProprioRms.count = srcProprioRms.count;
    for (let i = 0; i < oldPDim; i++) {
      dstProprioRms.mean[i] = srcProprioRms.mean[i];
      dstProprioRms.m2[i] = srcProprioRms.m2[i];
    }
    for (let i = oldPDim; i < newPDim; i++) {
      dstProprioRms.mean[i] = 0;
      dstProprioRms.m2[i] = Math.max(1e-4, dstProprioRms.count);
    }

    const dstContextRms = new RunningMeanStd(newCDim, srcContextRms.clip, 0);
    dstContextRms.count = srcContextRms.count;
    for (let i = 0; i < oldCDim; i++) {
      dstContextRms.mean[i] = srcContextRms.mean[i];
      dstContextRms.m2[i] = srcContextRms.m2[i];
    }
    for (let i = oldCDim; i < newCDim; i++) {
      dstContextRms.mean[i] = 0;
      dstContextRms.m2[i] = Math.max(1e-4, dstContextRms.count);
    }

    return {
      network: dstNet,
      proprioRms: dstProprioRms,
      contextRms: dstContextRms,
    };
  }
}

export class AdamWOptimizer {
  public readonly paramCount: number;
  public m: Float64Array;
  public v: Float64Array;
  public stepCount = 0;
  public beta1: number;
  public beta2: number;
  public eps: number;
  public weightDecay: number;
  private decayMask: Uint8Array;
  private motorMask: Uint8Array;

  constructor(
    layout: RL2ParamLayout,
    options?: { beta1?: number; beta2?: number; eps?: number; weightDecay?: number },
  ) {
    this.paramCount = layout.totalParams;
    this.m = new Float64Array(this.paramCount);
    this.v = new Float64Array(this.paramCount);
    this.beta1 = options?.beta1 ?? 0.9;
    this.beta2 = options?.beta2 ?? 0.999;
    this.eps = options?.eps ?? 1e-8;
    this.weightDecay = options?.weightDecay ?? 1e-4;

    this.decayMask = new Uint8Array(this.paramCount);
    this.motorMask = new Uint8Array(this.paramCount);
    for (const sl of layout.sliceList) {
      if (sl.decayable) {
        this.decayMask.fill(1, sl.offset, sl.offset + sl.length);
      }
      if (sl.isMotorDecoder) {
        this.motorMask.fill(1, sl.offset, sl.offset + sl.length);
      }
    }
  }

  public reset(): void {
    this.m.fill(0);
    this.v.fill(0);
    this.stepCount = 0;
  }

  public step(
    net: RL2ActorCritic,
    lr: number,
    freezeMotorDecoder = net.freezeMotorDecoder,
  ): void {
    this.stepCount += 1;
    const b1 = this.beta1;
    const b2 = this.beta2;
    const oneMinusB1 = 1 - b1;
    const oneMinusB2 = 1 - b2;
    const biasCorr1 = 1 - Math.pow(b1, this.stepCount);
    const biasCorr2 = 1 - Math.pow(b2, this.stepCount);
    const stepSize = lr / biasCorr1;
    const wd = this.weightDecay * lr;
    const eps = this.eps;

    const params = net.params;
    const grads = net.grads;
    const m = this.m;
    const v = this.v;

    for (let i = 0; i < this.paramCount; i++) {
      if (freezeMotorDecoder && this.motorMask[i] === 1) continue;
      const g = grads[i];
      if (!Number.isFinite(g)) continue;

      const mi = b1 * m[i] + oneMinusB1 * g;
      const vi = b2 * v[i] + oneMinusB2 * g * g;
      m[i] = mi;
      v[i] = vi;

      let pVal = params[i];
      if (this.decayMask[i] === 1 && wd > 0) {
        pVal -= wd * pVal;
      }
      const denom = Math.sqrt(vi / biasCorr2) + eps;
      const next = pVal - stepSize * (mi / denom);
      if (Number.isFinite(next)) {
        params[i] = next;
      }
    }

    net.clampLogStd();
  }
}

export { RL2ActorCritic as RL2Policy };

