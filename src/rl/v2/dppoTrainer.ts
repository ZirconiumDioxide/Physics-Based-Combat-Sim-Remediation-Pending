// Distributed PPO + PBT + PSI Main-Thread Coordinator for RL 2.0
// Orchestrates 1..6 parallel Rollout Web Workers + 1 dedicated Learner Web Worker,
// synchronizes Welford RunningMeanStd stats across workers, tracks PBT Elo & PFSP,
// auto-saves to IndexedDB, captures deterministic highlights, and hot-swaps live 3D arena weights.
// Pure headless TypeScript (safe for Next.js SSR; browser Worker APIs only created when started).

import { clamp } from '../../sim/math';
import {
  cloneMorphology,
  DEFAULT_MORPHOLOGY,
  encodeMorphologyToGenes,
  type MorphologyProfile,
} from '../../sim/morphology';
import type { AgentController, ArenaId, PhysicsProfileId } from '../../sim/types';
import {
  aegisDB,
  type CharacterProfile,
  type SkillTier,
  type StoredFighterRecord,
  type StoredRL2SessionState,
  type StoredSessionRecord,
} from '../../storage/db';
import type { HighlightReplayPacket } from '../highlights';
import {
  ensureGlicko2,
  fromLegacyElo,
  type Glicko2Match,
  type Glicko2Rating,
} from '../glicko2';
import { createHeldOutBot } from '../policyController';
import { SeededPRNG } from '../prng';
import type { PerturbationStressResult, ProbeSuiteResult } from '../probeTask';
import {
  assembleTournamentPayoffMatrix,
  buildTournamentTasks,
  type TournamentEntrant,
  type TournamentMatchResult,
  type TournamentPayoffMatrix,
} from '../trainer/tournament';
import type {
  GenerationMetrics,
  GuardHeatmapData,
  TrainerConfig,
  TrainerSimEnv,
  TrainerSnapshot,
  WatchLiveMode,
} from '../trainer/types';
import {
  CONTEXT_DIM,
  PROPRIO_DIM,
  type RewardChannelWeights,
} from './factoredObs';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2PolicyJSON,
} from './network';
import { RunningMeanStd } from './normalizer';
import {
  type MorphologyHistoryPoint,
  type PBTExploitEvent,
  PBTManager,
} from './pbtManager';
import { RL2PolicyController } from './policyController';
import {
  computeCosineLearningRate,
  computeDaggerBeta,
  concatTrajectories,
  getTrajectoryTransferables,
  type PPOUpdateStats,
} from './ppo';
import {
  type PSIBucketStats,
  PSISampler,
  type PSIScenarioId,
} from './psiSampler';
import {
  AutoCurriculumRunner,
  type AutoCurriculumSnapshot,
  type DomainRandomizeConfig,
  sampleDomainRandomizedOverrides,
} from './autoCurriculum';
import { getDefaultRewardWeightsForRuleset } from './rewardChannels';
import type {
  LearnerWorkerRequest,
  LearnerWorkerResponse,
  RolloutCollectResponse,
  RolloutWorkerRequest,
  RolloutWorkerResponse,
} from './workerTypes';

export interface DPPOConfig {
  workerCount: number; // 1..6 parallel rollout workers
  pbtPopulation: number; // 1..6 PBT agents (default 4)
  batchSteps: number; // 1024..4096 control steps per DPPO update (default 2048)
  episodeSeconds: number; // max simulated seconds per bout (default 4.0)
  shapingWeight: number; // 0..1 base shaping
  autoDecayShaping: boolean;
  psiEnabled: boolean;
  freezeMotorDecoder: boolean;
  terrainCurriculumEnabled: boolean;
  autoFullBodyUnlock: boolean;
  manualFullBodyUnlock: number;
  coEvolveMorphology: boolean;
  /** Enable AdA/PLR Auto-Curriculum & Budget milestone emission */
  autoCurriculumEnabled?: boolean;
  /** Target iteration budget (250 / 1000 / 3000 / 10000) */
  targetIterations?: number;
  /** Meta-RL multi-loop trials per encounter (1 = standard, 2..4 = multi-loop) */
  metaLoopCount?: number;
  /** Character name prefix for auto-emitted skill-tier checkpoints */
  characterName?: string;
  /** Kickstarting distillation teacher ID (from Character Cast) */
  distillTeacherId?: string | null;
  distillTeacherName?: string | null;
  distillCoef?: number;
  distillDecayIters?: number;
  /** Scripted Kickstart BC horizon in iterations (default 35; 0 disables BC kickstart) */
  scriptedKickstartIters?: number;
  /** Initial Gaussian Mean BC Kickstart weight w_bc (default 1.5) */
  kickstartWeight?: number;
  /** Initial DAgger expert-action blend horizon (default 10 iters, beta 0.7 -> 0.0) */
  daggerMixIters?: number;
  /** Use fast headless training physics profile (240 Hz, 6 Rapier solver iters) */
  fastTrainingPhysics?: boolean;
  /** Concentrate 100% of Novice Stage-1 updates on Agent 0, then auto-fork across PBT */
  fastStage1SingleAgent?: boolean;
  /** Optional multi-task generalist domain randomization across morphologies/mindsets/weapons */
  domainRandomize?: DomainRandomizeConfig;
  simEnv: TrainerSimEnv;
}

export interface RL2DiagnosticsSnapshot {
  approxKl: number;
  entropy: number;
  updateMs: number;
  clipFraction: number;
  gradNorm: number;
  klCoef: number;
  policyLoss: number;
  valueLoss: number;
  auxLoss: number;
  distillLoss: number;
  effectiveDistillWeight: number;
  bcLoss: number;
  effectiveBcWeight: number;
  stage1Forked: boolean;
  activePhysicsProfile: PhysicsProfileId;
  earlyStopped: boolean;
  activeAgentId: number;
  pbtPopulation: number;
  pbtElos: number[];
  pbtGlickos: Glicko2Rating[];
  psiBuckets: PSIBucketStats[];
  lastExploit: PBTExploitEvent | null;
  morphHistory: MorphologyHistoryPoint[];
  championMorphology: MorphologyProfile;
  autoCurriculum: AutoCurriculumSnapshot;
  lastMeanTDRegret: number;
  etaSeconds: number | null;
  dppoConfig: DPPOConfig;
}

export interface DPPOTrainerSnapshot extends TrainerSnapshot {
  rl2: RL2DiagnosticsSnapshot;
}

export function createDefaultDPPOConfig(simEnv: TrainerSimEnv): DPPOConfig {
  const hw =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  return {
    workerCount: clamp(Math.min(4, Math.max(2, hw - 1)), 1, 6),
    pbtPopulation: 4,
    batchSteps: 2048,
    episodeSeconds: 6.5,
    shapingWeight: 0.7,
    autoDecayShaping: true,
    psiEnabled: true,
    freezeMotorDecoder: false,
    terrainCurriculumEnabled: false,
    autoFullBodyUnlock: true,
    manualFullBodyUnlock: 1.0,
    coEvolveMorphology: false,
    autoCurriculumEnabled: true,
    targetIterations: 1000,
    metaLoopCount: 1,
    characterName: 'Aegis Apprentice',
    distillTeacherId: null,
    distillTeacherName: null,
    distillCoef: 0.5,
    distillDecayIters: 100,
    scriptedKickstartIters: 35,
    kickstartWeight: 1.5,
    daggerMixIters: 10,
    fastTrainingPhysics: true,
    fastStage1SingleAgent: true,
    domainRandomize: { morphologies: false, conflictLevels: false, weapons: false },
    simEnv: { ...simEnv },
  };
}

const HEATMAP_SIZE = 16;

function toLegacyTrainerConfig(cfg: DPPOConfig): TrainerConfig {
  return {
    workerCount: cfg.workerCount,
    populationSize: cfg.pbtPopulation,
    sigma: 0.04,
    learningRate: 3e-4,
    curriculumMode: 'auto',
    shapingWeight: cfg.shapingWeight,
    autoDecayShaping: cfg.autoDecayShaping,
    episodeSeconds: cfg.episodeSeconds,
    episodesPerCandidate: 1,
    coEvolutionEnabled: false,
    terrainCurriculumEnabled: cfg.terrainCurriculumEnabled,
    autoFullBodyUnlock: cfg.autoFullBodyUnlock,
    manualFullBodyUnlock: cfg.manualFullBodyUnlock,
    simEnv: { ...cfg.simEnv },
  };
}

export class DPPOTrainer {
  public readonly paramCount: number;
  private sessionId: string;
  private config: DPPOConfig;
  private pbt: PBTManager;
  private psi: PSISampler;
  private autoCurriculum: AutoCurriculumRunner;
  private proprioRms: RunningMeanStd;
  private contextRms: RunningMeanStd;
  private rng = new SeededPRNG(40401);

  private teacherId: string | null = null;
  private teacherPolicyJson: RL2PolicyJSON | null = null;
  private teacherSentToWorker = false;
  private lastIterDurationSec = 0;
  private lastMeanTDRegret = 0;

  private rolloutWorkers: Worker[] = [];
  private learnerWorker: Worker | null = null;
  private requestCounter = 1;
  private pendingRollout = new Map<
    number,
    { resolve: (r: RolloutWorkerResponse) => void; reject: (e: Error) => void }
  >();
  private pendingLearner = new Map<
    number,
    { resolve: (r: LearnerWorkerResponse) => void; reject: (e: Error) => void }
  >();

  private isRunning = false;
  private isLoopActive = false;
  private isProbing = false;
  private isStressTesting = false;
  private isRunningTournament = false;

  private generation = 0;
  private totalSimSteps = 0;
  private totalBouts = 0;
  private stepsPerSec = 0;
  private boutsPerSec = 0;
  private highlightsCount = 0;
  private lastAutoSaveGen = 0;
  private history: GenerationMetrics[] = [];
  private morphHistory: MorphologyHistoryPoint[] = [];
  private heatmapCells: number[] = new Array(HEATMAP_SIZE * HEATMAP_SIZE).fill(0);
  private heatmapSamples = 0;
  private lastProbeResult: ProbeSuiteResult | null = null;
  private lastStressResult: PerturbationStressResult | null = null;
  private lastUpdateStats: PPOUpdateStats | null = null;
  private lastActiveAgentId = 0;
  private prevBestParams: Float32Array;
  private statusNote = 'RL 2.0 DPPO + AdA Episodic Memory ready';
  private lastError: string | null = null;

  private listeners = new Set<(snap: DPPOTrainerSnapshot) => void>();
  private championListeners = new Set<
    (
      params: Float32Array,
      proprioRms: RunningMeanStd,
      contextRms: RunningMeanStd,
      freezeMotorDecoder: boolean,
      gen: number,
      championMorphology?: MorphologyProfile,
    ) => void
  >();
  private highlightListeners = new Set<(packet: HighlightReplayPacket) => void>();
  private characterMilestoneListeners = new Set<(profile: CharacterProfile) => void>();

  constructor(config: DPPOConfig) {
    this.config = {
      autoCurriculumEnabled: true,
      targetIterations: 1000,
      metaLoopCount: 1,
      characterName: 'Aegis Apprentice',
      distillTeacherId: null,
      distillTeacherName: null,
      distillCoef: 0.5,
      distillDecayIters: 100,
      scriptedKickstartIters: 35,
      kickstartWeight: 1.5,
      daggerMixIters: 10,
      fastTrainingPhysics: true,
      fastStage1SingleAgent: true,
      domainRandomize: { morphologies: false, conflictLevels: false, weapons: false },
      ...config,
      simEnv: { ...config.simEnv },
    };
    const tmp = new RL2ActorCritic(DEFAULT_RL2_ARCH, 1);
    this.paramCount = tmp.paramCount;
    this.sessionId = `rl2-${Date.now()}`;
    this.pbt = new PBTManager(this.config.pbtPopulation, 2025, 8);
    this.psi = new PSISampler();
    this.autoCurriculum = new AutoCurriculumRunner({
      targetIterations: this.config.targetIterations ?? 1000,
      metaLoopEnabled: (this.config.metaLoopCount ?? 1) > 1,
      maxLoops: Math.max(2, this.config.metaLoopCount ?? 1),
      characterName: this.config.characterName ?? 'Aegis Apprentice',
      baseLoadout: this.config.simEnv.redLoadout,
      baseMorphology: this.config.simEnv.redMorphology ?? DEFAULT_MORPHOLOGY,
      baseShapingWeight: this.config.shapingWeight,
      fastStage1SingleAgent: this.config.fastStage1SingleAgent ?? true,
      scriptedKickstartIters: this.config.scriptedKickstartIters ?? 35,
      domainRandomize: this.config.domainRandomize,
    });
    this.proprioRms = new RunningMeanStd(PROPRIO_DIM);
    this.contextRms = new RunningMeanStd(CONTEXT_DIM);
    this.prevBestParams = new Float32Array(this.pbt.getBestAgent().params);
  }

  public subscribe(listener: (snap: DPPOTrainerSnapshot) => void): () => void {
    this.listeners.add(listener);
    listener(this.getSnapshot());
    return () => {
      this.listeners.delete(listener);
    };
  }

  public onChampionUpdated(
    listener: (
      params: Float32Array,
      proprioRms: RunningMeanStd,
      contextRms: RunningMeanStd,
      freezeMotorDecoder: boolean,
      gen: number,
      championMorphology?: MorphologyProfile,
    ) => void,
  ): () => void {
    this.championListeners.add(listener);
    return () => {
      this.championListeners.delete(listener);
    };
  }

  public onHighlightCaptured(
    listener: (packet: HighlightReplayPacket) => void,
  ): () => void {
    this.highlightListeners.add(listener);
    return () => {
      this.highlightListeners.delete(listener);
    };
  }

  public onCharacterMilestone(
    listener: (profile: CharacterProfile) => void,
  ): () => void {
    this.characterMilestoneListeners.add(listener);
    return () => {
      this.characterMilestoneListeners.delete(listener);
    };
  }

  public setKickstartTeacher(
    teacherId: string | null,
    teacherName: string | null,
    policyJson: RL2PolicyJSON | null,
    distillCoef = this.config.distillCoef ?? 0.5,
    distillDecayIters = this.config.distillDecayIters ?? 100,
  ): void {
    this.teacherId = teacherId;
    this.teacherPolicyJson = policyJson;
    this.teacherSentToWorker = false;
    this.config.distillTeacherId = teacherId;
    this.config.distillTeacherName = teacherName;
    this.config.distillCoef = distillCoef;
    this.config.distillDecayIters = distillDecayIters;
    this.statusNote = teacherName
      ? `Kickstart Teacher set: ${teacherName}`
      : 'Kickstart Teacher cleared';
    this.emit();
  }

  private emit(): void {
    const snap = this.getSnapshot();
    for (const cb of this.listeners) cb(snap);
  }

  private emitChampion(): void {
    const best = this.pbt.getBestAgent();
    const copy = new Float32Array(best.params);
    const champMorph = this.config.coEvolveMorphology
      ? cloneMorphology(best.morphology)
      : undefined;
    for (const cb of this.championListeners) {
      cb(
        copy,
        this.proprioRms,
        this.contextRms,
        this.config.freezeMotorDecoder,
        this.generation,
        champMorph,
      );
    }
  }

  public getEffectiveFullBodyUnlock(): number {
    if (!this.config.autoFullBodyUnlock) {
      return clamp(this.config.manualFullBodyUnlock, 0, 1);
    }
    const elo = this.pbt.getBestAgent().elo;
    const t = clamp((elo - 960) / 260, 0, 1);
    return clamp(0.3 + 0.7 * t, 0.3, 1.0);
  }

  public getEffectiveShapingWeight(): number {
    if (!this.config.autoDecayShaping) return this.config.shapingWeight;
    const elo = this.pbt.getBestAgent().elo;
    const decay = clamp(1 - (elo - 1020) / 360, 0.1, 1.0);
    return this.config.shapingWeight * decay;
  }

  private getActiveTerrainStage(): ArenaId {
    if (!this.config.terrainCurriculumEnabled) return this.config.simEnv.arenaId;
    const elo = this.pbt.getBestAgent().elo;
    if (elo < 1080) return 'flat_duel';
    if (elo < 1180) return 'pillars_obstacles';
    if (elo < 1280) return 'interactive_props';
    return 'elevated_ring';
  }

  private getRewardWeights(): RewardChannelWeights {
    return getDefaultRewardWeightsForRuleset(this.config.simEnv.rulesetId);
  }

  public getSnapshot(): DPPOTrainerSnapshot {
    const best = this.pbt.getBestAgent();
    const stats = this.lastUpdateStats;
    const heatmap: GuardHeatmapData = {
      size: HEATMAP_SIZE,
      cells: [...this.heatmapCells],
      sampleCount: this.heatmapSamples,
    };

    const acSnap = this.autoCurriculum.getSnapshot();
    const remainingIters = Math.max(
      0,
      (this.config.targetIterations ?? 1000) - this.generation,
    );
    const etaSeconds =
      this.lastIterDurationSec > 0 && remainingIters > 0
        ? Math.round(remainingIters * this.lastIterDurationSec)
        : null;

    return {
      sessionId: this.sessionId,
      isRunning: this.isRunning,
      isProbing: this.isProbing,
      isStressTesting: this.isStressTesting,
      isRunningTournament: this.isRunningTournament,
      generation: this.generation,
      championElo: Math.round(best.glicko.rating),
      bestElo: Math.round(best.bestElo),
      championGlicko: { ...best.glicko },
      blueChampionElo: Math.round(best.glicko.rating),
      blueBestElo: Math.round(best.bestElo),
      blueChampionGlicko: { ...best.glicko },
      paramCount: this.paramCount,
      activeStage: this.generation < 2 ? 'warm_start' : 'league_self_play',
      activeTerrainStage: this.getActiveTerrainStage(),
      effectiveShapingWeight: this.config.autoCurriculumEnabled
        ? acSnap.directives.shapingWeight
        : this.getEffectiveShapingWeight(),
      effectiveFullBodyUnlock: this.config.autoCurriculumEnabled
        ? acSnap.directives.fullBodyUnlock
        : this.getEffectiveFullBodyUnlock(),
      stepsPerSec: Math.round(this.stepsPerSec),
      boutsPerSec: Number(this.boutsPerSec.toFixed(1)),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
      hofCount: this.pbt.hof.length,
      blueHofCount: this.pbt.hof.length,
      highlightsCount: this.highlightsCount,
      lastAutoSaveGen: this.lastAutoSaveGen,
      config: toLegacyTrainerConfig(this.config),
      history: [...this.history],
      heatmap,
      lastProbeResult: this.lastProbeResult,
      lastStressResult: this.lastStressResult,
      statusNote: this.statusNote,
      lastError: this.lastError,
      rl2: {
        approxKl: stats ? stats.approxKl : 0,
        entropy: stats ? stats.entropy : 0,
        updateMs: stats ? stats.updateMs : 0,
        clipFraction: stats ? stats.clipFraction : 0,
        gradNorm: stats ? stats.gradNorm : 0,
        klCoef: stats ? stats.klCoef : best.klCoef,
        policyLoss: stats ? stats.policyLoss : 0,
        valueLoss: stats ? stats.valueLoss : 0,
        auxLoss: stats ? stats.auxLoss : 0,
        distillLoss: stats ? stats.distillLoss : 0,
        effectiveDistillWeight: stats ? stats.effectiveDistillWeight : 0,
        bcLoss: stats ? stats.bcLoss : 0,
        effectiveBcWeight: stats ? stats.effectiveBcWeight : 0,
        stage1Forked: this.pbt.stage1Forked,
        activePhysicsProfile:
          this.config.fastTrainingPhysics !== false ? 'train_fast' : 'visual_high',
        earlyStopped: stats ? stats.earlyStopped : false,
        activeAgentId: this.lastActiveAgentId,
        pbtPopulation: this.pbt.populationSize,
        pbtElos: this.pbt.agents.map((a) => Math.round(a.glicko.rating)),
        pbtGlickos: this.pbt.agents.map((a) => ({ ...a.glicko })),
        psiBuckets: this.psi.getStats(),
        lastExploit: this.pbt.lastExploitEvent,
        morphHistory: [...this.morphHistory],
        championMorphology: cloneMorphology(best.morphology),
        autoCurriculum: acSnap,
        lastMeanTDRegret: this.lastMeanTDRegret,
        etaSeconds,
        dppoConfig: { ...this.config, simEnv: { ...this.config.simEnv } },
      },
    };
  }

  public updateConfig(partial: Partial<DPPOConfig>): void {
    const wasCoEvolve = this.config.coEvolveMorphology;
    this.config = {
      ...this.config,
      ...partial,
      simEnv: partial.simEnv ? { ...partial.simEnv } : this.config.simEnv,
    };
    if (partial.targetIterations !== undefined && partial.targetIterations > 0) {
      this.autoCurriculum.config.targetIterations = Math.floor(partial.targetIterations);
    }
    if (partial.metaLoopCount !== undefined) {
      const loops = clamp(Math.round(partial.metaLoopCount), 1, 4);
      this.config.metaLoopCount = loops;
      this.autoCurriculum.config.metaLoopEnabled = loops > 1;
      this.autoCurriculum.config.maxLoops = Math.max(2, loops);
    }
    if (partial.characterName !== undefined) {
      this.autoCurriculum.config.characterName =
        partial.characterName.trim() || 'Aegis Apprentice';
    }
    if (partial.fastStage1SingleAgent !== undefined) {
      this.autoCurriculum.config.fastStage1SingleAgent = partial.fastStage1SingleAgent;
    }
    if (partial.scriptedKickstartIters !== undefined) {
      this.autoCurriculum.config.scriptedKickstartIters = partial.scriptedKickstartIters;
    }
    if (partial.domainRandomize !== undefined) {
      this.autoCurriculum.config.domainRandomize = { ...partial.domainRandomize };
    }
    if (partial.pbtPopulation !== undefined) {
      this.pbt.resizePopulation(partial.pbtPopulation, 3033 + this.generation);
    }
    if (partial.coEvolveMorphology === true && !wasCoEvolve) {
      // Seed initial physiological diversity around the active Red morphology
      this.pbt.seedMorphologies(this.config.simEnv.redMorphology ?? DEFAULT_MORPHOLOGY, true);
      if (this.morphHistory.length === 0) {
        this.morphHistory.push(this.pbt.computeMorphologyHistoryPoint(this.generation));
      }
    }
    if (partial.workerCount !== undefined && this.rolloutWorkers.length > 0) {
      this.ensureRolloutWorkers(this.config.workerCount);
    }
    if (partial.freezeMotorDecoder !== undefined) {
      this.emitChampion();
    }
    this.emit();
  }

  public updateSimEnv(simEnv: TrainerSimEnv): void {
    this.config.simEnv = { ...simEnv };
    this.autoCurriculum.config.baseLoadout = simEnv.redLoadout;
    if (simEnv.redMorphology) {
      this.autoCurriculum.config.baseMorphology = cloneMorphology(simEnv.redMorphology);
    }
    if (!this.config.coEvolveMorphology && simEnv.redMorphology) {
      this.pbt.seedMorphologies(simEnv.redMorphology, false);
    }
    this.emit();
  }

  public buildBestPolicyJSON(label?: string): RL2PolicyJSON {
    const champ = this.pbt.getChampionParamsForExport();
    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 1, champ.params);
    net.freezeMotorDecoder = this.config.freezeMotorDecoder;
    const morph = this.config.coEvolveMorphology
      ? cloneMorphology(champ.morphology)
      : cloneMorphology(this.config.simEnv.redMorphology ?? champ.morphology);
    return net.toJSON(this.proprioRms, this.contextRms, {
      label: label ?? `RL2 G${this.generation} (${champ.label})`,
      generation: this.generation,
      elo: Math.round(champ.elo),
      loadout: this.config.simEnv.redLoadout,
      rulesetId: this.config.simEnv.rulesetId,
      morphology: morph,
      morphGenes: [...this.pbt.getBestAgent().morphGenes],
    });
  }

  public buildWatchLiveControllers(
    mode: WatchLiveMode,
  ): { red: AgentController; blue: AgentController } | null {
    const best = this.pbt.getBestAgent();
    const unlock = this.getEffectiveFullBodyUnlock();
    const rw = this.getRewardWeights();

    const makeCtrl = (params: Float32Array, label: string): RL2PolicyController => {
      const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 1, params);
      net.freezeMotorDecoder = this.config.freezeMotorDecoder;
      return new RL2PolicyController(
        net,
        this.proprioRms.clone(),
        this.contextRms.clone(),
        {
          name: label,
          label,
          fullBodyUnlock: unlock,
          stochastic: false,
          rewardWeights: rw,
          maxBoutSeconds: this.config.episodeSeconds,
        },
      );
    };

    const red = makeCtrl(best.params, `RL2 G${this.generation}`);
    if (mode === 'champ_vs_scripted') {
      return { red, blue: createHeldOutBot('aggressive', 8081) };
    }
    if (mode === 'champ_mirror') {
      return { red, blue: makeCtrl(best.params, `RL2 Mirror G${this.generation}`) };
    }
    if (mode === 'champ_vs_prev') {
      return {
        red,
        blue: makeCtrl(this.prevBestParams, `RL2 Prev G${Math.max(0, this.generation - 1)}`),
      };
    }
    if (mode === 'champ_vs_hof') {
      const hof = this.pbt.hof;
      if (hof.length > 0) {
        const pick = hof[Math.floor(this.rng.next() * hof.length)];
        return {
          red,
          blue: RL2PolicyController.fromJSON(pick.policyJson, {
            name: `HoF G${pick.generation}`,
            label: `HoF G${pick.generation}`,
            fullBodyUnlock: unlock,
            stochastic: false,
            rewardWeights: rw,
          }),
        };
      }
      return { red, blue: createHeldOutBot('defensive', 8091) };
    }
    if (mode === 'co_evo_live') {
      const second = this.pbt.agents.find((a) => a.id !== best.id) ?? best;
      return { red, blue: makeCtrl(second.params, `RL2 ${second.label}`) };
    }
    return null;
  }

  public start(): void {
    if (this.isRunning) return;
    this.isRunning = true;
    this.lastError = null;
    this.statusNote = `DPPO running (${this.config.workerCount}W + Learner)...`;
    this.emit();
    if (!this.isLoopActive) {
      void this.runTrainingLoop();
    }
  }

  public pause(): void {
    this.isRunning = false;
    this.statusNote = `Paused at Iter ${this.generation}`;
    this.emit();
  }

  public resetBrain(): void {
    this.isRunning = false;
    this.generation = 0;
    this.totalSimSteps = 0;
    this.totalBouts = 0;
    this.stepsPerSec = 0;
    this.boutsPerSec = 0;
    this.history = [];
    this.morphHistory = [];
    this.heatmapCells.fill(0);
    this.heatmapSamples = 0;
    this.lastProbeResult = null;
    this.lastStressResult = null;
    this.lastUpdateStats = null;
    this.lastAutoSaveGen = 0;
    this.pbt.initPopulation(2025 + Math.floor(Math.random() * 10000));
    if (this.config.coEvolveMorphology) {
      this.pbt.seedMorphologies(this.config.simEnv.redMorphology ?? DEFAULT_MORPHOLOGY, true);
    } else if (this.config.simEnv.redMorphology) {
      this.pbt.seedMorphologies(this.config.simEnv.redMorphology, false);
    }
    this.psi.reset();
    this.autoCurriculum.reset(this.config.targetIterations ?? 1000);
    this.lastMeanTDRegret = 0;
    this.lastIterDurationSec = 0;
    this.teacherSentToWorker = false;
    this.proprioRms.reset();
    this.contextRms.reset();
    this.prevBestParams = new Float32Array(this.pbt.getBestAgent().params);
    if (this.learnerWorker) {
      void this.sendLearnerRequest({
        type: 'reset_all',
        requestId: ++this.requestCounter,
      }).catch(() => {});
    }
    this.statusNote = 'RL 2.0 population reset';
    this.emitChampion();
    this.emit();
  }

  // ===========================================================================
  // WORKER POOL MANAGEMENT
  // ===========================================================================

  private ensureRolloutWorkers(count: number): Worker[] {
    const desired = clamp(Math.round(count), 1, 6);
    while (this.rolloutWorkers.length < desired) {
      const w = new Worker(new URL('./rolloutWorker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (ev: MessageEvent<RolloutWorkerResponse>) => {
        const msg = ev.data;
        const entry = this.pendingRollout.get(msg.requestId);
        if (!entry) return;
        this.pendingRollout.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      };
      w.onerror = (ev) => {
        this.lastError = ev.message || 'RL 2.0 Rollout Worker error';
        this.emit();
      };
      this.rolloutWorkers.push(w);
    }
    while (this.rolloutWorkers.length > desired) {
      const removed = this.rolloutWorkers.pop();
      removed?.terminate();
    }
    return this.rolloutWorkers;
  }

  private ensureLearnerWorker(): Worker {
    if (!this.learnerWorker) {
      const w = new Worker(new URL('./learnerWorker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (ev: MessageEvent<LearnerWorkerResponse>) => {
        const msg = ev.data;
        const entry = this.pendingLearner.get(msg.requestId);
        if (!entry) return;
        this.pendingLearner.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      };
      w.onerror = (ev) => {
        this.lastError = ev.message || 'RL 2.0 Learner Worker error';
        this.emit();
      };
      this.learnerWorker = w;
    }
    return this.learnerWorker;
  }

  private sendRolloutRequest(
    worker: Worker,
    req: RolloutWorkerRequest,
    transfer?: Transferable[],
  ): Promise<RolloutWorkerResponse> {
    return new Promise((resolve, reject) => {
      this.pendingRollout.set(req.requestId, { resolve, reject });
      if (transfer && transfer.length > 0) {
        worker.postMessage(req, transfer);
      } else {
        worker.postMessage(req);
      }
    });
  }

  private sendLearnerRequest(
    req: LearnerWorkerRequest,
    transfer?: Transferable[],
  ): Promise<LearnerWorkerResponse> {
    const worker = this.ensureLearnerWorker();
    return new Promise((resolve, reject) => {
      this.pendingLearner.set(req.requestId, { resolve, reject });
      if (transfer && transfer.length > 0) {
        worker.postMessage(req, transfer);
      } else {
        worker.postMessage(req);
      }
    });
  }

  // ===========================================================================
  // DISTRIBUTED PPO + PBT + PSI LOOP
  // ===========================================================================

  private async runTrainingLoop(): Promise<void> {
    this.isLoopActive = true;
    try {
      while (this.isRunning) {
        await this.runSingleIteration();
      }
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : String(err);
      this.isRunning = false;
      this.statusNote = 'Training halted on worker error';
      this.emit();
    } finally {
      this.isLoopActive = false;
    }
  }

  private async runSingleIteration(): Promise<void> {
    const iterStart = performance.now();
    const workers = this.ensureRolloutWorkers(this.config.workerCount);

    const acEnabled = Boolean(this.config.autoCurriculumEnabled);
    const sampledPLR = acEnabled ? this.autoCurriculum.sampleNextTask() : null;
    const directives = acEnabled ? this.autoCurriculum.getDirectives() : null;
    const singleAgentStage1 = Boolean(
      (this.config.fastStage1SingleAgent ?? true) &&
        (!directives || directives.singleAgentStage1Active),
    );
    const agent = this.pbt.nextAgentToTrain(singleAgentStage1);
    this.lastActiveAgentId = agent.id;

    const activeArena =
      sampledPLR && this.config.terrainCurriculumEnabled
        ? sampledPLR.task.arenaId
        : this.getActiveTerrainStage();
    const baseSimEnv: TrainerSimEnv = {
      ...this.config.simEnv,
      arenaId: activeArena,
      redMorphology: this.config.coEvolveMorphology
        ? cloneMorphology(agent.morphology)
        : this.config.simEnv.redMorphology,
    };
    const drOverrides = sampleDomainRandomizedOverrides(
      baseSimEnv,
      this.config.domainRandomize,
      () => this.rng.next(),
    );
    const activeSimEnv: TrainerSimEnv = {
      ...baseSimEnv,
      redLoadout: drOverrides.redLoadout,
      blueLoadout: drOverrides.blueLoadout,
      redMorphology: drOverrides.redMorphology ?? baseSimEnv.redMorphology,
      blueMorphology: drOverrides.blueMorphology ?? baseSimEnv.blueMorphology,
    };
    const rw = this.getRewardWeights();
    const fullBodyUnlock = directives
      ? directives.fullBodyUnlock
      : this.getEffectiveFullBodyUnlock();
    const shapingWeight = directives
      ? directives.shapingWeight
      : this.getEffectiveShapingWeight();
    const activeNumLoops = Math.max(
      this.config.metaLoopCount ?? 1,
      directives ? directives.numLoops : 1,
    );
    const physicsProfile: PhysicsProfileId =
      this.config.fastTrainingPhysics !== false ? 'train_fast' : 'visual_high';
    const activeMaxSimSeconds =
      acEnabled && directives
        ? Math.max(this.config.episodeSeconds, directives.maxBoutSeconds)
        : this.config.episodeSeconds;
    const kickstartIters = Math.max(0, this.config.scriptedKickstartIters ?? 35);
    const recordScriptedTargets =
      kickstartIters > 0 && this.generation < kickstartIters;
    const daggerBeta = recordScriptedTargets
      ? computeDaggerBeta(this.generation, this.config.daggerMixIters ?? 10)
      : 0;

    const stepsPerWorker = Math.max(
      64,
      Math.ceil(this.config.batchSteps / workers.length),
    );
    const proprioJson = this.proprioRms.toJSON();
    const contextJson = this.contextRms.toJSON();

    // 1. Dispatch parallel rollouts across Rollout Workers
    const promises = workers.map((worker, wi) => {
      const opponents = this.pbt.selectPFSPOpponents(
        agent,
        this.proprioRms,
        this.contextRms,
        4,
        this.generation,
        singleAgentStage1,
      );
      const psiProb = directives
        ? directives.psiProbability
        : this.config.psiEnabled
          ? 1.0
          : 0;
      const scenarios: PSIScenarioId[] = Array.from({ length: 8 }, () =>
        this.psi.sample(
          () => this.rng.next(),
          psiProb > 0 && this.rng.next() < psiProb,
        ),
      );
      const reqId = ++this.requestCounter;
      const paramsCopy = new Float32Array(agent.params);
      const req: RolloutWorkerRequest = {
        type: 'collect_rollout',
        requestId: reqId,
        simEnv: activeSimEnv,
        policyParams: paramsCopy,
        proprioRms: proprioJson,
        contextRms: contextJson,
        rewardWeights: rw,
        opponents,
        scenarios,
        targetControlSteps: stepsPerWorker,
        maxSimSeconds: activeMaxSimSeconds,
        shapingWeight,
        fullBodyUnlock,
        generation: this.generation + 1,
        seed: ((this.generation + 1) * 7919 + wi * 1013 + agent.id * 97) >>> 0,
        captureHighlight: wi === 0,
        collectGuardSamples: wi === 0,
        numLoops: activeNumLoops,
        physicsProfile,
        recordScriptedTargets,
        daggerBeta,
      };
      return this.sendRolloutRequest(worker, req, [paramsCopy.buffer as ArrayBuffer]);
    });

    const responses = (await Promise.all(promises)) as RolloutCollectResponse[];
    if (!this.isRunning) return;

    // 2. Synchronize Welford RunningMeanStd across all workers + aggregate telemetry
    let totalWins = 0;
    let totalLosses = 0;
    let totalDoubles = 0;
    let totalDraws = 0;
    let totalEpisodes = 0;
    let totalSimStepsIter = 0;
    let meanRewardWeighted = 0;
    let bestEpReward = -Infinity;
    let edgeAlignSum = 0;
    let edgeSampleCount = 0;
    let bladeBindSec = 0;
    let distSum = 0;
    let distSamples = 0;
    let bestHighlight: HighlightReplayPacket | null = null;

    const trajectories = [];
    const oppOutcomesAll: Array<{ key: string; score: number; opponentElo: number }> = [];
    let tdRegretSum = 0;
    let tdRegretCount = 0;
    for (const r of responses) {
      trajectories.push(r.trajectory);
      this.proprioRms.merge(RunningMeanStd.fromJSON(r.proprioRmsDelta));
      this.contextRms.merge(RunningMeanStd.fromJSON(r.contextRmsDelta));

      totalWins += r.wins;
      totalLosses += r.losses;
      totalDoubles += r.doubleHits;
      totalDraws += r.draws;
      totalEpisodes += r.episodesCompleted;
      totalSimStepsIter += r.simSteps;
      meanRewardWeighted += r.meanEpisodeReward * Math.max(1, r.episodesCompleted);
      if (r.bestEpisodeReward > bestEpReward) bestEpReward = r.bestEpisodeReward;
      edgeAlignSum += r.edgeAlignSum;
      edgeSampleCount += r.edgeSampleCount;
      bladeBindSec += r.bladeBindSeconds;
      distSum += r.avgDistanceSum;
      distSamples += r.distanceSamples;
      if (Number.isFinite(r.meanTDRegret) && r.meanTDRegret >= 0) {
        tdRegretSum += r.meanTDRegret;
        tdRegretCount += 1;
      }

      for (const out of r.psiOutcomes) {
        this.psi.recordOutcome(out.scenario, out.failed);
      }
      if (Array.isArray(r.opponentOutcomes)) {
        for (const oo of r.opponentOutcomes) {
          oppOutcomesAll.push(oo);
        }
      }
      this.ingestGuardSamples(r.neutralHandPositions);

      if (
        r.bestHighlight &&
        (!bestHighlight ||
          r.bestHighlight.excitementScore > bestHighlight.excitementScore)
      ) {
        bestHighlight = r.bestHighlight;
      }
    }
    this.lastMeanTDRegret = tdRegretCount > 0 ? tdRegretSum / tdRegretCount : 0;

    const mergedTraj = concatTrajectories(trajectories);

    // 3. Off-Main-Thread DPPO Truncated-BPTT Update on Learner Worker (with optional Kickstarting Distillation)
    const freezeNow =
      this.config.freezeMotorDecoder || agent.freezeWarmupRemaining > 0;
    const learnerParamsCopy = new Float32Array(agent.params);
    const sendTeacherPayload =
      this.teacherId !== null &&
      this.teacherPolicyJson !== null &&
      !this.teacherSentToWorker;
    const effectiveLr = directives
      ? clamp(agent.hyperparams.learningRate * directives.lrScale, 4e-5, 1.5e-3)
      : computeCosineLearningRate(
          agent.hyperparams.learningRate,
          this.generation,
          this.config.targetIterations ?? 1000,
          0.15,
        );
    const effectiveKlTarget = directives
      ? clamp(agent.hyperparams.klTarget * directives.klTargetScale, 0.005, 0.035)
      : agent.hyperparams.klTarget;
    const learnerReq: LearnerWorkerRequest = {
      type: 'ppo_update',
      requestId: ++this.requestCounter,
      agentId: agent.id,
      params: learnerParamsCopy,
      trajectory: mergedTraj,
      rewardWeights: rw,
      hyperparams: {
        learningRate: effectiveLr,
        entropyCoef: agent.hyperparams.entropyCoef,
        clipEps: agent.hyperparams.clipEps,
        klTarget: effectiveKlTarget,
        epochs: 4,
        chunkLength: 16,
        minibatchChunks: 8,
      },
      freezeMotorDecoder: freezeNow,
      klCoef: agent.klCoef,
      teacherId: this.teacherId,
      teacherPolicyJson: sendTeacherPayload ? this.teacherPolicyJson : undefined,
      distillCoef: this.config.distillCoef ?? 0.5,
      distillDecayIters: this.config.distillDecayIters ?? 100,
      currentIteration: this.generation,
      scriptedKickstartIters: kickstartIters,
      kickstartWeight: this.config.kickstartWeight ?? 1.5,
    };
    if (sendTeacherPayload) {
      this.teacherSentToWorker = true;
    }

    const learnerResp = await this.sendLearnerRequest(learnerReq, [
      learnerParamsCopy.buffer as ArrayBuffer,
      ...getTrajectoryTransferables(mergedTraj),
    ]);
    if (learnerResp.type !== 'ppo_update_result') {
      throw new Error('Unexpected response from RL 2.0 Learner Worker');
    }

    // 4. Commit updated weights, KL coef & PBT Elo update
    this.prevBestParams = new Float32Array(this.pbt.getBestAgent().params);
    agent.params = learnerResp.updatedParams;
    agent.klCoef = learnerResp.stats.klCoef;
    agent.iterations += 1;
    if (agent.freezeWarmupRemaining > 0) {
      agent.freezeWarmupRemaining -= 1;
    }
    this.lastUpdateStats = learnerResp.stats;

    const epDenom = Math.max(1, totalEpisodes);
    const daggerActive = daggerBeta > 0;
    // Only update Glicko-2 & PFSP win-rate tables on pure solo neural rollouts (never during DAgger expert blending)
    if (!daggerActive) {
      if (oppOutcomesAll.length > 0) {
        const glickoMatches: Glicko2Match[] = oppOutcomesAll.map((oo) => {
          this.pbt.recordMatchOutcome(agent, oo.key, oo.score);
          const oppGlicko: Glicko2Rating = {
            rating: oo.opponentElo,
            rd: 80,
            volatility: 0.06,
            matchesPlayed: 12,
          };
          const discreteScore: 0 | 0.5 | 1 =
            oo.score >= 0.75 ? 1 : oo.score <= 0.25 ? 0 : 0.5;
          return {
            opponent: oppGlicko,
            score: discreteScore,
          };
        });
        this.pbt.updateAgentGlicko(agent, glickoMatches);
      } else {
        const actualScore = clamp(
          (totalWins + 0.5 * totalDraws + 0.35 * totalDoubles) / epDenom,
          0,
          1,
        );
        const oppEloAvg =
          this.pbt.hof.length > 0
            ? Math.max(1060, this.pbt.getBestAgent().glicko.rating - 15)
            : 1050;
        const discreteScore: 0 | 0.5 | 1 =
          actualScore >= 0.65 ? 1 : actualScore <= 0.35 ? 0 : 0.5;
        this.pbt.updateAgentGlicko(agent, [
          {
            opponent: {
              rating: oppEloAvg,
              rd: 90,
              volatility: 0.06,
              matchesPlayed: 10,
            },
            score: discreteScore,
          },
        ]);
      }
    }

    this.generation += 1;
    this.totalSimSteps += totalSimStepsIter;
    this.totalBouts += totalEpisodes;

    // 5. Periodic HoF archive & PBT Exploit/Explore (every 8 iterations, after Stage-1 fork)
    const bestAgent = this.pbt.getBestAgent();
    if (!daggerActive && (this.pbt.hof.length === 0 || this.generation % 4 === 0)) {
      this.pbt.addHoFSnapshot({
        id: `rl2-hof-g${this.generation}`,
        generation: this.generation,
        elo: Math.round(bestAgent.glicko.rating),
        glicko: { ...bestAgent.glicko },
        policyJson: this.buildBestPolicyJSON(`RL2 HoF G${this.generation}`),
        createdAt: Date.now(),
      });
    }

    const exploitEv =
      !singleAgentStage1 && !daggerActive
        ? this.pbt.maybeExploitAndExplore(
            this.generation,
            this.config.coEvolveMorphology,
            this.config.coEvolveMorphology,
          )
        : null;
    if (exploitEv) {
      const dstAgent = this.pbt.agents[exploitEv.replacedAgentId];
      if (dstAgent) {
        const cloneBuf = new Float32Array(dstAgent.params);
        void this.sendLearnerRequest(
          {
            type: 'clone_agent',
            requestId: ++this.requestCounter,
            sourceAgentId: exploitEv.sourceAgentId,
            targetAgentId: exploitEv.replacedAgentId,
            params: cloneBuf,
            klCoef: dstAgent.klCoef,
          },
          [cloneBuf.buffer as ArrayBuffer],
        ).catch(() => {});
      }
    }

    if (this.config.coEvolveMorphology || this.morphHistory.length > 0) {
      this.morphHistory.push(this.pbt.computeMorphologyHistoryPoint(this.generation));
      if (this.morphHistory.length > 240) this.morphHistory.shift();
    }

    const iterSec = Math.max(0.05, (performance.now() - iterStart) / 1000);
    this.lastIterDurationSec =
      this.lastIterDurationSec > 0
        ? this.lastIterDurationSec * 0.7 + iterSec * 0.3
        : iterSec;
    this.stepsPerSec = totalSimStepsIter / iterSec;
    this.boutsPerSec = totalEpisodes / iterSec;

    // 6. Auto-Curriculum & PLR Regret Update + Stage-1 Auto-Fork PBT + Skill-Tier Milestones
    const winFrac = totalWins / epDenom;
    let scriptedWins = 0;
    let scriptedCount = 0;
    for (const oo of oppOutcomesAll) {
      if (oo.key.startsWith('bot:')) {
        scriptedCount += 1;
        if (oo.score >= 0.75) scriptedWins += 1;
      }
    }
    const winRateVsScripted = scriptedCount > 0 ? scriptedWins / scriptedCount : winFrac;

    const acRes = this.autoCurriculum.recordIteration(
      {
        iteration: this.generation,
        elo: bestAgent.glicko.rating,
        glicko: { ...bestAgent.glicko },
        winRateVsScripted,
        overallWinRate: winFrac,
        meanTDRegret: this.lastMeanTDRegret,
        evaluatedTask: sampledPLR?.task,
        daggerActive,
      },
      (tier: SkillTier) =>
        this.buildBestPolicyJSON(
          `${this.config.characterName ?? 'Aegis Apprentice'} (${tier})`,
        ),
    );
    if (!daggerActive && bestAgent.glicko.rd <= 115) {
      this.pbt.recordPeakChampion(bestAgent, this.generation);
    }
    if (acRes.stabilizationTriggered && acRes.shouldRestorePeakWeights) {
      const restored = this.pbt.restoreAgentFromPeakChampion(
        agent,
        acRes.criticWarmupIters,
        !acEnabled,
      );
      if (restored) {
        const cloneBuf = new Float32Array(agent.params);
        void this.sendLearnerRequest(
          {
            type: 'clone_agent',
            requestId: ++this.requestCounter,
            sourceAgentId: agent.id,
            targetAgentId: agent.id,
            params: cloneBuf,
            klCoef: agent.klCoef,
          },
          [cloneBuf.buffer as ArrayBuffer],
        ).catch(() => {});
      }
    }
    if (acRes.autoForkTriggered && !this.pbt.stage1Forked && this.pbt.populationSize > 1) {
      const forkRes = this.pbt.forkAgentToPopulation(
        0,
        this.config.coEvolveMorphology,
        this.generation,
      );
      for (const dstId of forkRes.forkedIds) {
        const dstAgent = this.pbt.agents[dstId];
        if (!dstAgent) continue;
        const cloneBuf = new Float32Array(dstAgent.params);
        void this.sendLearnerRequest(
          {
            type: 'clone_agent',
            requestId: ++this.requestCounter,
            sourceAgentId: forkRes.sourceAgentId,
            targetAgentId: dstId,
            params: cloneBuf,
            klCoef: dstAgent.klCoef,
          },
          [cloneBuf.buffer as ArrayBuffer],
        ).catch(() => {});
      }
    }
    for (const cp of acRes.emittedCheckpoints) {
      void aegisDB.saveCharacter(cp).catch(() => {});
      for (const cb of this.characterMilestoneListeners) cb(cp);
    }

    const meanFitness = meanRewardWeighted / epDenom;
    const metric: GenerationMetrics = {
      generation: this.generation,
      elo: Math.round(bestAgent.glicko.rating),
      rd: Math.round(bestAgent.glicko.rd),
      meanFitness,
      bestFitness: Number.isFinite(bestEpReward) ? bestEpReward : meanFitness,
      winRate: winFrac * 100,
      lossRate: (totalLosses / epDenom) * 100,
      doubleHitRate: (totalDoubles / epDenom) * 100,
      avgEdgeAlignment:
        edgeSampleCount > 0 ? (edgeAlignSum / edgeSampleCount) * 100 : 0,
      bladeBindsPerBout: bladeBindSec / epDenom,
      avgDistance: distSamples > 0 ? distSum / distSamples : 1.5,
      shapingWeight,
      fullBodyUnlock,
      activeArenaId: activeArena,
      activeStage: this.generation < 2 ? 'warm_start' : 'league_self_play',
      stepsPerSec: Math.round(this.stepsPerSec),
      boutsPerSec: Number(this.boutsPerSec.toFixed(1)),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
    };
    this.history.push(metric);
    if (this.history.length > 240) this.history.shift();

    if (bestHighlight) {
      this.highlightsCount += 1;
      void aegisDB.saveHighlight(bestHighlight).catch(() => {});
      for (const cb of this.highlightListeners) cb(bestHighlight);
    }

    if (this.generation % 5 === 0) {
      void this.saveSessionNow().catch(() => {});
    }

    if (acEnabled && this.autoCurriculum.isComplete) {
      this.isRunning = false;
      this.statusNote = `Budget complete (${this.generation}/${this.config.targetIterations} iters) · ${acRes.newStage}`;
    } else {
      this.statusNote = exploitEv
        ? `Iter ${this.generation} · PBT ${exploitEv.replacedAgentId + 1}←${exploitEv.sourceAgentId + 1}`
        : `Iter ${this.generation} · ${acRes.newStage} · KL ${learnerResp.stats.approxKl.toFixed(4)}`;
    }

    this.emitChampion();
    this.emit();
  }

  private ingestGuardSamples(samples: Array<[number, number]>): void {
    for (const [lx, ly] of samples) {
      const gx = Math.floor(((lx + 0.65) / 1.3) * HEATMAP_SIZE);
      const gy = Math.floor(((ly + 0.35) / 1.15) * HEATMAP_SIZE);
      if (gx >= 0 && gx < HEATMAP_SIZE && gy >= 0 && gy < HEATMAP_SIZE) {
        this.heatmapCells[gy * HEATMAP_SIZE + gx] += 1;
        this.heatmapSamples += 1;
      }
    }
  }

  // ===========================================================================
  // PROBE, PERTURBATION STRESS TEST & ROUND-ROBIN TOURNAMENT
  // ===========================================================================

  public async runProbeTest(): Promise<ProbeSuiteResult> {
    if (this.isProbing && this.lastProbeResult) return this.lastProbeResult;
    this.isProbing = true;
    this.statusNote = 'Running 15-attack RL 2.0 Defensive Probe...';
    this.emit();
    try {
      const workers = this.ensureRolloutWorkers(Math.max(1, this.config.workerCount));
      const resp = await this.sendRolloutRequest(workers[0], {
        type: 'rl2_probe',
        requestId: ++this.requestCounter,
        simEnv: this.config.simEnv,
        policyJson: this.buildBestPolicyJSON(),
        fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      });
      if (resp.type !== 'rl2_probe_result') {
        throw new Error('Unexpected probe worker response');
      }
      this.lastProbeResult = resp.result;
      this.statusNote = `Probe: ${resp.result.parriedOrEvadedPct.toFixed(0)}% defended`;
      return resp.result;
    } finally {
      this.isProbing = false;
      this.emit();
    }
  }

  public async runPerturbationStressTest(): Promise<PerturbationStressResult> {
    if (this.isStressTesting && this.lastStressResult) return this.lastStressResult;
    this.isStressTesting = true;
    this.statusNote = 'Running 6-trial RL 2.0 Perturbation Stress Test...';
    this.emit();
    try {
      const workers = this.ensureRolloutWorkers(Math.max(1, this.config.workerCount));
      const resp = await this.sendRolloutRequest(workers[0], {
        type: 'rl2_robustness',
        requestId: ++this.requestCounter,
        simEnv: this.config.simEnv,
        policyJson: this.buildBestPolicyJSON(),
        fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      });
      if (resp.type !== 'rl2_robustness_result') {
        throw new Error('Unexpected robustness worker response');
      }
      this.lastStressResult = resp.result;
      this.statusNote = `Stress Test: ${resp.result.robustnessScorePct}% robust`;
      return resp.result;
    } finally {
      this.isStressTesting = false;
      this.emit();
    }
  }

  public async runRoundRobinTournament(
    entrants: TournamentEntrant[],
    boutsPerPair: number,
  ): Promise<TournamentPayoffMatrix> {
    this.isRunningTournament = true;
    this.statusNote = `Running Round-Robin (${entrants.length} fighters)...`;
    this.emit();
    try {
      const tasks = buildTournamentTasks(entrants, boutsPerPair, this.config.simEnv);
      const workers = this.ensureRolloutWorkers(Math.max(1, this.config.workerCount));
      const buckets: typeof tasks[] = Array.from({ length: workers.length }, () => []);
      tasks.forEach((t, idx) => buckets[idx % workers.length].push(t));

      const responses = await Promise.all(
        buckets.map((chunk, wi) => {
          if (chunk.length === 0) return Promise.resolve(null);
          return this.sendRolloutRequest(workers[wi], {
            type: 'rl2_tournament_batch',
            requestId: ++this.requestCounter,
            maxSimSeconds: 3.4,
            tasks: chunk,
          });
        }),
      );

      const results: TournamentMatchResult[] = [];
      for (const r of responses) {
        if (r && r.type === 'rl2_tournament_batch_result') {
          results.push(...r.results);
        }
      }
      const matrix = assembleTournamentPayoffMatrix(entrants, results, boutsPerPair);
      this.statusNote = `Tournament complete (${matrix.totalBouts} bouts)`;
      return matrix;
    } finally {
      this.isRunningTournament = false;
      this.emit();
    }
  }

  // ===========================================================================
  // PERSISTENCE, FIGHTER LIBRARY & JSON IMPORT/EXPORT
  // ===========================================================================

  public async saveSessionNow(): Promise<void> {
    const rl2State: StoredRL2SessionState = {
      dppoConfig: { ...this.config, simEnv: { ...this.config.simEnv } },
      pbt: this.pbt.toJSON(),
      psi: this.psi.toJSON(),
      proprioRms: this.proprioRms.toJSON(),
      contextRms: this.contextRms.toJSON(),
      morphHistory: this.morphHistory.slice(-120),
    };

    const record: StoredSessionRecord = {
      id: this.sessionId,
      engine: 'rl2',
      label: `RL2 G${this.generation} · ${this.config.simEnv.redLoadout}`,
      generation: this.generation,
      updatedAt: Date.now(),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
      config: toLegacyTrainerConfig(this.config),
      rl2State,
      history: this.history.slice(-120),
      heatmapCells: [...this.heatmapCells],
      heatmapSamples: this.heatmapSamples,
    };

    await aegisDB.saveSession(record);
    this.lastAutoSaveGen = this.generation;
    this.statusNote = `Saved RL 2.0 session (Iter ${this.generation})`;
    this.emit();
  }

  public restoreSession(session: StoredSessionRecord): void {
    if (session.engine !== 'rl2' || !session.rl2State) return;
    this.isRunning = false;
    this.sessionId = session.id;
    this.generation = session.generation;
    this.totalSimSteps = session.totalSimSteps;
    this.totalBouts = session.totalBouts;
    this.config = {
      ...session.rl2State.dppoConfig,
      coEvolveMorphology: Boolean(session.rl2State.dppoConfig.coEvolveMorphology),
      simEnv: { ...session.rl2State.dppoConfig.simEnv },
    };
    this.pbt = PBTManager.fromJSON(session.rl2State.pbt);
    this.psi = PSISampler.fromJSON(session.rl2State.psi);
    const loadedProprioRms = RunningMeanStd.fromJSON(session.rl2State.proprioRms);
    const loadedContextRms = RunningMeanStd.fromJSON(session.rl2State.contextRms);

    // Upgrade Milestone 4.0-4.3 sessions smoothly to current DEFAULT_RL2_ARCH (51 proprio, 51 context, 16 EntityAttention, 15D action, 5 value channels)
    const needsUpgrade =
      loadedProprioRms.dim < PROPRIO_DIM ||
      loadedContextRms.dim < CONTEXT_DIM ||
      this.pbt.agents.some((a) => a.params.length !== this.paramCount);

    if (needsUpgrade) {
      let upgradedProprioRms = loadedProprioRms;
      let upgradedContextRms = loadedContextRms;
      const candidates = [
        // M4.0-M4.2 (no entity attention, no episodic attention, 14D action, 4 value channels)
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
          entityAttnDim: 0,
          episodicSlots: 0,
          episodicAttnDim: 0,
          actionDim: 14,
          valueChannels: 4,
        },
        // M4.3 (with entity attention, no episodic attention, 14D action, 4 value channels)
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
          episodicSlots: 0,
          episodicAttnDim: 0,
          actionDim: 14,
          valueChannels: 4,
        },
        // M4.4 (entity attention, 15D action, 5 value channels, no episodic attention)
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
          actionDim: 15,
          episodicSlots: 0,
          episodicAttnDim: 0,
        },
        // R1-R5 (entity attention + episodic attention, 15D action, 5 value channels)
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
          actionDim: 15,
        },
        // M4.0-M4.2 variant with current action/critic dims, no episodic attention
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
          entityAttnDim: 0,
          episodicSlots: 0,
          episodicAttnDim: 0,
        },
        // Current arch with older obs dims
        {
          ...DEFAULT_RL2_ARCH,
          proprioDim: loadedProprioRms.dim,
          contextDim: loadedContextRms.dim,
        },
      ];
      const candidateEntries = candidates.map((arch) => ({
        arch,
        count: new RL2ActorCritic(arch, 1).paramCount,
      }));
      for (const a of this.pbt.agents) {
        if (a.params.length !== this.paramCount) {
          const match = candidateEntries.find((c) => c.count === a.params.length);
          const srcArch = match ? match.arch : candidates[1];
          const legacyNet = new RL2ActorCritic(srcArch, 1, a.params);
          const up = RL2ActorCritic.upgradeCheckpointToArch(
            legacyNet,
            loadedProprioRms,
            loadedContextRms,
            DEFAULT_RL2_ARCH,
          );
          a.params = up.network.cloneParams();
          upgradedProprioRms = up.proprioRms;
          upgradedContextRms = up.contextRms;
        }
      }
      this.proprioRms = upgradedProprioRms;
      this.contextRms = upgradedContextRms;
    } else {
      this.proprioRms = loadedProprioRms;
      this.contextRms = loadedContextRms;
    }

    this.prevBestParams = new Float32Array(this.pbt.getBestAgent().params);
    this.history = session.history ? [...session.history] : [];
    this.morphHistory = session.rl2State.morphHistory
      ? [...session.rl2State.morphHistory]
      : [];
    if (session.heatmapCells?.length === HEATMAP_SIZE * HEATMAP_SIZE) {
      this.heatmapCells = [...session.heatmapCells];
      this.heatmapSamples = session.heatmapSamples ?? 0;
    }
    this.lastAutoSaveGen = this.generation;
    this.statusNote = `Resumed RL 2.0 Iter ${this.generation}`;
    this.emitChampion();
    this.emit();
  }

  public async saveChampionToLibrary(
    name: string,
    side: 'red' | 'blue' = 'red',
  ): Promise<StoredFighterRecord> {
    const best = this.pbt.getBestAgent();
    const cleanName =
      name.trim() || `RL2 ${this.config.simEnv.redLoadout} G${this.generation}`;
    const policyJson = this.buildBestPolicyJSON(cleanName);
    const morph =
      policyJson.metadata?.morphology ??
      cloneMorphology(
        side === 'red'
          ? this.config.simEnv.redMorphology ?? best.morphology
          : this.config.simEnv.blueMorphology ?? DEFAULT_MORPHOLOGY,
      );
    const record: StoredFighterRecord = {
      id: `rl2-fighter-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      engine: 'rl2',
      name: cleanName,
      side,
      loadout:
        side === 'red'
          ? this.config.simEnv.redLoadout
          : this.config.simEnv.blueLoadout,
      rulesetId: this.config.simEnv.rulesetId,
      arenaId: this.config.simEnv.arenaId,
      generation: this.generation,
      elo: Math.round(best.glicko.rating),
      glicko: { ...best.glicko },
      fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      paramCount: this.paramCount,
      weights: [],
      rl2Policy: policyJson,
      morphology: morph,
      morphGenes: [...best.morphGenes],
      createdAt: Date.now(),
    };
    await aegisDB.saveFighter(record);
    return record;
  }

  public loadFighterRecord(fighter: StoredFighterRecord): void {
    if (fighter.engine !== 'rl2' || !fighter.rl2Policy) return;
    const rawLoaded = RL2ActorCritic.fromJSON(fighter.rl2Policy);
    const { network, proprioRms, contextRms } = RL2ActorCritic.upgradeCheckpointToArch(
      rawLoaded.network,
      rawLoaded.proprioRms,
      rawLoaded.contextRms,
      DEFAULT_RL2_ARCH,
    );
    const best = this.pbt.getBestAgent();
    best.params = network.cloneParams();
    best.glicko = ensureGlicko2(fighter.glicko, fighter.elo);
    best.elo = Math.round(best.glicko.rating);
    best.bestElo = Math.max(best.bestElo, best.elo);
    const morph = fighter.morphology ?? fighter.rl2Policy.metadata?.morphology;
    if (morph) {
      best.morphology = cloneMorphology(morph);
      best.morphGenes =
        fighter.morphGenes?.length === 6
          ? [...fighter.morphGenes]
          : encodeMorphologyToGenes(best.morphology);
    }
    this.proprioRms.copyFrom(proprioRms);
    this.contextRms.copyFrom(contextRms);
    this.config.freezeMotorDecoder = network.freezeMotorDecoder;
    this.statusNote = `Loaded RL 2.0 Fighter: ${fighter.name}`;
    this.emitChampion();
    this.emit();
  }

  public exportChampionJSON(): string {
    return JSON.stringify(this.buildBestPolicyJSON(), null, 2);
  }

  public importChampionJSON(jsonText: string): void {
    const parsed = JSON.parse(jsonText) as RL2PolicyJSON;
    if (parsed.version !== 2 || parsed.engine !== 'rl2') {
      throw new Error('Selected JSON is not an RL 2.0 (v2) policy checkpoint.');
    }
    const rawLoaded = RL2ActorCritic.fromJSON(parsed);
    const { network, proprioRms, contextRms } = RL2ActorCritic.upgradeCheckpointToArch(
      rawLoaded.network,
      rawLoaded.proprioRms,
      rawLoaded.contextRms,
      DEFAULT_RL2_ARCH,
    );
    const best = this.pbt.getBestAgent();
    best.params = network.cloneParams();
    if (parsed.metadata?.elo !== undefined) {
      best.glicko = fromLegacyElo(parsed.metadata.elo);
      best.elo = Math.round(best.glicko.rating);
      best.bestElo = Math.max(best.bestElo, best.elo);
    }
    if (parsed.metadata?.morphology) {
      best.morphology = cloneMorphology(parsed.metadata.morphology);
      best.morphGenes =
        parsed.metadata.morphGenes?.length === 6
          ? [...parsed.metadata.morphGenes]
          : encodeMorphologyToGenes(best.morphology);
    }
    this.proprioRms.copyFrom(proprioRms);
    this.contextRms.copyFrom(contextRms);
    this.config.freezeMotorDecoder = network.freezeMotorDecoder;
    this.statusNote = `Imported RL 2.0 checkpoint (${network.paramCount} params)`;
    this.emitChampion();
    this.emit();
  }

  public dispose(): void {
    this.isRunning = false;
    for (const w of this.rolloutWorkers) {
      w.terminate();
    }
    this.rolloutWorkers = [];
    if (this.learnerWorker) {
      this.learnerWorker.terminate();
      this.learnerWorker = null;
    }
    this.pendingRollout.clear();
    this.pendingLearner.clear();
  }
}
