// Competence-Gated Auto-Curriculum Runner & Skill-Tier Milestone Emitter (Milestone 4.5)
// Accepts arbitrary target iteration budgets (250, 1000, 3000, 10000+) and progresses across:
//   1. Novice      — flat_duel, scripted warm-up, fullBodyUnlock 0.35 -> 0.75, high shaping
//   2. Adept       — PFSP + HoF, fullBodyUnlock 1.0, shaping decays 1.0 -> 0.15, PSI enabled
//   3. Veteran     — PLR expands across pillars, props, courtyard, ring-out, hidden conflicts, friction/shove perturbations
//   4. Grandmaster — full league polish + optional k=2..4 multi-loop Meta-RL trials
// Automatically emits immutable Skill-Tier CharacterProfile checkpoints at milestone percentages (10%, 30%, 60%, 100%).
// 100% headless TypeScript (zero React/DOM/Three.js imports).

import type { ConflictLevelSelection } from '../../sim/bioEconomics';
import { clamp } from '../../sim/math';
import {
  cloneMorphology,
  DEFAULT_MORPHOLOGY,
  MORPHOLOGY_PRESETS,
  type MorphologyProfile,
} from '../../sim/morphology';
import type { ArenaId, MatchFormat, WeaponPresetId } from '../../sim/types';
import type { CharacterProfile, SkillTier } from '../../storage/db';
import { fromLegacyElo, type Glicko2Rating } from '../glicko2';
import { SeededPRNG } from '../prng';
import type { RL2PolicyJSON } from './network';
import { PLRArchive, type PLRArchiveStats, type TaskSpec } from './plrCurriculum';

export type CurriculumStage = SkillTier;

export const CURRICULUM_STAGE_ORDER: readonly CurriculumStage[] = [
  'Novice',
  'Adept',
  'Veteran',
  'Grandmaster',
] as const;

export interface DomainRandomizeConfig {
  morphologies?: boolean;
  conflictLevels?: boolean;
  weapons?: boolean;
}

export interface AutoCurriculumConfig {
  /** Arbitrary training budget in DPPO iterations (e.g. 250, 1000, 3000, 10000). */
  targetIterations: number;
  /** Milestone percentages at which immutable Skill-Tier CharacterProfile checkpoints are emitted. */
  milestonePcts: number[];
  /** Enable k = 2..maxLoops multi-loop Meta-RL trials in Grandmaster stage. */
  metaLoopEnabled: boolean;
  /** Maximum trials per Meta-RL episode (default 4). */
  maxLoops: number;
  /** Character identity & loadout metadata for saved milestone checkpoints. */
  characterName: string;
  characterTitle?: string;
  baseLoadout: WeaponPresetId;
  baseMorphology: MorphologyProfile;
  baseConflictLevel: ConflictLevelSelection;
  allowEscalation: boolean;
  baseShapingWeight: number;
  /** Focus 100% of Novice-stage updates on Agent 0, then auto-fork into full PBT league. */
  fastStage1SingleAgent?: boolean;
  /** Scripted Kickstart horizon used to compute Stage-1 fallback fork deadline (kickstart + 80). */
  scriptedKickstartIters?: number;
  /** Optional multi-task generalist domain randomization (morphologies, conflict levels, weapons). */
  domainRandomize?: DomainRandomizeConfig;
  seed?: number;
}

export interface StageDirectives {
  stage: CurriculumStage;
  stageIndex: number;
  arenaPool: ArenaId[];
  fullBodyUnlock: number;
  shapingWeight: number;
  psiEnabled: boolean;
  /** Smooth probability [0..1] of sampling a hard PSI start (ramps across 100+ iters) */
  psiProbability: number;
  /** Smooth arena complexity ramp [0..1] across Veteran/Grandmaster */
  arenaComplexity: number;
  /** Cosine LR decay factor combined with collapse guardrail LR scaling */
  lrScale: number;
  /** KL target tightening factor (1.0 normal, tightened when collapse guardrail activates) */
  klTargetScale: number;
  usePFSP: boolean;
  hiddenConflictEnabled: boolean;
  perturbationsEnabled: boolean;
  numLoops: number;
  /** Stage-aware fast training bout duration cap (smoothly ramps 6.5s Novice -> 10-12s Adept+) */
  maxBoutSeconds: number;
  /** True while Novice Stage-1 should route 100% of rollouts to Agent 0 before PBT auto-fork */
  singleAgentStage1Active: boolean;
}

export interface IterationObservation {
  iteration: number;
  elo: number;
  glicko?: Glicko2Rating;
  winRateVsScripted: number; // [0..1]
  overallWinRate: number; // [0..1]
  meanTDRegret?: number;
  evaluatedTask?: TaskSpec;
  /** True while DAgger expert-action blending (beta > 0) is active during rollout collection. */
  daggerActive?: boolean;
}

export interface AutoCurriculumSnapshot {
  stage: CurriculumStage;
  stageIndex: number;
  currentIteration: number;
  targetIterations: number;
  progressPct: number;
  isComplete: boolean;
  metaLoopEnabled: boolean;
  stage1Forked: boolean;
  peakChampionElo: number;
  peakChampionIter: number;
  rollingElo: number;
  guardrailActivations: number;
  lrScale: number;
  klTargetScale: number;
  milestonesEmitted: SkillTier[];
  plrStats: PLRArchiveStats;
  directives: StageDirectives;
}

export const DEFAULT_AUTO_CURRICULUM_CONFIG: AutoCurriculumConfig = {
  targetIterations: 1000,
  milestonePcts: [0.1, 0.3, 0.6, 1.0],
  metaLoopEnabled: false,
  maxLoops: 4,
  characterName: 'Aegis Apprentice',
  characterTitle: 'Auto-Curriculum Trainee',
  baseLoadout: 'arming_sword',
  baseMorphology: cloneMorphology(DEFAULT_MORPHOLOGY),
  baseConflictLevel: 'lethal',
  allowEscalation: true,
  baseShapingWeight: 0.75,
  fastStage1SingleAgent: true,
  scriptedKickstartIters: 35,
  domainRandomize: { morphologies: false, conflictLevels: false, weapons: false },
  seed: 45001,
};

const VETERAN_ARENAS: ArenaId[] = [
  'flat_duel',
  'pillars_obstacles',
  'interactive_props',
  'courtyard_ambush',
  'elevated_ring',
];

const OPPONENT_LOADOUTS: WeaponPresetId[] = [
  'arming_sword',
  'longsword',
  'spear',
  'sword_buckler',
  'mace',
];

const OPPONENT_MORPH_KEYS = Object.keys(MORPHOLOGY_PRESETS) as Array<
  keyof typeof MORPHOLOGY_PRESETS
>;

const DOMAIN_RAND_CONFLICTS: ConflictLevelSelection[] = [
  'lethal',
  'no_quarter',
  'bloodlust',
  'combat_sport',
  'submission',
  'social_fight',
];

export function sampleDomainRandomizedOverrides(
  base: {
    redLoadout: WeaponPresetId;
    blueLoadout: WeaponPresetId;
    redMorphology?: MorphologyProfile;
    blueMorphology?: MorphologyProfile;
    redConflictLevel?: ConflictLevelSelection;
    blueConflictLevel?: ConflictLevelSelection;
  },
  domainRandomize: DomainRandomizeConfig | undefined,
  nextRand: () => number,
): {
  redLoadout: WeaponPresetId;
  blueLoadout: WeaponPresetId;
  redMorphology?: MorphologyProfile;
  blueMorphology?: MorphologyProfile;
  redConflictLevel?: ConflictLevelSelection;
  blueConflictLevel?: ConflictLevelSelection;
} {
  if (
    !domainRandomize ||
    (!domainRandomize.morphologies &&
      !domainRandomize.conflictLevels &&
      !domainRandomize.weapons)
  ) {
    return base;
  }

  let redLoadout = base.redLoadout;
  let blueLoadout = base.blueLoadout;
  let redMorphology = base.redMorphology;
  let blueMorphology = base.blueMorphology;
  let redConflictLevel = base.redConflictLevel;
  let blueConflictLevel = base.blueConflictLevel;

  if (domainRandomize.weapons) {
    redLoadout =
      OPPONENT_LOADOUTS[Math.floor(nextRand() * OPPONENT_LOADOUTS.length)] ??
      base.redLoadout;
    blueLoadout =
      OPPONENT_LOADOUTS[Math.floor(nextRand() * OPPONENT_LOADOUTS.length)] ??
      base.blueLoadout;
  }
  if (domainRandomize.morphologies) {
    const rKey =
      OPPONENT_MORPH_KEYS[Math.floor(nextRand() * OPPONENT_MORPH_KEYS.length)];
    const bKey =
      OPPONENT_MORPH_KEYS[Math.floor(nextRand() * OPPONENT_MORPH_KEYS.length)];
    redMorphology = cloneMorphology(
      MORPHOLOGY_PRESETS[rKey]?.profile ?? DEFAULT_MORPHOLOGY,
    );
    blueMorphology = cloneMorphology(
      MORPHOLOGY_PRESETS[bKey]?.profile ?? DEFAULT_MORPHOLOGY,
    );
  }
  if (domainRandomize.conflictLevels) {
    redConflictLevel =
      DOMAIN_RAND_CONFLICTS[
        Math.floor(nextRand() * DOMAIN_RAND_CONFLICTS.length)
      ] ?? 'lethal';
    blueConflictLevel =
      DOMAIN_RAND_CONFLICTS[
        Math.floor(nextRand() * DOMAIN_RAND_CONFLICTS.length)
      ] ?? 'lethal';
  }

  return {
    redLoadout,
    blueLoadout,
    redMorphology,
    blueMorphology,
    redConflictLevel,
    blueConflictLevel,
  };
}

export class AutoCurriculumRunner {
  public readonly config: AutoCurriculumConfig;
  public readonly plr: PLRArchive;

  private rng: SeededPRNG;
  private stageIdx = 0; // 0=Novice, 1=Adept, 2=Veteran, 3=Grandmaster
  private stageEnteredIter = 0;
  private currentIteration = 0;
  private lastElo = 1000;
  private rollingElo = 1000;
  private rollingEloInitialized = false;
  private rollingScriptedWinRate = 0;
  private rollingWinRateInitialized = false;
  public peakChampionElo = 1000;
  public peakChampionIter = 0;
  public peakChampionPolicy: RL2PolicyJSON | null = null;
  public guardrailActivations = 0;
  private guardrailLrScale = 1.0;
  private guardrailKlScale = 1.0;
  private lastGuardrailIter = -999;
  private restoresForCurrentPeak = 0;
  public stage1Forked = false;
  private emittedMilestoneIndices = new Set<number>();
  private emittedTiers: SkillTier[] = [];
  private taskCounter = 0;

  constructor(
    config?: Partial<AutoCurriculumConfig>,
    plrArchive?: PLRArchive,
  ) {
    this.config = {
      ...DEFAULT_AUTO_CURRICULUM_CONFIG,
      ...config,
      baseMorphology: cloneMorphology(
        config?.baseMorphology ?? DEFAULT_AUTO_CURRICULUM_CONFIG.baseMorphology,
      ),
      milestonePcts: config?.milestonePcts
        ? [...config.milestonePcts].sort((a, b) => a - b)
        : [...DEFAULT_AUTO_CURRICULUM_CONFIG.milestonePcts],
    };
    this.plr = plrArchive ?? new PLRArchive();
    this.rng = new SeededPRNG(this.config.seed ?? 45001);
  }

  public get stage(): CurriculumStage {
    return CURRICULUM_STAGE_ORDER[this.stageIdx];
  }

  public get stageIndex(): number {
    return this.stageIdx;
  }

  public get iteration(): number {
    return this.currentIteration;
  }

  public get isComplete(): boolean {
    return this.currentIteration >= Math.max(1, this.config.targetIterations);
  }

  public getProgressFraction(): number {
    return clamp(
      this.currentIteration / Math.max(1, this.config.targetIterations),
      0,
      1,
    );
  }

  private getTransitionWindowIters(): number {
    // Ramp smoothly over ~120 iterations on 1000+ iter budgets (scales gracefully for shorter budgets)
    return Math.max(15, Math.min(140, Math.round(this.config.targetIterations * 0.14)));
  }

  private getStageBlend(): number {
    const windowIters = this.getTransitionWindowIters();
    return clamp((this.currentIteration - this.stageEnteredIter) / windowIters, 0, 1);
  }

  public getCosineLrScale(): number {
    const prog = this.getProgressFraction();
    const minRatio = 0.15;
    const cosine = minRatio + (1 - minRatio) * 0.5 * (1 + Math.cos(Math.PI * prog));
    return clamp(cosine * this.guardrailLrScale, 0.05, 1.0);
  }

  public getKlTargetScale(): number {
    return this.guardrailKlScale;
  }

  /**
   * Computes smoothly ramped stage hyperparameters (fullBodyUnlock, shaping decay, PSI probability,
   * arena complexity, cosine LR decay + collapse guardrail scales, and multi-loop Meta-RL count).
   */
  public getDirectives(): StageDirectives {
    const prog = this.getProgressFraction();
    const stage = this.stage;
    const blend = this.getStageBlend();
    const lrScale = this.getCosineLrScale();
    const klTargetScale = this.guardrailKlScale;
    const singleAgentStage1Active =
      Boolean(this.config.fastStage1SingleAgent) &&
      this.stageIdx === 0 &&
      !this.stage1Forked;

    if (stage === 'Novice') {
      const localT = clamp(prog / 0.15, 0, 1);
      return {
        stage,
        stageIndex: 0,
        arenaPool: ['flat_duel'],
        fullBodyUnlock: 0.35 + 0.4 * localT, // 0.35 -> 0.75
        shapingWeight: this.config.baseShapingWeight * (1.0 - 0.15 * localT), // 1.0 -> 0.85
        psiEnabled: false,
        psiProbability: 0,
        arenaComplexity: 0,
        lrScale,
        klTargetScale,
        usePFSP: false,
        hiddenConflictEnabled: false,
        perturbationsEnabled: false,
        numLoops: 1,
        maxBoutSeconds: 6.5,
        singleAgentStage1Active,
      };
    }

    if (stage === 'Adept') {
      // Smoothly ramp fullBodyUnlock 0.75 -> 1.0, shaping 0.85 -> 0.25, PSI prob 0.0 -> 0.55, bout 6.5s -> 10.0s
      const localT = Math.max(blend, clamp((prog - 0.15) / 0.3, 0, 1));
      const shapingMult = 0.85 - 0.6 * localT; // 0.85 -> 0.25
      const psiProb = 0.05 + 0.5 * blend; // smooth ramp from 5% -> 55%
      return {
        stage,
        stageIndex: 1,
        arenaPool: ['flat_duel'],
        fullBodyUnlock: 0.75 + 0.25 * blend,
        shapingWeight: this.config.baseShapingWeight * shapingMult,
        psiEnabled: true,
        psiProbability: psiProb,
        arenaComplexity: 0,
        lrScale,
        klTargetScale,
        usePFSP: true,
        hiddenConflictEnabled: false,
        perturbationsEnabled: false,
        numLoops: 1,
        maxBoutSeconds: 10.0,
        singleAgentStage1Active: false,
      };
    }

    if (stage === 'Veteran') {
      // Progressively expand arena complexity across the transition window rather than a sudden 5-arena shock
      const unlockedCount = Math.min(
        VETERAN_ARENAS.length,
        2 + Math.floor(blend * (VETERAN_ARENAS.length - 1.5)),
      );
      const activeArenas = VETERAN_ARENAS.slice(0, unlockedCount);
      return {
        stage,
        stageIndex: 2,
        arenaPool: activeArenas,
        fullBodyUnlock: 1.0,
        shapingWeight: this.config.baseShapingWeight * (0.25 - 0.1 * blend), // 0.25 -> 0.15
        psiEnabled: true,
        psiProbability: 0.55 + 0.3 * blend, // 0.55 -> 0.85
        arenaComplexity: blend,
        lrScale,
        klTargetScale,
        usePFSP: true,
        hiddenConflictEnabled: blend >= 0.35,
        perturbationsEnabled: blend >= 0.25,
        numLoops: 1,
        maxBoutSeconds: 10.0 + 1.0 * blend,
        singleAgentStage1Active: false,
      };
    }

    // Grandmaster: full league polish + optional k = 2..maxLoops Meta-RL trials
    const maxL = Math.max(2, Math.min(4, Math.floor(this.config.maxLoops)));
    const numLoops = this.config.metaLoopEnabled
      ? 2 + Math.floor(this.rng.next() * (maxL - 1))
      : 1;
    return {
      stage: 'Grandmaster',
      stageIndex: 3,
      arenaPool: [...VETERAN_ARENAS],
      fullBodyUnlock: 1.0,
      shapingWeight: this.config.baseShapingWeight * (0.15 - 0.05 * blend), // 0.15 -> 0.10
      psiEnabled: true,
      psiProbability: 0.85 + 0.15 * blend, // 0.85 -> 1.0
      arenaComplexity: 1.0,
      lrScale,
      klTargetScale,
      usePFSP: true,
      hiddenConflictEnabled: true,
      perturbationsEnabled: true,
      numLoops,
      maxBoutSeconds: 11.0 + 1.0 * blend,
      singleAgentStage1Active: false,
    };
  }

  /**
   * Samples the next encounter TaskSpec via PLR (for Veteran/Grandmaster or warmed archives)
   * or stage-appropriate generator.
   */
  public sampleNextTask(): { mode: 'new' | 'replay'; task: TaskSpec } {
    const dir = this.getDirectives();
    const generate = (): TaskSpec => {
      this.taskCounter += 1;
      // Smoothly blend exotic arena sampling weight with arenaComplexity so flat_duel skills don't catastrophically forget
      const useFlatAnchor =
        this.stageIdx === 2 && this.rng.next() > 0.25 + 0.65 * dir.arenaComplexity;
      const arenaId = useFlatAnchor
        ? 'flat_duel'
        : dir.arenaPool[Math.floor(this.rng.next() * dir.arenaPool.length)] ?? 'flat_duel';
      const loadout =
        this.stageIdx === 0
          ? this.config.baseLoadout
          : OPPONENT_LOADOUTS[
              Math.floor(this.rng.next() * OPPONENT_LOADOUTS.length)
            ];
      const oppMorph =
        this.stageIdx >= 2
          ? cloneMorphology(
              MORPHOLOGY_PRESETS[
                OPPONENT_MORPH_KEYS[
                  Math.floor(this.rng.next() * OPPONENT_MORPH_KEYS.length)
                ]
              ]?.profile ?? DEFAULT_MORPHOLOGY,
            )
          : cloneMorphology(DEFAULT_MORPHOLOGY);
      const conflict: ConflictLevelSelection = dir.hiddenConflictEnabled
        ? 'hidden_random'
        : this.config.baseConflictLevel;
      const matchFormat: MatchFormat =
        this.stageIdx >= 2 && this.rng.next() < 0.25 * dir.arenaComplexity
          ? '1v2'
          : '1v1';

      return {
        id: `plr-${this.stage.toLowerCase()}-${this.taskCounter}`,
        seed: (this.taskCounter * 7919 + 1337) >>> 0,
        arenaId,
        matchFormat,
        opponentId: this.stageIdx === 0 ? 'scripted_bot' : `pfsp_opp_${this.taskCounter % 6}`,
        opponentLoadout: loadout,
        opponentMorphology: oppMorph,
        opponentConflictLevel: conflict,
        numLoops: dir.numLoops,
      };
    };

    return this.plr.sample(generate, () => this.rng.next());
  }

  /**
   * Ingests iteration telemetry, updates PLR regret, tracks Peak-Elo Champion & rolling Elo
   * collapse guardrail (>50 Elo drop below peak -> tighten KL / halve LR / request peak rollback),
   * advances competence-gated stages, and emits immutable Skill-Tier milestone checkpoints.
   */
  public recordIteration(
    obs: IterationObservation,
    buildPolicyJSON?: (tier: SkillTier) => RL2PolicyJSON,
  ): {
    stageChanged: boolean;
    newStage: CurriculumStage;
    autoForkTriggered: boolean;
    stabilizationTriggered: boolean;
    shouldRestorePeakWeights: boolean;
    criticWarmupIters: number;
    peakChampionElo: number;
    rollingElo: number;
    emittedCheckpoints: CharacterProfile[];
  } {
    this.currentIteration = Math.max(this.currentIteration, obs.iteration);
    const daggerActive = Boolean(obs.daggerActive);
    const glickoRd = obs.glicko?.rd;
    // When Glicko-2 RD is supplied, wait until RD <= 115 so provisional 1-iteration luck never poisons peaks or guardrails.
    const ratingReliable = !daggerActive && (glickoRd === undefined || glickoRd <= 115);

    if (!daggerActive) {
      this.lastElo = obs.elo;
      // Update rolling eval Elo EMA (smoothing 0.35 after first solo reading)
      if (!this.rollingEloInitialized) {
        this.rollingElo = obs.elo;
        this.rollingEloInitialized = true;
      } else {
        this.rollingElo = this.rollingElo * 0.65 + obs.elo * 0.35;
      }
      if (!this.rollingWinRateInitialized) {
        this.rollingScriptedWinRate = obs.winRateVsScripted;
        this.rollingWinRateInitialized = true;
      } else {
        this.rollingScriptedWinRate =
          this.rollingScriptedWinRate * 0.6 + obs.winRateVsScripted * 0.4;
      }
    }

    // Separate Peak-Elo Champion preservation (only for genuine post-DAgger, non-provisional ratings)
    if (ratingReliable && obs.elo > this.peakChampionElo) {
      this.peakChampionElo = obs.elo;
      this.peakChampionIter = this.currentIteration;
      this.restoresForCurrentPeak = 0;
      if (buildPolicyJSON) {
        this.peakChampionPolicy = buildPolicyJSON(this.stage);
      }
      // Gently relax guardrail dampening once policy surpasses previous peak
      this.guardrailKlScale = Math.min(1.0, this.guardrailKlScale * 1.05);
      this.guardrailLrScale = Math.min(1.0, this.guardrailLrScale * 1.1);
    }

    // Automatic Elo-Collapse Stabilization Guardrail:
    // Require a genuine post-DAgger peak AND both current Elo and rolling EMA to be >50 below peak
    // (prevents lagged-EMA false positives while climbing, and prevents infinite rollback loops).
    let stabilizationTriggered = false;
    let shouldRestorePeakWeights = false;
    let criticWarmupIters = 0;
    const eloDropFromPeak = this.peakChampionElo - this.rollingElo;
    const instantDropFromPeak = this.peakChampionElo - obs.elo;
    const guardrailCooldown = Math.min(40, 10 + this.guardrailActivations * 6);
    const kickstartHorizon = Math.max(0, this.config.scriptedKickstartIters ?? 35);
    if (
      ratingReliable &&
      this.currentIteration > kickstartHorizon &&
      this.peakChampionIter > 0 &&
      this.currentIteration > this.peakChampionIter &&
      eloDropFromPeak > 50 &&
      instantDropFromPeak > 50 &&
      this.currentIteration - this.lastGuardrailIter >= guardrailCooldown
    ) {
      if (this.restoresForCurrentPeak >= 2) {
        // Re-anchor peak baseline if two restores to the same snapshot could not hold
        // (e.g. opponent pool strengthened via PFSP), preventing an infinite rollback loop.
        this.peakChampionElo = Math.max(this.rollingElo, obs.elo);
        this.peakChampionIter = this.currentIteration;
        this.restoresForCurrentPeak = 0;
        this.guardrailLrScale = Math.min(1.0, Math.max(0.5, this.guardrailLrScale * 1.25));
      } else {
        stabilizationTriggered = true;
        shouldRestorePeakWeights = true;
        criticWarmupIters = 2;
        this.guardrailActivations += 1;
        this.restoresForCurrentPeak += 1;
        this.lastGuardrailIter = this.currentIteration;
        this.guardrailLrScale = Math.max(0.35, this.guardrailLrScale * 0.5);
        this.guardrailKlScale = Math.max(0.5, this.guardrailKlScale * 0.65);
        // Reset EMA baseline to peak after restoring peak weights so it requires fresh post-restore evidence.
        this.rollingElo = this.peakChampionElo;
      }
    }

    const prog = this.getProgressFraction();

    if (obs.evaluatedTask && obs.meanTDRegret !== undefined) {
      this.plr.recordEvaluation(obs.evaluatedTask, obs.meanTDRegret);
    }

    const prevStageIdx = this.stageIdx;
    let autoForkTriggered = false;

    // Competence-gated stage transitions (strictly at most one stage per iteration via else-if,
    // never triggered by DAgger-assisted rollouts or unverified provisional ratings).
    const forkIterFloor = (this.config.scriptedKickstartIters ?? 35) + 80;
    const minStageDwell = Math.min(
      8,
      Math.max(1, Math.floor(this.config.targetIterations * 0.02)),
    );
    const stageDwell = this.currentIteration - this.stageEnteredIter;

    if (this.stageIdx === 0) {
      const passedCompetence =
        !daggerActive &&
        stageDwell >= minStageDwell &&
        this.rollingScriptedWinRate >= 0.7 &&
        (glickoRd === undefined || glickoRd <= 125);
      const passedIterGate =
        !daggerActive && (this.currentIteration >= forkIterFloor || prog >= 0.15);
      if (passedCompetence || passedIterGate) {
        this.stageIdx = 1;
        this.stageEnteredIter = this.currentIteration;
        if (this.config.fastStage1SingleAgent && !this.stage1Forked) {
          this.stage1Forked = true;
          autoForkTriggered = true;
        }
      }
    } else if (this.stageIdx === 1) {
      const passedCompetence =
        !daggerActive &&
        stageDwell >= minStageDwell &&
        obs.elo >= 1120 &&
        obs.overallWinRate >= 0.55 &&
        (glickoRd === undefined || glickoRd <= 105);
      if (passedCompetence || prog >= 0.4) {
        this.stageIdx = 2;
        this.stageEnteredIter = this.currentIteration;
      }
    } else if (this.stageIdx === 2) {
      const passedCompetence =
        !daggerActive &&
        stageDwell >= minStageDwell &&
        obs.elo >= 1220 &&
        (glickoRd === undefined || glickoRd <= 95);
      if (passedCompetence || prog >= 0.72) {
        this.stageIdx = 3;
        this.stageEnteredIter = this.currentIteration;
      }
    }

    // Emit immutable Skill-Tier Character Checkpoints at configured milestone percentages
    const emittedCheckpoints: CharacterProfile[] = [];
    const tierByMilestoneIndex: SkillTier[] = [
      'Novice',
      'Adept',
      'Veteran',
      'Grandmaster',
    ];

    for (let m = 0; m < this.config.milestonePcts.length; m++) {
      if (this.emittedMilestoneIndices.has(m)) continue;
      const thresholdPct = this.config.milestonePcts[m];
      if (prog + 1e-9 >= thresholdPct) {
        this.emittedMilestoneIndices.add(m);
        const tier =
          tierByMilestoneIndex[Math.min(m, tierByMilestoneIndex.length - 1)];
        this.emittedTiers.push(tier);

        if (buildPolicyJSON) {
          const policyJSON = buildPolicyJSON(tier);
          const checkpointElo = Math.round(
            Math.max(this.lastElo, this.peakChampionElo),
          );
          const checkpointGlicko: Glicko2Rating = obs.glicko
            ? {
                ...obs.glicko,
                rating: Math.max(obs.glicko.rating, checkpointElo),
              }
            : fromLegacyElo(checkpointElo, Math.min(24, this.currentIteration));
          const checkpoint: CharacterProfile = {
            id: `char-${this.config.characterName.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-${tier.toLowerCase()}-i${this.currentIteration}-${Date.now()}`,
            name: `${this.config.characterName} (${tier})`,
            title: `${tier} · Gen ${this.currentIteration}`,
            morphology: cloneMorphology(this.config.baseMorphology),
            loadout: this.config.baseLoadout,
            conflictLevel: this.config.baseConflictLevel,
            allowEscalation: this.config.allowEscalation,
            skillTier: tier,
            iterationsTrained: this.currentIteration,
            elo: Math.round(checkpointGlicko.rating),
            glicko: checkpointGlicko,
            policyJSON,
            createdAt: Date.now(),
          };
          emittedCheckpoints.push(checkpoint);
        }
      }
    }

    return {
      stageChanged: this.stageIdx !== prevStageIdx,
      newStage: this.stage,
      autoForkTriggered,
      stabilizationTriggered,
      shouldRestorePeakWeights,
      criticWarmupIters,
      peakChampionElo: this.peakChampionElo,
      rollingElo: this.rollingElo,
      emittedCheckpoints,
    };
  }

  public getSnapshot(): AutoCurriculumSnapshot {
    return {
      stage: this.stage,
      stageIndex: this.stageIdx,
      currentIteration: this.currentIteration,
      targetIterations: this.config.targetIterations,
      progressPct: Math.round(this.getProgressFraction() * 1000) / 10,
      isComplete: this.isComplete,
      metaLoopEnabled: this.config.metaLoopEnabled,
      stage1Forked: this.stage1Forked,
      peakChampionElo: Math.round(this.peakChampionElo),
      peakChampionIter: this.peakChampionIter,
      rollingElo: Math.round(this.rollingElo),
      guardrailActivations: this.guardrailActivations,
      lrScale: this.getCosineLrScale(),
      klTargetScale: this.guardrailKlScale,
      milestonesEmitted: [...this.emittedTiers],
      plrStats: this.plr.getStats(),
      directives: this.getDirectives(),
    };
  }

  public reset(newTargetIterations?: number): void {
    if (newTargetIterations !== undefined && newTargetIterations > 0) {
      this.config.targetIterations = Math.floor(newTargetIterations);
    }
    this.stageIdx = 0;
    this.stageEnteredIter = 0;
    this.currentIteration = 0;
    this.lastElo = 1000;
    this.rollingElo = 1000;
    this.rollingEloInitialized = false;
    this.rollingScriptedWinRate = 0;
    this.rollingWinRateInitialized = false;
    this.peakChampionElo = 1000;
    this.peakChampionIter = 0;
    this.peakChampionPolicy = null;
    this.guardrailActivations = 0;
    this.guardrailLrScale = 1.0;
    this.guardrailKlScale = 1.0;
    this.lastGuardrailIter = -999;
    this.restoresForCurrentPeak = 0;
    this.stage1Forked = false;
    this.emittedMilestoneIndices.clear();
    this.emittedTiers = [];
    this.taskCounter = 0;
    this.plr.reset();
  }
}
