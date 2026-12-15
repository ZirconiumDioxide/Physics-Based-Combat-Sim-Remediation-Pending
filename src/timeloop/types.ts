// Milestone 4.6: Headless Time-Loop Core Data Model
// 100% headless TypeScript (zero React/DOM/Three.js imports)

import type { RL2PolicyJSON } from '../rl/v2/network';
import type {
  ArenaId,
  BioEconomicLedger,
  CombatEvent,
  ConflictLevelId,
  ConflictLevelSelection,
  FighterId,
  FighterSpawnSpec,
  MatchFormat,
  MorphologyPresetId,
  MorphologyProfile,
  PhysicsProfileId,
  RulesetId,
  TeamId,
  WeaponPresetId,
} from '../sim/types';
import type { CharacterProfile } from '../storage/db';

/** Alias matching Prompt 6 spec for simulation events stored on LoopResult */
export type SimEvent = CombatEvent;

/** Number of low-frequency control knots over [lockTime, maxDuration] */
export const LATENT_BIAS_KNOT_COUNT = 8;
/** Control dimensions per latent bias knot: [forward, strafe, crouch, attack, guard, expertBias] */
export const LATENT_BIAS_KNOT_DIMS = 6;
/** Total flat length of TimelinePlan.latentBiasKnots */
export const LATENT_BIAS_TOTAL_LEN = LATENT_BIAS_KNOT_COUNT * LATENT_BIAS_KNOT_DIMS;

export type CueType =
  | 'SIDESTEP_LEFT'
  | 'SIDESTEP_RIGHT'
  | 'DUCK_EVADE'
  | 'FEINT_BAIT'
  | 'COMMIT_STRIKE'
  | 'DEFENSIVE_GUARD'
  | 'SHOVE_PROP'
  | 'BLUFF_INTIMIDATE'
  | 'CONFLICT_SHIFT';

export const ALL_CUE_TYPES: readonly CueType[] = [
  'SIDESTEP_LEFT',
  'SIDESTEP_RIGHT',
  'DUCK_EVADE',
  'FEINT_BAIT',
  'COMMIT_STRIKE',
  'DEFENSIVE_GUARD',
  'SHOVE_PROP',
  'BLUFF_INTIMIDATE',
  'CONFLICT_SHIFT',
] as const;

export interface TimelineCue {
  id: string;
  startTime: number;
  duration: number;
  type: CueType;
  /** Cue strength in [0, 1] */
  intensity: number;
  /** Optional target co-player index for COMMIT_STRIKE / SHOVE_PROP / BLUFF_INTIMIDATE */
  targetIndex?: number;
  /** Temporary conflict level override when type === 'CONFLICT_SHIFT' */
  conflictOverride?: ConflictLevelId;
}

export interface TimelinePlan {
  seed: number;
  encounterId: string;
  maxDuration: number;
  /**
   * Determinism lock: both Web Worker loop search and live 3D Golden Run playback
   * MUST run with the exact same physicsProfile so trajectories never diverge.
   */
  physicsProfile: PhysicsProfileId;
  cues: TimelineCue[];
  /** Timestamp (seconds) before which lockedPrefixActions replay bit-identically */
  lockTime: number;
  /** Recorded 15D action vectors for bit-exact prefix playback (t < lockTime) */
  lockedPrefixActions?: Float32Array[];
  /** Low-frequency spline knots (LATENT_BIAS_KNOT_COUNT * LATENT_BIAS_KNOT_DIMS) over [lockTime, maxDuration] */
  latentBiasKnots?: Float32Array;
}

export type GhostEventMarker =
  | 'DEATH'
  | 'FRACTURE'
  | 'BLEED'
  | 'DISARM'
  | 'YIELD'
  | 'WIN';

/** Compact 15 Hz pose snapshot for the Protagonist (for Prompt 7 Failed Loop Ghost Renderer) */
export interface LoopGhostFrame {
  t: number;
  pelvisPos: [number, number, number];
  pelvisRot: [number, number, number, number];
  torsoPos: [number, number, number];
  headPos: [number, number, number];
  handLPos: [number, number, number];
  handRPos: [number, number, number];
  footLPos: [number, number, number];
  footRPos: [number, number, number];
  weaponTipPos?: [number, number, number];
  eventMarker?: GhostEventMarker;
}

/** Diegetic enemy tell progression unlocked across loops */
export interface EnemyTellState {
  enemyId: string;
  enemyName: string;
  deathsToEnemy: number;
  encountersWithEnemy: number;
  revealedMorphologyTraits: boolean;
  revealedConflictLevel: boolean;
  revealedNeuralMind: boolean;
  observedNotes: string[];
}

export interface LoopResult {
  loopNumber: number;
  seed: number;
  duration: number;
  survived: boolean;
  victory: boolean;
  enemiesNeutralized: number;
  enemiesYielded: number;
  friendlyFireHits: number;
  enemyTrips: number;
  fracturesSustained: number;
  damageTaken: number;
  bioLedger: BioEconomicLedger;
  loopScore: number;
  deathTime?: number;
  deathCause?: string;
  events: SimEvent[];
  ghostFrames: LoopGhostFrame[];
  actionTape: Float32Array[];
}

export type TimeLoopAdaptationMode = 'search_hybrid' | 'in_context_ada';

export interface TimeLoopSessionState {
  encounterId: string;
  seed: number;
  loopCount: number;
  mentalStrain: number;
  enableMentalStrain: boolean;
  adaptationMode: TimeLoopAdaptationMode;
  activePlan: TimelinePlan;
  bestResult?: LoopResult;
  ghostArchive: LoopResult[];
  enemyTells: Record<string, EnemyTellState>;
}

export type EncounterId =
  | 'tavern_misunderstanding'
  | 'protect_the_witness'
  | 'the_armored_giant'
  | 'overwhelming_odds';

export interface EncounterFighterBlueprint {
  id: FighterId;
  name: string;
  team: TeamId;
  role: 'protagonist' | 'ally' | 'enemy';
  loadout: WeaponPresetId;
  morphologyPreset: MorphologyPresetId;
  /** Optional morphology tweaks layered on top of preset (e.g. reactionDelayMs, boneFragility) */
  morphologyOverrides?: Partial<MorphologyProfile>;
  conflictLevel: ConflictLevelSelection;
  allowEscalation: boolean;
  /** Optional frozen neural brain (from CharacterProfile or public/brains/) */
  policyJSON?: RL2PolicyJSON;
  /** Deterministic scripted controller seed offset when no policyJSON is provided */
  scriptedSeedOffset: number;
}

export interface EncounterConfig {
  id: EncounterId;
  title: string;
  subtitle: string;
  description: string;
  matchFormat: MatchFormat;
  arenaId: ArenaId;
  rulesetId: RulesetId;
  friendlyFire: boolean;
  allowEscalation: boolean;
  maxDuration: number;
  defaultSeed: number;
  defaultPhysicsProfile: PhysicsProfileId;
  protagonistId: FighterId;
  fighters: EncounterFighterBlueprint[];
  /** Built-in FightSpawnSpecs resolved lazily with optional CharacterProfile overrides */
  suggestedCues?: TimelineCue[];
}

export type EncounterCharacterOverrides = Partial<Record<FighterId, CharacterProfile>>;

export interface LoopCandidateSummary {
  candidateIndex: number;
  loopScore: number;
  survived: boolean;
  victory: boolean;
  duration: number;
  enemiesNeutralized: number;
  enemiesYielded: number;
  friendlyFireHits: number;
  enemyTrips: number;
  damageTaken: number;
  deathTime?: number;
  deathCause?: string;
}

export interface LoopSearchResult {
  bestLoop: LoopResult;
  bestPlan: TimelinePlan;
  allSummaries: LoopCandidateSummary[];
  updatedGhostArchive: LoopResult[];
  updatedEnemyTells: Record<string, EnemyTellState>;
  loopsBurned: number;
  elapsedMs: number;
}

export interface AdAInContextResult {
  loops: LoopResult[];
  bestLoop: LoopResult;
  episodicSlotsPerLoop: number[];
  updatedGhostArchive: LoopResult[];
  updatedEnemyTells: Record<string, EnemyTellState>;
}

export interface ResolvedEncounterSim {
  encounter: EncounterConfig;
  roster: FighterSpawnSpec[];
  fighterPolicies: Partial<Record<FighterId, RL2PolicyJSON>>;
  fighterSeedOffsets: Record<string, number>;
}

/**
 * Diegetic Mental Strain curve:
 * - Returns 0 when disabled or deaths <= 10.
 * - Smoothly ramps from 0 -> 1 between 10 and 40 deaths.
 */
export function computeMentalStrain(deaths: number, enabled: boolean): number {
  if (!enabled || deaths <= 10) return 0;
  const t = (deaths - 10) / 30;
  return Math.max(0, Math.min(1, t));
}

export function cloneTimelineCue(cue: TimelineCue): TimelineCue {
  return {
    id: cue.id,
    startTime: cue.startTime,
    duration: cue.duration,
    type: cue.type,
    intensity: cue.intensity,
    targetIndex: cue.targetIndex,
    conflictOverride: cue.conflictOverride,
  };
}

export function cloneTimelinePlan(plan: TimelinePlan): TimelinePlan {
  return {
    seed: plan.seed,
    encounterId: plan.encounterId,
    maxDuration: plan.maxDuration,
    physicsProfile: plan.physicsProfile,
    cues: plan.cues.map(cloneTimelineCue),
    lockTime: plan.lockTime,
    lockedPrefixActions: plan.lockedPrefixActions
      ? plan.lockedPrefixActions.map((arr) => new Float32Array(arr))
      : undefined,
    latentBiasKnots: plan.latentBiasKnots
      ? new Float32Array(plan.latentBiasKnots)
      : undefined,
  };
}

export function createDefaultTimelinePlan(
  encounter: EncounterConfig,
  seed?: number,
  physicsProfile?: PhysicsProfileId,
): TimelinePlan {
  return {
    seed: seed ?? encounter.defaultSeed,
    encounterId: encounter.id,
    maxDuration: encounter.maxDuration,
    physicsProfile: physicsProfile ?? encounter.defaultPhysicsProfile,
    cues: [],
    lockTime: 0,
    lockedPrefixActions: undefined,
    latentBiasKnots: undefined,
  };
}

export function createInitialEnemyTells(
  encounter: EncounterConfig,
): Record<string, EnemyTellState> {
  const tells: Record<string, EnemyTellState> = {};
  for (const f of encounter.fighters) {
    if (f.role !== 'enemy') continue;
    tells[f.id] = {
      enemyId: f.id,
      enemyName: f.name,
      deathsToEnemy: 0,
      encountersWithEnemy: 0,
      revealedMorphologyTraits: false,
      revealedConflictLevel: false,
      revealedNeuralMind: false,
      observedNotes: [],
    };
  }
  return tells;
}

export function createInitialSessionState(
  encounter: EncounterConfig,
  options?: {
    seed?: number;
    physicsProfile?: PhysicsProfileId;
    enableMentalStrain?: boolean;
    adaptationMode?: TimeLoopAdaptationMode;
  },
): TimeLoopSessionState {
  const seed = options?.seed ?? encounter.defaultSeed;
  return {
    encounterId: encounter.id,
    seed,
    loopCount: 0,
    mentalStrain: 0,
    enableMentalStrain: options?.enableMentalStrain ?? false,
    adaptationMode: options?.adaptationMode ?? 'search_hybrid',
    activePlan: createDefaultTimelinePlan(
      encounter,
      seed,
      options?.physicsProfile ?? encounter.defaultPhysicsProfile,
    ),
    bestResult: undefined,
    ghostArchive: [],
    enemyTells: createInitialEnemyTells(encounter),
  };
}
