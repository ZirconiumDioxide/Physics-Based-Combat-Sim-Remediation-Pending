// Shared types & message protocol for multi-threaded Micro-RL Web Worker training,
// Asymmetric Co-Evolution, Terrain Curriculum, Perturbation Probes, Highlights, and Tournaments

import type { ConflictLevelSelection } from '../../sim/bioEconomics';
import type { ArenaId, MorphologyProfile, RulesetId, WeaponPresetId } from '../../sim/types';
import type { Glicko2Rating } from '../glicko2';
import type { HighlightReplayPacket } from '../highlights';
import type { HeldOutBotId } from '../policyController';
import type { PerturbationStressResult, ProbeSuiteResult } from '../probeTask';
import type { TournamentMatchResult, TournamentMatchTask } from './tournament';

export type CurriculumMode = 'auto' | 'warm_start' | 'league_self_play';

export type WatchLiveMode =
  | 'scripted_demo'
  | 'champ_vs_prev'
  | 'champ_vs_hof'
  | 'champ_vs_scripted'
  | 'champ_mirror'
  | 'co_evo_live';

export interface TrainerSimEnv {
  rulesetId: RulesetId;
  arenaId: ArenaId;
  redLoadout: WeaponPresetId;
  blueLoadout: WeaponPresetId;
  redMorphology?: MorphologyProfile;
  blueMorphology?: MorphologyProfile;
  redConflictLevel?: ConflictLevelSelection;
  blueConflictLevel?: ConflictLevelSelection;
  allowEscalation?: boolean;
}

export interface TrainerConfig {
  workerCount: number; // 1..8
  populationSize: number; // 8..48 (even for antithetic pairs)
  sigma: number; // 0.01..0.12
  learningRate: number; // default 0.015
  curriculumMode: CurriculumMode;
  shapingWeight: number; // 0..1.0 base shaping weight
  autoDecayShaping: boolean; // smoothly decays shaping as Elo rises
  episodeSeconds: number; // 2.2..4.5s simulated bout cap during training
  episodesPerCandidate: number; // 1..2
  coEvolutionEnabled: boolean; // simultaneous Red & Blue species optimization
  terrainCurriculumEnabled: boolean; // Flat -> Pillars -> Props -> Elevated Ring by Elo
  autoFullBodyUnlock: boolean; // Heess-style progressive lower-body/torso DoF ramp
  manualFullBodyUnlock: number; // 0..1 manual slider when autoFullBodyUnlock is false
  simEnv: TrainerSimEnv;
}

export type OpponentDescriptor =
  | { kind: 'held_out'; botId: HeldOutBotId; seed: number }
  | { kind: 'neural'; weights: Float32Array; label: string };

export interface WorkerEvalTask {
  taskId: number;
  side?: 'red' | 'blue';
  noiseSeed: number;
  sign: 1 | -1 | 0; // 0 => use explicitWeights directly (e.g., Elo benchmark)
  explicitWeights?: Float32Array;
  opponent: OpponentDescriptor;
  episodeSeeds: number[];
  maxSimSeconds?: number;
  collectGuardSamples: boolean;
  captureHighlight?: boolean;
}

export interface WorkerEvalBatchRequest {
  type: 'eval_batch';
  requestId: number;
  simEnv: TrainerSimEnv;
  baseWeights: Float32Array;
  blueBaseWeights?: Float32Array;
  sigma: number;
  maxSimSeconds: number;
  shapingWeight: number;
  fullBodyUnlock: number;
  generation: number;
  tasks: WorkerEvalTask[];
}

export interface WorkerProbeRequest {
  type: 'probe';
  requestId: number;
  simEnv: TrainerSimEnv;
  weights: Float32Array;
  fullBodyUnlock: number;
}

export interface WorkerRobustnessRequest {
  type: 'robustness';
  requestId: number;
  simEnv: TrainerSimEnv;
  weights: Float32Array;
  fullBodyUnlock: number;
}

export interface WorkerTournamentBatchRequest {
  type: 'tournament_batch';
  requestId: number;
  maxSimSeconds: number;
  tasks: TournamentMatchTask[];
}

export type WorkerRequest =
  | WorkerEvalBatchRequest
  | WorkerProbeRequest
  | WorkerRobustnessRequest
  | WorkerTournamentBatchRequest;

export interface WorkerTaskResult {
  taskId: number;
  side: 'red' | 'blue';
  totalReward: number;
  blueReward: number;
  win: number;
  loss: number;
  doubleHit: number;
  draw: number;
  ringOut: number;
  disarms: number;
  damageDealt: number;
  damageTaken: number;
  avgEdgeAlignment: number;
  edgeSampleCount: number;
  bladeBindSeconds: number;
  parryCount: number;
  avgDistance: number;
  simSteps: number;
  boutsRun: number;
  neutralHandPositions: Array<[number, number]>;
  bestHighlight?: HighlightReplayPacket | null;
}

export interface WorkerEvalBatchResponse {
  type: 'eval_batch_result';
  requestId: number;
  results: WorkerTaskResult[];
}

export interface WorkerProbeResponse {
  type: 'probe_result';
  requestId: number;
  result: ProbeSuiteResult;
}

export interface WorkerRobustnessResponse {
  type: 'robustness_result';
  requestId: number;
  result: PerturbationStressResult;
}

export interface WorkerTournamentBatchResponse {
  type: 'tournament_batch_result';
  requestId: number;
  results: TournamentMatchResult[];
}

export interface WorkerErrorResponse {
  type: 'error';
  requestId: number;
  message: string;
}

export type WorkerResponse =
  | WorkerEvalBatchResponse
  | WorkerProbeResponse
  | WorkerRobustnessResponse
  | WorkerTournamentBatchResponse
  | WorkerErrorResponse;

export interface HallOfFameEntry {
  id: string;
  generation: number;
  elo: number;
  weights: Float32Array;
  createdAt: number;
}

export interface GenerationMetrics {
  generation: number;
  elo: number;
  rd?: number;
  blueElo?: number;
  meanFitness: number;
  bestFitness: number;
  winRate: number; // 0..100
  lossRate: number; // 0..100
  doubleHitRate: number; // 0..100
  avgEdgeAlignment: number; // 0..100 (%)
  bladeBindsPerBout: number;
  avgDistance: number;
  shapingWeight: number;
  fullBodyUnlock: number;
  activeArenaId: ArenaId;
  activeStage: 'warm_start' | 'league_self_play';
  stepsPerSec: number;
  boutsPerSec: number;
  totalSimSteps: number;
  totalBouts: number;
}

export interface GuardHeatmapData {
  size: number;
  cells: number[]; // flattened size*size density values
  sampleCount: number;
}

export interface TrainerSnapshot {
  sessionId: string;
  isRunning: boolean;
  isProbing: boolean;
  isStressTesting: boolean;
  isRunningTournament: boolean;
  generation: number;
  championElo: number;
  championGlicko?: Glicko2Rating;
  bestElo: number;
  blueChampionElo: number;
  blueChampionGlicko?: Glicko2Rating;
  blueBestElo: number;
  paramCount: number;
  activeStage: 'warm_start' | 'league_self_play';
  activeTerrainStage: ArenaId;
  effectiveShapingWeight: number;
  effectiveFullBodyUnlock: number;
  stepsPerSec: number;
  boutsPerSec: number;
  totalSimSteps: number;
  totalBouts: number;
  hofCount: number;
  blueHofCount: number;
  highlightsCount: number;
  lastAutoSaveGen: number;
  config: TrainerConfig;
  history: GenerationMetrics[];
  heatmap: GuardHeatmapData;
  lastProbeResult: ProbeSuiteResult | null;
  lastStressResult: PerturbationStressResult | null;
  statusNote: string;
  lastError: string | null;
}
