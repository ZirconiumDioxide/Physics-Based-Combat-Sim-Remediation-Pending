// Typed message protocol for RL 2.0 Distributed Rollout Workers & Off-Main-Thread Learner Worker
// Pure headless TypeScript (zero React/DOM/Three imports).

import type { PhysicsProfileId } from '../../sim/types';
import type { HighlightReplayPacket } from '../highlights';
import type { PerturbationStressResult, ProbeSuiteResult } from '../probeTask';
import type { TournamentMatchResult, TournamentMatchTask } from '../trainer/tournament';
import type { TrainerSimEnv } from '../trainer/types';
import type { RewardChannelWeights } from './factoredObs';
import type { RL2PolicyJSON } from './network';
import type { RunningMeanStdJSON } from './normalizer';
import type { PPOHyperparams, PPOUpdateStats, RolloutTrajectory } from './ppo';
import type { PSIScenarioId } from './psiSampler';
import type {
  OpponentEpisodeOutcome,
  PSIEpisodeOutcome,
  RL2OpponentSpec,
} from './rolloutCollector';

// =============================================================================
// ROLLOUT WORKER PROTOCOL
// =============================================================================

export interface RolloutCollectRequest {
  type: 'collect_rollout';
  requestId: number;
  simEnv: TrainerSimEnv;
  policyParams: Float32Array;
  proprioRms: RunningMeanStdJSON;
  contextRms: RunningMeanStdJSON;
  rewardWeights: RewardChannelWeights;
  opponents: RL2OpponentSpec[];
  scenarios: PSIScenarioId[];
  targetControlSteps: number;
  maxSimSeconds: number;
  shapingWeight: number;
  fullBodyUnlock: number;
  generation: number;
  seed: number;
  captureHighlight: boolean;
  collectGuardSamples: boolean;
  numLoops?: number;
  physicsProfile?: PhysicsProfileId;
  recordScriptedTargets?: boolean;
  daggerBeta?: number;
}

export interface RL2ProbeRequest {
  type: 'rl2_probe';
  requestId: number;
  simEnv: TrainerSimEnv;
  policyJson: RL2PolicyJSON;
  fullBodyUnlock: number;
}

export interface RL2RobustnessRequest {
  type: 'rl2_robustness';
  requestId: number;
  simEnv: TrainerSimEnv;
  policyJson: RL2PolicyJSON;
  fullBodyUnlock: number;
}

export interface RL2TournamentBatchRequest {
  type: 'rl2_tournament_batch';
  requestId: number;
  maxSimSeconds: number;
  tasks: TournamentMatchTask[];
}

export type RolloutWorkerRequest =
  | RolloutCollectRequest
  | RL2ProbeRequest
  | RL2RobustnessRequest
  | RL2TournamentBatchRequest;

export interface RolloutCollectResponse {
  type: 'rollout_result';
  requestId: number;
  trajectory: RolloutTrajectory;
  proprioRmsDelta: RunningMeanStdJSON;
  contextRmsDelta: RunningMeanStdJSON;
  episodesCompleted: number;
  simSteps: number;
  wins: number;
  losses: number;
  doubleHits: number;
  draws: number;
  meanEpisodeReward: number;
  bestEpisodeReward: number;
  edgeAlignSum: number;
  edgeSampleCount: number;
  bladeBindSeconds: number;
  avgDistanceSum: number;
  distanceSamples: number;
  meanTDRegret: number;
  psiOutcomes: PSIEpisodeOutcome[];
  opponentOutcomes: OpponentEpisodeOutcome[];
  neutralHandPositions: Array<[number, number]>;
  bestHighlight: HighlightReplayPacket | null;
}

export interface RL2ProbeResponse {
  type: 'rl2_probe_result';
  requestId: number;
  result: ProbeSuiteResult;
}

export interface RL2RobustnessResponse {
  type: 'rl2_robustness_result';
  requestId: number;
  result: PerturbationStressResult;
}

export interface RL2TournamentBatchResponse {
  type: 'rl2_tournament_batch_result';
  requestId: number;
  results: TournamentMatchResult[];
}

export interface WorkerErrorMsg {
  type: 'error';
  requestId: number;
  message: string;
}

export type RolloutWorkerResponse =
  | RolloutCollectResponse
  | RL2ProbeResponse
  | RL2RobustnessResponse
  | RL2TournamentBatchResponse
  | WorkerErrorMsg;

// =============================================================================
// LEARNER WORKER PROTOCOL
// =============================================================================

export interface LearnerPPOUpdateRequest {
  type: 'ppo_update';
  requestId: number;
  agentId: number;
  params: Float32Array;
  trajectory: RolloutTrajectory;
  rewardWeights: RewardChannelWeights;
  hyperparams: Partial<PPOHyperparams>;
  freezeMotorDecoder: boolean;
  klCoef?: number;
  teacherId?: string | null;
  teacherPolicyJson?: RL2PolicyJSON | null;
  distillCoef?: number;
  distillDecayIters?: number;
  currentIteration?: number;
  scriptedKickstartIters?: number;
  kickstartWeight?: number;
}

export interface LearnerCloneAgentRequest {
  type: 'clone_agent';
  requestId: number;
  sourceAgentId: number;
  targetAgentId: number;
  params: Float32Array;
  klCoef: number;
}

export interface LearnerResetRequest {
  type: 'reset_all';
  requestId: number;
}

export type LearnerWorkerRequest =
  | LearnerPPOUpdateRequest
  | LearnerCloneAgentRequest
  | LearnerResetRequest;

export interface LearnerPPOUpdateResponse {
  type: 'ppo_update_result';
  requestId: number;
  agentId: number;
  updatedParams: Float32Array;
  stats: PPOUpdateStats;
}

export interface LearnerAckResponse {
  type: 'ack';
  requestId: number;
}

export type LearnerWorkerResponse =
  | LearnerPPOUpdateResponse
  | LearnerAckResponse
  | WorkerErrorMsg;
