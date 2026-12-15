// RL 2.0 AgentController wrapper exposing live 4-channel value decomposition,
// incoming danger probability, and 6 MoE motor expert activations for the Neural Mind Overlay.
// 100% headless TypeScript (zero React/DOM/Three imports).

import type { Action, AgentController, Observation } from '../../sim/types';
import { ActionAdapter, encodeFighterActionToRL } from '../actionAdapter';
import { SeededPRNG } from '../prng';
import type { EpisodicMajorEvent, EpisodicResetMode } from './episodicMemory';
import {
  DEFAULT_REWARD_WEIGHTS,
  encodeCoPlayers,
  ENTITY_TOKEN_DIM,
  FactoredObsEncoder,
  MAX_CO_PLAYERS,
  type RewardChannelWeights,
} from './factoredObs';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2PolicyJSON,
} from './network';
import { RunningMeanStd } from './normalizer';

export interface NeuralMindSnapshot {
  label: string;
  vPrize: number;
  vInjury: number;
  vDeath: number;
  vEnergy: number;
  vRestraint: number;
  yieldIntent: number;
  pDanger: number; // 0..1 probability of taking damage within 0.5s
  expertWeights: number[]; // length 6, sums to 1
  dominantExpert: number; // 0..5
  freezeMotorDecoder: boolean;
  simTime: number;
  episodicSlotsUsed?: number;
}

export interface RL2StepRecord {
  rawProprio: Float32Array;
  rawContext: Float32Array;
  normProprio: Float32Array;
  normContext: Float32Array;
  hPrev: Float32Array;
  wHatPrev: Float32Array;
  action: Float32Array;
  mu: Float32Array;
  logStd: Float32Array;
  logProb: number;
  values: Float32Array;
  pDanger: number;
  coPlayerTokens: Float32Array;
  coPlayerCount: number;
  scriptedTarget?: Float32Array;
}

export class RL2PolicyController implements AgentController {
  public readonly name: string;
  public readonly network: RL2ActorCritic;
  public readonly encoder: FactoredObsEncoder;
  public readonly adapter: ActionAdapter;
  public readonly proprioRms: RunningMeanStd;
  public readonly contextRms: RunningMeanStd;

  private label: string;
  private stochastic: boolean;
  private rng: SeededPRNG;
  private rewardWeights: RewardChannelWeights;
  private maxBoutSeconds: number;
  private afterblowActive = false;
  private prevStepReward = 0;
  private loopIndexNorm = 0;
  private loopsRemainingNorm = 0;
  private pendingMajorEvent: EpisodicMajorEvent | undefined = undefined;

  private rawProprioBuf: Float32Array;
  private rawContextBuf: Float32Array;
  private normProprioBuf: Float32Array;
  private normContextBuf: Float32Array;
  private coPlayerTokensBuf: Float32Array;
  private sampledActionBuf: Float32Array;

  private lastMind: NeuralMindSnapshot;
  private lastStepRecord: RL2StepRecord | null = null;
  private kickstartExpert: AgentController | null = null;
  private kickstartDaggerBeta = 0;
  private recordScriptedTargets = false;

  constructor(
    network: RL2ActorCritic,
    proprioRms?: RunningMeanStd,
    contextRms?: RunningMeanStd,
    options?: {
      name?: string;
      label?: string;
      smoothingAlpha?: number;
      fullBodyUnlock?: number;
      stochastic?: boolean;
      seed?: number;
      rewardWeights?: RewardChannelWeights;
      maxBoutSeconds?: number;
    },
  ) {
    this.network = network;
    this.encoder = new FactoredObsEncoder();
    const pDim = network.arch.proprioDim;
    const cDim = network.arch.contextDim;
    this.rawProprioBuf = new Float32Array(pDim);
    this.rawContextBuf = new Float32Array(cDim);
    this.normProprioBuf = new Float32Array(pDim);
    this.normContextBuf = new Float32Array(cDim);
    const maxEnt = network.arch.maxEntities ?? MAX_CO_PLAYERS;
    const eDim = network.arch.entityDim ?? ENTITY_TOKEN_DIM;
    this.coPlayerTokensBuf = new Float32Array(maxEnt * eDim);
    this.sampledActionBuf = new Float32Array(network.arch.actionDim ?? DEFAULT_RL2_ARCH.actionDim);
    this.proprioRms = proprioRms ?? new RunningMeanStd(pDim);
    this.contextRms = contextRms ?? new RunningMeanStd(cDim);
    this.adapter = new ActionAdapter(
      options?.smoothingAlpha ?? 0.65,
      options?.fullBodyUnlock ?? 1.0,
    );
    this.name = options?.name ?? 'RL 2.0 Policy';
    this.label = options?.label ?? 'RL 2.0 Champ';
    this.stochastic = options?.stochastic ?? false;
    this.rng = new SeededPRNG(options?.seed ?? 9001);
    this.rewardWeights = options?.rewardWeights
      ? { ...options.rewardWeights }
      : { ...DEFAULT_REWARD_WEIGHTS };
    this.maxBoutSeconds = options?.maxBoutSeconds ?? 6.0;

    this.lastMind = {
      label: this.label,
      vPrize: 0,
      vInjury: 0,
      vDeath: 0,
      vEnergy: 0,
      vRestraint: 0,
      yieldIntent: 0,
      pDanger: 0.15,
      expertWeights: Array.from({ length: network.arch.numExperts }, () => 1 / network.arch.numExperts),
      dominantExpert: 0,
      freezeMotorDecoder: network.freezeMotorDecoder,
      simTime: 0,
    };
  }

  public static fromJSON(
    json: RL2PolicyJSON,
    options?: {
      name?: string;
      label?: string;
      fullBodyUnlock?: number;
      stochastic?: boolean;
      seed?: number;
      rewardWeights?: RewardChannelWeights;
    },
  ): RL2PolicyController {
    const { network, proprioRms, contextRms } = RL2ActorCritic.fromJSON(json);
    return new RL2PolicyController(network, proprioRms, contextRms, {
      ...options,
      label: options?.label ?? json.metadata?.label ?? 'RL 2.0 Fighter',
    });
  }

  public setFullBodyUnlock(unlock: number): void {
    this.adapter.setFullBodyUnlock(unlock);
  }

  public setRewardWeights(rw: RewardChannelWeights): void {
    this.rewardWeights = { ...rw };
  }

  public setBoutContext(afterblowActive: boolean, maxBoutSeconds?: number): void {
    this.afterblowActive = afterblowActive;
    if (maxBoutSeconds !== undefined) {
      this.maxBoutSeconds = Math.max(1.0, maxBoutSeconds);
    }
  }

  public setLabel(label: string): void {
    this.label = label;
    this.lastMind.label = label;
  }

  public setStochastic(enabled: boolean, seed?: number): void {
    this.stochastic = enabled;
    if (seed !== undefined) {
      this.rng = new SeededPRNG(seed);
    }
  }

  public hotSwapWeights(
    params: Float32Array,
    proprioRms?: RunningMeanStd,
    contextRms?: RunningMeanStd,
    freezeMotorDecoder?: boolean,
  ): void {
    this.network.setParams(params);
    if (proprioRms) this.proprioRms.copyFrom(proprioRms);
    if (contextRms) this.contextRms.copyFrom(contextRms);
    if (freezeMotorDecoder !== undefined) {
      this.network.freezeMotorDecoder = freezeMotorDecoder;
      this.lastMind.freezeMotorDecoder = freezeMotorDecoder;
    }
  }

  public getLastActionEnergy(): number {
    return this.adapter.lastActionEnergy;
  }

  public getLastStepRecord(): RL2StepRecord | null {
    return this.lastStepRecord;
  }

  public getMindSnapshot(): NeuralMindSnapshot {
    return {
      ...this.lastMind,
      expertWeights: [...this.lastMind.expertWeights],
    };
  }

  public setMetaLoopContext(
    prevStepReward: number,
    loopIndex = 0,
    totalLoops = 1,
  ): void {
    this.prevStepReward = Number.isFinite(prevStepReward) ? prevStepReward : 0;
    if (totalLoops <= 1) {
      this.loopIndexNorm = 0;
      this.loopsRemainingNorm = 0;
    } else {
      const denom = Math.max(1, totalLoops - 1);
      const clampedIdx = Math.max(0, Math.min(totalLoops - 1, loopIndex));
      this.loopIndexNorm = clampedIdx / denom;
      this.loopsRemainingNorm = (totalLoops - 1 - clampedIdx) / denom;
    }
  }

  public notifyMajorEvent(ev: EpisodicMajorEvent): void {
    this.pendingMajorEvent = ev;
  }

  public configureKickstart(
    expert: AgentController | null,
    daggerBeta = 0,
    recordTargets = false,
  ): void {
    this.kickstartExpert = expert;
    this.kickstartDaggerBeta = Math.max(0, Math.min(1, daggerBeta));
    this.recordScriptedTargets = recordTargets;
  }

  public resetMemory(mode: EpisodicResetMode = 'episode', summaryVec?: ArrayLike<number>): void {
    this.network.resetMemory(mode, summaryVec);
    this.adapter.reset();
    this.kickstartExpert?.reset();
    this.lastStepRecord = null;
    this.pendingMajorEvent = undefined;
    if (mode === 'episode') {
      this.prevStepReward = 0;
      this.loopIndexNorm = 0;
      this.loopsRemainingNorm = 0;
    }
  }

  public reset(): void {
    this.resetMemory('episode');
  }

  public decide(obs: Observation, dt: number): Action {
    const boutTimeNorm = Math.min(1, Math.max(0, obs.timestamp / this.maxBoutSeconds));
    const { proprio: rawP, context: rawC } = this.encoder.encode(
      obs,
      this.adapter.getSmoothedSnapshot(),
      {
        boutTimeNorm,
        afterblowActive: this.afterblowActive ? 1 : 0,
        rewardWeights: this.rewardWeights,
        prevStepReward: this.prevStepReward,
        loopIndexNorm: this.loopIndexNorm,
        loopsRemainingNorm: this.loopsRemainingNorm,
      },
      this.rawProprioBuf,
      this.rawContextBuf,
    );

    const normP = this.proprioRms.normalize(rawP, this.normProprioBuf);
    const normC = this.contextRms.normalize(rawC, this.normContextBuf);
    const { tokens: coTokens, count: coCount } = encodeCoPlayers(
      obs,
      this.coPlayerTokensBuf,
      this.network.arch.maxEntities ?? MAX_CO_PLAYERS,
    );

    // Snapshot pre-step recurrent state before stepping
    const hPrev = new Float32Array(this.network.hState);
    const wHatPrev = new Float32Array(this.network.wHatState);

    const majorEv = this.pendingMajorEvent;
    this.pendingMajorEvent = undefined;
    const out = this.network.step(normP, normC, coTokens, coCount, majorEv);

    const aDim = this.network.arch.actionDim;
    let logProb = 0;
    const HALF_LOG_2PI = 0.9189385332046727;

    for (let i = 0; i < aDim; i++) {
      const mu = out.mu[i];
      const ls = out.logStd[i];
      const std = Math.exp(ls);
      let act = mu;
      if (this.stochastic) {
        act = mu + std * this.rng.nextGaussian();
      }
      this.sampledActionBuf[i] = act;
      const diff = (act - mu) / std;
      logProb += -0.5 * diff * diff - ls - HALF_LOG_2PI;
    }

    // Update live Neural Mind snapshot
    let domIdx = 0;
    let domVal = -1;
    const experts: number[] = new Array(out.wHat.length);
    for (let e = 0; e < out.wHat.length; e++) {
      const w = out.wHat[e];
      experts[e] = w;
      if (w > domVal) {
        domVal = w;
        domIdx = e;
      }
    }

    // Optional Scripted Kickstart expert query & DAgger blending
    let scriptedTarget: Float32Array | undefined;
    let actionToDecode: Float32Array = this.sampledActionBuf;
    if (
      this.kickstartExpert &&
      (this.recordScriptedTargets || this.kickstartDaggerBeta > 0)
    ) {
      const expertAction = this.kickstartExpert.decide(obs, dt);
      scriptedTarget = encodeFighterActionToRL(
        expertAction,
        obs,
        dt,
        this.adapter.fullBodyUnlock,
      );
      if (this.kickstartDaggerBeta > 0 && this.rng.next() < this.kickstartDaggerBeta) {
        actionToDecode = scriptedTarget;
        // Re-evaluate behavior logProb under executed DAgger action so PPO ratio stays consistent
        logProb = 0;
        for (let i = 0; i < aDim; i++) {
          const mu = out.mu[i];
          const ls = out.logStd[i];
          const std = Math.exp(ls);
          const act = scriptedTarget[i];
          this.sampledActionBuf[i] = act;
          const diff = (act - mu) / std;
          logProb += -0.5 * diff * diff - ls - HALF_LOG_2PI;
        }
      }
    }

    const action = this.adapter.decode(actionToDecode, obs, dt);
    action.intentLabel = this.label;

    this.lastMind = {
      label: this.label,
      vPrize: out.values[0] ?? 0,
      vInjury: out.values[1] ?? 0,
      vDeath: out.values[2] ?? 0,
      vEnergy: out.values[3] ?? 0,
      vRestraint: out.values[4] ?? 0,
      yieldIntent: action.yieldIntent ?? 0,
      pDanger: out.pDanger,
      expertWeights: experts,
      dominantExpert: domIdx,
      freezeMotorDecoder: this.network.freezeMotorDecoder,
      simTime: obs.timestamp,
      episodicSlotsUsed: this.network.episodicMemory.count,
    };

    if (this.stochastic) {
      this.lastStepRecord = {
        rawProprio: new Float32Array(rawP),
        rawContext: new Float32Array(rawC),
        normProprio: new Float32Array(normP),
        normContext: new Float32Array(normC),
        hPrev,
        wHatPrev,
        action: new Float32Array(this.sampledActionBuf),
        mu: new Float32Array(out.mu),
        logStd: new Float32Array(out.logStd),
        logProb,
        values: new Float32Array(out.values),
        pDanger: out.pDanger,
        coPlayerTokens: new Float32Array(coTokens),
        coPlayerCount: coCount,
        scriptedTarget,
      };
    }

    return action;
  }
}
