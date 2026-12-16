// AgentController wrapper for NeuralPolicy + 3 fixed Held-Out Evaluation Bots

import { ScriptedFighterController } from '../sim/controllers';
import { getWeaponSpec } from '../sim/equipment';
import { clamp } from '../sim/math';
import type { Action, AgentController, Observation } from '../sim/types';
import { ActionAdapter } from './actionAdapter';
import { NeuralPolicy } from './network';
import { ObsEncoder } from './obsEncoder';

export class NeuralPolicyController implements AgentController {
  public readonly name: string;
  public readonly policy: NeuralPolicy;
  public readonly encoder: ObsEncoder;
  public readonly adapter: ActionAdapter;
  private label: string;

  constructor(
    policy: NeuralPolicy,
    options?: {
      name?: string;
      label?: string;
      smoothingAlpha?: number;
      fullBodyUnlock?: number;
    },
  ) {
    this.policy = policy;
    this.encoder = new ObsEncoder();
    this.adapter = new ActionAdapter(
      options?.smoothingAlpha ?? 0.65,
      options?.fullBodyUnlock ?? 1.0,
    );
    this.name = options?.name ?? 'Neural Policy';
    this.label = options?.label ?? 'Evolved NN';
  }

  public setFullBodyUnlock(unlock: number): void {
    this.adapter.setFullBodyUnlock(unlock);
  }

  public getFullBodyUnlock(): number {
    return this.adapter.fullBodyUnlock;
  }

  public setWeights(params: Float32Array): void {
    this.policy.setParams(params);
  }

  public setLabel(label: string): void {
    this.label = label;
  }

  public getLastActionEnergy(): number {
    return this.adapter.lastActionEnergy;
  }

  public reset(): void {
    this.policy.resetHiddenState();
    this.adapter.reset();
  }

  public decide(obs: Observation, dt: number): Action {
    const vec = this.encoder.encode(obs);
    const raw = this.policy.forward(vec);
    const action = this.adapter.decode(raw, obs, dt);
    action.intentLabel = this.label;
    return action;
  }
}

export type HeldOutBotId = 'passive' | 'aggressive' | 'defensive';

/**
 * Held-Out Bot 1: Passive / Slow Sparring Target
 * Holds balanced guard and slowly adjusts spacing — ideal for Stage 1 warm-start & baseline Elo.
 */
export class PassiveSparringBot implements AgentController {
  public readonly name = 'Held-Out: Passive Target';
  private inner: ScriptedFighterController;

  constructor(seed = 7001) {
    this.inner = new ScriptedFighterController(seed, true);
  }

  public reset(): void {
    this.inner.reset();
  }

  public decide(obs: Observation, dt: number): Action {
    const base = this.inner.decide(obs, dt);
    // Gentle measure keeping without attacking
    const dx = obs.entities.opponentPelvisPos.x - obs.proprio.pelvisPos.x;
    const dz = obs.entities.opponentPelvisPos.z - obs.proprio.pelvisPos.z;
    const dist = Math.max(0.01, Math.hypot(dx, dz));
    const spec = getWeaponSpec(obs.weaponPreset);
    const desired = spec.optimalRange * 1.16;
    const speed = clamp((dist - desired) * 0.75, -0.5, 0.75);
    base.moveVelocityXZ = { x: (dx / dist) * speed, y: 0, z: (dz / dist) * speed };
    base.intentLabel = 'Passive Bot';
    return base;
  }
}

/**
 * Held-Out Bot 2: Aggressive Scripted Bot (fast pressure & frequent strikes).
 */
export class AggressiveEvaluationBot implements AgentController {
  public readonly name = 'Held-Out: Aggressive Bot';
  private inner: ScriptedFighterController;

  constructor(seed = 8002) {
    this.inner = new ScriptedFighterController(seed, false);
  }

  public reset(): void {
    this.inner.reset();
  }

  public decide(obs: Observation, dt: number): Action {
    // Advance decision timer slightly faster for aggressive tempo
    const act = this.inner.decide(obs, dt * 1.28);
    act.intentLabel = act.isAttacking ? `Aggro: ${act.intentLabel}` : 'Aggro Pressure';
    return act;
  }
}

/**
 * Held-Out Bot 3: Defensive Counter-Fencer Bot (strong parry priority & spacing).
 */
export class DefensiveEvaluationBot implements AgentController {
  public readonly name = 'Held-Out: Defensive Bot';
  private inner: ScriptedFighterController;

  constructor(seed = 9003) {
    this.inner = new ScriptedFighterController(seed, false);
  }

  public reset(): void {
    this.inner.reset();
  }

  public decide(obs: Observation, dt: number): Action {
    const act = this.inner.decide(obs, dt * 0.88);
    const dx = obs.entities.opponentPelvisPos.x - obs.proprio.pelvisPos.x;
    const dz = obs.entities.opponentPelvisPos.z - obs.proprio.pelvisPos.z;
    const dist = Math.max(0.01, Math.hypot(dx, dz));
    // Strong reactive defensive parry whenever visible opponent blade tip swings briskly inside 1.95m
    const oppWVel = obs.entities.opponentWeaponTipVel ?? obs.entities.opponentWeaponVel;
    const oppWSpeed = oppWVel ? Math.hypot(oppWVel.x, oppWVel.y, oppWVel.z) : 0;
    if (obs.entities.opponentVisible && oppWSpeed > 2.6 && dist < 1.95) {
      act.jointTargets = {
        ...act.jointTargets,
        shoulderR: { eulerXYZ: { x: -1.32, y: 0.48, z: 0.28 }, stiffness: 235 },
        elbowR: { eulerXYZ: { x: -0.78, y: 0, z: 0 }, stiffness: 175 },
        wristR: { eulerXYZ: { x: 0.2, y: 0.12, z: 0.68 }, stiffness: 145 },
      };
      act.moveVelocityXZ = {
        x: -(dx / dist) * 0.65,
        y: 0,
        z: -(dz / dist) * 0.65,
      };
      act.intentLabel = 'Defensive Parry';
      act.isAttacking = false;
      act.attackPhase = 'idle';
    }
    return act;
  }
}

export function createHeldOutBot(botId: HeldOutBotId, seed: number): AgentController {
  switch (botId) {
    case 'passive':
      return new PassiveSparringBot(seed);
    case 'aggressive':
      return new AggressiveEvaluationBot(seed);
    case 'defensive':
      return new DefensiveEvaluationBot(seed);
  }
}
