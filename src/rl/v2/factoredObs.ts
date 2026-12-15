// Factored Observation Encoder for RL 2.0 (Heess et al. 2017 Fig. 2 & Won et al. 2021)
// Splits Observation into:
//   1. proprioVec (46 dims): Immediate own body, joints, weapon grip, smoothed action, & morphology/integrity slots
//   2. contextVec (48 dims): Delayed opponent state + relative scale cues, ZERO-DELAY blade-bind forces (Fühlen), terrain, arena/prop, bout state & active reward weights
// 100% headless TypeScript (zero React/DOM/Three imports).

import type { Observation, Vec3 } from '../../sim/types';
import { MOTOR_ACTION_DIM } from '../actionAdapter';
import { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS } from './entityAttention';

export const PROPRIO_DIM = 51;
export const CONTEXT_DIM = 54;
export { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS };

export interface RewardChannelWeights {
  prize: number;
  injury: number;
  death: number;
  energy: number;
  restraint?: number;
}

export const DEFAULT_REWARD_WEIGHTS: RewardChannelWeights = {
  prize: 1.0,
  injury: 1.0,
  death: 1.0,
  energy: 0.25,
  restraint: 1.0,
};

export interface FactoredObsContextExtras {
  /** Normalized bout timer in [0, 1] (0 = start, 1 = max bout cap) */
  boutTimeNorm?: number;
  /** Whether an afterblow window is currently open (0 or 1) */
  afterblowActive?: number;
  /** Active multi-objective reward weights [wPrize, wInjury, wDeath, wEnergy] */
  rewardWeights?: RewardChannelWeights;
  /** Optional morphology/limb-integrity overrides for Milestones 4.1-4.4 (6 slots) */
  morphologyIntegrity?: [number, number, number, number, number, number];
  /** Meta-RL conditioning (Milestone 4.5): previous step scalar reward (0 during standard single-trial bouts) */
  prevStepReward?: number;
  /** Meta-RL conditioning (Milestone 4.5): normalized current trial/loop index in [0, 1] */
  loopIndexNorm?: number;
  /** Meta-RL conditioning (Milestone 4.5): normalized remaining trials/loops in [0, 1] */
  loopsRemainingNorm?: number;
}

export interface FactoredObsBuffers {
  proprio: Float32Array;
  context: Float32Array;
}

function clampVal(x: number, limit = 5.0): number {
  if (!Number.isFinite(x)) return 0;
  return x < -limit ? -limit : x > limit ? limit : x;
}

function toHeadingLocal(v: Vec3, sinYaw: number, cosYaw: number): [number, number, number] {
  const localX = v.x * cosYaw - v.z * sinYaw;
  const localZ = v.x * sinYaw + v.z * cosYaw;
  return [localX, v.y, localZ];
}

export class FactoredObsEncoder {
  public readonly proprioDim = PROPRIO_DIM;
  public readonly contextDim = CONTEXT_DIM;

  private proprioBuf = new Float32Array(PROPRIO_DIM);
  private contextBuf = new Float32Array(CONTEXT_DIM);

  /**
   * Encodes an Observation into factored `proprio` (46 dims) and `context` (45 dims) Float32Arrays.
   * Reuses internal buffers unless `outProprio` / `outContext` are supplied (zero GC churn).
   */
  public encode(
    obs: Observation,
    smoothedAction?: Float32Array,
    extras?: FactoredObsContextExtras,
    outProprio?: Float32Array,
    outContext?: Float32Array,
  ): FactoredObsBuffers {
    const pDst = outProprio ?? this.proprioBuf;
    const cDst = outContext ?? this.contextBuf;

    const p = obs.proprio;
    const e = obs.entities;
    const sinY = Math.sin(p.facingYaw);
    const cosY = Math.cos(p.facingYaw);

    // =========================================================================
    // 1. PROPRIOCEPTIVE STREAM (46 dims — zero visual delay!)
    // =========================================================================
    let pi = 0;

    // 0..1: Pelvis height relative to arena floor & torso uprightness
    pDst[pi++] = clampVal((p.pelvisPos.y - obs.arenaBounds.floorY - 0.96) * 2.0, 2.0);
    pDst[pi++] = clampVal(p.torsoUpY, 1.5);

    // 2..4: Pelvis linear velocity in heading frame
    const [vx, vy, vz] = toHeadingLocal(p.pelvisVel, sinY, cosY);
    pDst[pi++] = clampVal(vx / 3.5, 2.5);
    pDst[pi++] = clampVal(vy / 3.5, 2.5);
    pDst[pi++] = clampVal(vz / 3.5, 2.5);

    // 5..10: Consciousness, ATP-PCr burst reserve, stagger, grounded feet, weapon & offhand presence
    const bioObs = p.bioenergetics;
    pDst[pi++] = clampVal((p.consciousness ?? 1.0) * 2 - 1, 1.0);
    pDst[pi++] = clampVal((bioObs?.atpPcrFraction ?? 1.0) * 2 - 1, 1.0);
    pDst[pi++] = clampVal(p.staggerRemaining * 2.0, 2.0);
    pDst[pi++] = clampVal(p.groundedFeet * 0.5, 1.0);
    pDst[pi++] = p.hasPrimaryWeapon ? 1 : -1;
    pDst[pi++] = p.hasOffhandItem ? 1 : -1;

    // 11..16: Own weapon relative position & velocity in heading frame
    if (p.weaponPos) {
      const [wx, wy, wz] = toHeadingLocal(
        {
          x: p.weaponPos.x - p.pelvisPos.x,
          y: p.weaponPos.y - p.pelvisPos.y,
          z: p.weaponPos.z - p.pelvisPos.z,
        },
        sinY,
        cosY,
      );
      pDst[pi++] = clampVal(wx / 1.2, 2.0);
      pDst[pi++] = clampVal(wy / 1.2, 2.0);
      pDst[pi++] = clampVal(wz / 1.2, 2.0);
    } else {
      pDst[pi++] = 0;
      pDst[pi++] = 0;
      pDst[pi++] = 0;
    }

    if (p.weaponVel) {
      const [wvx, wvy, wvz] = toHeadingLocal(p.weaponVel, sinY, cosY);
      pDst[pi++] = clampVal(wvx / 8.0, 2.5);
      pDst[pi++] = clampVal(wvy / 8.0, 2.5);
      pDst[pi++] = clampVal(wvz / 8.0, 2.5);
    } else {
      pDst[pi++] = 0;
      pDst[pi++] = 0;
      pDst[pi++] = 0;
    }

    // 17..25: Own joint angles (dominant & off-hand arm chains)
    const shR = p.jointAngles.shoulderR;
    const elR = p.jointAngles.elbowR;
    const wrR = p.jointAngles.wristR;
    const shL = p.jointAngles.shoulderL;
    const elL = p.jointAngles.elbowL;
    pDst[pi++] = clampVal((shR?.x ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((shR?.y ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((shR?.z ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((elR?.x ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((wrR?.x ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((wrR?.z ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((shL?.x ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((shL?.y ?? 0) / Math.PI, 1.5);
    pDst[pi++] = clampVal((elL?.x ?? 0) / Math.PI, 1.5);

    // 26..39: Previous smoothed motor action (14 dims; keeps PROPRIO_DIM=51 aligned)
    for (let a = 0; a < MOTOR_ACTION_DIM; a++) {
      pDst[pi++] = smoothedAction ? clampVal(smoothedAction[a], 1.0) : 0;
    }

    // 40..45: Morphology & arm-integrity slots (6 dims, Milestones 4.1-4.2)
    // [heightDelta, armLengthDelta, massRatioDelta, vo2MaxDelta, rightArmIntegrity, leftArmIntegrity]
    const physObs = p.physiology;
    const armRInt = clampVal(physObs?.armRIntegrity ?? 1.0, 1.5);
    const armLInt = clampVal(physObs?.armLIntegrity ?? 1.0, 1.5);
    const morphOverride = extras?.morphologyIntegrity;
    if (morphOverride) {
      for (let m = 0; m < 6; m++) {
        pDst[pi++] = clampVal(morphOverride[m], 2.5);
      }
    } else if (p.morphology) {
      pDst[pi++] = clampVal(p.morphology.heightScale - 1.0, 2.0);
      pDst[pi++] = clampVal(p.morphology.armLengthScale - 1.0, 2.0);
      pDst[pi++] = clampVal(p.morphology.massRatio - 1.0, 2.5);
      pDst[pi++] = clampVal((p.morphology.vo2Max - 48) / 25, 2.0);
      pDst[pi++] = armRInt;
      pDst[pi++] = armLInt;
    } else {
      pDst[pi++] = 0; // heightScale - 1
      pDst[pi++] = 0; // armLengthScale - 1
      pDst[pi++] = 0; // massRatio - 1
      pDst[pi++] = 0; // vo2Max delta
      pDst[pi++] = armRInt;
      pDst[pi++] = armLInt;
    }

    // 46..50: Extended live physiology & bioenergetics cues
    // [minLegIntegrity, bloodFraction, bleedNorm + acidosis, max(stress, MET/20), cnsShock]
    // Only written when destination buffer supports >= 51 dims (preserves 46-dim M4.0/M4.1 buffers)
    if (pDst.length >= 51) {
      const bleedNorm = (physObs?.bleedRateMlPerSec ?? 0) / 50.0;
      const acidosis = bioObs?.acidosisFraction ?? 0;
      const metNorm = bioObs?.instantMetNorm ?? 0.06;
      pDst[pi++] = clampVal(physObs?.minLegIntegrity ?? 1.0, 1.5);
      pDst[pi++] = clampVal(physObs?.bloodFraction ?? 1.0, 1.5);
      pDst[pi++] = clampVal(bleedNorm + acidosis, 3.0);
      pDst[pi++] = clampVal(Math.max(physObs?.stress ?? 0, metNorm), 1.5);
      pDst[pi++] = clampVal(Math.max(physObs?.cnsShock ?? 0, physObs?.concussed ?? 0), 1.5);
    }

    while (pi < pDst.length) {
      pDst[pi++] = 0;
    }

    // =========================================================================
    // 2. CONTEXT / EXTEROCEPTIVE STREAM (48 dims; backward-compatible with 45-dim M4.0 buffers)
    // =========================================================================
    let ci = 0;

    // 0..5: Delayed opponent relative position, range, and bearing
    const [ox, oy, oz] = toHeadingLocal(
      {
        x: e.opponentPelvisPos.x - p.pelvisPos.x,
        y: e.opponentPelvisPos.y - p.pelvisPos.y,
        z: e.opponentPelvisPos.z - p.pelvisPos.z,
      },
      sinY,
      cosY,
    );
    const oppDist = Math.hypot(ox, oz);
    const relAngle = Math.atan2(ox, oz);
    cDst[ci++] = clampVal(ox / 4.0, 2.5);
    cDst[ci++] = clampVal(oy / 1.5, 2.5);
    cDst[ci++] = clampVal(oz / 4.0, 2.5);
    cDst[ci++] = clampVal((oppDist - 1.4) / 2.5, 2.5);
    cDst[ci++] = Math.sin(relAngle);
    cDst[ci++] = Math.cos(relAngle);

    // 6..8: Delayed opponent relative velocity
    const [ovx, ovy, ovz] = toHeadingLocal(e.opponentPelvisVel, sinY, cosY);
    cDst[ci++] = clampVal(ovx / 3.5, 2.5);
    cDst[ci++] = clampVal(ovy / 3.5, 2.5);
    cDst[ci++] = clampVal(ovz / 3.5, 2.5);

    // 9..14: Delayed opponent weapon position & velocity in heading frame
    if (e.opponentWeaponPos) {
      const [owx, owy, owz] = toHeadingLocal(
        {
          x: e.opponentWeaponPos.x - p.pelvisPos.x,
          y: e.opponentWeaponPos.y - p.pelvisPos.y,
          z: e.opponentWeaponPos.z - p.pelvisPos.z,
        },
        sinY,
        cosY,
      );
      cDst[ci++] = clampVal(owx / 2.5, 2.5);
      cDst[ci++] = clampVal(owy / 1.8, 2.5);
      cDst[ci++] = clampVal(owz / 2.5, 2.5);
    } else {
      cDst[ci++] = 0;
      cDst[ci++] = 0;
      cDst[ci++] = 0;
    }

    if (e.opponentWeaponVel) {
      const [owvx, owvy, owvz] = toHeadingLocal(e.opponentWeaponVel, sinY, cosY);
      cDst[ci++] = clampVal(owvx / 10.0, 2.5);
      cDst[ci++] = clampVal(owvy / 10.0, 2.5);
      cDst[ci++] = clampVal(owvz / 10.0, 2.5);
    } else {
      cDst[ci++] = 0;
      cDst[ci++] = 0;
      cDst[ci++] = 0;
    }

    // 15..19: Delayed opponent guard/attack posture & head height
    cDst[ci++] = e.opponentIsAttacking ? 1 : -1;
    cDst[ci++] = e.opponentAttackPhase === 'windup' ? 1 : 0;
    cDst[ci++] = e.opponentAttackPhase === 'active' ? 1 : 0;
    cDst[ci++] = e.opponentAlive ? 1 : -1;
    cDst[ci++] = clampVal((e.opponentHeadPos.y - obs.arenaBounds.floorY - 1.6) * 2.0, 2.0);

    // 20..23: IMMEDIATE (ZERO-DELAY) tactile blade-bind contact forces (Fühlen!)
    const [fx, fy, fz] = toHeadingLocal(p.bladeContactForce, sinY, cosY);
    cDst[ci++] = clampVal(fx / 250, 2.0);
    cDst[ci++] = clampVal(fy / 250, 2.0);
    cDst[ci++] = clampVal(fz / 250, 2.0);
    cDst[ci++] = Math.tanh(p.bladeContactMagnitude / 220);

    // 24..32: Compact 3x3 local terrain heightmap
    const hm = obs.terrainHeightmap;
    const baseFloor = obs.arenaBounds.floorY;
    const sampleCoords = [1, 4, 7];
    for (const gz of sampleCoords) {
      for (const gx of sampleCoords) {
        const idx = gz * hm.gridSize + gx;
        const h = hm.heights[idx] ?? baseFloor;
        cDst[ci++] = clampVal((h - baseFloor) / 1.2, 2.0);
      }
    }

    // 33..38: Arena edge margins, center bearing, nearest dynamic prop XZ
    const hw = Math.max(1, obs.arenaBounds.halfWidth);
    const hd = Math.max(1, obs.arenaBounds.halfDepth);
    cDst[ci++] = clampVal(((hw - Math.abs(p.pelvisPos.x)) / hw) * 2 - 1, 1.5);
    cDst[ci++] = clampVal(((hd - Math.abs(p.pelvisPos.z)) / hd) * 2 - 1, 1.5);

    const [cx, , cz] = toHeadingLocal(
      { x: -p.pelvisPos.x, y: 0, z: -p.pelvisPos.z },
      sinY,
      cosY,
    );
    cDst[ci++] = clampVal(cx / hw, 1.5);
    cDst[ci++] = clampVal(cz / hd, 1.5);

    let nearX = 0;
    let nearZ = 0;
    let bestDistSq = 9.0;
    for (const prop of e.nearbyProps) {
      const dx = prop.pos.x - p.pelvisPos.x;
      const dz = prop.pos.z - p.pelvisPos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        const [px, , pz] = toHeadingLocal({ x: dx, y: 0, z: dz }, sinY, cosY);
        nearX = px / 3.0;
        nearZ = pz / 3.0;
      }
    }
    cDst[ci++] = clampVal(nearX, 1.5);
    cDst[ci++] = clampVal(nearZ, 1.5);

    // 39..40: Bout timer & afterblow status
    cDst[ci++] = clampVal((extras?.boutTimeNorm ?? 0) * 2 - 1, 1.0);
    cDst[ci++] = extras?.afterblowActive ? 1 : -1;

    // 41..44: Active own multi-objective reward weights [wPrize, wInjury, wDeath, wEnergy]
    // Uses own conflict profile weights when available (NEVER exposes opponent conflict level!)
    const rw = extras?.rewardWeights ?? DEFAULT_REWARD_WEIGHTS;
    const ownW = obs.ownConflictWeights;
    cDst[ci++] = clampVal(ownW ? ownW[0] : rw.prize, 3.0);
    cDst[ci++] = clampVal(ownW ? ownW[1] : rw.injury, 3.0);
    cDst[ci++] = clampVal(ownW ? ownW[2] : rw.death, 3.0);
    cDst[ci++] = clampVal(ownW ? ownW[3] : rw.energy, 3.0);

    // 45..47: Delayed opponent relative physical scale cues (height, reach, mass ratio)
    // Only written when destination buffer supports >= 48 dims (preserves 45-dim M4.0 checkpoints)
    if (cDst.length >= 48) {
      const ownH = Math.max(0.5, p.morphology?.heightScale ?? 1.0);
      const ownReach = Math.max(0.5, ownH * (p.morphology?.armLengthScale ?? 1.0));
      const ownMass = Math.max(0.4, p.morphology?.massRatio ?? 1.0);
      const oppM = e.opponentMorphology;
      if (oppM) {
        const oppReach = oppM.heightScale * oppM.armLengthScale;
        cDst[ci++] = clampVal(oppM.heightScale / ownH - 1.0, 2.0);
        cDst[ci++] = clampVal(oppReach / ownReach - 1.0, 2.0);
        cDst[ci++] = clampVal(oppM.massRatio / ownMass - 1.0, 2.5);
      } else {
        cDst[ci++] = 0;
        cDst[ci++] = 0;
        cDst[ci++] = 0;
      }
    }

    // 48..50: Own restraint weight & observable physical yield cues (Milestone 4.4)
    // Only written when destination buffer supports >= 51 dims (preserves 45/48-dim checkpoints)
    if (cDst.length >= 51) {
      const wRestraint = ownW ? ownW[4] : (rw.restraint ?? 1.0);
      cDst[ci++] = clampVal(wRestraint, 4.0);
      cDst[ci++] = obs.selfYielded ? 1 : 0;
      cDst[ci++] = obs.oppYielded ? 1 : 0;
    }

    // 51..53: Meta-RL multi-trial conditioning [prevStepReward, loopIndexNorm, loopsRemainingNorm] (Milestone 4.5)
    // Zeroed during standard single-trial bouts; only written when buffer supports >= 54 dims
    if (cDst.length >= 54) {
      cDst[ci++] = clampVal(extras?.prevStepReward ?? 0, 5.0);
      cDst[ci++] = clampVal(extras?.loopIndexNorm ?? 0, 1.0);
      cDst[ci++] = clampVal(extras?.loopsRemainingNorm ?? 0, 1.0);
    }

    while (ci < cDst.length) {
      cDst[ci++] = 0;
    }

    return { proprio: pDst, context: cDst };
  }
}

export interface EncodedCoPlayers {
  tokens: Float32Array;
  count: number;
}

/**
 * Packs up to `maxEntities` co-player observations from `obs` into a contiguous
 * `[maxEntities * ENTITY_TOKEN_DIM]` Float32Array for order-invariant EntityAttention.
 */
export function encodeCoPlayers(
  obs: Observation,
  outBuf?: Float32Array,
  maxEntities = MAX_CO_PLAYERS,
): EncodedCoPlayers {
  const cap = maxEntities * ENTITY_TOKEN_DIM;
  const buf = outBuf && outBuf.length >= cap ? outBuf : new Float32Array(cap);
  buf.fill(0, 0, cap);

  const list = obs.coPlayers ?? obs.entities?.coPlayers;
  if (!list || list.length === 0) {
    return { tokens: buf, count: 0 };
  }

  const count = Math.min(maxEntities, list.length);
  for (let i = 0; i < count; i++) {
    const tok = list[i].token14;
    const base = i * ENTITY_TOKEN_DIM;
    for (let k = 0; k < ENTITY_TOKEN_DIM; k++) {
      buf[base + k] = clampVal(tok[k] ?? 0, 5.0);
    }
  }
  return { tokens: buf, count };
}

