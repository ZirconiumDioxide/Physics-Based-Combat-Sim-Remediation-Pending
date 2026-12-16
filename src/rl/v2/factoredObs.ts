// Unconfounded Factored Observation Encoder v2 for RL 2.0
// Splits Observation cleanly without physiological conflation or telepathic intent leaks:
//   1. proprioVec (97 dims): Immediate own body, 18-part joints, weapon grip + blade axis/edge normal,
//      21D previous motor action, morphology, all 9 region integrities/fractures, & unconfounded phys/bio slots
//   2. contextVec (87 dims): Visual-cone & LOS-filtered delayed opponent pos/vel/hilt/tip/armor/yield/scale cues,
//      coarse rear audio, ~70 ms tactile Fuhlen, 8 obstacle rays, nearestTrippable, escape bearing,
//      3x3 terrain, observable social cues, own conflict weights & meta-RL conditioning.
// 100% headless TypeScript (zero React/DOM/Three imports).

import { ANATOMICAL_REGIONS } from '../../sim/physiology';
import type { Observation, Vec3 } from '../../sim/types';
import { MOTOR_ACTION_DIM } from '../actionAdapter';
import { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS } from './entityAttention';

export const PROPRIO_DIM = 97;
export const CONTEXT_DIM = 87;
export { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS };

export const PROPRIO_IDX = {
  pelvisHeight: 0,
  torsoUpY: 1,
  pelvisVelStart: 2,
  consciousness: 5,
  atpPcrFraction: 6,
  staggerRemaining: 7,
  groundedFeet: 8,
  hasPrimaryWeapon: 9,
  hasOffhandItem: 10,
  weaponPosStart: 11,
  weaponVelStart: 14,
  weaponAxisStart: 17,
  weaponEdgeNormalStart: 20,
  jointAnglesStart: 23,
  prevActionStart: 45,
  morphologyStart: 66,
  heightDelta: 66,
  armLengthDelta: 67,
  massRatioDelta: 68,
  vo2MaxDelta: 69,
  armRIntegrity: 70,
  armLIntegrity: 71,
  regionIntegrityStart: 72,
  regionFracturedStart: 81,
  bloodFraction: 90,
  bleedRateNorm: 91,
  acidosisFraction: 92,
  instantMetNorm: 93,
  cnsShock: 94,
  visceralShock: 95,
  stress: 96,
} as const;

export const CONTEXT_IDX = {
  oppPelvisStart: 0,
  oppPelvisVelStart: 6,
  oppWeaponHiltStart: 9,
  oppWeaponTipStart: 15,
  opponentVisible: 21,
  opponentVisibility: 22,
  opponentAlive: 23,
  opponentYielded: 24,
  opponentHasWeapon: 25,
  opponentHeadY: 26,
  armorStart: 27,
  headPlate: 27,
  chestPlate: 28,
  abdomenPlate: 29,
  limbPlate: 30,
  hasShield: 31,
  audioStart: 32,
  tactileStart: 36,
  obstacleRaysStart: 40,
  nearestTrippableStart: 48,
  escapeBearingStart: 51,
  terrainStart: 54,
  arenaMarginsStart: 63,
  boutTimeNorm: 69,
  afterblowActive: 70,
  conflictWeightsStart: 71,
  oppScaleStart: 76,
  socialCuesStart: 79,
  selfYielded: 83,
  metaRlStart: 84,
} as const;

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
  /** Optional morphology/limb-integrity overrides (6 slots) */
  morphologyIntegrity?: [number, number, number, number, number, number];
  /** Meta-RL conditioning: previous step scalar reward (0 during standard single-trial bouts) */
  prevStepReward?: number;
  /** Meta-RL conditioning: normalized current trial/loop index in [0, 1] */
  loopIndexNorm?: number;
  /** Meta-RL conditioning: normalized remaining trials/loops in [0, 1] */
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
   * Encodes an Observation into unconfounded `proprio` (97 dims) and `context` (87 dims) Float32Arrays.
   * Reuses internal buffers unless `outProprio` / `outContext` are supplied (zero GC churn).
   * Writes safely inside any shorter destination array for legacy checkpoint forward compatibility.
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
    // 1. PROPRIOCEPTIVE STREAM (97 dims — immediate body, zero conflation)
    // =========================================================================
    let pi = 0;
    const writeP = (val: number) => {
      if (pi < pDst.length) {
        pDst[pi] = val;
      }
      pi += 1;
    };

    // 0..1: Pelvis height relative to arena floor & torso uprightness
    writeP(clampVal((p.pelvisPos.y - obs.arenaBounds.floorY - 0.96) * 2.0, 2.0));
    writeP(clampVal(p.torsoUpY, 1.5));

    // 2..4: Pelvis linear velocity in heading frame
    const [vx, vy, vz] = toHeadingLocal(p.pelvisVel, sinY, cosY);
    writeP(clampVal(vx / 3.5, 2.5));
    writeP(clampVal(vy / 3.5, 2.5));
    writeP(clampVal(vz / 3.5, 2.5));

    // 5..10: Consciousness, ATP-PCr burst reserve, stagger, grounded feet, weapon & offhand presence
    const bioObs = p.bioenergetics;
    writeP(clampVal((p.consciousness ?? 1.0) * 2 - 1, 1.0));
    writeP(clampVal((bioObs?.atpPcrFraction ?? 1.0) * 2 - 1, 1.0));
    writeP(clampVal(p.staggerRemaining * 2.0, 2.0));
    writeP(clampVal(p.groundedFeet * 0.5, 1.0));
    writeP(p.hasPrimaryWeapon ? 1 : -1);
    writeP(p.hasOffhandItem ? 1 : -1);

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
      writeP(clampVal(wx / 1.2, 2.0));
      writeP(clampVal(wy / 1.2, 2.0));
      writeP(clampVal(wz / 1.2, 2.0));
    } else {
      writeP(0);
      writeP(0);
      writeP(0);
    }

    if (p.weaponVel) {
      const [wvx, wvy, wvz] = toHeadingLocal(p.weaponVel, sinY, cosY);
      writeP(clampVal(wvx / 8.0, 2.5));
      writeP(clampVal(wvy / 8.0, 2.5));
      writeP(clampVal(wvz / 8.0, 2.5));
    } else {
      writeP(0);
      writeP(0);
      writeP(0);
    }

    // 17..22: Own weapon blade axis (3D) & sharp edge normal (3D) in heading frame
    if (p.weaponAxisWorld) {
      const [ax, ay, az] = toHeadingLocal(p.weaponAxisWorld, sinY, cosY);
      writeP(clampVal(ax, 1.0));
      writeP(clampVal(ay, 1.0));
      writeP(clampVal(az, 1.0));
    } else {
      writeP(0);
      writeP(0);
      writeP(0);
    }
    if (p.weaponEdgeNormalWorld) {
      const [ex, ey, ez] = toHeadingLocal(p.weaponEdgeNormalWorld, sinY, cosY);
      writeP(clampVal(ex, 1.0));
      writeP(clampVal(ey, 1.0));
      writeP(clampVal(ez, 1.0));
    } else {
      writeP(0);
      writeP(0);
      writeP(0);
    }

    // 23..44: Own 18-part joint angles (22 dims: lumbar/thoracic spine, L/R clavicles, shoulders, elbows, wrists)
    const jSp = p.jointAngles.spine;
    const jTh = p.jointAngles.thoracicSpine;
    const clR = p.jointAngles.clavicleR;
    const clL = p.jointAngles.clavicleL;
    const shR = p.jointAngles.shoulderR;
    const elR = p.jointAngles.elbowR;
    const wrR = p.jointAngles.wristR;
    const shL = p.jointAngles.shoulderL;
    const elL = p.jointAngles.elbowL;
    const wrL = p.jointAngles.wristL;

    writeP(clampVal((jSp?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((jSp?.y ?? 0) / Math.PI, 1.5));
    writeP(clampVal((jSp?.z ?? 0) / Math.PI, 1.5));
    writeP(clampVal((jTh?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((jTh?.y ?? 0) / Math.PI, 1.5));
    writeP(clampVal((jTh?.z ?? 0) / Math.PI, 1.5));
    writeP(clampVal((clR?.y ?? 0) / 0.5, 1.5));
    writeP(clampVal((clR?.z ?? 0) / 0.5, 1.5));
    writeP(clampVal((clL?.y ?? 0) / 0.5, 1.5));
    writeP(clampVal((clL?.z ?? 0) / 0.5, 1.5));
    writeP(clampVal((shR?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((shR?.y ?? 0) / Math.PI, 1.5));
    writeP(clampVal((shR?.z ?? 0) / Math.PI, 1.5));
    writeP(clampVal((elR?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((wrR?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((wrR?.z ?? 0) / Math.PI, 1.5));
    writeP(clampVal((shL?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((shL?.y ?? 0) / Math.PI, 1.5));
    writeP(clampVal((shL?.z ?? 0) / Math.PI, 1.5));
    writeP(clampVal((elL?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((wrL?.x ?? 0) / Math.PI, 1.5));
    writeP(clampVal((wrL?.z ?? 0) / Math.PI, 1.5));

    // 45..65: Previous smoothed 21D motor action
    for (let a = 0; a < MOTOR_ACTION_DIM; a++) {
      writeP(smoothedAction ? clampVal(smoothedAction[a], 1.0) : 0);
    }

    // 66..71: Morphology & arm-integrity slots (6 dims)
    const physObs = p.physiology;
    const armRInt = clampVal(physObs?.armRIntegrity ?? 1.0, 1.5);
    const armLInt = clampVal(physObs?.armLIntegrity ?? 1.0, 1.5);
    const morphOverride = extras?.morphologyIntegrity;
    if (morphOverride) {
      for (let m = 0; m < 6; m++) {
        writeP(clampVal(morphOverride[m], 2.5));
      }
    } else if (p.morphology) {
      writeP(clampVal(p.morphology.heightScale - 1.0, 2.0));
      writeP(clampVal(p.morphology.armLengthScale - 1.0, 2.0));
      writeP(clampVal(p.morphology.massRatio - 1.0, 2.5));
      writeP(clampVal((p.morphology.vo2Max - 48) / 25, 2.0));
      writeP(armRInt);
      writeP(armLInt);
    } else {
      writeP(0);
      writeP(0);
      writeP(0);
      writeP(0);
      writeP(armRInt);
      writeP(armLInt);
    }

    // 72..80: All 9 Dossier III anatomical region integrities
    for (const region of ANATOMICAL_REGIONS) {
      writeP(clampVal(physObs?.regionIntegrity?.[region] ?? 1.0, 1.5));
    }

    // 81..89: All 9 Dossier III anatomical region fracture indicators (0 or 1)
    for (const region of ANATOMICAL_REGIONS) {
      writeP(physObs?.regionFractured?.[region] ? 1 : 0);
    }

    // 90..96: Strictly unconfounded physiology & bioenergetics signals (7 dims)
    writeP(clampVal(physObs?.bloodFraction ?? 1.0, 1.5));
    writeP(clampVal((physObs?.bleedRateMlPerSec ?? 0) / 85.0, 2.5));
    writeP(clampVal(bioObs?.acidosisFraction ?? 0, 1.5));
    writeP(clampVal(bioObs?.instantMetNorm ?? 0.06, 1.5));
    writeP(clampVal(Math.max(physObs?.cnsShock ?? 0, physObs?.concussed ?? 0), 1.5));
    writeP(clampVal(physObs?.visceralShock ?? 0, 1.5));
    writeP(clampVal(physObs?.stress ?? 0, 1.5));

    while (pi < pDst.length) {
      pDst[pi++] = 0;
    }

    // =========================================================================
    // 2. CONTEXT / EXTEROCEPTIVE STREAM (87 dims — ZERO telepathic intent!)
    // =========================================================================
    let ci = 0;
    const writeC = (val: number) => {
      if (ci < cDst.length) {
        cDst[ci] = val;
      }
      ci += 1;
    };

    const oppVisible = e.opponentVisible !== false;

    // 0..5: Delayed opponent relative position, range, and bearing (zeroed if occluded/blind rear)
    if (oppVisible) {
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
      writeC(clampVal(ox / 4.0, 2.5));
      writeC(clampVal(oy / 1.5, 2.5));
      writeC(clampVal(oz / 4.0, 2.5));
      writeC(clampVal((oppDist - 1.4) / 2.5, 2.5));
      writeC(Math.sin(relAngle));
      writeC(Math.cos(relAngle));
    } else {
      for (let k = 0; k < 6; k++) writeC(0);
    }

    // 6..8: Delayed opponent pelvis velocity (zeroed if not visible)
    if (oppVisible) {
      const [ovx, ovy, ovz] = toHeadingLocal(e.opponentPelvisVel, sinY, cosY);
      writeC(clampVal(ovx / 3.5, 2.5));
      writeC(clampVal(ovy / 3.5, 2.5));
      writeC(clampVal(ovz / 3.5, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 9..14: Delayed opponent weapon hilt position & velocity (zeroed if not visible)
    if (oppVisible && e.opponentWeaponPos) {
      const [owx, owy, owz] = toHeadingLocal(
        {
          x: e.opponentWeaponPos.x - p.pelvisPos.x,
          y: e.opponentWeaponPos.y - p.pelvisPos.y,
          z: e.opponentWeaponPos.z - p.pelvisPos.z,
        },
        sinY,
        cosY,
      );
      writeC(clampVal(owx / 2.5, 2.5));
      writeC(clampVal(owy / 1.8, 2.5));
      writeC(clampVal(owz / 2.5, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    if (oppVisible && e.opponentWeaponVel) {
      const [owvx, owvy, owvz] = toHeadingLocal(e.opponentWeaponVel, sinY, cosY);
      writeC(clampVal(owvx / 10.0, 2.5));
      writeC(clampVal(owvy / 10.0, 2.5));
      writeC(clampVal(owvz / 10.0, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 15..20: Delayed opponent weapon TIP position & velocity (zeroed if not visible)
    if (oppVisible && e.opponentWeaponTipPos) {
      const [tx, ty, tz] = toHeadingLocal(
        {
          x: e.opponentWeaponTipPos.x - p.pelvisPos.x,
          y: e.opponentWeaponTipPos.y - p.pelvisPos.y,
          z: e.opponentWeaponTipPos.z - p.pelvisPos.z,
        },
        sinY,
        cosY,
      );
      writeC(clampVal(tx / 2.8, 2.5));
      writeC(clampVal(ty / 2.0, 2.5));
      writeC(clampVal(tz / 2.8, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    if (oppVisible && e.opponentWeaponTipVel) {
      const [tvx, tvy, tvz] = toHeadingLocal(e.opponentWeaponTipVel, sinY, cosY);
      writeC(clampVal(tvx / 14.0, 2.5));
      writeC(clampVal(tvy / 14.0, 2.5));
      writeC(clampVal(tvz / 14.0, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 21..26: Physical visual state (ZERO opponentIsAttacking / attackPhase!)
    writeC(oppVisible ? 1 : -1);
    writeC(clampVal(e.opponentVisibility ?? (oppVisible ? 1 : 0), 1.0));
    writeC(e.opponentAlive ? 1 : -1);
    writeC(oppVisible && (e.opponentYielded || obs.oppYielded) ? 1 : 0);
    writeC(oppVisible ? (e.opponentHasWeapon ? 1 : -1) : 0);
    writeC(
      oppVisible
        ? clampVal((e.opponentHeadPos.y - obs.arenaBounds.floorY - 1.6) * 2.0, 2.0)
        : 0,
    );

    // 27..31: Visible opponent armor summary (zeroed if not visible)
    const armorSum = e.opponentArmorSummary;
    if (oppVisible && armorSum) {
      writeC(clampVal(armorSum.headPlate, 1.0));
      writeC(clampVal(armorSum.chestPlate, 1.0));
      writeC(clampVal(armorSum.abdomenPlate, 1.0));
      writeC(clampVal(armorSum.limbPlate, 1.0));
      writeC(armorSum.hasShield ? 1 : 0);
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 32..35: Coarse rear / occluded auditory presence
    const audio = e.audioPresence;
    writeC(clampVal(audio?.bearingSin ?? 0, 1.0));
    writeC(clampVal(audio?.bearingCos ?? 1, 1.0));
    writeC(clampVal(audio?.distNorm ?? 1, 1.0));
    writeC(clampVal(audio?.intensity ?? 0, 1.0));

    // 36..39: ~70 ms tactile blade-bind contact forces (Fuhlen!)
    const [fx, fy, fz] = toHeadingLocal(p.bladeContactForce, sinY, cosY);
    writeC(clampVal(fx / 250, 2.0));
    writeC(clampVal(fy / 250, 2.0));
    writeC(clampVal(fz / 250, 2.0));
    writeC(Math.tanh(p.bladeContactMagnitude / 220));

    // 40..47: 8 egocentric normalized obstacle clearance rays
    const rays = obs.obstacleRays8;
    for (let r = 0; r < 8; r++) {
      writeC(clampVal(rays?.[r] ?? 1.0, 1.0));
    }

    // 48..50: Wired nearestTrippable [relX, relZ, dist]
    const trip = obs.nearestTrippable ?? e.nearestTrippable;
    if (trip) {
      writeC(clampVal(trip[0] / 4.0, 2.0));
      writeC(clampVal(trip[1] / 4.0, 2.0));
      writeC(clampVal(1 - trip[2] / 8.0, 1.0));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 51..53: Escape exit / doorway bearing [dirX, dirZ, distNorm]
    const esc = obs.escapeExitBearing;
    writeC(clampVal(esc?.[0] ?? 0, 1.0));
    writeC(clampVal(esc?.[1] ?? 1, 1.0));
    writeC(clampVal(esc?.[2] ?? 1, 1.0));

    // 54..62: Compact 3x3 local terrain elevation grid
    const hm = obs.terrainHeightmap;
    const sampleCoords = [1, 4, 7];
    for (const gz of sampleCoords) {
      for (const gx of sampleCoords) {
        const idx = gz * hm.gridSize + gx;
        const h = hm.heights[idx] ?? 0;
        writeC(clampVal(h / 1.2, 2.0));
      }
    }

    // 63..68: Arena edge margins, center bearing, nearest dynamic prop XZ
    const hw = Math.max(1, obs.arenaBounds.halfWidth);
    const hd = Math.max(1, obs.arenaBounds.halfDepth);
    writeC(clampVal(((hw - Math.abs(p.pelvisPos.x)) / hw) * 2 - 1, 1.5));
    writeC(clampVal(((hd - Math.abs(p.pelvisPos.z)) / hd) * 2 - 1, 1.5));

    const [cx, , cz] = toHeadingLocal(
      { x: -p.pelvisPos.x, y: 0, z: -p.pelvisPos.z },
      sinY,
      cosY,
    );
    writeC(clampVal(cx / hw, 1.5));
    writeC(clampVal(cz / hd, 1.5));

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
    writeC(clampVal(nearX, 1.5));
    writeC(clampVal(nearZ, 1.5));

    // 69..70: Bout timer & afterblow status
    writeC(clampVal((extras?.boutTimeNorm ?? 0) * 2 - 1, 1.0));
    writeC(extras?.afterblowActive ? 1 : -1);

    // 71..75: Active own 5-channel conflict weights [wPrize, wInjury, wDeath, wEnergy, wRestraint]
    const rw = extras?.rewardWeights ?? DEFAULT_REWARD_WEIGHTS;
    const ownW = obs.ownConflictWeights;
    writeC(clampVal(ownW ? ownW[0] : rw.prize, 3.0));
    writeC(clampVal(ownW ? ownW[1] : rw.injury, 3.0));
    writeC(clampVal(ownW ? ownW[2] : rw.death, 3.0));
    writeC(clampVal(ownW ? ownW[3] : rw.energy, 3.0));
    writeC(clampVal(ownW ? ownW[4] : (rw.restraint ?? 1.0), 4.0));

    // 76..78: Delayed opponent relative physical scale cues (zeroed if not visible)
    const ownH = Math.max(0.5, p.morphology?.heightScale ?? 1.0);
    const ownReach = Math.max(0.5, ownH * (p.morphology?.armLengthScale ?? 1.0));
    const ownMass = Math.max(0.4, p.morphology?.massRatio ?? 1.0);
    const oppM = e.opponentMorphology;
    if (oppVisible && oppM) {
      const oppReach = oppM.heightScale * oppM.armLengthScale;
      writeC(clampVal(oppM.heightScale / ownH - 1.0, 2.0));
      writeC(clampVal(oppReach / ownReach - 1.0, 2.0));
      writeC(clampVal(oppM.massRatio / ownMass - 1.0, 2.5));
    } else {
      writeC(0);
      writeC(0);
      writeC(0);
    }

    // 79..82: Observable social/witness cues (zero hidden opponent conflict leak)
    const sc = obs.socialCues;
    writeC(clampVal(sc?.witnessCountNorm ?? 0, 1.0));
    writeC(clampVal(sc?.expectedExternalSanctionScale ?? 0, 1.0));
    writeC(clampVal(sc?.expectedHonorPressure ?? 0, 1.0));
    writeC(clampVal(sc?.internalConscienceWeight ?? 0, 1.0));

    // 83: Own physical yield status
    writeC(obs.selfYielded ? 1 : 0);

    // 84..86: Meta-RL multi-trial conditioning [prevStepReward, loopIndexNorm, loopsRemainingNorm]
    writeC(clampVal(extras?.prevStepReward ?? 0, 5.0));
    writeC(clampVal(extras?.loopIndexNorm ?? 0, 1.0));
    writeC(clampVal(extras?.loopsRemainingNorm ?? 0, 1.0));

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
 * Packs up to `maxEntities` visible co-player observations from `obs` into a contiguous
 * `[maxEntities * ENTITY_TOKEN_DIM]` Float32Array for order-invariant EntityAttention.
 * Occluded / blind-rear co-players are skipped so hidden coordinates never enter EntityAttention.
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

  let count = 0;
  for (let i = 0; i < list.length && count < maxEntities; i++) {
    const cp = list[i];
    if (cp.isVisible === false) continue;
    const tok = cp.token14;
    const base = count * ENTITY_TOKEN_DIM;
    for (let k = 0; k < ENTITY_TOKEN_DIM; k++) {
      buf[base + k] = clampVal(tok[k] ?? 0, 5.0);
    }
    count += 1;
  }
  return { tokens: buf, count };
}
