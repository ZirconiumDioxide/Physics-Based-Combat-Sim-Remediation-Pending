// Articulated 15-part biomechanical humanoid rig with:
// - Stiff 3-axis wrist PD control (tight pitch/roll + stiff zero-target ulnar/radial yaw)
// - Inertia-scaled arm gains & analytical gravity compensation for crisp guard holds
// - Contact-normal inward-torque arrest to eliminate blade-through-body clipping
// - Ground-contact-gated locomotion & two-phase foot-planted stepping with 2-bone analytical leg IK

import type RAPIER from '@dimforge/rapier3d-compat';
import {
  type ColliderMeta,
  getFighterBodyCollisionGroups,
  resolveFighterSlot,
} from './collisionGroups';
import {
  addVec3,
  angleWrap,
  clamp,
  clampMagVec3,
  crossVec3,
  dotVec3,
  normalizeVec3,
  quatConjugate,
  quatDeltaRotationVector,
  quatFromBasis,
  quatFromEulerXYZ,
  quatFromEulerYXZ,
  quatMultiply,
  rotateVec3ByQuat,
  scaleVec3,
  subVec3,
} from './math';
import {
  cloneMorphology,
  computeMorphologyMetrics,
  DEFAULT_MORPHOLOGY,
  morphologyGeometrySignature,
  type MorphologyMetrics,
  type MorphologyProfile,
} from './morphology';
import {
  computeBioenergeticsFatigueModifiers,
  createBioenergeticsState,
  ECCENTRIC_EFFICIENCY,
  stepBioenergetics,
  type BioenergeticsState,
} from './bioenergetics';
import {
  cloneInitialPhysiology,
  computeHillForceLength,
  computeHillForceVelocity,
  computeLegMobilityFactors,
  computePassiveElasticTorque,
  computeRegionActivationCap,
  computeStressTremorEuler,
  createPhysiologyState,
  getEffectiveJointRom,
  getJointProstheticSpec,
  isPhysiologicallyIncapacitated,
  JOINT_PEAK_SPEED_RAD_S,
  jointToRegion,
  type GripMode,
  type InitialPhysiologyConfig,
  type PhysiologyState,
} from './physiology';
import type {
  Action,
  BodyConfig,
  BodyPartName,
  BodyPartSpec,
  ConflictLevelId,
  FighterId,
  GuardPoseId,
  JointName,
  Quat,
  TeamId,
  Vec3,
} from './types';

// Realistic ~75.4 kg, 1.78m adult human proportion & mass table
// Coordinate convention at yaw = 0: +Z forward, +Y up, +X left, -X right
export const HUMANOID_PARTS: BodyPartSpec[] = [
  {
    name: 'pelvis',
    mass: 11.5,
    shape: 'box',
    halfExtents: { x: 0.14, y: 0.085, z: 0.095 },
    offsetFromPelvis: { x: 0, y: 0, z: 0 },
    damageMultiplier: 0.9,
    defaultArmor: 0,
  },
  {
    name: 'torso',
    mass: 22.0,
    shape: 'box',
    halfExtents: { x: 0.165, y: 0.21, z: 0.105 },
    offsetFromPelvis: { x: 0, y: 0.31, z: 0 },
    damageMultiplier: 1.15,
    defaultArmor: 0,
  },
  {
    name: 'head',
    mass: 4.8,
    shape: 'sphere',
    radius: 0.115,
    offsetFromPelvis: { x: 0, y: 0.67, z: 0.01 },
    damageMultiplier: 1.6,
    defaultArmor: 0,
  },
  // Left Arm (+X)
  {
    name: 'upperArmL',
    mass: 2.3,
    shape: 'capsule',
    halfHeight: 0.115,
    radius: 0.048,
    offsetFromPelvis: { x: 0.23, y: 0.35, z: 0 },
    damageMultiplier: 0.72,
    defaultArmor: 0,
  },
  {
    name: 'lowerArmL',
    mass: 1.6,
    shape: 'capsule',
    halfHeight: 0.105,
    radius: 0.04,
    offsetFromPelvis: { x: 0.23, y: 0.09, z: 0 },
    damageMultiplier: 0.68,
    defaultArmor: 0,
  },
  {
    name: 'handL',
    mass: 0.6,
    shape: 'sphere',
    radius: 0.046,
    offsetFromPelvis: { x: 0.23, y: -0.08, z: 0 },
    damageMultiplier: 0.6,
    defaultArmor: 0,
  },
  // Right Arm (-X)
  {
    name: 'upperArmR',
    mass: 2.3,
    shape: 'capsule',
    halfHeight: 0.115,
    radius: 0.048,
    offsetFromPelvis: { x: -0.23, y: 0.35, z: 0 },
    damageMultiplier: 0.72,
    defaultArmor: 0,
  },
  {
    name: 'lowerArmR',
    mass: 1.6,
    shape: 'capsule',
    halfHeight: 0.105,
    radius: 0.04,
    offsetFromPelvis: { x: -0.23, y: 0.09, z: 0 },
    damageMultiplier: 0.68,
    defaultArmor: 0,
  },
  {
    name: 'handR',
    mass: 0.6,
    shape: 'sphere',
    radius: 0.046,
    offsetFromPelvis: { x: -0.23, y: -0.08, z: 0 },
    damageMultiplier: 0.6,
    defaultArmor: 0,
  },
  // Left Leg (+X)
  {
    name: 'thighL',
    mass: 8.5,
    shape: 'capsule',
    halfHeight: 0.16,
    radius: 0.068,
    offsetFromPelvis: { x: 0.105, y: -0.28, z: 0 },
    damageMultiplier: 0.78,
    defaultArmor: 0,
  },
  {
    name: 'shinL',
    mass: 4.2,
    shape: 'capsule',
    halfHeight: 0.16,
    radius: 0.052,
    offsetFromPelvis: { x: 0.105, y: -0.68, z: 0 },
    damageMultiplier: 0.65,
    defaultArmor: 0,
  },
  {
    name: 'footL',
    mass: 1.3,
    shape: 'box',
    halfExtents: { x: 0.055, y: 0.036, z: 0.11 },
    offsetFromPelvis: { x: 0.105, y: -0.91, z: 0.035 },
    damageMultiplier: 0.45,
    defaultArmor: 0,
  },
  // Right Leg (-X)
  {
    name: 'thighR',
    mass: 8.5,
    shape: 'capsule',
    halfHeight: 0.16,
    radius: 0.068,
    offsetFromPelvis: { x: -0.105, y: -0.28, z: 0 },
    damageMultiplier: 0.78,
    defaultArmor: 0,
  },
  {
    name: 'shinR',
    mass: 4.2,
    shape: 'capsule',
    halfHeight: 0.16,
    radius: 0.052,
    offsetFromPelvis: { x: -0.105, y: -0.68, z: 0 },
    damageMultiplier: 0.65,
    defaultArmor: 0,
  },
  {
    name: 'footR',
    mass: 1.3,
    shape: 'box',
    halfExtents: { x: 0.055, y: 0.036, z: 0.11 },
    offsetFromPelvis: { x: -0.105, y: -0.91, z: 0.035 },
    damageMultiplier: 0.45,
    defaultArmor: 0,
  },
];

export const PART_SPECS_MAP: Record<BodyPartName, BodyPartSpec> = Object.fromEntries(
  HUMANOID_PARTS.map((p) => [p.name, p]),
) as Record<BodyPartName, BodyPartSpec>;

export interface JointSpec {
  name: JointName;
  parent: BodyPartName;
  child: BodyPartName;
  anchorParent: Vec3;
  anchorChild: Vec3;
  kind: 'spherical' | 'revolute';
  axis?: Vec3;
  limits?: [number, number];
  kp: number;
  kd: number;
  maxTorque: number;
  /** Child limb rotational inertia ratio relative to standard_human for explicit-dt stability */
  inertiaRatio?: number;
}

export const HUMANOID_JOINTS: JointSpec[] = [
  {
    name: 'spine',
    parent: 'pelvis',
    child: 'torso',
    anchorParent: { x: 0, y: 0.095, z: 0 },
    anchorChild: { x: 0, y: -0.215, z: 0 },
    kind: 'spherical',
    kp: 240,
    kd: 14,
    maxTorque: 240,
  },
  {
    name: 'neck',
    parent: 'torso',
    child: 'head',
    anchorParent: { x: 0, y: 0.23, z: 0.01 },
    anchorChild: { x: 0, y: -0.13, z: 0 },
    kind: 'spherical',
    kp: 85,
    kd: 9,
    maxTorque: 65,
  },
  // Left Arm
  {
    name: 'shoulderL',
    parent: 'torso',
    child: 'upperArmL',
    anchorParent: { x: 0.21, y: 0.175, z: 0 },
    anchorChild: { x: 0, y: 0.135, z: 0 },
    kind: 'spherical',
    kp: 125,
    kd: 11,
    maxTorque: 120,
  },
  {
    name: 'elbowL',
    parent: 'upperArmL',
    child: 'lowerArmL',
    anchorParent: { x: 0, y: -0.135, z: 0 },
    anchorChild: { x: 0, y: 0.125, z: 0 },
    kind: 'revolute',
    axis: { x: 1, y: 0, z: 0 },
    limits: [-2.45, 0.08],
    kp: 95,
    kd: 8.5,
    maxTorque: 95,
  },
  {
    name: 'wristL',
    parent: 'lowerArmL',
    child: 'handL',
    anchorParent: { x: 0, y: -0.125, z: 0 },
    anchorChild: { x: 0, y: 0.045, z: 0 },
    kind: 'spherical',
    kp: 45,
    kd: 4.5,
    maxTorque: 42,
  },
  // Right Arm (dominant weapon arm: inertia-scaled & gravity-compensated for zero flail)
  {
    name: 'shoulderR',
    parent: 'torso',
    child: 'upperArmR',
    anchorParent: { x: -0.21, y: 0.175, z: 0 },
    anchorChild: { x: 0, y: 0.135, z: 0 },
    kind: 'spherical',
    kp: 185,
    kd: 16,
    maxTorque: 185,
  },
  {
    name: 'elbowR',
    parent: 'upperArmR',
    child: 'lowerArmR',
    anchorParent: { x: 0, y: -0.135, z: 0 },
    anchorChild: { x: 0, y: 0.125, z: 0 },
    kind: 'revolute',
    axis: { x: 1, y: 0, z: 0 },
    limits: [-2.45, 0.08],
    kp: 145,
    kd: 13,
    maxTorque: 145,
  },
  {
    name: 'wristR',
    parent: 'lowerArmR',
    child: 'handR',
    anchorParent: { x: 0, y: -0.125, z: 0 },
    anchorChild: { x: 0, y: 0.045, z: 0 },
    kind: 'spherical',
    kp: 125,
    kd: 12,
    maxTorque: 125,
  },
  // Left Leg
  {
    name: 'hipL',
    parent: 'pelvis',
    child: 'thighL',
    anchorParent: { x: 0.105, y: -0.09, z: 0 },
    anchorChild: { x: 0, y: 0.19, z: 0 },
    kind: 'spherical',
    kp: 220,
    kd: 13,
    maxTorque: 220,
  },
  {
    name: 'kneeL',
    parent: 'thighL',
    child: 'shinL',
    anchorParent: { x: 0, y: -0.2, z: 0 },
    anchorChild: { x: 0, y: 0.2, z: 0 },
    kind: 'revolute',
    axis: { x: 1, y: 0, z: 0 },
    limits: [-0.08, 2.35],
    kp: 185,
    kd: 11,
    maxTorque: 185,
  },
  {
    name: 'ankleL',
    parent: 'shinL',
    child: 'footL',
    anchorParent: { x: 0, y: -0.2, z: 0 },
    anchorChild: { x: 0, y: 0.036, z: -0.035 },
    kind: 'spherical',
    kp: 85,
    kd: 3.4,
    maxTorque: 88,
  },
  // Right Leg
  {
    name: 'hipR',
    parent: 'pelvis',
    child: 'thighR',
    anchorParent: { x: -0.105, y: -0.09, z: 0 },
    anchorChild: { x: 0, y: 0.19, z: 0 },
    kind: 'spherical',
    kp: 220,
    kd: 13,
    maxTorque: 220,
  },
  {
    name: 'kneeR',
    parent: 'thighR',
    child: 'shinR',
    anchorParent: { x: 0, y: -0.2, z: 0 },
    anchorChild: { x: 0, y: 0.2, z: 0 },
    kind: 'revolute',
    axis: { x: 1, y: 0, z: 0 },
    limits: [-0.08, 2.35],
    kp: 185,
    kd: 11,
    maxTorque: 185,
  },
  {
    name: 'ankleR',
    parent: 'shinR',
    child: 'footR',
    anchorParent: { x: 0, y: -0.2, z: 0 },
    anchorChild: { x: 0, y: 0.036, z: -0.035 },
    kind: 'spherical',
    kp: 85,
    kd: 3.4,
    maxTorque: 88,
  },
];

export const STANDING_PELVIS_HEIGHT = 0.94;

// Tight anatomical dominant-wrist limits (eliminates flail/whip)
export const WRIST_PITCH_LIMIT: readonly [number, number] = [-0.85, 0.85];
export const WRIST_YAW_LIMIT: readonly [number, number] = [-0.35, 0.35];
export const WRIST_ROLL_LIMIT: readonly [number, number] = [-1.3, 1.3];

export interface FootworkState {
  stanceFoot: 'left' | 'right';
  stanceWorldPos: Vec3;
  swingStartPos: Vec3;
  swingTargetPos: Vec3;
  swingProgress: number; // [0..1]
  isStepping: boolean;
  leftFootGrounded: boolean;
  rightFootGrounded: boolean;
}

export interface ScaledHumanoidSpecs {
  morphology: MorphologyProfile;
  metrics: MorphologyMetrics;
  morphologyKey: string;
  partSpecList: BodyPartSpec[];
  partSpecs: Record<BodyPartName, BodyPartSpec>;
  partInertiaRatios: Record<BodyPartName, number>;
  jointSpecList: JointSpec[];
  jointSpecs: Record<JointName, JointSpec>;
  basePelvisY: number;
  footHalfY: number;
  thighLen: number;
  shinLen: number;
  upperArmLen: number;
  lowerArmHandLen: number;
  leftShoulderInTorso: Vec3;
  rightShoulderInTorso: Vec3;
  stanceLeadLeftLocal: Vec3;
  stanceRearRightLocal: Vec3;
  legScale: number;
  armScale: number;
  torsoScale: number;
  radTorso: number;
  massRatio: number;
  torsoInertiaRatio: number;
}

export function computeScaledHumanoidSpecs(
  profileInput?: Partial<MorphologyProfile> | null,
): ScaledHumanoidSpecs {
  const m = cloneMorphology(profileInput);
  const metrics = computeMorphologyMetrics(m);
  const h = m.heightScale;
  const armY = m.heightScale * m.armLengthScale;
  const legY = m.heightScale * m.legLengthScale;
  const torsoY = m.heightScale;
  const bulk = m.torsoBulk;

  const radTorso = bulk * Math.pow(h, 0.35);
  const radHead = Math.pow(h, 0.72) * Math.pow(bulk, 0.25);
  const radLimb = Math.pow(bulk, 0.78) * Math.pow(h, 0.3);
  const footLenScale = Math.pow(h, 0.65) * Math.pow(bulk, 0.18);
  const footHalfY = 0.036 * Math.pow(legY, 0.55) * Math.pow(bulk, 0.18);

  const spineParentY = 0.095 * torsoY;
  const spineChildY = -0.215 * torsoY;
  const torsoOffsetY = spineParentY - spineChildY; // 0.31 * torsoY

  const neckParentY = 0.23 * torsoY;
  const neckParentZ = 0.01 * radTorso;
  const neckChildY = -0.13 * radHead;
  const headOffsetY = torsoOffsetY + neckParentY - neckChildY;

  const shoulderAbsX = 0.21 * radTorso;
  const armSpawnOffsetX = 0.23 * radTorso;
  const shoulderInTorsoY = 0.175 * torsoY;
  const upperArmHalfLen = 0.135 * armY;
  const lowerArmHalfLen = 0.125 * armY;
  const wristToHandY = 0.045 * radLimb;

  const upperArmOffsetY = torsoOffsetY + shoulderInTorsoY - upperArmHalfLen;
  const lowerArmOffsetY = upperArmOffsetY - upperArmHalfLen - lowerArmHalfLen;
  const handOffsetY = lowerArmOffsetY - lowerArmHalfLen - wristToHandY;

  const hipAbsX = 0.105 * radTorso;
  const hipInPelvisY = -0.09 * torsoY;
  const thighHalfTop = 0.19 * legY;
  const thighHalfBot = 0.2 * legY;
  const shinHalf = 0.2 * legY;
  const footAnkleZ = -0.035 * footLenScale;

  const thighOffsetY = hipInPelvisY - thighHalfTop;
  const shinOffsetY = thighOffsetY - thighHalfBot - shinHalf;
  const footOffsetY = shinOffsetY - shinHalf - footHalfY + 0.006 * legY;

  // Exact standing height matching standard_human = 0.9400 m
  const totalLegSpan = -hipInPelvisY + (thighHalfTop + thighHalfBot) + 2 * shinHalf + 2 * footHalfY;
  const basePelvisY = totalLegSpan * (STANDING_PELVIS_HEIGHT / 0.952);

  // Distribute mass biomorphically across torso/limbs, then normalize to baseMass * massRatio
  const rawPartWeights: Record<BodyPartName, number> = {
    pelvis: PART_SPECS_MAP.pelvis.mass * torsoY * bulk * bulk,
    torso: PART_SPECS_MAP.torso.mass * torsoY * bulk * bulk,
    head: PART_SPECS_MAP.head.mass * Math.pow(radHead, 3),
    upperArmL: PART_SPECS_MAP.upperArmL.mass * armY * radLimb * radLimb,
    lowerArmL: PART_SPECS_MAP.lowerArmL.mass * armY * radLimb * radLimb,
    handL: PART_SPECS_MAP.handL.mass * radLimb * radLimb * radLimb,
    upperArmR: PART_SPECS_MAP.upperArmR.mass * armY * radLimb * radLimb,
    lowerArmR: PART_SPECS_MAP.lowerArmR.mass * armY * radLimb * radLimb,
    handR: PART_SPECS_MAP.handR.mass * radLimb * radLimb * radLimb,
    thighL: PART_SPECS_MAP.thighL.mass * legY * radLimb * radLimb,
    shinL: PART_SPECS_MAP.shinL.mass * legY * radLimb * radLimb,
    footL: PART_SPECS_MAP.footL.mass * footLenScale * radLimb * footHalfY / 0.036,
    thighR: PART_SPECS_MAP.thighR.mass * legY * radLimb * radLimb,
    shinR: PART_SPECS_MAP.shinR.mass * legY * radLimb * radLimb,
    footR: PART_SPECS_MAP.footR.mass * footLenScale * radLimb * footHalfY / 0.036,
  };
  let rawSum = 0;
  let baseSum = 0;
  for (const p of HUMANOID_PARTS) {
    rawSum += rawPartWeights[p.name];
    baseSum += p.mass;
  }
  const targetTotalMass = baseSum * metrics.massRatio;
  const massNorm = rawSum > 1e-6 ? targetTotalMass / rawSum : 1;

  const partSpecList: BodyPartSpec[] = HUMANOID_PARTS.map((base) => {
    const mass = rawPartWeights[base.name] * massNorm;
    if (base.name === 'pelvis') {
      return {
        ...base,
        mass,
        halfExtents: {
          x: 0.14 * radTorso,
          y: 0.085 * torsoY,
          z: 0.095 * radTorso,
        },
        offsetFromPelvis: { x: 0, y: 0, z: 0 },
      };
    }
    if (base.name === 'torso') {
      return {
        ...base,
        mass,
        halfExtents: {
          x: 0.165 * radTorso,
          y: 0.21 * torsoY,
          z: 0.105 * radTorso,
        },
        offsetFromPelvis: { x: 0, y: torsoOffsetY, z: 0 },
      };
    }
    if (base.name === 'head') {
      return {
        ...base,
        mass,
        radius: 0.115 * radHead,
        offsetFromPelvis: { x: 0, y: headOffsetY, z: neckParentZ },
      };
    }
    if (base.name === 'upperArmL' || base.name === 'upperArmR') {
      const sign = base.name === 'upperArmL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfHeight: 0.115 * armY,
        radius: 0.048 * radLimb,
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: upperArmOffsetY, z: 0 },
      };
    }
    if (base.name === 'lowerArmL' || base.name === 'lowerArmR') {
      const sign = base.name === 'lowerArmL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfHeight: 0.105 * armY,
        radius: 0.04 * radLimb,
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: lowerArmOffsetY, z: 0 },
      };
    }
    if (base.name === 'handL' || base.name === 'handR') {
      const sign = base.name === 'handL' ? 1 : -1;
      return {
        ...base,
        mass,
        radius: 0.046 * radLimb,
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: handOffsetY, z: 0 },
      };
    }
    if (base.name === 'thighL' || base.name === 'thighR') {
      const sign = base.name === 'thighL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfHeight: 0.16 * legY,
        radius: 0.068 * radLimb,
        offsetFromPelvis: { x: sign * hipAbsX, y: thighOffsetY, z: 0 },
      };
    }
    if (base.name === 'shinL' || base.name === 'shinR') {
      const sign = base.name === 'shinL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfHeight: 0.16 * legY,
        radius: 0.052 * radLimb,
        offsetFromPelvis: { x: sign * hipAbsX, y: shinOffsetY, z: 0 },
      };
    }
    // footL / footR
    const sign = base.name === 'footL' ? 1 : -1;
    return {
      ...base,
      mass,
      halfExtents: {
        x: 0.055 * radLimb,
        y: footHalfY,
        z: 0.11 * footLenScale,
      },
      offsetFromPelvis: { x: sign * hipAbsX, y: footOffsetY, z: -footAnkleZ },
    };
  });

  const partSpecs = Object.fromEntries(
    partSpecList.map((p) => [p.name, p]),
  ) as Record<BodyPartName, BodyPartSpec>;

  const partInertiaRatios = {} as Record<BodyPartName, number>;
  for (const p of partSpecList) {
    const base = PART_SPECS_MAP[p.name];
    const mScale = p.mass / Math.max(0.05, base.mass);
    const isArm =
      p.name === 'upperArmL' ||
      p.name === 'lowerArmL' ||
      p.name === 'handL' ||
      p.name === 'upperArmR' ||
      p.name === 'lowerArmR' ||
      p.name === 'handR';
    const isLeg =
      p.name === 'thighL' ||
      p.name === 'shinL' ||
      p.name === 'footL' ||
      p.name === 'thighR' ||
      p.name === 'shinR' ||
      p.name === 'footR';
    const lenScale = isArm ? armY : isLeg ? legY : p.name === 'head' ? radHead : torsoY;
    const radScale = isArm || isLeg ? radLimb : p.name === 'head' ? radHead : radTorso;
    const iRatio = mScale * (0.65 * lenScale * lenScale + 0.35 * radScale * radScale);
    partInertiaRatios[p.name] = clamp(iRatio, 0.42, 7.5);
  }

  const jointSpecList: JointSpec[] = HUMANOID_JOINTS.map((j) => {
    let anchorParent = { ...j.anchorParent };
    let anchorChild = { ...j.anchorChild };
    if (j.name === 'spine') {
      anchorParent = { x: 0, y: spineParentY, z: 0 };
      anchorChild = { x: 0, y: spineChildY, z: 0 };
    } else if (j.name === 'neck') {
      anchorParent = { x: 0, y: neckParentY, z: neckParentZ };
      anchorChild = { x: 0, y: neckChildY, z: 0 };
    } else if (j.name === 'shoulderL' || j.name === 'shoulderR') {
      const sign = j.name === 'shoulderL' ? 1 : -1;
      anchorParent = { x: sign * shoulderAbsX, y: shoulderInTorsoY, z: 0 };
      anchorChild = { x: 0, y: upperArmHalfLen, z: 0 };
    } else if (j.name === 'elbowL' || j.name === 'elbowR') {
      anchorParent = { x: 0, y: -upperArmHalfLen, z: 0 };
      anchorChild = { x: 0, y: lowerArmHalfLen, z: 0 };
    } else if (j.name === 'wristL' || j.name === 'wristR') {
      anchorParent = { x: 0, y: -lowerArmHalfLen, z: 0 };
      anchorChild = { x: 0, y: wristToHandY, z: 0 };
    } else if (j.name === 'hipL' || j.name === 'hipR') {
      const sign = j.name === 'hipL' ? 1 : -1;
      anchorParent = { x: sign * hipAbsX, y: hipInPelvisY, z: 0 };
      anchorChild = { x: 0, y: thighHalfTop, z: 0 };
    } else if (j.name === 'kneeL' || j.name === 'kneeR') {
      anchorParent = { x: 0, y: -thighHalfBot, z: 0 };
      anchorChild = { x: 0, y: shinHalf, z: 0 };
    } else if (j.name === 'ankleL' || j.name === 'ankleR') {
      anchorParent = { x: 0, y: -shinHalf, z: 0 };
      anchorChild = { x: 0, y: footHalfY, z: footAnkleZ };
    }

    const inertiaRatio = partInertiaRatios[j.child];
    return {
      ...j,
      anchorParent,
      anchorChild,
      inertiaRatio,
      kp: j.kp * inertiaRatio * m.jointStiffnessScale,
      kd: j.kd * inertiaRatio * Math.sqrt(m.jointStiffnessScale),
      maxTorque: j.maxTorque * inertiaRatio * m.muscleStrengthScale,
    };
  });

  const jointSpecs = Object.fromEntries(
    jointSpecList.map((j) => [j.name, j]),
  ) as Record<JointName, JointSpec>;

  const torsoInertiaRatio = clamp(
    metrics.massRatio * (0.65 * torsoY * torsoY + 0.35 * radTorso * radTorso),
    0.45,
    7.5,
  );

  return {
    morphology: m,
    metrics,
    morphologyKey: morphologyGeometrySignature(m),
    partSpecList,
    partSpecs,
    partInertiaRatios,
    jointSpecList,
    jointSpecs,
    basePelvisY,
    footHalfY,
    thighLen: thighHalfTop + thighHalfBot,
    shinLen: 2 * shinHalf,
    upperArmLen: 2 * upperArmHalfLen,
    lowerArmHandLen: 2 * lowerArmHalfLen + wristToHandY,
    leftShoulderInTorso: { x: shoulderAbsX, y: shoulderInTorsoY, z: 0 },
    rightShoulderInTorso: { x: -shoulderAbsX, y: shoulderInTorsoY, z: 0 },
    stanceLeadLeftLocal: { x: 0.135 * radTorso, y: 0, z: 0.19 * legY },
    stanceRearRightLocal: { x: -0.145 * radTorso, y: 0, z: -0.19 * legY },
    legScale: legY,
    armScale: armY,
    torsoScale: torsoY,
    radTorso,
    massRatio: metrics.massRatio,
    torsoInertiaRatio,
  };
}

export interface HumanoidRig {
  fighterId: FighterId;
  team: TeamId;
  slotIndex: number;
  name: string;
  config: BodyConfig;
  morphology: MorphologyProfile;
  metrics: MorphologyMetrics;
  morphologyKey: string;
  scaledSpecs: ScaledHumanoidSpecs;
  partSpecList: BodyPartSpec[];
  partSpecs: Record<BodyPartName, BodyPartSpec>;
  jointSpecList: JointSpec[];
  jointSpecs: Record<JointName, JointSpec>;
  parts: Record<BodyPartName, RAPIER.RigidBody>;
  colliders: Record<BodyPartName, RAPIER.Collider>;
  joints: Record<JointName, RAPIER.ImpulseJoint>;
  totalMass: number;
  staggerTimer: number;
  staggerStiffnessFloor: number;
  /** Brief lower-body balance-PD dip timer after tripping over cobblestones or loose weapons */
  tripBalanceTimer: number;
  /** Per-fighter cooldown preventing infinite chaining of trip stumbles */
  tripCooldownTimer: number;
  knockdownTimer: number;
  isKnockedDown: boolean;
  facingYaw: number;
  walkPhase: number;
  /** Short inward-torque dampener after hitting opponent armor/torso to stop blade clipping */
  weaponArrestTimer: number;
  /** Outward unit normal pointing FROM opponent INTO attacker's weapon */
  weaponArrestNormal: Vec3;
  /** Grounded two-phase stance vs. swing footwork controller state */
  footwork: FootworkState;
  /** Live 3-pillar physiology (localized integrity, blood mL, bleed, CNS head-G shock, pathologies) */
  physiology: PhysiologyState;
  /** Live 3-compartment thermodynamic bioenergetics (Watts, METs, VO2 max, ATP-PCr, EPOC, kcal) */
  bioenergetics: BioenergeticsState;
  /** Instantaneous mechanical power accumulated on the last physics substep (Watts) */
  lastSubstepMechanicalWatts: number;
  /** 80ms low-pass filtered joint angular velocity (filters 240Hz contact/PD micro-chatter) */
  smoothedJointAngVel: Record<JointName, Vec3>;
  /** 80ms low-pass filtered pelvis XZ translational velocity */
  smoothedPelvisVelXZ: { x: number; z: number };
  /** Optional campaign/pre-bout initial wounds preserved across reset() */
  initialPhysiology?: InitialPhysiologyConfig;
  /** Strength-adaptive two-handed vs. one-handed grip policy */
  gripMode: GripMode;
  /** Active Bio-Economic conflict level (may escalate mid-bout) */
  conflictLevel: ConflictLevelId;
  /** Initial Bio-Economic conflict level for this bout */
  initialConflictLevel: ConflictLevelId;
  /** True if fighter escalated conflict level mid-bout */
  escalated: boolean;
  /** True if mid-bout escalation is enabled for this fighter */
  allowEscalation: boolean;
  /** Continuous seconds sustaining yieldIntent > 0.72 (0.45s triggers physical YIELD) */
  yieldHoldTimer: number;
  /** True once fighter physically yielded (weapon dropped, defensive cover posture) */
  yielded: boolean;
  /** True if fighter disengaged across outer perimeter */
  escaped: boolean;
  /** Restraint violations committed during this bout */
  restraintViolations: number;
  /** Cumulative impact severity dealt to opposing team this bout */
  damageDealtToOpponent: number;
  /** Cumulative impact severity taken from opposing team this bout */
  damageTakenFromOpponent: number;
  /** Exact pelvis height above floor immediately after neutral-stance FK spawn/reset */
  spawnedPelvisY: number;
  /** Smooth initial PD motor authority ramp timer to eliminate frame-0 snap */
  spawnRampTimer: number;
  lastAction: Action;
}

export function createDefaultAction(facingYaw: number): Action {
  return {
    moveVelocityXZ: { x: 0, y: 0, z: 0 },
    facingYaw,
    pelvisHeightOffset: 0,
    torsoLeanPitch: 0.06,
    torsoTwistYaw: 0,
    jointTargets: {
      shoulderR: { eulerXYZ: { x: -0.55, y: 0.15, z: -0.2 } },
      elbowR: { eulerXYZ: { x: -1.15, y: 0, z: 0 } },
      wristR: { eulerXYZ: { x: 0.1, y: 0, z: 0 } },
      shoulderL: { eulerXYZ: { x: -0.45, y: -0.2, z: 0.25 } },
      elbowL: { eulerXYZ: { x: -1.25, y: 0, z: 0 } },
      wristL: { eulerXYZ: { x: 0, y: 0, z: 0 } },
    },
    intentLabel: 'Ready Guard',
    isAttacking: false,
    attackPhase: 'idle',
    guardPose: 'pflug',
  };
}

function computeInitialFootworkState(
  spawnGroundPos: Vec3,
  facingYaw: number,
  scaledSpecs: ScaledHumanoidSpecs,
): FootworkState {
  const yawQuat = quatFromEulerYXZ(facingYaw, 0, 0);
  const footY = spawnGroundPos.y + scaledSpecs.footHalfY;
  const leftWorld = addVec3(
    { x: spawnGroundPos.x, y: footY, z: spawnGroundPos.z },
    rotateVec3ByQuat(scaledSpecs.stanceLeadLeftLocal, yawQuat),
  );
  const rightWorld = addVec3(
    { x: spawnGroundPos.x, y: footY, z: spawnGroundPos.z },
    rotateVec3ByQuat(scaledSpecs.stanceRearRightLocal, yawQuat),
  );
  return {
    stanceFoot: 'left',
    stanceWorldPos: leftWorld,
    swingStartPos: rightWorld,
    swingTargetPos: rightWorld,
    swingProgress: 0,
    isStepping: false,
    leftFootGrounded: true,
    rightFootGrounded: true,
  };
}

/**
 * Computes the world-space minimum Y coordinate of a cuboid body (exact OBB vertical extent).
 */
function computeFootMinWorldY(body: RAPIER.RigidBody, spec: BodyPartSpec): number {
  const pos = body.translation();
  const rot: Quat = body.rotation();
  const he = spec.halfExtents ?? { x: 0.055, y: 0.04, z: 0.11 };
  const ex = rotateVec3ByQuat({ x: he.x, y: 0, z: 0 }, rot);
  const ey = rotateVec3ByQuat({ x: 0, y: he.y, z: 0 }, rot);
  const ez = rotateVec3ByQuat({ x: 0, y: 0, z: he.z }, rot);
  const extentY = Math.abs(ex.y) + Math.abs(ey.y) + Math.abs(ez.y);
  return pos.y - extentY;
}

/**
 * Kinematic forward-kinematics setter for a leg chain (`hip -> thigh -> knee -> shin -> ankle -> foot`)
 * with zero joint anchor constraint violation.
 */
function poseLegChainFK(
  rig: HumanoidRig,
  side: 'left' | 'right',
  ik: { hip: Vec3; knee: Vec3; ankle: Vec3 },
): void {
  const pelvis = rig.parts.pelvis;
  const pPos = pelvis.translation();
  const pRot: Quat = pelvis.rotation();

  const hipJ = side === 'left' ? rig.jointSpecs.hipL : rig.jointSpecs.hipR;
  const kneeJ = side === 'left' ? rig.jointSpecs.kneeL : rig.jointSpecs.kneeR;
  const ankleJ = side === 'left' ? rig.jointSpecs.ankleL : rig.jointSpecs.ankleR;

  const thighBody = side === 'left' ? rig.parts.thighL : rig.parts.thighR;
  const shinBody = side === 'left' ? rig.parts.shinL : rig.parts.shinR;
  const footBody = side === 'left' ? rig.parts.footL : rig.parts.footR;
  const zero = { x: 0, y: 0, z: 0 };

  const hipWorld = addVec3(pPos, rotateVec3ByQuat(hipJ.anchorParent, pRot));
  const qThigh = quatMultiply(pRot, quatFromEulerXYZ(ik.hip.x, ik.hip.y, ik.hip.z));
  const thighPos = subVec3(hipWorld, rotateVec3ByQuat(hipJ.anchorChild, qThigh));

  const kneeWorld = addVec3(thighPos, rotateVec3ByQuat(kneeJ.anchorParent, qThigh));
  const qShin = quatMultiply(qThigh, quatFromEulerXYZ(ik.knee.x, ik.knee.y, ik.knee.z));
  const shinPos = subVec3(kneeWorld, rotateVec3ByQuat(kneeJ.anchorChild, qShin));

  const ankleWorld = addVec3(shinPos, rotateVec3ByQuat(ankleJ.anchorParent, qShin));
  const qFoot = quatMultiply(qShin, quatFromEulerXYZ(ik.ankle.x, ik.ankle.y, ik.ankle.z));
  const footPos = subVec3(ankleWorld, rotateVec3ByQuat(ankleJ.anchorChild, qFoot));

  for (const [body, pos, rot] of [
    [thighBody, thighPos, qThigh] as const,
    [shinBody, shinPos, qShin] as const,
    [footBody, footPos, qFoot] as const,
  ]) {
    body.setTranslation(pos, true);
    body.setRotation(rot, true);
    body.setLinvel(zero, true);
    body.setAngvel(zero, true);
    body.resetForces(true);
    body.resetTorques(true);
  }
}

/**
 * Poses all 15 rigid bodies into a balanced neutral ready stance via exact joint-anchor FK:
 * - Slightly bent knees in asymmetric martial stance matching footwork targets
 * - Torso slightly leaned (+0.05 rad) with arms & weapon already raised clear of the floor
 * - Exact vertical shift so minFootY === spawnGroundPos.y + 0.01 m (zero frame-0 floor penetration)
 * - Records rig.spawnedPelvisY and initializes rig.spawnRampTimer = 0.15 s
 */
export function poseNeutralReadyStanceFK(
  rig: HumanoidRig,
  spawnGroundPos: Vec3,
  facingYaw: number,
): void {
  const sc = rig.scaledSpecs;
  const zero = { x: 0, y: 0, z: 0 };
  const pelvisOrigin: Vec3 = {
    x: spawnGroundPos.x,
    y: spawnGroundPos.y + sc.basePelvisY,
    z: spawnGroundPos.z,
  };
  const pelvisQuat = quatFromEulerYXZ(facingYaw, 0, 0);

  for (const spec of rig.partSpecList) {
    const body = rig.parts[spec.name];
    const worldOffset = rotateVec3ByQuat(spec.offsetFromPelvis, pelvisQuat);
    const pos = addVec3(pelvisOrigin, worldOffset);
    body.setTranslation(pos, true);
    body.setRotation(pelvisQuat, true);
  }

  // Shift all 15 parts vertically so minFootY === spawnGroundPos.y + 0.002 m (zero frame-0 floor penetration)
  const minFootL = computeFootMinWorldY(rig.parts.footL, rig.partSpecs.footL);
  const minFootR = computeFootMinWorldY(rig.parts.footR, rig.partSpecs.footR);
  const minFootY = Math.min(minFootL, minFootR);
  const desiredMinFootY = spawnGroundPos.y + 0.002;
  const dy = desiredMinFootY - minFootY;

  for (const spec of rig.partSpecList) {
    const body = rig.parts[spec.name];
    const t = body.translation();
    body.setTranslation({ x: t.x, y: t.y + dy, z: t.z }, true);
    body.setLinvel(zero, true);
    body.setAngvel(zero, true);
    body.resetForces(true);
    body.resetTorques(true);
  }

  rig.footwork = computeInitialFootworkState(spawnGroundPos, facingYaw, sc);
  rig.spawnedPelvisY = rig.parts.pelvis.translation().y - spawnGroundPos.y;
  rig.spawnRampTimer = 0.6;
}

/**
 * Fast, zero-leak in-place reset of all 15 rigid bodies, velocities, and biomechanical state.
 */
export function resetHumanoidInPlace(
  rig: HumanoidRig,
  spawnGroundPos: Vec3,
  facingYaw: number,
): void {
  rig.colliders.footL.setFriction(1.55);
  rig.colliders.footR.setFriction(1.55);

  rig.staggerTimer = 0;
  rig.staggerStiffnessFloor = 1;
  rig.tripBalanceTimer = 0;
  rig.tripCooldownTimer = 0;
  rig.knockdownTimer = 0;
  rig.isKnockedDown = false;
  rig.facingYaw = facingYaw;
  rig.walkPhase = rig.slotIndex % 2 === 0 ? 0 : Math.PI;
  rig.weaponArrestTimer = 0;
  rig.weaponArrestNormal = { x: 0, y: 0, z: 0 };
  rig.physiology = createPhysiologyState(
    rig.initialPhysiology,
    rig.morphology.conditions,
    rig.metrics.totalMassKg,
  );
  rig.bioenergetics = createBioenergeticsState(
    rig.metrics.totalMassKg,
    rig.morphology.vo2Max,
    rig.physiology.bloodFraction,
  );
  rig.lastSubstepMechanicalWatts = 0;
  for (const jSpec of rig.jointSpecList) {
    rig.smoothedJointAngVel[jSpec.name] = { x: 0, y: 0, z: 0 };
  }
  rig.smoothedPelvisVelXZ = { x: 0, z: 0 };
  rig.conflictLevel = rig.initialConflictLevel;
  rig.escalated = false;
  rig.yieldHoldTimer = 0;
  rig.yielded = false;
  rig.escaped = false;
  rig.restraintViolations = 0;
  rig.damageDealtToOpponent = 0;
  rig.damageTakenFromOpponent = 0;
  rig.lastAction = createDefaultAction(facingYaw);

  poseNeutralReadyStanceFK(rig, spawnGroundPos, facingYaw);
}

export function spawnHumanoid(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  fighterId: FighterId,
  spawnGroundPos: Vec3,
  facingYaw: number,
  config: BodyConfig,
  colliderRegistry: Map<number, ColliderMeta>,
  morphologyInput?: MorphologyProfile,
  initialPhysiology?: InitialPhysiologyConfig,
  gripMode?: GripMode,
  slotMeta?: { team?: TeamId; slotIndex?: number; name?: string },
): HumanoidRig {
  const team: TeamId =
    slotMeta?.team ?? (String(fighterId).startsWith('red') ? 'red' : 'blue');
  const slotIndex = slotMeta?.slotIndex ?? resolveFighterSlot(fighterId);
  const fighterName = slotMeta?.name ?? String(fighterId).toUpperCase();
  const scaledSpecs = computeScaledHumanoidSpecs(morphologyInput ?? DEFAULT_MORPHOLOGY);
  const physiology = createPhysiologyState(
    initialPhysiology,
    scaledSpecs.morphology.conditions,
    scaledSpecs.metrics.totalMassKg,
  );
  const bioenergetics = createBioenergeticsState(
    scaledSpecs.metrics.totalMassKg,
    scaledSpecs.morphology.vo2Max,
    physiology.bloodFraction,
  );
  const resolvedGripMode: GripMode = gripMode ?? scaledSpecs.morphology.gripMode ?? 'auto';
  const pelvisOrigin: Vec3 = {
    x: spawnGroundPos.x,
    y: spawnGroundPos.y + scaledSpecs.basePelvisY,
    z: spawnGroundPos.z,
  };
  const rootQuat = quatFromEulerYXZ(facingYaw, 0, 0);

  const parts = {} as Record<BodyPartName, RAPIER.RigidBody>;
  const colliders = {} as Record<BodyPartName, RAPIER.Collider>;
  let totalMass = 0;

  for (const spec of scaledSpecs.partSpecList) {
    const worldOffset = rotateVec3ByQuat(spec.offsetFromPelvis, rootQuat);
    const pos = addVec3(pelvisOrigin, worldOffset);

    const bodyDesc = rapier.RigidBodyDesc.dynamic()
      .setTranslation(pos.x, pos.y, pos.z)
      .setRotation(rootQuat)
      .setLinearDamping(0.32)
      .setAngularDamping(1.1)
      .setCanSleep(false);

    if (
      spec.name === 'handR' ||
      spec.name === 'handL' ||
      spec.name === 'head' ||
      spec.name === 'torso'
    ) {
      bodyDesc.setCcdEnabled(true);
    }

    const body = world.createRigidBody(bodyDesc);
    if (
      spec.name === 'upperArmR' ||
      spec.name === 'lowerArmR' ||
      spec.name === 'handR' ||
      spec.name === 'upperArmL' ||
      spec.name === 'lowerArmL' ||
      spec.name === 'handL' ||
      spec.name === 'footL' ||
      spec.name === 'footR'
    ) {
      // Inertia-scaled rotational floor guarantees identical explicit-dt servo stability
      // from a ~48 kg Glass Prodigy all the way to a ~240 kg Ogre!
      const baseFloor =
        spec.name === 'upperArmR' || spec.name === 'upperArmL'
          ? 0.058
          : spec.name === 'lowerArmR' || spec.name === 'lowerArmL'
            ? 0.044
            : spec.name === 'footL' || spec.name === 'footR'
              ? 0.028
              : 0.034;
      const iFloor = baseFloor * scaledSpecs.partInertiaRatios[spec.name];
      body.setAdditionalMassProperties(
        0.04 * scaledSpecs.massRatio,
        { x: 0, y: 0, z: 0 },
        { x: iFloor, y: iFloor, z: iFloor },
        { x: 0, y: 0, z: 0, w: 1 },
        true,
      );
    }
    parts[spec.name] = body;
    totalMass += spec.mass;

    let colDesc: RAPIER.ColliderDesc;
    if (spec.shape === 'box' && spec.halfExtents) {
      colDesc = rapier.ColliderDesc.cuboid(
        spec.halfExtents.x,
        spec.halfExtents.y,
        spec.halfExtents.z,
      );
    } else if (spec.shape === 'sphere' && spec.radius) {
      colDesc = rapier.ColliderDesc.ball(spec.radius);
    } else {
      colDesc = rapier.ColliderDesc.capsule(
        spec.halfHeight ?? 0.12,
        spec.radius ?? 0.05,
      );
    }

    const isFoot = spec.name === 'footL' || spec.name === 'footR';
    const partGroups = getFighterBodyCollisionGroups(slotIndex, spec.name);
    colDesc
      .setMass(spec.mass)
      .setFriction(isFoot ? 1.55 : 0.45)
      .setRestitution(0.08)
      .setCollisionGroups(partGroups)
      .setActiveEvents(
        rapier.ActiveEvents.COLLISION_EVENTS |
          rapier.ActiveEvents.CONTACT_FORCE_EVENTS,
      )
      .setContactForceEventThreshold(0.5);

    const collider = world.createCollider(colDesc, body);
    colliders[spec.name] = collider;
    colliderRegistry.set(collider.handle, {
      kind: 'limb',
      fighterId,
      team,
      slotIndex,
      bodyPart: spec.name,
    });
  }

  const joints = {} as Record<JointName, RAPIER.ImpulseJoint>;
  for (const jSpec of scaledSpecs.jointSpecList) {
    const parentBody = parts[jSpec.parent];
    const childBody = parts[jSpec.child];
    let jData: RAPIER.JointData;
    if (jSpec.kind === 'revolute' && jSpec.axis) {
      jData = rapier.JointData.revolute(
        jSpec.anchorParent,
        jSpec.anchorChild,
        jSpec.axis,
      );
    } else {
      jData = rapier.JointData.spherical(jSpec.anchorParent, jSpec.anchorChild);
    }

    const joint = world.createImpulseJoint(jData, parentBody, childBody, true);
    joint.setContactsEnabled(false);
    if (jSpec.kind === 'revolute' && jSpec.limits) {
      const rom = getEffectiveJointRom(jSpec.name, physiology.conditions);
      const limMin = rom.contracted ? rom.minLim : jSpec.limits[0];
      const limMax = rom.contracted ? rom.maxLim : jSpec.limits[1];
      (joint as RAPIER.RevoluteImpulseJoint).setLimits(limMin, limMax);
    }
    joints[jSpec.name] = joint;
  }

  const resolvedConfig: BodyConfig = {
    ...config,
    height: scaledSpecs.metrics.heightMeters,
    totalMass,
  };

  const rig: HumanoidRig = {
    fighterId,
    team,
    slotIndex,
    name: fighterName,
    config: resolvedConfig,
    morphology: scaledSpecs.morphology,
    metrics: scaledSpecs.metrics,
    morphologyKey: scaledSpecs.morphologyKey,
    scaledSpecs,
    partSpecList: scaledSpecs.partSpecList,
    partSpecs: scaledSpecs.partSpecs,
    jointSpecList: scaledSpecs.jointSpecList,
    jointSpecs: scaledSpecs.jointSpecs,
    parts,
    colliders,
    joints,
    totalMass,
    staggerTimer: 0,
    staggerStiffnessFloor: 1,
    tripBalanceTimer: 0,
    tripCooldownTimer: 0,
    knockdownTimer: 0,
    isKnockedDown: false,
    facingYaw,
    walkPhase: slotIndex % 2 === 0 ? 0 : Math.PI,
    weaponArrestTimer: 0,
    weaponArrestNormal: { x: 0, y: 0, z: 0 },
    footwork: computeInitialFootworkState(spawnGroundPos, facingYaw, scaledSpecs),
    physiology,
    bioenergetics,
    lastSubstepMechanicalWatts: 0,
    smoothedJointAngVel: Object.fromEntries(
      scaledSpecs.jointSpecList.map((j) => [j.name, { x: 0, y: 0, z: 0 }]),
    ) as Record<JointName, Vec3>,
    smoothedPelvisVelXZ: { x: 0, z: 0 },
    initialPhysiology: cloneInitialPhysiology(initialPhysiology),
    gripMode: resolvedGripMode,
    conflictLevel: 'lethal',
    initialConflictLevel: 'lethal',
    escalated: false,
    allowEscalation: false,
    yieldHoldTimer: 0,
    yielded: false,
    escaped: false,
    restraintViolations: 0,
    damageDealtToOpponent: 0,
    damageTakenFromOpponent: 0,
    spawnedPelvisY: scaledSpecs.basePelvisY * (0.895 / STANDING_PELVIS_HEIGHT),
    spawnRampTimer: 0.15,
    lastAction: createDefaultAction(facingYaw),
  };

  poseNeutralReadyStanceFK(rig, spawnGroundPos, facingYaw);
  return rig;
}

export function getEffectiveStiffnessScale(rig: HumanoidRig): number {
  if (isPhysiologicallyIncapacitated(rig.physiology)) {
    // Hemorrhagic collapse, CNS knockout, or structural collapse -> natural ragdoll collapse
    return 0.025;
  }
  const bioMod = computeBioenergeticsFatigueModifiers(rig.bioenergetics);
  let scale = rig.config.jointStiffnessScale * bioMod.sustainedStiffnessScale;
  if (rig.staggerTimer > 0) {
    scale *= rig.staggerStiffnessFloor;
  }
  if (rig.physiology.cnsShock > 0.15) {
    scale *= clamp(1 - rig.physiology.cnsShock * 0.35, 0.58, 1.0);
  } else if (rig.physiology.concussionTimer > 0.05) {
    scale *= 0.88;
  }
  return scale;
}

export function computeHumanoidGroundStatus(
  rig: HumanoidRig,
  sampleGroundY: (x: number, z: number) => number,
): {
  groundedFeet: number;
  leftFootGrounded: boolean;
  rightFootGrounded: boolean;
  groundY: number;
  torsoUpY: number;
} {
  const footLPos = rig.parts.footL.translation();
  const footRPos = rig.parts.footR.translation();
  const pelvisPos = rig.parts.pelvis.translation();
  const groundL = sampleGroundY(footLPos.x, footLPos.z);
  const groundR = sampleGroundY(footRPos.x, footRPos.z);
  const groundPelvis = sampleGroundY(pelvisPos.x, pelvisPos.z);

  // Foot half-height scaled by morphology (heel/toe pitch lifts center while sole touches floor)
  const footGroundTol = rig.scaledSpecs.footHalfY + 0.089 * Math.max(0.85, rig.scaledSpecs.legScale);
  const leftFootGrounded = footLPos.y - groundL < footGroundTol && footLPos.y - groundL > -0.1;
  const rightFootGrounded = footRPos.y - groundR < footGroundTol && footRPos.y - groundR > -0.1;
  const groundedFeet = (leftFootGrounded ? 1 : 0) + (rightFootGrounded ? 1 : 0);

  const torsoRot = rig.parts.torso.rotation();
  const torsoUp = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, torsoRot);

  return {
    groundedFeet,
    leftFootGrounded,
    rightFootGrounded,
    groundY: groundPelvis,
    torsoUpY: torsoUp.y,
  };
}

/**
 * Analytical 2-bone leg IK in pelvis-local coordinates (morphology-scaled thighLen & shinLen).
 */
function solveAnalyticalLegIK(
  hipWorldPos: Vec3,
  targetFootWorld: Vec3,
  pelvisInvQuat: Quat,
  footYawLocal: number,
  thighLen = 0.39,
  shinLen = 0.4,
): { hip: Vec3; knee: Vec3; ankle: Vec3 } {
  const diffWorld = subVec3(targetFootWorld, hipWorldPos);
  const local = rotateVec3ByQuat(diffWorld, pelvisInvQuat);

  const L1 = thighLen;
  const L2 = shinLen;
  const rawDist = Math.hypot(local.x, local.y, local.z);
  const d = clamp(rawDist, 0.24 * ((L1 + L2) / 0.79), L1 + L2 - 0.015);

  const cosKneeInner = clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1);
  const kneeBend = clamp(Math.PI - Math.acos(cosKneeInner), 0.1, 2.05);

  const cosAlpha = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const alpha = Math.acos(cosAlpha);

  const downDist = Math.max(0.18 * ((L1 + L2) / 0.79), -local.y);
  const phi = Math.atan2(local.z, downDist); // + when foot is forward (+Z)
  const hipPitch = clamp(-(phi + alpha), -1.25, 0.85);
  const hipRoll = clamp(Math.atan2(local.x, downDist), -0.42, 0.42);
  const anklePitch = clamp(-(hipPitch + kneeBend), -0.65, 0.65);
  const ankleRoll = clamp(-hipRoll * 0.72, -0.35, 0.35);

  const hipYaw = clamp(footYawLocal * 0.22, -0.18, 0.18);
  const ankleYaw = clamp(footYawLocal - hipYaw, -0.55, 0.55);

  return {
    hip: { x: hipPitch, y: hipYaw, z: hipRoll },
    knee: { x: kneeBend, y: 0, z: 0 },
    ankle: { x: anklePitch, y: ankleYaw, z: ankleRoll },
  };
}

const UPPER_ARM_LEN = 0.27;
const LOWER_ARM_HAND_LEN = 0.295;

/**
 * Exact 3D analytical 2-bone arm IK for left arm (`shoulderL` + `elbowL`) in torso-local frame.
 */
export function solveAnalyticalLeftArmIK(
  shoulderWorldPos: Vec3,
  targetHandWorld: Vec3,
  torsoRot: Quat,
  upperArmLen = UPPER_ARM_LEN,
  lowerArmHandLen = LOWER_ARM_HAND_LEN,
): { qShoulderRel: Quat; elbowFlexX: number } {
  const torsoInv = quatConjugate(torsoRot);
  const p = rotateVec3ByQuat(subVec3(targetHandWorld, shoulderWorldPos), torsoInv);
  const rawDist = Math.hypot(p.x, p.y, p.z);
  const L1 = upperArmLen;
  const L2 = lowerArmHandLen;

  if (rawDist < 1e-4) {
    return {
      qShoulderRel: quatFromEulerXYZ(-0.85, -0.35, 0.22),
      elbowFlexX: -1.65,
    };
  }

  const u = scaleVec3(p, 1 / rawDist);
  const d = clamp(rawDist, 0.08 * ((L1 + L2) / 0.565), L1 + L2 - 0.004);

  const cosInner = clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1);
  const beta = clamp(Math.PI - Math.acos(cosInner), 0.08, 2.35);

  const cosAlpha = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const alpha = Math.acos(cosAlpha);

  const poleHint = normalizeVec3({ x: 0.62, y: -0.76, z: -0.18 });
  const proj = dotVec3(poleHint, u);
  let bendNormal = subVec3(poleHint, scaleVec3(u, proj));
  const bendLen = Math.hypot(bendNormal.x, bendNormal.y, bendNormal.z);
  if (bendLen < 1e-4) {
    const fallback = Math.abs(u.x) < 0.85 ? { x: 1, y: 0, z: 0 } : { x: 0, y: -1, z: 0 };
    bendNormal = normalizeVec3(subVec3(fallback, scaleVec3(u, dotVec3(fallback, u))));
  } else {
    bendNormal = scaleVec3(bendNormal, 1 / bendLen);
  }

  const d1 = normalizeVec3(
    addVec3(scaleVec3(u, Math.cos(alpha)), scaleVec3(bendNormal, Math.sin(alpha))),
  );
  const yAxis = { x: -d1.x, y: -d1.y, z: -d1.z };

  let zAxis = subVec3(u, scaleVec3(d1, dotVec3(u, d1)));
  const zLen = Math.hypot(zAxis.x, zAxis.y, zAxis.z);
  if (zLen < 1e-4) {
    zAxis = { x: -bendNormal.x, y: -bendNormal.y, z: -bendNormal.z };
  } else {
    zAxis = scaleVec3(zAxis, 1 / zLen);
  }
  const xAxis = normalizeVec3(crossVec3(yAxis, zAxis));
  const orthoZ = normalizeVec3(crossVec3(xAxis, yAxis));

  return {
    qShoulderRel: quatFromBasis(xAxis, yAxis, orthoZ),
    elbowFlexX: -beta,
  };
}

/**
 * Kinematic forward-kinematics setter for either arm chain at spawn/reset (zero joint anchor violation).
 */
export function poseArmChainFK(
  rig: HumanoidRig,
  side: 'left' | 'right',
  qShoulderRel: Quat,
  elbowFlexX: number,
  wristEuler: Vec3 = { x: 0, y: 0, z: 0 },
): void {
  const torso = rig.parts.torso;
  const torsoPos = torso.translation();
  const torsoRot: Quat = torso.rotation();
  const shoulderJoint = side === 'left' ? rig.jointSpecs.shoulderL : rig.jointSpecs.shoulderR;
  const elbowJoint = side === 'left' ? rig.jointSpecs.elbowL : rig.jointSpecs.elbowR;
  const wristJoint = side === 'left' ? rig.jointSpecs.wristL : rig.jointSpecs.wristR;
  const upperBody = side === 'left' ? rig.parts.upperArmL : rig.parts.upperArmR;
  const lowerBody = side === 'left' ? rig.parts.lowerArmL : rig.parts.lowerArmR;
  const handBody = side === 'left' ? rig.parts.handL : rig.parts.handR;
  const zero = { x: 0, y: 0, z: 0 };

  const shoulderWorld = addVec3(torsoPos, rotateVec3ByQuat(shoulderJoint.anchorParent, torsoRot));
  const qUpper = quatMultiply(torsoRot, qShoulderRel);
  const upperPos = subVec3(shoulderWorld, rotateVec3ByQuat(shoulderJoint.anchorChild, qUpper));

  const elbowWorld = addVec3(upperPos, rotateVec3ByQuat(elbowJoint.anchorParent, qUpper));
  const qLower = quatMultiply(qUpper, quatFromEulerXYZ(elbowFlexX, 0, 0));
  const lowerPos = subVec3(elbowWorld, rotateVec3ByQuat(elbowJoint.anchorChild, qLower));

  const wristWorld = addVec3(lowerPos, rotateVec3ByQuat(wristJoint.anchorParent, qLower));
  const qHand = quatMultiply(
    qLower,
    quatFromEulerXYZ(wristEuler.x, wristEuler.y, wristEuler.z),
  );
  const handPos = subVec3(wristWorld, rotateVec3ByQuat(wristJoint.anchorChild, qHand));

  for (const [body, pos, rot] of [
    [upperBody, upperPos, qUpper] as const,
    [lowerBody, lowerPos, qLower] as const,
    [handBody, handPos, qHand] as const,
  ]) {
    body.setTranslation(pos, true);
    body.setRotation(rot, true);
    body.setLinvel(zero, true);
    body.setAngvel(zero, true);
    body.resetForces(true);
    body.resetTorques(true);
  }
}

/**
 * Immediately seats `leftArm` (`upperArmL`, `lowerArmL`, `handL`) onto a world-space off-hand
 * weapon grip point at spawn / `reset()` using exact morphology-scaled 2-bone analytical IK + FK.
 */
export function seatLeftArmOnTargetWorld(
  rig: HumanoidRig,
  targetHandWorld: Vec3,
): void {
  const torsoPos = rig.parts.torso.translation();
  const torsoRot: Quat = rig.parts.torso.rotation();
  const shoulderLWorld = addVec3(
    torsoPos,
    rotateVec3ByQuat(rig.scaledSpecs.leftShoulderInTorso, torsoRot),
  );
  const ik = solveAnalyticalLeftArmIK(
    shoulderLWorld,
    targetHandWorld,
    torsoRot,
    rig.scaledSpecs.upperArmLen,
    rig.scaledSpecs.lowerArmHandLen,
  );
  poseArmChainFK(rig, 'left', ik.qShoulderRel, ik.elbowFlexX);
}

export interface HumanoidPDOptions {
  /** Active two-handed grip (drives left arm via analytical 2-bone IK toward offhandTargetWorld) */
  offhandGripActive?: boolean;
  /** World-space target position of the two-handed weapon's off-hand grip point */
  offhandTargetWorld?: Vec3;
  /** Held primary weapon mass (kg) for inertia-scaled gains & analytical gravity compensation */
  heldWeaponMass?: number;
  /** Held primary weapon rotational inertia (kg·m^2) about handR wrist */
  heldWeaponInertia?: number;
  /** Held primary weapon center-of-mass in handR local space */
  heldWeaponComInHand?: Vec3;
  /** Held off-hand shield/buckler mass (kg) for crisp I.33 guard gravity compensation */
  heldShieldMass?: number;
  /** Current arena floor friction coefficient (scales grounded foot traction) */
  floorFriction?: number;
  /** True when wielding a heavy 2H weapon one-handed due to armL injury (reduces swing torque & recovery) */
  forcedWeakOneHanded?: boolean;
}

/**
 * Step internal joint PD torque servos, inertia-scaled/gravity-compensated weapon arm control,
 * contact-normal torque arrest, and grounded foot-planted bipedal locomotion.
 */
export function applyHumanoidPDControl(
  rig: HumanoidRig,
  action: Action,
  dt: number,
  sampleGroundY: (x: number, z: number) => number,
  options?: HumanoidPDOptions,
): void {
  rig.lastAction = action;

  if (rig.staggerTimer > 0) {
    rig.staggerTimer = Math.max(0, rig.staggerTimer - dt);
    if (rig.staggerTimer <= 0) {
      rig.staggerStiffnessFloor = 1;
    }
  }
  if (rig.tripBalanceTimer > 0) {
    rig.tripBalanceTimer = Math.max(0, rig.tripBalanceTimer - dt);
  }
  if (rig.tripCooldownTimer > 0) {
    rig.tripCooldownTimer = Math.max(0, rig.tripCooldownTimer - dt);
  }
  if (rig.weaponArrestTimer > 0) {
    rig.weaponArrestTimer = Math.max(0, rig.weaponArrestTimer - dt);
  }
  if (rig.spawnRampTimer > 0) {
    rig.spawnRampTimer = Math.max(0, rig.spawnRampTimer - dt);
  }

  const phys = rig.physiology;
  const alive = !isPhysiologicallyIncapacitated(phys);
  const bioMod = computeBioenergeticsFatigueModifiers(rig.bioenergetics);
  const stiffnessScale = getEffectiveStiffnessScale(rig);
  const dampingScale =
    !alive ? 0.15 : rig.config.jointDampingScale * Math.sqrt(Math.max(0.2, stiffnessScale));
  let substepMechanicalWatts = 0;
  let substepExtraMetabolicWatts = 0;

  // Snapshot post-constraint angular velocities BEFORE any substep torque impulses are applied,
  // preventing un-constrained Rapier impulse spikes from inflating biomechanical power readings.
  const preStepAngVel = {} as Record<BodyPartName, Vec3>;
  if (alive) {
    for (const partSpec of rig.partSpecList) {
      const av = rig.parts[partSpec.name].angvel();
      preStepAngVel[partSpec.name] = { x: av.x, y: av.y, z: av.z };
    }
  }

  const pelvis = rig.parts.pelvis;
  const torso = rig.parts.torso;
  const pPos = pelvis.translation();
  const pVel = pelvis.linvel();
  const pRot: Quat = pelvis.rotation();
  const pAngVel = pelvis.angvel();

  const groundStatus = computeHumanoidGroundStatus(rig, sampleGroundY);
  const { groundedFeet, leftFootGrounded, rightFootGrounded, groundY, torsoUpY } = groundStatus;
  rig.footwork.leftFootGrounded = leftFootGrounded;
  rig.footwork.rightFootGrounded = rightFootGrounded;

  // Check knockdown state (height thresholds scaled proportionally to leg length)
  const sc = rig.scaledSpecs;
  const heightAboveGround = pPos.y - groundY;
  const knockdownMinY = 0.5 * sc.legScale;
  const standRecoveryY = 0.72 * sc.legScale;
  if (!alive || (heightAboveGround < knockdownMinY && torsoUpY < 0.45)) {
    rig.knockdownTimer += dt;
    if (rig.knockdownTimer > 0.45) {
      rig.isKnockedDown = true;
    }
  } else {
    rig.knockdownTimer = Math.max(0, rig.knockdownTimer - dt * 1.5);
    if (heightAboveGround > standRecoveryY && torsoUpY > 0.65) {
      rig.isKnockedDown = false;
    }
  }

  // Physical Yield posture override: once yielded, stop swinging, raise arms to shield head/vitals,
  // and step cautiously back rather than advancing.
  let effectiveAction = action;
  if (rig.yielded && alive && !rig.isKnockedDown) {
    const sinY = Math.sin(rig.facingYaw);
    const cosY = Math.cos(rig.facingYaw);
    const fwdDot = action.moveVelocityXZ.x * sinY + action.moveVelocityXZ.z * cosY;
    const backSpeed = Math.min(-0.35, Math.min(0, fwdDot));
    effectiveAction = {
      ...action,
      moveVelocityXZ: {
        x: sinY * backSpeed,
        y: 0,
        z: cosY * backSpeed,
      },
      pelvisHeightOffset: -0.05,
      torsoLeanPitch: 0.14,
      torsoTwistYaw: 0,
      jointTargets: {
        shoulderR: { eulerXYZ: { x: -1.42, y: 0.48, z: -0.22 }, stiffness: 165, damping: 12 },
        elbowR: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
        wristR: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
        shoulderL: { eulerXYZ: { x: -1.42, y: -0.48, z: 0.22 }, stiffness: 165, damping: 12 },
        elbowL: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
        wristL: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
      },
      wristPitch: 0.05,
      wristRoll: 0,
      isAttacking: false,
      attackPhase: 'idle',
      guardPose: 'boxing_high',
      intentLabel: 'Yielded (Cover)',
    };
    rig.lastAction = effectiveAction;
  }

  // Smoothly track desired facing yaw (gated when airborne so suspended fighters don't spin freely)
  const yawDiff = angleWrap(effectiveAction.facingYaw - rig.facingYaw);
  const yawRateLimit = groundedFeet > 0 ? 6.5 : 1.5;
  rig.facingYaw = angleWrap(rig.facingYaw + clamp(yawDiff, -yawRateLimit * dt, yawRateLimit * dt));

  const legMobility = computeLegMobilityFactors(phys);
  const desiredMoveX = effectiveAction.moveVelocityXZ.x * legMobility.speedScale;
  const desiredMoveZ = effectiveAction.moveVelocityXZ.z * legMobility.speedScale;
  const horizSpeed = Math.hypot(pVel.x, pVel.z);
  const desiredSpeed = Math.hypot(desiredMoveX, desiredMoveZ);
  const stepSpeed = Math.max(horizSpeed, desiredSpeed * 0.75);
  if (stepSpeed > 0.12 && groundedFeet > 0 && alive) {
    rig.walkPhase += (stepSpeed / Math.max(0.75, sc.legScale)) * 5.2 * dt;
  } else {
    rig.walkPhase += (0 - Math.sin(rig.walkPhase)) * 2.5 * dt;
  }

  // Real mechanical locomotion power baseline: computed directly from actual impulses & joint work below!

  // 1. Two-Phase Foot-Planted Stepping State Machine & Analytical 2-Bone Leg IK
  const hasGroundContact = groundedFeet > 0;
  const floorFriction = clamp(options?.floorFriction ?? 0.95, 0.08, 1.8);
  const fw = rig.footwork;
  const footHalfY = sc.footHalfY;

  const yawQuat = quatFromEulerYXZ(rig.facingYaw, 0, 0);
  const idealLOffset = rotateVec3ByQuat(sc.stanceLeadLeftLocal, yawQuat);
  const idealROffset = rotateVec3ByQuat(sc.stanceRearRightLocal, yawQuat);
  const idealLWorld: Vec3 = {
    x: pPos.x + idealLOffset.x,
    y: sampleGroundY(pPos.x + idealLOffset.x, pPos.z + idealLOffset.z) + footHalfY,
    z: pPos.z + idealLOffset.z,
  };
  const idealRWorld: Vec3 = {
    x: pPos.x + idealROffset.x,
    y: sampleGroundY(pPos.x + idealROffset.x, pPos.z + idealROffset.z) + footHalfY,
    z: pPos.z + idealROffset.z,
  };

  const footLBody = rig.parts.footL;
  const footRBody = rig.parts.footR;
  const footLPos = footLBody.translation();
  const footRPos = footRBody.translation();

  if (alive && !rig.isKnockedDown && hasGroundContact) {
    const stanceBody = fw.stanceFoot === 'left' ? footLBody : footRBody;
    const swingBody = fw.stanceFoot === 'left' ? footRBody : footLBody;
    const stancePos = stanceBody.translation();
    const swingPos = swingBody.translation();
    const idealStance = fw.stanceFoot === 'left' ? idealLWorld : idealRWorld;
    const idealSwing = fw.stanceFoot === 'left' ? idealRWorld : idealLWorld;

    const stanceDrift = Math.hypot(
      fw.stanceWorldPos.x - idealStance.x,
      fw.stanceWorldPos.z - idealStance.z,
    );
    const swingDrift = Math.hypot(
      swingPos.x - idealSwing.x,
      swingPos.z - idealSwing.z,
    );

    if (
      Math.hypot(fw.stanceWorldPos.x - stancePos.x, fw.stanceWorldPos.z - stancePos.z) >
      0.42 * sc.legScale
    ) {
      fw.stanceWorldPos = {
        x: stancePos.x,
        y: sampleGroundY(stancePos.x, stancePos.z) + footHalfY,
        z: stancePos.z,
      };
    }

    if (!fw.isStepping) {
      const shouldStep =
        (desiredSpeed > 0.14 &&
          (stanceDrift > 0.11 * sc.legScale || swingDrift > 0.14 * sc.legScale)) ||
        stanceDrift > 0.44 * sc.legScale ||
        swingDrift > 0.46 * sc.legScale;

      if (shouldStep) {
        fw.stanceWorldPos = {
          x: stancePos.x,
          y: sampleGroundY(stancePos.x, stancePos.z) + footHalfY,
          z: stancePos.z,
        };
        fw.swingStartPos = { x: swingPos.x, y: swingPos.y, z: swingPos.z };

        const swingLegPush =
          fw.stanceFoot === 'left' ? legMobility.rightPushScale : legMobility.leftPushScale;
        const leadDist = clamp(desiredSpeed * 0.22 * swingLegPush, 0, 0.34 * sc.legScale * swingLegPush);
        const dirScale = desiredSpeed > 0.08 ? leadDist / desiredSpeed : 0;
        const tx = idealSwing.x + desiredMoveX * dirScale;
        const tz = idealSwing.z + desiredMoveZ * dirScale;
        fw.swingTargetPos = {
          x: tx,
          y: sampleGroundY(tx, tz) + footHalfY,
          z: tz,
        };
        fw.swingProgress = 0;
        fw.isStepping = true;
      }
    } else {
      const stanceLegPush =
        fw.stanceFoot === 'left' ? legMobility.leftPushScale : legMobility.rightPushScale;
      const stepFreq = clamp(
        ((2.4 + Math.max(desiredSpeed, horizSpeed) * 1.15) * (0.68 + 0.32 * stanceLegPush)) /
          Math.pow(sc.legScale, 0.4),
        1.6,
        4.3,
      );
      fw.swingProgress += dt * stepFreq;
      const swingGrounded =
        fw.stanceFoot === 'left' ? rightFootGrounded : leftFootGrounded;
      if ((fw.swingProgress >= 0.92 && swingGrounded) || fw.swingProgress >= 1.15) {
        fw.stanceFoot = fw.stanceFoot === 'left' ? 'right' : 'left';
        const newStanceBody = fw.stanceFoot === 'left' ? footLBody : footRBody;
        const newStancePos = newStanceBody.translation();
        fw.stanceWorldPos = {
          x: newStancePos.x,
          y: sampleGroundY(newStancePos.x, newStancePos.z) + footHalfY,
          z: newStancePos.z,
        };
        if (floorFriction > 0.2) {
          const nsv = newStanceBody.linvel();
          const bite = clamp(1 - floorFriction * 0.65, 0.25, 0.95);
          newStanceBody.setLinvel({ x: nsv.x * bite, y: nsv.y, z: nsv.z * bite }, true);
        }
        fw.swingProgress = 0;
        fw.isStepping = false;
      }
    }

    const stanceCol = fw.stanceFoot === 'left' ? rig.colliders.footL : rig.colliders.footR;
    const swingCol = fw.stanceFoot === 'left' ? rig.colliders.footR : rig.colliders.footL;
    const plantedFriction = clamp(1.55 + floorFriction * 0.5, 0.35, 2.0);
    stanceCol.setFriction(plantedFriction);
    swingCol.setFriction(fw.isStepping ? 0.32 : plantedFriction * 0.92);

    const stanceGrounded =
      fw.stanceFoot === 'left' ? leftFootGrounded : rightFootGrounded;
    if (stanceGrounded && floorFriction > 0.15) {
      const sv = stanceBody.linvel();
      const slipSpeed = Math.hypot(sv.x, sv.z);
      if (slipSpeed > 0.008) {
        const slipDecay = Math.exp(-95.0 * floorFriction * dt);
        stanceBody.setLinvel(
          { x: sv.x * slipDecay, y: sv.y, z: sv.z * slipDecay },
          true,
        );
      }
      const dxAnchor = fw.stanceWorldPos.x - stancePos.x;
      const dzAnchor = fw.stanceWorldPos.z - stancePos.z;
      const anchorErr = Math.hypot(dxAnchor, dzAnchor);
      if (anchorErr > 0.004 && anchorErr < 0.22 * sc.legScale) {
        const gripK = 140 * sc.massRatio * clamp(floorFriction, 0.15, 1.4);
        const pinCap = 65 * sc.massRatio;
        const fxPin = clamp(dxAnchor * gripK, -pinCap, pinCap);
        const fzPin = clamp(dzAnchor * gripK, -pinCap, pinCap);
        stanceBody.applyImpulse({ x: fxPin * dt, y: 0, z: fzPin * dt }, true);
      }
    }
  } else {
    fw.isStepping = false;
    fw.swingProgress = 0;
  }

  // 2. Active Bipedal Balance & Ground-Contact-Gated Locomotion (Inertia- & Mass-Scaled)
  const canStand =
    alive &&
    !rig.isKnockedDown &&
    heightAboveGround < 1.38 * sc.legScale &&
    heightAboveGround > 0.32 * sc.legScale;
  const tripDipScale = rig.tripBalanceTimer > 0 ? 0.38 : 1.0;
  const balanceFactor = canStand
    ? (hasGroundContact ? 1.0 : 0.25) * clamp(stiffnessScale, 0.08, 1.8) * tripDipScale
    : 0;

  if (balanceFactor > 0.01) {
    const tIRatio = sc.torsoInertiaRatio;
    const strengthScale = rig.morphology.muscleStrengthScale;
    const morphStiff = rig.morphology.jointStiffnessScale;

    const targetPelvisQuat = quatFromEulerYXZ(rig.facingYaw, 0.03, 0);
    const pelvisErr = quatDeltaRotationVector(pRot, targetPelvisQuat);
    const pelvisTorque = clampMagVec3(
      {
        x: (pelvisErr.x * 320 * morphStiff - pAngVel.x * 16 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        y: (pelvisErr.y * 280 * morphStiff - pAngVel.y * 15 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        z: (pelvisErr.z * 320 * morphStiff - pAngVel.z * 16 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
      },
      320 * tIRatio * Math.max(0.5, stiffnessScale) * Math.max(0.75, strengthScale),
    );
    pelvis.applyTorqueImpulse(
      { x: pelvisTorque.x * dt, y: pelvisTorque.y * dt, z: pelvisTorque.z * dt },
      true,
    );

    const tRot: Quat = torso.rotation();
    const tAngVel = torso.angvel();
    const targetTorsoQuat = quatFromEulerYXZ(
      rig.facingYaw + effectiveAction.torsoTwistYaw,
      effectiveAction.torsoLeanPitch,
      0,
    );
    const torsoErr = quatDeltaRotationVector(tRot, targetTorsoQuat);
    const torsoTorque = clampMagVec3(
      {
        x: (torsoErr.x * 310 * morphStiff - tAngVel.x * 20 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        y: (torsoErr.y * 290 * morphStiff - tAngVel.y * 18 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        z: (torsoErr.z * 310 * morphStiff - tAngVel.z * 20 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
      },
      320 * tIRatio * Math.max(0.5, stiffnessScale) * Math.max(0.75, strengthScale),
    );
    torso.applyTorqueImpulse(
      { x: torsoTorque.x * dt, y: torsoTorque.y * dt, z: torsoTorque.z * dt },
      true,
    );

    if (hasGroundContact) {
      const stanceLegPush =
        fw.stanceFoot === 'left' ? legMobility.leftPushScale : legMobility.rightPushScale;
      const stanceWeightDrop = fw.isStepping
        ? -0.02 * sc.legScale * Math.sin(Math.PI * clamp(fw.swingProgress, 0, 1))
        : 0;
      const limpDrop = stanceLegPush < 0.85 ? -0.055 * (1 - stanceLegPush) * sc.legScale : 0;
      const neutralPelvisY = sc.basePelvisY * (0.895 / STANDING_PELVIS_HEIGHT);
      const targetPelvisY =
        groundY +
        neutralPelvisY +
        effectiveAction.pelvisHeightOffset * sc.legScale +
        stanceWeightDrop +
        limpDrop;
      const heightErr = targetPelvisY - pPos.y;
      const spawnYWorld = groundY + rig.spawnedPelvisY;
      const inPrimarySettle = rig.spawnRampTimer > 0.25;
      const isHeavy = sc.massRatio > 1.8;
      const effectiveHeightErr =
        isHeavy && rig.spawnRampTimer > 0.35 ? Math.min(0, heightErr) : heightErr;
      const risingAboveSpawn = isHeavy
        ? rig.spawnRampTimer > 0 && pVel.y > 0.005 && pPos.y > spawnYWorld - 0.004
        : (inPrimarySettle && pVel.y > 0.005 && pPos.y > spawnYWorld - 0.015) ||
          (rig.spawnRampTimer > 0 && pVel.y > 0.005 && pPos.y > spawnYWorld + 0.006);
      const antiPopScale = risingAboveSpawn ? (isHeavy ? 0.0 : 0.15) : 1.0;
      const extraUpDamp = risingAboveSpawn ? pVel.y * (isHeavy ? 3200 : 1195) * sc.massRatio : 0;
      const gravityComp = rig.totalMass * 9.81 * 0.98 * antiPopScale;
      const minVertForce =
        risingAboveSpawn && isHeavy ? -3200 * sc.massRatio : -750 * sc.massRatio;
      const vertForce = clamp(
        (gravityComp +
          effectiveHeightErr * 2800 * sc.massRatio -
          pVel.y * 280 * sc.massRatio -
          extraUpDamp) *
          balanceFactor,
        minVertForce,
        rig.totalMass * 26.0,
      );

      const frictionTraction = clamp(floorFriction, 0.15, 1.35);
      const footContactScale = groundedFeet >= 2 ? 1.0 : 0.88;
      const pushOffEnvelope = fw.isStepping
        ? 0.78 + 0.44 * Math.sin(Math.PI * clamp(fw.swingProgress, 0, 1))
        : 0.85;
      const vxErr = desiredMoveX - pVel.x;
      const vzErr = desiredMoveZ - pVel.z;
      const moveGain =
        350 *
        sc.massRatio *
        balanceFactor *
        frictionTraction *
        footContactScale *
        pushOffEnvelope *
        stanceLegPush;
      const horizForce = clampMagVec3(
        { x: vxErr * moveGain, y: 0, z: vzErr * moveGain },
        580 *
          sc.massRatio *
          Math.max(0.75, strengthScale) *
          frictionTraction *
          Math.max(0.4, balanceFactor) *
          Math.max(0.28, legMobility.speedScale * stanceLegPush),
      );

      pelvis.applyImpulse(
        {
          x: horizForce.x * 0.75 * dt,
          y: vertForce * 0.72 * dt,
          z: horizForce.z * 0.75 * dt,
        },
        true,
      );
      torso.applyImpulse(
        {
          x: horizForce.x * 0.25 * dt,
          y: vertForce * 0.28 * dt,
          z: horizForce.z * 0.25 * dt,
        },
        true,
      );

      // Real locomotion mechanical work using 80ms low-pass filtered pelvis velocity
      // (filters quiet-standing 240Hz contact chatter while preserving true strides/footwork)
      const velAlpha = 1 - Math.exp(-dt / 0.08);
      rig.smoothedPelvisVelXZ.x += (pVel.x - rig.smoothedPelvisVelXZ.x) * velAlpha;
      rig.smoothedPelvisVelXZ.z += (pVel.z - rig.smoothedPelvisVelXZ.z) * velAlpha;
      const macroSpeed = Math.hypot(rig.smoothedPelvisVelXZ.x, rig.smoothedPelvisVelXZ.z);
      const pLocomotionRaw =
        horizForce.x * rig.smoothedPelvisVelXZ.x + horizForce.z * rig.smoothedPelvisVelXZ.z;
      const pLocomotion =
        macroSpeed > 0.24
          ? Math.max(0, pLocomotionRaw) * 0.55 +
            0.55 * rig.totalMass * (macroSpeed - 0.24) * (macroSpeed - 0.24)
          : 0;
      substepMechanicalWatts += pLocomotion;
    }
  }

  // 3. Compute Analytical 2-Bone Leg IK Targets for Left & Right Legs (Morphology-Scaled)
  const pelvisInvQuat = quatConjugate(pRot);
  const hipLWorld = addVec3(
    pPos,
    rotateVec3ByQuat(rig.jointSpecs.hipL.anchorParent, pRot),
  );
  const hipRWorld = addVec3(
    pPos,
    rotateVec3ByQuat(rig.jointSpecs.hipR.anchorParent, pRot),
  );

  let targetFootL = idealLWorld;
  let targetFootR = idealRWorld;

  if (alive && !rig.isKnockedDown && hasGroundContact) {
    const u = clamp(fw.swingProgress, 0, 1);
    const smoothU = u * u * (3 - 2 * u);
    const swingLift = fw.isStepping ? 0.115 * sc.legScale * Math.sin(Math.PI * u) : 0;
    const swingWorld: Vec3 = fw.isStepping
      ? {
          x: fw.swingStartPos.x + (fw.swingTargetPos.x - fw.swingStartPos.x) * smoothU,
          y:
            fw.swingStartPos.y +
            (fw.swingTargetPos.y - fw.swingStartPos.y) * smoothU +
            swingLift,
          z: fw.swingStartPos.z + (fw.swingTargetPos.z - fw.swingStartPos.z) * smoothU,
        }
      : fw.stanceFoot === 'left'
        ? idealRWorld
        : idealLWorld;

    if (fw.stanceFoot === 'left') {
      targetFootL = fw.stanceWorldPos;
      targetFootR = swingWorld;
    } else {
      targetFootR = fw.stanceWorldPos;
      targetFootL = swingWorld;
    }
  }

  const ikL = solveAnalyticalLegIK(hipLWorld, targetFootL, pelvisInvQuat, 0.08, sc.thighLen, sc.shinLen);
  const ikR = solveAnalyticalLegIK(hipRWorld, targetFootR, pelvisInvQuat, -0.66, sc.thighLen, sc.shinLen);

  const legDefaults: Partial<Record<JointName, Vec3>> = {
    spine: { x: effectiveAction.torsoLeanPitch * 0.5, y: effectiveAction.torsoTwistYaw * 0.5, z: 0 },
    neck: { x: -effectiveAction.torsoLeanPitch * 0.35, y: -effectiveAction.torsoTwistYaw * 0.4, z: 0 },
    hipL: ikL.hip,
    kneeL: ikL.knee,
    ankleL: ikL.ankle,
    hipR: ikR.hip,
    kneeR: ikR.knee,
    ankleR: ikR.ankle,
  };

  // 4. Momentum-Conserving Analytical Gravity Compensation on Weapon Arm (Scaled Part Masses!)
  const offhandGripActive = Boolean(options?.offhandGripActive);
  const offhandTargetWorld = options?.offhandTargetWorld;
  const heldMass = Math.max(0, options?.heldWeaponMass ?? 0);
  const heldInertia = Math.max(0, options?.heldWeaponInertia ?? 0);
  const heldComInHand = options?.heldWeaponComInHand ?? { x: 0, y: 0, z: 0 };
  const heldShieldMass = Math.max(0, options?.heldShieldMass ?? 0);

  const handRBody = rig.parts.handR;
  const handRPos = handRBody.translation();
  const handRRot: Quat = handRBody.rotation();
  const lowerArmRBody = rig.parts.lowerArmR;
  const upperArmRBody = rig.parts.upperArmR;
  const weaponComWorld =
    heldMass > 0
      ? addVec3(handRPos, rotateVec3ByQuat(heldComInHand, handRRot))
      : handRPos;

  const canCompensateGravity =
    alive && !rig.isKnockedDown && rig.staggerTimer <= 0 && stiffnessScale > 0.35;

  if (canCompensateGravity) {
    const compScale = clamp(stiffnessScale, 0.5, 1.0);
    // Fractured/disabled arm loses gravity compensation -> sword visibly droops!
    const armRComp = clamp(computeRegionActivationCap(phys, 'armR'), 0.18, 1.0);
    const armLComp = clamp(computeRegionActivationCap(phys, 'armL'), 0.18, 1.0);
    const weak1HComp = options?.forcedWeakOneHanded ? 0.62 : 1.0;
    const effArmRComp = compScale * armRComp * weak1HComp;
    const effArmLComp = compScale * armLComp;
    let totalReactionY = 0;

    if (heldMass > 0) {
      const jyWeapon = heldMass * 9.81 * dt * effArmRComp;
      handRBody.applyImpulseAtPoint({ x: 0, y: jyWeapon, z: 0 }, weaponComWorld, true);
      totalReactionY += jyWeapon;
    }
    const jyHand = rig.partSpecs.handR.mass * 9.81 * dt * effArmRComp;
    const jyLower = rig.partSpecs.lowerArmR.mass * 9.81 * dt * effArmRComp;
    const jyUpper = rig.partSpecs.upperArmR.mass * 9.81 * dt * effArmRComp;
    handRBody.applyImpulse({ x: 0, y: jyHand, z: 0 }, true);
    lowerArmRBody.applyImpulse({ x: 0, y: jyLower, z: 0 }, true);
    upperArmRBody.applyImpulse({ x: 0, y: jyUpper, z: 0 }, true);
    totalReactionY += jyHand + jyLower + jyUpper;

    if (offhandGripActive || heldShieldMass > 0) {
      const jyHandL = (rig.partSpecs.handL.mass + heldShieldMass) * 9.81 * dt * effArmLComp;
      const jyLowerL = rig.partSpecs.lowerArmL.mass * 9.81 * dt * effArmLComp;
      const jyUpperL = rig.partSpecs.upperArmL.mass * 9.81 * dt * effArmLComp;
      rig.parts.handL.applyImpulse({ x: 0, y: jyHandL, z: 0 }, true);
      rig.parts.lowerArmL.applyImpulse({ x: 0, y: jyLowerL, z: 0 }, true);
      rig.parts.upperArmL.applyImpulse({ x: 0, y: jyUpperL, z: 0 }, true);
      totalReactionY += jyHandL + jyLowerL + jyUpperL;
    }

    torso.applyImpulse({ x: 0, y: -totalReactionY, z: 0 }, true);
  }

  // Analytical 2-bone left-arm IK when gripping a two-handed weapon (Morphology-Scaled)
  const leftArmIK =
    offhandGripActive && offhandTargetWorld && alive && !rig.isKnockedDown
      ? solveAnalyticalLeftArmIK(
          addVec3(
            torso.translation(),
            rotateVec3ByQuat(sc.leftShoulderInTorso, torso.rotation()),
          ),
          offhandTargetWorld,
          torso.rotation(),
          sc.upperArmLen,
          sc.lowerArmHandLen,
        )
      : null;

  // 5. Joint-Space Quaternion PD Torques + Hill-Type Envelopes + Pathologies/Prostheses
  const stressTremor = computeStressTremorEuler(phys, bioMod.acidosisTremorRad);
  for (const jSpec of rig.jointSpecList) {
    const parentBody = rig.parts[jSpec.parent];
    const childBody = rig.parts[jSpec.child];
    const jInertia = jSpec.inertiaRatio ?? 1.0;

    const qParent: Quat = parentBody.rotation();
    const qChild: Quat = childBody.rotation();
    const qParentConj = quatConjugate(qParent);
    const relAngVel = subVec3(childBody.angvel(), parentBody.angvel());

    // Lee et al. passive-spring prosthesis replaces active muscular torque on prosthetic lower limb/forearm
    const prosth = getJointProstheticSpec(jSpec.name, phys.conditions);
    if (prosth.isProsthetic) {
      const qRestRel = quatFromEulerXYZ(prosth.restAngle, 0, 0);
      const qRestWorld = quatMultiply(qParent, qRestRel);
      const pErr = quatDeltaRotationVector(qChild, qRestWorld);
      const pKp = Math.min(260 * jInertia, prosth.kp * jInertia);
      const pKd = Math.min(6.5 * jInertia, prosth.kd * jInertia);
      let pTorque: Vec3 = {
        x: pErr.x * pKp - relAngVel.x * pKd,
        y: pErr.y * pKp - relAngVel.y * pKd,
        z: pErr.z * pKp - relAngVel.z * pKd,
      };
      if (jSpec.kind === 'revolute' && jSpec.axis) {
        const worldAxis = rotateVec3ByQuat(jSpec.axis, qParent);
        const proj = dotVec3(pTorque, worldAxis);
        pTorque = scaleVec3(worldAxis, proj);
      }
      const clampedProsth = clampMagVec3(pTorque, jSpec.maxTorque * 1.15);
      const pImp: Vec3 = {
        x: clampedProsth.x * dt,
        y: clampedProsth.y * dt,
        z: clampedProsth.z * dt,
      };
      childBody.applyTorqueImpulse(pImp, true);
      parentBody.applyTorqueImpulse({ x: -pImp.x, y: -pImp.y, z: -pImp.z }, true);
      continue;
    }

    const customTarget = effectiveAction.jointTargets[jSpec.name];
    let euler = customTarget?.eulerXYZ ?? legDefaults[jSpec.name] ?? { x: 0, y: 0, z: 0 };

    if (jSpec.name === 'wristR') {
      const rawPitch = (effectiveAction.wristPitch ?? euler.x) + stressTremor.x;
      const rawRoll = (effectiveAction.wristRoll ?? euler.z) + stressTremor.z;
      euler = {
        x: clamp(rawPitch, WRIST_PITCH_LIMIT[0], WRIST_PITCH_LIMIT[1]),
        y: clamp(euler.y + stressTremor.y, WRIST_YAW_LIMIT[0], WRIST_YAW_LIMIT[1]),
        z: clamp(rawRoll, WRIST_ROLL_LIMIT[0], WRIST_ROLL_LIMIT[1]),
      };
    } else if (jSpec.name === 'shoulderR' && (stressTremor.x !== 0 || stressTremor.z !== 0)) {
      euler = {
        x: euler.x + stressTremor.x * 0.35,
        y: euler.y + stressTremor.y * 0.35,
        z: euler.z + stressTremor.z * 0.35,
      };
    }

    const isIKShoulderL = Boolean(leftArmIK) && jSpec.name === 'shoulderL';
    const isIKElbowL = Boolean(leftArmIK) && jSpec.name === 'elbowL';
    const isSoftenedOffhandWrist = offhandGripActive && jSpec.name === 'wristL';
    const isLegacySoftenedOffhand =
      offhandGripActive &&
      !leftArmIK &&
      (jSpec.name === 'shoulderL' || jSpec.name === 'elbowL' || jSpec.name === 'wristL');

    if (isIKElbowL && leftArmIK) {
      euler = { x: leftArmIK.elbowFlexX, y: 0, z: 0 };
    } else if (isSoftenedOffhandWrist) {
      euler = { x: 0, y: 0, z: 0 };
    }

    const kpGripMult = isLegacySoftenedOffhand
      ? 0.22
      : isSoftenedOffhandWrist
        ? 0.32
        : isIKShoulderL || isIKElbowL
          ? 1.65
          : 1.0;
    const kdGripMult = isLegacySoftenedOffhand
      ? 0.65
      : isSoftenedOffhandWrist
        ? 0.7
        : 1.0;
    const maxTorqueGripMult = isLegacySoftenedOffhand
      ? 0.35
      : isSoftenedOffhandWrist
        ? 0.45
        : isIKShoulderL || isIKElbowL
          ? 1.55
          : 1.0;

    // Inertia-scaled explicit-dt stability caps: kdCap * dt / I_eff <= 0.45 is scale-invariant!
    const capScale = heldMass > 0 && (jSpec.name === 'wristR' || jSpec.name === 'elbowR' || jSpec.name === 'shoulderR')
      ? Math.max(jInertia, 0.72)
      : jInertia;
    let armKpScale = 1.0;
    let armKdScale = 1.0;
    let armMaxTScale = 1.0;
    let kpCap = 999 * capScale;
    let kdCap = 99 * capScale;
    if (heldMass > 0) {
      const weaponLoad = clamp(heldMass * 0.22 + heldInertia * 0.3, 0, 1.0);
      if (jSpec.name === 'wristR') {
        armKpScale = 1.0 + weaponLoad * 0.25;
        armKdScale = 1.0 + weaponLoad * 0.15;
        armMaxTScale = 1.0 + weaponLoad * 0.4;
        kpCap = 108 * capScale;
        kdCap = 2.6 * capScale;
      } else if (jSpec.name === 'elbowR') {
        armKpScale = 1.0 + weaponLoad * 0.3;
        armKdScale = 1.0 + weaponLoad * 0.2;
        armMaxTScale = 1.0 + weaponLoad * 0.45;
        kpCap = 185 * capScale;
        kdCap = 5.0 * capScale;
      } else if (jSpec.name === 'shoulderR') {
        armKpScale = 1.0 + weaponLoad * 0.4;
        armKdScale = 1.0 + weaponLoad * 0.25;
        armMaxTScale = 1.0 + weaponLoad * 0.55;
        kpCap = 260 * capScale;
        kdCap = 8.5 * capScale;
      } else if (jSpec.name === 'shoulderL') {
        kpCap = (isIKShoulderL ? 245 : 215) * capScale;
        kdCap = (isIKShoulderL ? 6.8 : 5.8) * capScale;
      } else if (jSpec.name === 'elbowL') {
        kpCap = (isIKElbowL ? 195 : 165) * capScale;
        kdCap = (isIKElbowL ? 4.8 : 4.2) * capScale;
      } else if (jSpec.name === 'wristL') {
        kpCap = 72 * capScale;
        kdCap = 2.2 * capScale;
      }
    } else if (jSpec.name === 'wristR' || jSpec.name === 'wristL') {
      kpCap = 72 * capScale;
      kdCap = 2.2 * capScale;
    } else if (jSpec.name === 'shoulderR' || jSpec.name === 'shoulderL') {
      kpCap = 220 * capScale;
      kdCap = 5.8 * capScale;
    } else if (jSpec.name === 'elbowR' || jSpec.name === 'elbowL') {
      kpCap = 165 * capScale;
      kdCap = 4.0 * capScale;
    }

    const useDefaultIKGain = isIKShoulderL || isIKElbowL;
    const customKpScaled =
      customTarget?.stiffness !== undefined
        ? customTarget.stiffness * jInertia * rig.morphology.jointStiffnessScale
        : jSpec.kp;
    const customKdScaled =
      customTarget?.damping !== undefined
        ? customTarget.damping * jInertia * Math.sqrt(rig.morphology.jointStiffnessScale)
        : jSpec.kd;
    const region = jointToRegion(jSpec.name);
    const aCap = computeRegionActivationCap(phys, region);
    const weak1HScale =
      options?.forcedWeakOneHanded &&
      (jSpec.name === 'shoulderR' || jSpec.name === 'elbowR' || jSpec.name === 'wristR')
        ? 0.58
        : 1.0;
    const activeCapacity = clamp(aCap * weak1HScale, 0.03, 1.18);
    const gainWeakScale = Math.min(1.0, activeCapacity);

    const jointSpawnRamp = 1.0;

    const baseKp =
      (useDefaultIKGain ? jSpec.kp : customKpScaled) *
      stiffnessScale *
      kpGripMult *
      gainWeakScale *
      jointSpawnRamp;
    const localKp = Math.min(kpCap, baseKp * armKpScale);
    const localKd = Math.min(
      kdCap,
      (useDefaultIKGain ? jSpec.kd : customKdScaled) *
        dampingScale *
        kdGripMult *
        armKdScale *
        Math.sqrt(Math.max(0.25, gainWeakScale)),
    );

    const qRelTarget =
      isIKShoulderL && leftArmIK
        ? leftArmIK.qShoulderRel
        : quatFromEulerXYZ(euler.x, euler.y, euler.z);
    const qWorldTarget = quatMultiply(qParent, qRelTarget);

    const rotErr = quatDeltaRotationVector(qChild, qWorldTarget);

    let torque: Vec3;
    if (jSpec.name === 'wristR') {
      const localErr = rotateVec3ByQuat(rotErr, qParentConj);
      const localVel = rotateVec3ByQuat(relAngVel, qParentConj);

      const qRelCur = quatMultiply(qParentConj, qChild);
      const curLocal = quatDeltaRotationVector({ x: 0, y: 0, z: 0, w: 1 }, qRelCur);

      const yawKp = Math.min(98 * capScale, localKp * 1.15);
      const yawKd = Math.min(2.8 * capScale, localKd * 1.08);
      const rollKp = Math.min(68 * capScale, localKp * 0.82);
      const rollKd = Math.min(1.75 * capScale, localKd * 0.72);

      let tx = localErr.x * localKp - localVel.x * localKd;
      let ty = localErr.y * yawKp - localVel.y * yawKd;
      let tz = localErr.z * rollKp - localVel.z * rollKd;

      const limitK = Math.min(78 * capScale, localKp * 0.95);
      if (curLocal.x > WRIST_PITCH_LIMIT[1]) {
        tx -= (curLocal.x - WRIST_PITCH_LIMIT[1]) * limitK;
      } else if (curLocal.x < WRIST_PITCH_LIMIT[0]) {
        tx -= (curLocal.x - WRIST_PITCH_LIMIT[0]) * limitK;
      }
      if (curLocal.y > WRIST_YAW_LIMIT[1]) {
        ty -= (curLocal.y - WRIST_YAW_LIMIT[1]) * limitK * 1.1;
      } else if (curLocal.y < WRIST_YAW_LIMIT[0]) {
        ty -= (curLocal.y - WRIST_YAW_LIMIT[0]) * limitK * 1.1;
      }
      if (curLocal.z > WRIST_ROLL_LIMIT[1]) {
        tz -= (curLocal.z - WRIST_ROLL_LIMIT[1]) * limitK * 0.85;
      } else if (curLocal.z < WRIST_ROLL_LIMIT[0]) {
        tz -= (curLocal.z - WRIST_ROLL_LIMIT[0]) * limitK * 0.85;
      }

      torque = rotateVec3ByQuat({ x: tx, y: ty, z: tz }, qParent);
    } else {
      torque = {
        x: rotErr.x * localKp - relAngVel.x * localKd,
        y: rotErr.y * localKp - relAngVel.y * localKd,
        z: rotErr.z * localKp - relAngVel.z * localKd,
      };
    }

    if (
      rig.weaponArrestTimer > 0 &&
      (jSpec.name === 'shoulderR' || jSpec.name === 'elbowR' || jSpec.name === 'wristR')
    ) {
      const jointWorldPos = addVec3(
        parentBody.translation(),
        rotateVec3ByQuat(jSpec.anchorParent, qParent),
      );
      const armVec = subVec3(handRPos, jointWorldPos);
      const pushDir = crossVec3(torque, armVec);
      const n = rig.weaponArrestNormal;
      const intoDot = dotVec3(pushDir, { x: -n.x, y: -n.y, z: -n.z });
      if (intoDot > 0) {
        torque = {
          x: torque.x * 0.1,
          y: torque.y * 0.1,
          z: torque.z * 0.1,
        };
      }
    }

    const worldAxis =
      jSpec.kind === 'revolute' && jSpec.axis
        ? rotateVec3ByQuat(jSpec.axis, qParent)
        : null;
    if (worldAxis) {
      const proj = dotVec3(torque, worldAxis);
      torque = scaleVec3(worldAxis, proj);
    }

    // Hill-Type Force-Velocity f_v(q_dot), Force-Length f_l(q), and Passive Elasticity f_p(q)
    const qRelCur = quatMultiply(qParentConj, qChild);
    const curLocalRot = quatDeltaRotationVector({ x: 0, y: 0, z: 0, w: 1 }, qRelCur);
    const qCur =
      jSpec.kind === 'revolute' && jSpec.axis
        ? dotVec3(curLocalRot, jSpec.axis)
        : curLocalRot.x;
    const rom = getEffectiveJointRom(jSpec.name, phys.conditions);

    const tMag = Math.hypot(torque.x, torque.y, torque.z);
    const concentricSpeed =
      tMag > 1e-4 ? dotVec3(relAngVel, scaleVec3(torque, 1 / tMag)) : 0;
    // ATP-PCr depletion scales down Hill f_v peak contraction speed & explosive burst torque ceiling
    const fV = computeHillForceVelocity(
      concentricSpeed,
      JOINT_PEAK_SPEED_RAD_S[jSpec.name] * bioMod.hillVelocityScale,
    );
    const fL = computeHillForceLength(qCur, rom.minLim, rom.maxLim);

    const maxT =
      jSpec.maxTorque *
      Math.max(0.05, stiffnessScale) *
      maxTorqueGripMult *
      armMaxTScale *
      activeCapacity *
      bioMod.burstTorqueScale *
      fV *
      fL *
      jointSpawnRamp;
    const activeTorque = clampMagVec3(torque, maxT);
    let totalTorque = activeTorque;

    // Accumulate real joint metabolic power:
    //  - Concentric positive work (torque · angVel > 0) -> divided by 0.25 inside stepBioenergetics
    //  - Eccentric braking work (torque · angVel < 0) -> divided by 1.25 (ECCENTRIC_EFFICIENCY)
    //  - Isometric muscle holding cost (c_iso * |torque|, scaled by joint size, subtracting quiet standing posture)
    if (alive) {
      // 42ms low-pass filters quiet-standing 240Hz solver jitter while preserving fast weapon swings
      const jointAlpha = 1 - Math.exp(-dt / 0.042);
      const preP = preStepAngVel[jSpec.parent];
      const preC = preStepAngVel[jSpec.child];
      const trueRelX = preC.x - preP.x;
      const trueRelY = preC.y - preP.y;
      const trueRelZ = preC.z - preP.z;
      const sv = rig.smoothedJointAngVel[jSpec.name];
      sv.x += (trueRelX - sv.x) * jointAlpha;
      sv.y += (trueRelY - sv.y) * jointAlpha;
      sv.z += (trueRelZ - sv.z) * jointAlpha;

      const isPosturalLegJoint =
        jSpec.name === 'hipL' ||
        jSpec.name === 'hipR' ||
        jSpec.name === 'kneeL' ||
        jSpec.name === 'kneeR' ||
        jSpec.name === 'ankleL' ||
        jSpec.name === 'ankleR';
      const isSpineJoint = jSpec.name === 'spine';
      const isArmJoint =
        jSpec.name === 'shoulderL' ||
        jSpec.name === 'shoulderR' ||
        jSpec.name === 'elbowL' ||
        jSpec.name === 'elbowR' ||
        jSpec.name === 'wristL' ||
        jSpec.name === 'wristR';

      const deadband = isPosturalLegJoint ? 2.4 : isSpineJoint ? 0.75 : 0.22;
      const macroAngSpd = Math.hypot(sv.x, sv.y, sv.z);
      if (macroAngSpd > deadband) {
        const excessRatio = (macroAngSpd - deadband) / macroAngSpd;
        const rawPower = dotVec3(activeTorque, sv);
        const weight = isPosturalLegJoint ? 0.14 : isSpineJoint ? 0.65 : 1.0;
        if (rawPower > 0) {
          // Concentric work (cost / 0.25 inside stepBioenergetics)
          substepMechanicalWatts += rawPower * excessRatio * weight;
        } else if (rawPower < 0) {
          // Eccentric braking work (cost / 1.25)
          substepExtraMetabolicWatts += (-rawPower * excessRatio * weight) / ECCENTRIC_EFFICIENCY;
        }
      }

      // Isometric muscle holding power (c_iso * |torque| above quiet neutral standing baseline)
      const activeTMag = Math.hypot(activeTorque.x, activeTorque.y, activeTorque.z);
      const isoBaseTorque = isPosturalLegJoint ? 42 : isSpineJoint ? 30 : isArmJoint ? 18 : 12;
      const excessIsoT = Math.max(0, activeTMag - isoBaseTorque * sc.massRatio);
      const cIso = isArmJoint
        ? 1.75
        : isSpineJoint
          ? 0.95
          : isPosturalLegJoint
            ? 0.22
            : 0.22;
      if (excessIsoT > 0) {
        substepExtraMetabolicWatts += excessIsoT * cIso;
      }
    }

    // Hard 3-Axis Passive Anatomical Ligament Limits & Velocity Damping.
    // CRITICAL: Passive ligaments NEVER scale by stiffnessScale, activeCapacity, or alive —
    // they stay 100% active even under fractures, concussions, or complete unconsciousness!
    const localRelVel = rotateVec3ByQuat(relAngVel, qParentConj);
    const applyPassiveAxisBarrier = (
      angle: number,
      vel: number,
      minLim: number,
      maxLim: number,
      kLin: number,
      kQuad: number,
      kDamp: number,
    ): number => {
      if (angle > maxLim) {
        const over = angle - maxLim;
        const outVel = Math.max(0, vel);
        return -(kLin * over + kQuad * over * over + kDamp * outVel);
      }
      if (angle < minLim) {
        const over = minLim - angle;
        const outVel = Math.max(0, -vel);
        return kLin * over + kQuad * over * over + kDamp * outVel;
      }
      return 0;
    };

    if (jSpec.name === 'neck') {
      // Hard cervical ligament bounds: pitch [-0.55, 0.65], roll [-0.45, 0.45], yaw [-0.85, 0.85]
      const neckScale = Math.max(0.55, jInertia);
      const txL = applyPassiveAxisBarrier(curLocalRot.x, localRelVel.x, -0.55, 0.65, 220 * neckScale, 420 * neckScale, 2.8 * neckScale);
      const tyL = applyPassiveAxisBarrier(curLocalRot.y, localRelVel.y, -0.85, 0.85, 190 * neckScale, 360 * neckScale, 2.4 * neckScale);
      const tzL = applyPassiveAxisBarrier(curLocalRot.z, localRelVel.z, -0.45, 0.45, 220 * neckScale, 420 * neckScale, 2.8 * neckScale);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(125, jSpec.maxTorque * 2.5) * neckScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
      // Taut-ligament inelastic angular-velocity arrest if extreme blow pushes head past cervical stop
      let vxNew = localRelVel.x;
      let vyNew = localRelVel.y;
      let vzNew = localRelVel.z;
      let arrested = false;
      if ((curLocalRot.x > 0.68 && vxNew > 0) || (curLocalRot.x < -0.58 && vxNew < 0)) {
        vxNew *= 0.12;
        arrested = true;
      }
      if ((curLocalRot.y > 0.88 && vyNew > 0) || (curLocalRot.y < -0.88 && vyNew < 0)) {
        vyNew *= 0.12;
        arrested = true;
      }
      if ((curLocalRot.z > 0.48 && vzNew > 0) || (curLocalRot.z < -0.48 && vzNew < 0)) {
        vzNew *= 0.12;
        arrested = true;
      }
      if (arrested) {
        const dampedWorldRel = rotateVec3ByQuat({ x: vxNew, y: vyNew, z: vzNew }, qParent);
        childBody.setAngvel(addVec3(parentBody.angvel(), dampedWorldRel), true);
      }
    } else if (jSpec.name === 'spine') {
      const spScale = Math.max(0.65, jInertia);
      const txL = applyPassiveAxisBarrier(curLocalRot.x, localRelVel.x, -0.75, 0.95, 240 * spScale, 400 * spScale, 5.0 * spScale);
      const tyL = applyPassiveAxisBarrier(curLocalRot.y, localRelVel.y, -1.05, 1.05, 200 * spScale, 340 * spScale, 4.4 * spScale);
      const tzL = applyPassiveAxisBarrier(curLocalRot.z, localRelVel.z, -0.65, 0.65, 240 * spScale, 400 * spScale, 5.0 * spScale);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(220, jSpec.maxTorque * 1.8) * spScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'shoulderL' || jSpec.name === 'shoulderR') {
      // Cone-based glenohumeral ligament cap (permits full 155 deg overhead cuts while blocking dislocating flips)
      const shScale = Math.max(0.55, jInertia);
      const rotMag = Math.hypot(curLocalRot.x, curLocalRot.y, curLocalRot.z);
      const maxCone = 2.65;
      if (rotMag > maxCone) {
        const over = rotMag - maxCone;
        const invM = 1 / rotMag;
        const dir = { x: curLocalRot.x * invM, y: curLocalRot.y * invM, z: curLocalRot.z * invM };
        const outVel = Math.max(0, dotVec3(localRelVel, dir));
        const mag = Math.min(Math.max(140, jSpec.maxTorque * 1.5) * shScale, (180 * over + 280 * over * over + 3.0 * outVel) * shScale);
        const ligLocal = scaleVec3(dir, -mag);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'hipL' || jSpec.name === 'hipR') {
      const hpScale = Math.max(0.65, jInertia);
      const txL = applyPassiveAxisBarrier(curLocalRot.x, localRelVel.x, -1.85, 1.05, 200 * hpScale, 300 * hpScale, 4.0 * hpScale);
      const tyL = applyPassiveAxisBarrier(curLocalRot.y, localRelVel.y, -0.95, 0.95, 160 * hpScale, 240 * hpScale, 3.2 * hpScale);
      const tzL = applyPassiveAxisBarrier(curLocalRot.z, localRelVel.z, -1.05, 1.05, 160 * hpScale, 240 * hpScale, 3.2 * hpScale);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(190, jSpec.maxTorque * 1.5) * hpScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'elbowL' || jSpec.name === 'elbowR') {
      const elScale = Math.max(0.55, jInertia);
      const elVel = jSpec.axis ? dotVec3(localRelVel, jSpec.axis) : localRelVel.x;
      const tLig = applyPassiveAxisBarrier(qCur, elVel, -2.45, 0.08, 190 * elScale, 300 * elScale, 2.8 * elScale);
      if (Math.abs(tLig) > 1e-4 && worldAxis) {
        const clampedLig = clamp(tLig, -jSpec.maxTorque * 1.6 * elScale, jSpec.maxTorque * 1.6 * elScale);
        totalTorque = addVec3(totalTorque, scaleVec3(worldAxis, clampedLig));
      }
    } else if (jSpec.name === 'kneeL' || jSpec.name === 'kneeR') {
      const knScale = Math.max(0.65, jInertia);
      const knVel = jSpec.axis ? dotVec3(localRelVel, jSpec.axis) : localRelVel.x;
      const tLig = applyPassiveAxisBarrier(qCur, knVel, -0.08, 2.35, 220 * knScale, 340 * knScale, 3.8 * knScale);
      if (Math.abs(tLig) > 1e-4 && worldAxis) {
        const clampedLig = clamp(tLig, -jSpec.maxTorque * 1.6 * knScale, jSpec.maxTorque * 1.6 * knScale);
        totalTorque = addVec3(totalTorque, scaleVec3(worldAxis, clampedLig));
      }
    }

    // Smooth passive elastic restoring torque near joint limits (and contracture rest bias)
    const passiveScalar = computePassiveElasticTorque(
      qCur,
      rom.minLim,
      rom.maxLim,
      rom.contractureKp * jInertia,
    );
    const contractureScalar = rom.contracted
      ? clamp((rom.restAngle - qCur) * rom.contractureKp * 0.45 * jInertia, -maxT * 0.65, maxT * 0.65)
      : 0;
    const netPassive = passiveScalar + contractureScalar;
    if (Math.abs(netPassive) > 1e-4) {
      const passiveAxis = worldAxis ?? rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const clampedPassive = clamp(netPassive, -jSpec.maxTorque * 0.9, jSpec.maxTorque * 0.9);
      totalTorque = addVec3(totalTorque, scaleVec3(passiveAxis, clampedPassive));
    }

    const imp: Vec3 = {
      x: totalTorque.x * dt,
      y: totalTorque.y * dt,
      z: totalTorque.z * dt,
    };
    childBody.applyTorqueImpulse(imp, true);
    parentBody.applyTorqueImpulse({ x: -imp.x, y: -imp.y, z: -imp.z }, true);
  }

  // 5b. Step Real 3-Compartment Bioenergetics Engine with concentric, eccentric & isometric work
  const clampedMechW = alive ? clamp(substepMechanicalWatts, 0, rig.totalMass * 42) : 0;
  const clampedExtraMetW = alive ? clamp(substepExtraMetabolicWatts, 0, rig.totalMass * 32) : 0;
  rig.lastSubstepMechanicalWatts = clampedMechW;
  stepBioenergetics(
    rig.bioenergetics,
    clampedMechW,
    dt,
    phys.bloodFraction,
    phys.stress,
    clampedExtraMetW,
  );

  // 5. Numerical Safety Clamp across all 15 rigid bodies (prevents explosions / NaNs)
  for (const spec of rig.partSpecList) {
    const b = rig.parts[spec.name];
    const lv = b.linvel();
    const av = b.angvel();
    const clampedLv = clampMagVec3(lv, 24);
    const clampedAv = clampMagVec3(av, 32);
    if (
      clampedLv.x !== lv.x ||
      clampedLv.y !== lv.y ||
      clampedLv.z !== lv.z
    ) {
      b.setLinvel(clampedLv, true);
    }
    if (
      clampedAv.x !== av.x ||
      clampedAv.y !== av.y ||
      clampedAv.z !== av.z
    ) {
      b.setAngvel(clampedAv, true);
    }
  }
}

/**
 * Extract approximate local relative joint rotation vectors for RL proprioception.
 */
export function readJointAngles(rig: HumanoidRig): Partial<Record<JointName, Vec3>> {
  const out: Partial<Record<JointName, Vec3>> = {};
  for (const jSpec of HUMANOID_JOINTS) {
    const qP = rig.parts[jSpec.parent].rotation();
    const qC = rig.parts[jSpec.child].rotation();
    const qRel = quatMultiply(quatConjugate(qP), qC);
    const angleVec = quatDeltaRotationVector({ x: 0, y: 0, z: 0, w: 1 }, qRel);
    out[jSpec.name] = angleVec;
  }
  return out;
}

export function getGuardLabel(guard: GuardPoseId): string {
  switch (guard) {
    case 'vom_tag':
      return 'Vom Tag (High)';
    case 'pflug':
      return 'Pflug (Mid)';
    case 'alber':
      return 'Alber (Low)';
    case 'ochs':
      return 'Ochs (Hanging)';
    case 'boxing_high':
      return 'High Shell';
    case 'parry_high':
      return 'Parry Bind';
  }
}
