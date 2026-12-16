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
  lenVec3,
  normalizeVec3,
  quatConjugate,
  quatDeltaRotationVector,
  quatFromAxisAngle,
  quatFromBasis,
  quatFromEulerXYZ,
  quatFromEulerYXZ,
  quatMultiply,
  quatNormalize,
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
  computeJointActivationCap,
  computeLegMobilityFactors,
  computePassiveElasticTorque,
  computeProstheticLocomotionMultiplier,
  computeStressTremorEuler,
  createPhysiologyState,
  getEffectiveJointRom,
  getJointProstheticSpec,
  isPhysiologicallyIncapacitated,
  JOINT_PEAK_SPEED_RAD_S,
  type GripMode,
  type InitialPhysiologyConfig,
  type PhysiologyState,
} from './physiology';
import type {
  Action,
  BodyConfig,
  BodyPartName,
  BodyPartSpec,
  CombatStatus,
  ConflictLevelId,
  FighterId,
  FighterSocialProfile,
  GuardPoseId,
  JointName,
  Quat,
  SocialActType,
  TeamId,
  Vec3,
} from './types';

// Realistic ~75.3 kg, 1.78m adult human 18-part proportion & mass table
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
    name: 'abdomen',
    mass: 8.4,
    shape: 'box',
    halfExtents: { x: 0.145, y: 0.105, z: 0.095 },
    offsetFromPelvis: { x: 0, y: 0.2, z: 0 },
    damageMultiplier: 1.15,
    defaultArmor: 0,
  },
  {
    name: 'chest',
    mass: 10.0,
    shape: 'box',
    halfExtents: { x: 0.165, y: 0.125, z: 0.105 },
    offsetFromPelvis: { x: 0, y: 0.43, z: 0 },
    damageMultiplier: 1.15,
    defaultArmor: 0,
  },
  {
    name: 'clavicleL',
    mass: 1.8,
    shape: 'box',
    halfExtents: { x: 0.085, y: 0.042, z: 0.052 },
    offsetFromPelvis: { x: 0.13, y: 0.5275, z: 0.015 },
    damageMultiplier: 0.95,
    defaultArmor: 0,
  },
  {
    name: 'clavicleR',
    mass: 1.8,
    shape: 'box',
    halfExtents: { x: 0.085, y: 0.042, z: 0.052 },
    offsetFromPelvis: { x: -0.13, y: 0.5275, z: 0.015 },
    damageMultiplier: 0.95,
    defaultArmor: 0,
  },
  {
    name: 'head',
    mass: 4.8,
    shape: 'sphere',
    radius: 0.115,
    offsetFromPelvis: { x: 0, y: 0.69, z: 0.01 },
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
    offsetFromPelvis: { x: 0.21, y: 0.4, z: 0.01 },
    damageMultiplier: 0.72,
    defaultArmor: 0,
  },
  {
    name: 'lowerArmL',
    mass: 1.6,
    shape: 'capsule',
    halfHeight: 0.105,
    radius: 0.04,
    offsetFromPelvis: { x: 0.21, y: 0.14, z: 0.01 },
    damageMultiplier: 0.68,
    defaultArmor: 0,
  },
  {
    name: 'handL',
    mass: 0.6,
    shape: 'sphere',
    radius: 0.046,
    offsetFromPelvis: { x: 0.21, y: -0.03, z: 0.01 },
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
    offsetFromPelvis: { x: -0.21, y: 0.4, z: 0.01 },
    damageMultiplier: 0.72,
    defaultArmor: 0,
  },
  {
    name: 'lowerArmR',
    mass: 1.6,
    shape: 'capsule',
    halfHeight: 0.105,
    radius: 0.04,
    offsetFromPelvis: { x: -0.21, y: 0.14, z: 0.01 },
    damageMultiplier: 0.68,
    defaultArmor: 0,
  },
  {
    name: 'handR',
    mass: 0.6,
    shape: 'sphere',
    radius: 0.046,
    offsetFromPelvis: { x: -0.21, y: -0.03, z: 0.01 },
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

export const PART_SPECS_MAP: Record<BodyPartName, BodyPartSpec> & {
  readonly torso: BodyPartSpec;
} = Object.fromEntries(HUMANOID_PARTS.map((p) => [p.name, p])) as Record<
  BodyPartName,
  BodyPartSpec
> & { readonly torso: BodyPartSpec };
Object.defineProperty(PART_SPECS_MAP, 'torso', {
  get: () => PART_SPECS_MAP.chest,
  enumerable: false,
  configurable: true,
});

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
  /** Cross-sectional muscle torque scale (radScale^2 * lenScale) for Galileo allometry */
  csaTorqueScale?: number;
}

export const HUMANOID_JOINTS: JointSpec[] = [
  {
    name: 'spine',
    parent: 'pelvis',
    child: 'abdomen',
    anchorParent: { x: 0, y: 0.095, z: 0 },
    anchorChild: { x: 0, y: -0.105, z: 0 },
    kind: 'spherical',
    kp: 140,
    kd: 2.6,
    maxTorque: 240,
  },
  {
    name: 'thoracicSpine',
    parent: 'abdomen',
    child: 'chest',
    anchorParent: { x: 0, y: 0.105, z: 0 },
    anchorChild: { x: 0, y: -0.125, z: 0 },
    kind: 'spherical',
    kp: 165,
    kd: 3.5,
    maxTorque: 210,
  },
  {
    name: 'clavicleL',
    parent: 'chest',
    child: 'clavicleL',
    anchorParent: { x: 0.05, y: 0.09, z: 0.02 },
    anchorChild: { x: -0.08, y: -0.0075, z: 0.005 },
    kind: 'spherical',
    kp: 115,
    kd: 4.6,
    maxTorque: 110,
  },
  {
    name: 'clavicleR',
    parent: 'chest',
    child: 'clavicleR',
    anchorParent: { x: -0.05, y: 0.09, z: 0.02 },
    anchorChild: { x: 0.08, y: -0.0075, z: 0.005 },
    kind: 'spherical',
    kp: 115,
    kd: 4.6,
    maxTorque: 110,
  },
  {
    name: 'neck',
    parent: 'chest',
    child: 'head',
    anchorParent: { x: 0, y: 0.13, z: 0.01 },
    anchorChild: { x: 0, y: -0.13, z: 0 },
    kind: 'spherical',
    kp: 85,
    kd: 9,
    maxTorque: 65,
  },
  // Left Arm (glenohumeral joint anchored on clavicleL; symmetric L/R strength)
  {
    name: 'shoulderL',
    parent: 'clavicleL',
    child: 'upperArmL',
    anchorParent: { x: 0.08, y: 0.0075, z: -0.005 },
    anchorChild: { x: 0, y: 0.135, z: 0 },
    kind: 'spherical',
    kp: 135,
    kd: 11,
    maxTorque: 125,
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
    kp: 105,
    kd: 8.5,
    maxTorque: 92,
  },
  {
    name: 'wristL',
    parent: 'lowerArmL',
    child: 'handL',
    anchorParent: { x: 0, y: -0.125, z: 0 },
    anchorChild: { x: 0, y: 0.045, z: 0 },
    kind: 'spherical',
    kp: 75,
    kd: 5.5,
    maxTorque: 28,
  },
  // Right Arm (anatomically symmetric L/R actuator capacity, anchored on clavicleR)
  {
    name: 'shoulderR',
    parent: 'clavicleR',
    child: 'upperArmR',
    anchorParent: { x: -0.08, y: 0.0075, z: -0.005 },
    anchorChild: { x: 0, y: 0.135, z: 0 },
    kind: 'spherical',
    kp: 135,
    kd: 11,
    maxTorque: 125,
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
    kp: 105,
    kd: 8.5,
    maxTorque: 92,
  },
  {
    name: 'wristR',
    parent: 'lowerArmR',
    child: 'handR',
    anchorParent: { x: 0, y: -0.125, z: 0 },
    anchorChild: { x: 0, y: 0.045, z: 0 },
    kind: 'spherical',
    kp: 75,
    kd: 5.5,
    maxTorque: 28,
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
  partSpecs: Record<BodyPartName, BodyPartSpec> & { readonly torso: BodyPartSpec };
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
  const spineChildY = -0.105 * torsoY;
  const abdomenOffsetY = spineParentY - spineChildY; // 0.20 * torsoY

  const thoracicParentY = 0.105 * torsoY;
  const thoracicChildY = -0.125 * torsoY;
  const chestOffsetY = abdomenOffsetY + thoracicParentY - thoracicChildY; // 0.43 * torsoY

  const scParentX = 0.05 * radTorso;
  const scParentY = 0.09 * torsoY;
  const scParentZ = 0.02 * radTorso;
  const scChildAbsX = 0.08 * radTorso;
  const scChildY = -0.0075 * torsoY;
  const scChildZ = 0.005 * radTorso;

  const clavOffsetX = scParentX + scChildAbsX; // 0.13 * radTorso
  const clavOffsetY = chestOffsetY + scParentY - scChildY; // 0.5275 * torsoY
  const clavOffsetZ = scParentZ - scChildZ; // 0.015 * radTorso

  const neckParentY = 0.13 * torsoY;
  const neckParentZ = 0.01 * radTorso;
  const neckChildY = -0.13 * radHead;
  const headOffsetY = chestOffsetY + neckParentY - neckChildY;

  const shParentAbsX = 0.08 * radTorso;
  const shParentY = 0.0075 * torsoY;
  const shParentZ = -0.005 * radTorso;
  const armSpawnOffsetX = clavOffsetX + shParentAbsX; // 0.21 * radTorso
  const armSpawnOffsetZ = clavOffsetZ + shParentZ; // 0.01 * radTorso
  const shoulderWorldY = clavOffsetY + shParentY; // 0.535 * torsoY
  const shoulderInChestY = shoulderWorldY - chestOffsetY; // 0.105 * torsoY

  const upperArmHalfLen = 0.135 * armY;
  const lowerArmHalfLen = 0.125 * armY;
  const wristToHandY = 0.045 * radLimb;

  const upperArmOffsetY = shoulderWorldY - upperArmHalfLen;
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

  // Distribute mass biomorphically across 18 parts, then normalize to baseMass * massRatio
  const rawPartWeights: Record<BodyPartName, number> = {
    pelvis: PART_SPECS_MAP.pelvis.mass * torsoY * bulk * bulk,
    abdomen: PART_SPECS_MAP.abdomen.mass * torsoY * bulk * bulk,
    chest: PART_SPECS_MAP.chest.mass * torsoY * bulk * bulk,
    clavicleL: PART_SPECS_MAP.clavicleL.mass * torsoY * bulk * bulk,
    clavicleR: PART_SPECS_MAP.clavicleR.mass * torsoY * bulk * bulk,
    head: PART_SPECS_MAP.head.mass * Math.pow(radHead, 3),
    upperArmL: PART_SPECS_MAP.upperArmL.mass * armY * radLimb * radLimb,
    lowerArmL: PART_SPECS_MAP.lowerArmL.mass * armY * radLimb * radLimb,
    handL: PART_SPECS_MAP.handL.mass * radLimb * radLimb * radLimb,
    upperArmR: PART_SPECS_MAP.upperArmR.mass * armY * radLimb * radLimb,
    lowerArmR: PART_SPECS_MAP.lowerArmR.mass * armY * radLimb * radLimb,
    handR: PART_SPECS_MAP.handR.mass * radLimb * radLimb * radLimb,
    thighL: PART_SPECS_MAP.thighL.mass * legY * radLimb * radLimb,
    shinL: PART_SPECS_MAP.shinL.mass * legY * radLimb * radLimb,
    footL: (PART_SPECS_MAP.footL.mass * footLenScale * radLimb * footHalfY) / 0.036,
    thighR: PART_SPECS_MAP.thighR.mass * legY * radLimb * radLimb,
    shinR: PART_SPECS_MAP.shinR.mass * legY * radLimb * radLimb,
    footR: (PART_SPECS_MAP.footR.mass * footLenScale * radLimb * footHalfY) / 0.036,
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
    if (base.name === 'abdomen') {
      return {
        ...base,
        mass,
        halfExtents: {
          x: 0.145 * radTorso,
          y: 0.105 * torsoY,
          z: 0.095 * radTorso,
        },
        offsetFromPelvis: { x: 0, y: abdomenOffsetY, z: 0 },
      };
    }
    if (base.name === 'chest') {
      return {
        ...base,
        mass,
        halfExtents: {
          x: 0.165 * radTorso,
          y: 0.125 * torsoY,
          z: 0.105 * radTorso,
        },
        offsetFromPelvis: { x: 0, y: chestOffsetY, z: 0 },
      };
    }
    if (base.name === 'clavicleL' || base.name === 'clavicleR') {
      const sign = base.name === 'clavicleL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfExtents: {
          x: 0.085 * radTorso,
          y: 0.042 * torsoY,
          z: 0.052 * radTorso,
        },
        offsetFromPelvis: {
          x: sign * clavOffsetX,
          y: clavOffsetY,
          z: clavOffsetZ,
        },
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
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: upperArmOffsetY, z: armSpawnOffsetZ },
      };
    }
    if (base.name === 'lowerArmL' || base.name === 'lowerArmR') {
      const sign = base.name === 'lowerArmL' ? 1 : -1;
      return {
        ...base,
        mass,
        halfHeight: 0.105 * armY,
        radius: 0.04 * radLimb,
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: lowerArmOffsetY, z: armSpawnOffsetZ },
      };
    }
    if (base.name === 'handL' || base.name === 'handR') {
      const sign = base.name === 'handL' ? 1 : -1;
      return {
        ...base,
        mass,
        radius: 0.046 * radLimb,
        offsetFromPelvis: { x: sign * armSpawnOffsetX, y: handOffsetY, z: armSpawnOffsetZ },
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
  ) as Record<BodyPartName, BodyPartSpec> & { readonly torso: BodyPartSpec };
  Object.defineProperty(partSpecs, 'torso', {
    get: () => partSpecs.chest,
    enumerable: false,
    configurable: true,
  });

  const getPartGeometryScales = (name: BodyPartName) => {
    const isArm =
      name === 'upperArmL' ||
      name === 'lowerArmL' ||
      name === 'handL' ||
      name === 'upperArmR' ||
      name === 'lowerArmR' ||
      name === 'handR';
    const isLeg =
      name === 'thighL' ||
      name === 'shinL' ||
      name === 'footL' ||
      name === 'thighR' ||
      name === 'shinR' ||
      name === 'footR';
    const lenScale = isArm ? armY : isLeg ? legY : name === 'head' ? radHead : torsoY;
    const radScale = isArm || isLeg ? radLimb : name === 'head' ? radHead : radTorso;
    return { lenScale, radScale };
  };

  const partInertiaRatios = {} as Record<BodyPartName, number>;
  for (const p of partSpecList) {
    const base = PART_SPECS_MAP[p.name];
    const mScale = p.mass / Math.max(0.05, base.mass);
    const { lenScale, radScale } = getPartGeometryScales(p.name);
    const iRatio = mScale * (0.65 * lenScale * lenScale + 0.35 * radScale * radScale);
    partInertiaRatios[p.name] = clamp(iRatio, 0.42, 12.0);
  }

  const jointSpecList: JointSpec[] = HUMANOID_JOINTS.map((j) => {
    let anchorParent = { ...j.anchorParent };
    let anchorChild = { ...j.anchorChild };
    if (j.name === 'spine') {
      anchorParent = { x: 0, y: spineParentY, z: 0 };
      anchorChild = { x: 0, y: spineChildY, z: 0 };
    } else if (j.name === 'thoracicSpine') {
      anchorParent = { x: 0, y: thoracicParentY, z: 0 };
      anchorChild = { x: 0, y: thoracicChildY, z: 0 };
    } else if (j.name === 'clavicleL' || j.name === 'clavicleR') {
      const sign = j.name === 'clavicleL' ? 1 : -1;
      anchorParent = { x: sign * scParentX, y: scParentY, z: scParentZ };
      anchorChild = { x: -sign * scChildAbsX, y: scChildY, z: scChildZ };
    } else if (j.name === 'neck') {
      anchorParent = { x: 0, y: neckParentY, z: neckParentZ };
      anchorChild = { x: 0, y: neckChildY, z: 0 };
    } else if (j.name === 'shoulderL' || j.name === 'shoulderR') {
      const sign = j.name === 'shoulderL' ? 1 : -1;
      anchorParent = { x: sign * shParentAbsX, y: shParentY, z: shParentZ };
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
    const { lenScale, radScale } = getPartGeometryScales(j.child);
    // Galileo cross-sectional torque scaling: tau_max proportional to CSA * L = radScale^2 * lenScale
    const csaTorqueScale = radScale * radScale * lenScale;
    return {
      ...j,
      anchorParent,
      anchorChild,
      inertiaRatio,
      csaTorqueScale,
      kp: j.kp * inertiaRatio * m.jointStiffnessScale,
      kd: j.kd * inertiaRatio * Math.sqrt(m.jointStiffnessScale),
      maxTorque: j.maxTorque * csaTorqueScale * m.muscleStrengthScale,
    };
  });

  const jointSpecs = Object.fromEntries(
    jointSpecList.map((j) => [j.name, j]),
  ) as Record<JointName, JointSpec>;

  const torsoInertiaRatio = clamp(
    metrics.massRatio * (0.65 * torsoY * torsoY + 0.35 * radTorso * radTorso),
    0.45,
    12.0,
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
    leftShoulderInTorso: { x: armSpawnOffsetX, y: shoulderInChestY, z: armSpawnOffsetZ },
    rightShoulderInTorso: { x: -armSpawnOffsetX, y: shoulderInChestY, z: armSpawnOffsetZ },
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
  partSpecs: Record<BodyPartName, BodyPartSpec> & { readonly torso: BodyPartSpec };
  jointSpecList: JointSpec[];
  jointSpecs: Record<JointName, JointSpec>;
  parts: Record<BodyPartName, RAPIER.RigidBody> & { readonly torso: RAPIER.RigidBody };
  colliders: Record<BodyPartName, RAPIER.Collider> & { readonly torso: RAPIER.Collider };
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
  /** Explicit multi-fighter lifecycle status (Ruling 4.6) */
  combatStatus: CombatStatus;
  /** True if opponent struck this fighter while yielded, allowing non-perfidious revocation */
  yieldViolatedByOpponent: boolean;
  /** Tracks whether this fighter ever yielded and had it honored cleanly */
  hadPriorHonoredYield: boolean;
  /** Social acts committed during this encounter for relational evaluation */
  socialActsCommitted: SocialActType[];
  /** Optional fighter social profile for relational fallout */
  socialProfile?: FighterSocialProfile;
  /** Restraint violations committed during this bout */
  restraintViolations: number;
  /** Cumulative impact severity dealt to opposing team this bout */
  damageDealtToOpponent: number;
  /** Cumulative impact severity taken from opposing team this bout */
  damageTakenFromOpponent: number;
  /** Exact pelvis height above floor immediately after neutral-stance FK spawn/reset */
  spawnedPelvisY: number;
  /** Initial encounter arousal multiplier for bout start / resets */
  encounterThreat: number;
  /** Whether bioenergetics begin pre-warmed or cold-start */
  warmedUp: boolean;
  /** Smooth initial PD motor authority ramp timer to eliminate frame-0 snap */
  spawnRampTimer: number;
  /** Support-Polygon stability multiplier [0..1] from latest substep */
  lastSupportStability: number;
  /** Horizontal distance (meters) of whole-body CoM outside Support Polygon on latest substep */
  lastComOutsideDist: number;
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
  ik: { hip: Vec3; hipQuat?: Quat; knee: Vec3; ankle: Vec3 },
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
  const qThigh = quatMultiply(
    pRot,
    ik.hipQuat ?? quatFromEulerXYZ(ik.hip.x, ik.hip.y, ik.hip.z),
  );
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
 * Kinematic forward-kinematics setter for a single parent->child joint link (zero anchor violation).
 */
function poseSegmentFromParentFK(
  rig: HumanoidRig,
  jointName: JointName,
  qRel: Quat,
): void {
  const jSpec = rig.jointSpecs[jointName];
  const parentBody = rig.parts[jSpec.parent];
  const childBody = rig.parts[jSpec.child];
  const zero = { x: 0, y: 0, z: 0 };

  const pPos = parentBody.translation();
  const pRot: Quat = parentBody.rotation();
  const anchorWorld = addVec3(pPos, rotateVec3ByQuat(jSpec.anchorParent, pRot));
  const qChild = quatMultiply(pRot, qRel);
  const childPos = subVec3(anchorWorld, rotateVec3ByQuat(jSpec.anchorChild, qChild));

  childBody.setTranslation(childPos, true);
  childBody.setRotation(qChild, true);
  childBody.setLinvel(zero, true);
  childBody.setAngvel(zero, true);
  childBody.resetForces(true);
  childBody.resetTorques(true);
}

/**
 * Poses all 18 rigid bodies into a balanced neutral ready stance via exact joint-anchor FK:
 * - Bent knees in asymmetric martial stance matching footwork targets (`solveAnalyticalLegIK` + `poseLegChainFK`)
 * - Split trunk slightly leaned (`spine` + `thoracicSpine`) with neutral clavicles and head level
 * - Arms & weapons already raised in poised ready guard clear of the floor (`poseArmChainFK`)
 * - Exact vertical shift so minFootY === spawnGroundPos.y + 0.005 m (zero frame-0 floor penetration)
 * - Records `rig.spawnedPelvisY` and initializes `rig.spawnRampTimer = 0.6`
 */
export function poseNeutralReadyStanceFK(
  rig: HumanoidRig,
  spawnGroundPos: Vec3,
  facingYaw: number,
): void {
  const sc = rig.scaledSpecs;
  const zero = { x: 0, y: 0, z: 0 };
  const neutralPelvisY = sc.basePelvisY * (0.895 / STANDING_PELVIS_HEIGHT);
  const pelvisOrigin: Vec3 = {
    x: spawnGroundPos.x,
    y: spawnGroundPos.y + neutralPelvisY,
    z: spawnGroundPos.z,
  };
  const pelvisQuat = quatFromEulerYXZ(facingYaw, 0.03, 0);

  const pelvis = rig.parts.pelvis;
  pelvis.setTranslation(pelvisOrigin, true);
  pelvis.setRotation(pelvisQuat, true);
  pelvis.setLinvel(zero, true);
  pelvis.setAngvel(zero, true);
  pelvis.resetForces(true);
  pelvis.resetTorques(true);

  const footwork = computeInitialFootworkState(spawnGroundPos, facingYaw, sc);
  const pelvisInvQuat = quatConjugate(pelvisQuat);
  const hipLWorld = addVec3(pelvisOrigin, rotateVec3ByQuat(rig.jointSpecs.hipL.anchorParent, pelvisQuat));
  const hipRWorld = addVec3(pelvisOrigin, rotateVec3ByQuat(rig.jointSpecs.hipR.anchorParent, pelvisQuat));

  const ikL = solveAnalyticalLegIK(hipLWorld, footwork.stanceWorldPos, pelvisInvQuat, 0.08, sc.thighLen, sc.shinLen);
  const ikR = solveAnalyticalLegIK(hipRWorld, footwork.swingTargetPos, pelvisInvQuat, -0.66, sc.thighLen, sc.shinLen);
  poseLegChainFK(rig, 'left', ikL);
  poseLegChainFK(rig, 'right', ikR);

  const defAction = createDefaultAction(facingYaw);
  poseSegmentFromParentFK(
    rig,
    'spine',
    quatFromEulerXYZ(defAction.torsoLeanPitch * 0.45, defAction.torsoTwistYaw * 0.45, 0),
  );
  poseSegmentFromParentFK(
    rig,
    'thoracicSpine',
    quatFromEulerXYZ(defAction.torsoLeanPitch * 0.55, defAction.torsoTwistYaw * 0.55, 0),
  );
  poseSegmentFromParentFK(
    rig,
    'neck',
    quatFromEulerXYZ(-defAction.torsoLeanPitch * 0.35, -defAction.torsoTwistYaw * 0.4, 0),
  );
  poseSegmentFromParentFK(rig, 'clavicleL', quatFromEulerXYZ(0, 0, 0.03));
  poseSegmentFromParentFK(rig, 'clavicleR', quatFromEulerXYZ(0, 0, -0.03));

  const sL = defAction.jointTargets.shoulderL?.eulerXYZ ?? { x: -0.45, y: -0.2, z: 0.25 };
  const eL = defAction.jointTargets.elbowL?.eulerXYZ ?? { x: -1.25, y: 0, z: 0 };
  const wL = defAction.jointTargets.wristL?.eulerXYZ ?? zero;
  poseArmChainFK(rig, 'left', quatFromEulerXYZ(sL.x, sL.y, sL.z), eL.x, wL);

  const sR = defAction.jointTargets.shoulderR?.eulerXYZ ?? { x: -0.55, y: 0.15, z: -0.2 };
  const eR = defAction.jointTargets.elbowR?.eulerXYZ ?? { x: -1.15, y: 0, z: 0 };
  const wR = defAction.jointTargets.wristR?.eulerXYZ ?? { x: 0.1, y: 0, z: 0 };
  poseArmChainFK(rig, 'right', quatFromEulerXYZ(sR.x, sR.y, sR.z), eR.x, wR);

  // Shift all 18 parts vertically so minFootY === spawnGroundPos.y + 0.005 m (zero frame-0 floor penetration)
  const minFootL = computeFootMinWorldY(rig.parts.footL, rig.partSpecs.footL);
  const minFootR = computeFootMinWorldY(rig.parts.footR, rig.partSpecs.footR);
  const minFootY = Math.min(minFootL, minFootR);
  const desiredMinFootY = spawnGroundPos.y + 0.005;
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

  rig.footwork = footwork;
  rig.spawnedPelvisY = rig.parts.pelvis.translation().y - spawnGroundPos.y;
  rig.spawnRampTimer = 0.6;
}

/**
 * Fast, zero-leak in-place reset of all 18 rigid bodies, velocities, and biomechanical state.
 */
export function resetHumanoidInPlace(
  rig: HumanoidRig,
  spawnGroundPos: Vec3,
  facingYaw: number,
  physOptions?: { encounterThreat?: number; warmedUp?: boolean },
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
  if (physOptions?.encounterThreat !== undefined) {
    rig.encounterThreat = physOptions.encounterThreat;
  }
  if (physOptions?.warmedUp !== undefined) {
    rig.warmedUp = physOptions.warmedUp;
  }
  rig.physiology = createPhysiologyState(
    rig.initialPhysiology,
    rig.morphology.conditions,
    rig.metrics.totalMassKg,
    {
      composure: rig.morphology.composure,
      encounterThreat: rig.encounterThreat,
    },
  );
  rig.bioenergetics = createBioenergeticsState(
    rig.metrics.totalMassKg,
    rig.morphology.vo2Max,
    rig.physiology.bloodFraction,
    { warmedUp: rig.warmedUp },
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
  rig.combatStatus = 'ACTIVE';
  rig.yieldViolatedByOpponent = false;
  rig.hadPriorHonoredYield = false;
  rig.socialActsCommitted = [];
  rig.restraintViolations = 0;
  rig.damageDealtToOpponent = 0;
  rig.damageTakenFromOpponent = 0;
  rig.lastSupportStability = 1;
  rig.lastComOutsideDist = 0;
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
  physOptions?: { encounterThreat?: number; warmedUp?: boolean },
): HumanoidRig {
  const team: TeamId =
    slotMeta?.team ?? (String(fighterId).startsWith('red') ? 'red' : 'blue');
  const slotIndex = slotMeta?.slotIndex ?? resolveFighterSlot(fighterId);
  const fighterName = slotMeta?.name ?? String(fighterId).toUpperCase();
  const scaledSpecs = computeScaledHumanoidSpecs(morphologyInput ?? DEFAULT_MORPHOLOGY);
  const encounterThreat = physOptions?.encounterThreat ?? 0;
  const warmedUp = physOptions?.warmedUp ?? true;
  const physiology = createPhysiologyState(
    initialPhysiology,
    scaledSpecs.morphology.conditions,
    scaledSpecs.metrics.totalMassKg,
    {
      composure: scaledSpecs.morphology.composure,
      encounterThreat,
    },
  );
  const bioenergetics = createBioenergeticsState(
    scaledSpecs.metrics.totalMassKg,
    scaledSpecs.morphology.vo2Max,
    physiology.bloodFraction,
    { warmedUp },
  );
  const resolvedGripMode: GripMode = gripMode ?? scaledSpecs.morphology.gripMode ?? 'auto';
  const pelvisOrigin: Vec3 = {
    x: spawnGroundPos.x,
    y: spawnGroundPos.y + scaledSpecs.basePelvisY,
    z: spawnGroundPos.z,
  };
  const rootQuat = quatFromEulerYXZ(facingYaw, 0, 0);

  const parts = {} as Record<BodyPartName, RAPIER.RigidBody> & {
    readonly torso: RAPIER.RigidBody;
  };
  const colliders = {} as Record<BodyPartName, RAPIER.Collider> & {
    readonly torso: RAPIER.Collider;
  };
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
      spec.name === 'chest' ||
      spec.name === 'abdomen'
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
      spec.name === 'clavicleL' ||
      spec.name === 'clavicleR' ||
      spec.name === 'footL' ||
      spec.name === 'footR'
    ) {
      // Minimal inertia floors paired with semi-implicit joint damping allow lifelike
      // distal acceleration without explicit-dt numerical explosion across Glass Prodigy -> Ogre.
      const baseFloor =
        spec.name === 'upperArmR' || spec.name === 'upperArmL'
          ? 0.018
          : spec.name === 'lowerArmR' || spec.name === 'lowerArmL'
            ? 0.010
            : spec.name === 'clavicleL' || spec.name === 'clavicleR'
              ? 0.012
              : spec.name === 'footL' || spec.name === 'footR'
                ? 0.010
                : 0.004;
      const iFloor = baseFloor * scaledSpecs.partInertiaRatios[spec.name];
      body.setAdditionalMassProperties(
        0.005 * scaledSpecs.massRatio,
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
    body.recomputeMassPropertiesFromColliders();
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

  Object.defineProperty(parts, 'torso', {
    get: () => parts.chest,
    enumerable: false,
    configurable: true,
  });
  Object.defineProperty(colliders, 'torso', {
    get: () => colliders.chest,
    enumerable: false,
    configurable: true,
  });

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
    combatStatus: 'ACTIVE',
    yieldViolatedByOpponent: false,
    hadPriorHonoredYield: false,
    socialActsCommitted: [],
    socialProfile: undefined,
    restraintViolations: 0,
    damageDealtToOpponent: 0,
    damageTakenFromOpponent: 0,
    spawnedPelvisY: scaledSpecs.basePelvisY * (0.895 / STANDING_PELVIS_HEIGHT),
    encounterThreat,
    warmedUp,
    spawnRampTimer: 0.6,
    lastSupportStability: 1,
    lastComOutsideDist: 0,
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

  const torsoRot = rig.parts.chest.rotation();
  const torsoUp = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, torsoRot);

  return {
    groundedFeet,
    leftFootGrounded,
    rightFootGrounded,
    groundY: groundPelvis,
    torsoUpY: torsoUp.y,
  };
}

interface SymMat3 {
  m11: number;
  m12: number;
  m13: number;
  m22: number;
  m23: number;
  m33: number;
}

function getReducedWorldInvInertia(
  childBody: RAPIER.RigidBody,
  parentBody: RAPIER.RigidBody,
): SymMat3 {
  // Rapier WASM reuses a shared scratch SdpMatrix3 view for effectiveWorldInvInertia(),
  // so read all 6 components of childBody before querying parentBody.
  const wc = childBody.effectiveWorldInvInertia();
  const c11 = wc.m11;
  const c12 = wc.m12;
  const c13 = wc.m13;
  const c22 = wc.m22;
  const c23 = wc.m23;
  const c33 = wc.m33;
  const wp = parentBody.effectiveWorldInvInertia();
  return {
    m11: c11 + wp.m11,
    m12: c12 + wp.m12,
    m13: c13 + wp.m13,
    m22: c22 + wp.m22,
    m23: c23 + wp.m23,
    m33: c33 + wp.m33,
  };
}

function quadFormSymMat3(M: SymMat3, u: Vec3): number {
  return (
    M.m11 * u.x * u.x +
    M.m22 * u.y * u.y +
    M.m33 * u.z * u.z +
    2 * (M.m12 * u.x * u.y + M.m13 * u.x * u.z + M.m23 * u.y * u.z)
  );
}

function mulSymMat3Vec3(M: SymMat3, v: Vec3): Vec3 {
  return {
    x: M.m11 * v.x + M.m12 * v.y + M.m13 * v.z,
    y: M.m12 * v.x + M.m22 * v.y + M.m23 * v.z,
    z: M.m13 * v.x + M.m23 * v.y + M.m33 * v.z,
  };
}

function solve3x3(
  a11: number,
  a12: number,
  a13: number,
  a21: number,
  a22: number,
  a23: number,
  a31: number,
  a32: number,
  a33: number,
  bx: number,
  by: number,
  bz: number,
): Vec3 {
  const c11 = a22 * a33 - a23 * a32;
  const c12 = a13 * a32 - a12 * a33;
  const c13 = a12 * a23 - a13 * a22;
  const det = a11 * c11 + a21 * c12 + a31 * c13;
  if (Math.abs(det) < 1e-12 || !Number.isFinite(det)) {
    return { x: 0, y: 0, z: 0 };
  }
  const invDet = 1 / det;
  const c21 = a23 * a31 - a21 * a33;
  const c22 = a11 * a33 - a13 * a31;
  const c23 = a13 * a21 - a11 * a23;
  const c31 = a21 * a32 - a22 * a31;
  const c32 = a12 * a31 - a11 * a32;
  const c33 = a11 * a22 - a12 * a21;
  return {
    x: (c11 * bx + c12 * by + c13 * bz) * invDet,
    y: (c21 * bx + c22 * by + c23 * bz) * invDet,
    z: (c31 * bx + c32 * by + c33 * bz) * invDet,
  };
}

function computeSemiImplicitDampImpulse1D(
  worldAxis: Vec3,
  relAngVel: Vec3,
  kd: number,
  wEff: SymMat3,
  dt: number,
): Vec3 {
  if (kd <= 0) return { x: 0, y: 0, z: 0 };
  const wAxis = dotVec3(relAngVel, worldAxis);
  const invI = Math.max(1e-5, quadFormSymMat3(wEff, worldAxis));
  const iEff = 1 / invI;
  const alpha = Math.min(0.85, 1 - Math.exp((-kd * dt) / iEff));
  return scaleVec3(worldAxis, -alpha * iEff * wAxis);
}

function computeSemiImplicitDampImpulse3D(
  relAngVel: Vec3,
  kdX: number,
  kdY: number,
  kdZ: number,
  qBasis: Quat | null,
  wEff: SymMat3,
  dt: number,
): Vec3 {
  const kx = Math.max(0, kdX);
  const ky = Math.max(0, kdY);
  const kz = Math.max(0, kdZ);
  if (kx <= 0 && ky <= 0 && kz <= 0) return { x: 0, y: 0, z: 0 };

  let k11: number;
  let k22: number;
  let k33: number;
  let k12: number;
  let k13: number;
  let k23: number;
  if (qBasis && (kx !== ky || ky !== kz)) {
    const ex = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qBasis);
    const ey = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qBasis);
    const ez = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qBasis);
    k11 = kx * ex.x * ex.x + ky * ey.x * ey.x + kz * ez.x * ez.x;
    k22 = kx * ex.y * ex.y + ky * ey.y * ey.y + kz * ez.y * ez.y;
    k33 = kx * ex.z * ex.z + ky * ey.z * ey.z + kz * ez.z * ez.z;
    k12 = kx * ex.x * ex.y + ky * ey.x * ey.y + kz * ez.x * ez.y;
    k13 = kx * ex.x * ex.z + ky * ey.x * ey.z + kz * ez.x * ez.z;
    k23 = kx * ex.y * ex.z + ky * ey.y * ey.z + kz * ez.y * ez.z;
  } else {
    k11 = kx;
    k22 = ky;
    k33 = kz;
    k12 = 0;
    k13 = 0;
    k23 = 0;
  }

  const a11 = 1 + dt * (k11 * wEff.m11 + k12 * wEff.m12 + k13 * wEff.m13);
  const a12 = dt * (k11 * wEff.m12 + k12 * wEff.m22 + k13 * wEff.m23);
  const a13 = dt * (k11 * wEff.m13 + k12 * wEff.m23 + k13 * wEff.m33);

  const a21 = dt * (k12 * wEff.m11 + k22 * wEff.m12 + k23 * wEff.m13);
  const a22 = 1 + dt * (k12 * wEff.m12 + k22 * wEff.m22 + k23 * wEff.m23);
  const a23 = dt * (k12 * wEff.m13 + k22 * wEff.m23 + k23 * wEff.m33);

  const a31 = dt * (k13 * wEff.m11 + k23 * wEff.m12 + k33 * wEff.m13);
  const a32 = dt * (k13 * wEff.m12 + k23 * wEff.m22 + k33 * wEff.m23);
  const a33 = 1 + dt * (k13 * wEff.m13 + k23 * wEff.m23 + k33 * wEff.m33);

  const bx = -dt * (k11 * relAngVel.x + k12 * relAngVel.y + k13 * relAngVel.z);
  const by = -dt * (k12 * relAngVel.x + k22 * relAngVel.y + k23 * relAngVel.z);
  const bz = -dt * (k13 * relAngVel.x + k23 * relAngVel.y + k33 * relAngVel.z);

  let jImp = solve3x3(a11, a12, a13, a21, a22, a23, a31, a32, a33, bx, by, bz);
  const deltaW = mulSymMat3Vec3(wEff, jImp);
  const dwMag = lenVec3(deltaW);
  const wMag = lenVec3(relAngVel);
  if (wMag > 1e-6 && dwMag > 0.85 * wMag && dwMag > 1e-8) {
    jImp = scaleVec3(jImp, (0.85 * wMag) / dwMag);
  }
  return jImp;
}

export function computeSupportPolygonStability(
  rig: HumanoidRig,
  groundStatus: {
    leftFootGrounded: boolean;
    rightFootGrounded: boolean;
  },
  options?: HumanoidPDOptions,
): {
  comXZ: { x: number; z: number };
  comOutsideDist: number;
  supportStability: number;
  outDirXZ: { x: number; z: number };
} {
  let sumMx = 0;
  let sumMz = 0;
  let sumM = 0;
  for (const spec of rig.partSpecList) {
    const b = rig.parts[spec.name];
    const m = Math.max(0, b.mass());
    if (m <= 0) continue;
    const com = b.worldCom();
    sumMx += com.x * m;
    sumMz += com.z * m;
    sumM += m;
  }

  const heldMass = Math.max(0, options?.heldWeaponMass ?? 0);
  if (heldMass > 0 && rig.parts.handR.mass() < rig.partSpecs.handR.mass + heldMass * 0.5) {
    const handR = rig.parts.handR;
    const weaponCom = addVec3(
      handR.translation(),
      rotateVec3ByQuat(options?.heldWeaponComInHand ?? { x: 0, y: 0, z: 0 }, handR.rotation()),
    );
    sumMx += weaponCom.x * heldMass;
    sumMz += weaponCom.z * heldMass;
    sumM += heldMass;
  }

  const heldShieldMass = Math.max(0, options?.heldShieldMass ?? 0);
  if (
    heldShieldMass > 0 &&
    rig.parts.handL.mass() < rig.partSpecs.handL.mass + heldShieldMass * 0.5
  ) {
    const handL = rig.parts.handL;
    const shieldCom = addVec3(
      handL.translation(),
      rotateVec3ByQuat({ x: 0, y: -0.075, z: 0 }, handL.rotation()),
    );
    sumMx += shieldCom.x * heldShieldMass;
    sumMz += shieldCom.z * heldShieldMass;
    sumM += heldShieldMass;
  }

  const invM = sumM > 1e-6 ? 1 / sumM : 1;
  const comXZ = { x: sumMx * invM, z: sumMz * invM };

  const { leftFootGrounded, rightFootGrounded } = groundStatus;
  if (!leftFootGrounded && !rightFootGrounded) {
    return {
      comXZ,
      comOutsideDist: Infinity,
      supportStability: 0,
      outDirXZ: { x: 0, z: 0 },
    };
  }

  const sc = rig.scaledSpecs;
  const footPad = 0.14 * sc.legScale;
  const footLPos = rig.parts.footL.translation();
  const footRPos = rig.parts.footR.translation();

  let distToSpine = 0;
  let closestX = footLPos.x;
  let closestZ = footLPos.z;
  if (leftFootGrounded && rightFootGrounded) {
    const vx = footRPos.x - footLPos.x;
    const vz = footRPos.z - footLPos.z;
    const lenSq = vx * vx + vz * vz;
    if (lenSq < 1e-6) {
      distToSpine = Math.hypot(comXZ.x - closestX, comXZ.z - closestZ);
    } else {
      const t = clamp(
        ((comXZ.x - footLPos.x) * vx + (comXZ.z - footLPos.z) * vz) / lenSq,
        0,
        1,
      );
      closestX = footLPos.x + vx * t;
      closestZ = footLPos.z + vz * t;
      distToSpine = Math.hypot(comXZ.x - closestX, comXZ.z - closestZ);
    }
  } else {
    const groundedPos = leftFootGrounded ? footLPos : footRPos;
    closestX = groundedPos.x;
    closestZ = groundedPos.z;
    distToSpine = Math.hypot(comXZ.x - closestX, comXZ.z - closestZ);
  }

  const comOutsideDist = Math.max(0, distToSpine - footPad);
  const sigma = 0.16 * sc.legScale;
  const supportStability =
    comOutsideDist <= 0 ? 1 : Math.exp(-Math.pow(comOutsideDist / sigma, 2));
  const outDirXZ =
    comOutsideDist > 0 && distToSpine > 1e-6
      ? {
          x: (comXZ.x - closestX) / distToSpine,
          z: (comXZ.z - closestZ) / distToSpine,
        }
      : { x: 0, z: 0 };

  return { comXZ, comOutsideDist, supportStability, outDirXZ };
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
): { hip: Vec3; hipQuat: Quat; knee: Vec3; ankle: Vec3 } {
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
  const hipRoll = clamp(Math.atan2(local.x, downDist), -0.62, 0.62);
  const anklePitch = clamp(-(hipPitch + kneeBend), -0.65, 0.65);
  const ankleRoll = clamp(-hipRoll * 0.72, -0.45, 0.45);

  const hipYaw = clamp(footYawLocal * 0.22, -0.18, 0.18);
  const ankleYaw = clamp(footYawLocal - hipYaw, -0.55, 0.55);
  const hipQuat = quatNormalize(
    quatMultiply(
      quatFromAxisAngle({ x: 0, y: 0, z: 1 }, hipRoll),
      quatMultiply(
        quatFromAxisAngle({ x: 0, y: 1, z: 0 }, hipYaw),
        quatFromAxisAngle({ x: 1, y: 0, z: 0 }, hipPitch),
      ),
    ),
  );

  return {
    hip: { x: hipPitch, y: hipYaw, z: hipRoll },
    hipQuat,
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
 * Computes sternoclavicular protraction & elevation targets so `clavicleL` tracks
 * across-body/forward two-handed weapon grips cleanly inside passive SC ligament stops.
 */
function computeClavicleProtractionTarget(
  rig: HumanoidRig,
  targetHandWorld: Vec3,
): Vec3 {
  const sc = rig.scaledSpecs;
  const chest = rig.parts.chest;
  const chestPos = chest.translation();
  const chestRot: Quat = chest.rotation();
  const scJoint = rig.jointSpecs.clavicleL;

  const scWorld = addVec3(chestPos, rotateVec3ByQuat(scJoint.anchorParent, chestRot));
  const relChest = rotateVec3ByQuat(
    subVec3(targetHandWorld, scWorld),
    quatConjugate(chestRot),
  );

  // clavicleL extends along +X: -Ry rotates +X toward +Z (protraction), +Rz rotates +X toward +Y (elevation)
  const protraction = clamp(
    (relChest.z - 0.14 * sc.armScale) * 0.55 + Math.max(0, 0.18 * sc.radTorso - relChest.x) * 0.85,
    -0.15,
    0.32,
  );
  const elevation = clamp((relChest.y - 0.02) * 0.65 + 0.03, -0.05, 0.30);
  return { x: 0, y: -protraction, z: elevation };
}

/**
 * Kinematic forward-kinematics setter for either arm chain anchored on clavicleL/clavicleR (zero joint anchor violation).
 */
export function poseArmChainFK(
  rig: HumanoidRig,
  side: 'left' | 'right',
  qShoulderRel: Quat,
  elbowFlexX: number,
  wristEuler: Vec3 = { x: 0, y: 0, z: 0 },
): void {
  const clavicle = side === 'left' ? rig.parts.clavicleL : rig.parts.clavicleR;
  const clavPos = clavicle.translation();
  const clavRot: Quat = clavicle.rotation();
  const shoulderJoint = side === 'left' ? rig.jointSpecs.shoulderL : rig.jointSpecs.shoulderR;
  const elbowJoint = side === 'left' ? rig.jointSpecs.elbowL : rig.jointSpecs.elbowR;
  const wristJoint = side === 'left' ? rig.jointSpecs.wristL : rig.jointSpecs.wristR;
  const upperBody = side === 'left' ? rig.parts.upperArmL : rig.parts.upperArmR;
  const lowerBody = side === 'left' ? rig.parts.lowerArmL : rig.parts.lowerArmR;
  const handBody = side === 'left' ? rig.parts.handL : rig.parts.handR;
  const zero = { x: 0, y: 0, z: 0 };

  const shoulderWorld = addVec3(clavPos, rotateVec3ByQuat(shoulderJoint.anchorParent, clavRot));
  const qUpper = quatMultiply(clavRot, qShoulderRel);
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
 * Immediately seats `leftArm` (`clavicleL`, `upperArmL`, `lowerArmL`, `handL`) onto a world-space off-hand
 * weapon grip point at spawn / `reset()` using sternoclavicular protraction + exact analytical 2-bone IK + FK.
 */
export function seatLeftArmOnTargetWorld(
  rig: HumanoidRig,
  targetHandWorld: Vec3,
): void {
  const clavEuler = computeClavicleProtractionTarget(rig, targetHandWorld);
  poseSegmentFromParentFK(
    rig,
    'clavicleL',
    quatFromEulerXYZ(clavEuler.x, clavEuler.y, clavEuler.z),
  );
  const clavPos = rig.parts.clavicleL.translation();
  const clavRot: Quat = rig.parts.clavicleL.rotation();
  const shoulderLWorld = addVec3(
    clavPos,
    rotateVec3ByQuat(rig.jointSpecs.shoulderL.anchorParent, clavRot),
  );
  const ik = solveAnalyticalLeftArmIK(
    shoulderLWorld,
    targetHandWorld,
    clavRot,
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
  const abdomen = rig.parts.abdomen;
  const chest = rig.parts.chest;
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
  if (
    !alive ||
    phys.visceralKnockdownTimer > 0.05 ||
    (heightAboveGround < knockdownMinY && torsoUpY < 0.45)
  ) {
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

  // Action passes through directly (no hardcoded physics-engine yield puppet override).
  const effectiveAction = action;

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
  const gripMask = clamp((floorFriction - 0.28) / 0.55, 0, 1);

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

    const computeCaptureLead = (swingLegPush: number): { x: number; z: number } => {
      const maxLead = 0.48 * sc.legScale * swingLegPush;
      const cpTime = 0.28 * Math.sqrt(sc.legScale);
      const velDotCmd = pVel.x * desiredMoveX + pVel.z * desiredMoveZ;
      let lx: number;
      let lz: number;
      if (velDotCmd < -0.15 && horizSpeed > 0.35) {
        // Hard cut / direction reversal: plant foot ahead of actual momentum (Hof Capture Point)
        lx = pVel.x * (cpTime * 1.15);
        lz = pVel.z * (cpTime * 1.15);
      } else {
        const cmdScale = desiredSpeed > 1.8 ? 1.8 / desiredSpeed : 1.0;
        lx = pVel.x * cpTime + desiredMoveX * cmdScale * 0.18;
        lz = pVel.z * cpTime + desiredMoveZ * cmdScale * 0.18;
      }
      const len = Math.hypot(lx, lz);
      if (len > maxLead && len > 1e-5) {
        const s = maxLead / len;
        return { x: lx * s, z: lz * s };
      }
      return { x: lx, z: lz };
    };

    if (!fw.isStepping) {
      const driftLim = desiredSpeed > 0.6 ? 0.055 : 0.11;
      const shouldStep =
        (desiredSpeed > 0.14 &&
          (stanceDrift > driftLim * sc.legScale || swingDrift > (driftLim + 0.03) * sc.legScale)) ||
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
        const lead = computeCaptureLead(swingLegPush);
        const tx = idealSwing.x + lead.x;
        const tz = idealSwing.z + lead.z;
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
      const swingLegPush =
        fw.stanceFoot === 'left' ? legMobility.rightPushScale : legMobility.leftPushScale;
      if (fw.swingProgress < 0.80 && (desiredSpeed > 0.14 || horizSpeed > 0.45)) {
        const lead = computeCaptureLead(swingLegPush);
        const tx = idealSwing.x + lead.x;
        const tz = idealSwing.z + lead.z;
        fw.swingTargetPos = {
          x: tx,
          y: sampleGroundY(tx, tz) + footHalfY,
          z: tz,
        };
      }
      const stepFreq = clamp(
        ((2.0 + Math.max(desiredSpeed, horizSpeed) * 1.05) * (0.72 + 0.28 * stanceLegPush)) /
          Math.pow(sc.legScale, 0.4),
        1.6,
        4.6,
      );
      fw.swingProgress += dt * stepFreq;
      const swingGrounded =
        fw.stanceFoot === 'left' ? rightFootGrounded : leftFootGrounded;
      if ((fw.swingProgress >= 0.78 && swingGrounded) || fw.swingProgress >= 1.25) {
        fw.stanceFoot = fw.stanceFoot === 'left' ? 'right' : 'left';
        const newStanceBody = fw.stanceFoot === 'left' ? footLBody : footRBody;
        const newStancePos = newStanceBody.translation();
        fw.stanceWorldPos = {
          x: newStancePos.x,
          y: sampleGroundY(newStancePos.x, newStancePos.z) + footHalfY,
          z: newStancePos.z,
        };
        if (gripMask > 0.01) {
          const nsv = newStanceBody.linvel();
          const bite = clamp(1 - floorFriction * 0.65 * gripMask, 0.25, 1.0);
          newStanceBody.setLinvel({ x: nsv.x * bite, y: nsv.y, z: nsv.z * bite }, true);
        }
        fw.swingProgress = 0;
        fw.isStepping = false;
      }
    }

    const stanceCol = fw.stanceFoot === 'left' ? rig.colliders.footL : rig.colliders.footR;
    const swingCol = fw.stanceFoot === 'left' ? rig.colliders.footR : rig.colliders.footL;
    const plantedFriction = clamp(floorFriction * 1.65, 0.08, 2.0);
    stanceCol.setFriction(plantedFriction);
    swingCol.setFriction(fw.isStepping ? Math.min(0.32, plantedFriction) : plantedFriction * 0.92);
  } else {
    fw.isStepping = false;
    fw.swingProgress = 0;
  }

  // 2. Active Bipedal Balance & Support-Polygon-Gated Locomotion (Zero Airborne Skyhook)
  const support = computeSupportPolygonStability(rig, groundStatus, options);
  rig.lastSupportStability = support.supportStability;
  rig.lastComOutsideDist = support.comOutsideDist;

  const canStand =
    alive &&
    !rig.isKnockedDown &&
    hasGroundContact &&
    heightAboveGround < 1.38 * sc.legScale &&
    heightAboveGround > 0.32 * sc.legScale;
  const tripDipScale = rig.tripBalanceTimer > 0 ? 0.38 : 1.0;
  const dynamicStrideStability =
    fw.isStepping && desiredSpeed > 0.35
      ? Math.exp(-Math.pow(support.comOutsideDist / (0.28 * sc.legScale), 2))
      : support.supportStability;
  const effectiveSupportStability = Math.max(
    support.supportStability,
    dynamicStrideStability,
  );
  const visceralFactor = phys.visceralKnockdownTimer > 0.05 ? 0.08 : 1.0;
  const balanceFactor = canStand
    ? clamp(stiffnessScale, 0.08, 1.8) * tripDipScale * effectiveSupportStability * visceralFactor
    : 0;
  const prostheticGaitMult = computeProstheticLocomotionMultiplier(phys);
  let gaitMacroSpeed = 0;

  if (balanceFactor > 0.01 && hasGroundContact) {
    const tIRatio = sc.torsoInertiaRatio;
    const abIRatio = sc.partInertiaRatios.abdomen;
    const chIRatio = sc.partInertiaRatios.chest;
    const strengthScale = rig.morphology.muscleStrengthScale;
    const morphStiff = rig.morphology.jointStiffnessScale;
    const lateralBend = effectiveAction.torsoLateralBend ?? 0;

    const targetPelvisQuat = quatFromEulerYXZ(rig.facingYaw, 0.03, 0);
    const pelvisErr = quatDeltaRotationVector(pRot, targetPelvisQuat);
    const pelvisTorque = clampMagVec3(
      {
        x: (pelvisErr.x * 320 * morphStiff - pAngVel.x * 16 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        y: (pelvisErr.y * 280 * morphStiff - pAngVel.y * 15 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
        z: (pelvisErr.z * 320 * morphStiff - pAngVel.z * 16 * Math.sqrt(morphStiff)) * tIRatio * balanceFactor,
      },
      320 * tIRatio * Math.max(0.5, stiffnessScale) * Math.max(0.75, strengthScale) * effectiveSupportStability,
    );
    pelvis.applyTorqueImpulse(
      { x: pelvisTorque.x * dt, y: pelvisTorque.y * dt, z: pelvisTorque.z * dt },
      true,
    );

    const aRot: Quat = abdomen.rotation();
    const aAngVel = abdomen.angvel();
    const targetAbdomenQuat = quatFromEulerYXZ(
      rig.facingYaw + effectiveAction.torsoTwistYaw * 0.45,
      effectiveAction.torsoLeanPitch * 0.45,
      lateralBend * 0.45,
    );
    const abdomenErr = quatDeltaRotationVector(aRot, targetAbdomenQuat);
    const abdomenTorque = clampMagVec3(
      {
        x: (abdomenErr.x * 85 * morphStiff - aAngVel.x * 1.8 * Math.sqrt(morphStiff)) * abIRatio * balanceFactor,
        y: (abdomenErr.y * 80 * morphStiff - aAngVel.y * 1.6 * Math.sqrt(morphStiff)) * abIRatio * balanceFactor,
        z: (abdomenErr.z * 85 * morphStiff - aAngVel.z * 1.8 * Math.sqrt(morphStiff)) * abIRatio * balanceFactor,
      },
      120 * abIRatio * Math.max(0.5, stiffnessScale) * Math.max(0.75, strengthScale) * effectiveSupportStability,
    );
    abdomen.applyTorqueImpulse(
      { x: abdomenTorque.x * dt, y: abdomenTorque.y * dt, z: abdomenTorque.z * dt },
      true,
    );

    const cRot: Quat = chest.rotation();
    const cAngVel = chest.angvel();
    const targetChestQuat = quatFromEulerYXZ(
      rig.facingYaw + effectiveAction.torsoTwistYaw,
      effectiveAction.torsoLeanPitch,
      lateralBend,
    );
    const chestErr = quatDeltaRotationVector(cRot, targetChestQuat);
    const chestTorque = clampMagVec3(
      {
        x: (chestErr.x * 135 * morphStiff - cAngVel.x * 3.2 * Math.sqrt(morphStiff)) * chIRatio * balanceFactor,
        y: (chestErr.y * 125 * morphStiff - cAngVel.y * 2.8 * Math.sqrt(morphStiff)) * chIRatio * balanceFactor,
        z: (chestErr.z * 135 * morphStiff - cAngVel.z * 3.2 * Math.sqrt(morphStiff)) * chIRatio * balanceFactor,
      },
      190 * chIRatio * Math.max(0.5, stiffnessScale) * Math.max(0.75, strengthScale) * effectiveSupportStability,
    );
    chest.applyTorqueImpulse(
      { x: chestTorque.x * dt, y: chestTorque.y * dt, z: chestTorque.z * dt },
      true,
    );

    const regL = phys.regions.legL;
    const regR = phys.regions.legR;
    const legLoadCap = (reg: typeof regL): number => {
      if (reg.prosthetic) return 0.88;
      if (reg.fractured) return clamp(0.32 + 0.12 * reg.integrity, 0.25, 0.40);
      return clamp(0.45 + 0.55 * reg.integrity, 0.45, 1.0);
    };
    const legLCap = legLoadCap(regL);
    const legRCap = legLoadCap(regR);
    const leftHealthy =
      leftFootGrounded && (regL.prosthetic || (!regL.fractured && regL.integrity > 0.45));
    const rightHealthy =
      rightFootGrounded && (regR.prosthetic || (!regR.fractured && regR.integrity > 0.45));

    let groundedLegSupportCap = 1.0;
    if (leftFootGrounded && !rightFootGrounded) {
      groundedLegSupportCap = legLCap;
    } else if (rightFootGrounded && !leftFootGrounded) {
      groundedLegSupportCap = legRCap;
    } else if (leftFootGrounded && rightFootGrounded) {
      if (!leftHealthy && !rightHealthy) {
        groundedLegSupportCap = Math.max(legLCap, legRCap);
      } else if (!leftHealthy || !rightHealthy) {
        const vx = footRPos.x - footLPos.x;
        const vz = footRPos.z - footLPos.z;
        const lenSq = vx * vx + vz * vz;
        const weightR =
          lenSq > 1e-6
            ? clamp(
                ((support.comXZ.x - footLPos.x) * vx +
                  (support.comXZ.z - footLPos.z) * vz) /
                  lenSq,
                0,
                1,
              )
            : 0.5;
        const weightL = 1 - weightR;
        const weightedCap = weightL * legLCap + weightR * legRCap;
        const loadingBrokenStance =
          (!rightHealthy && (weightR > 0.6 || fw.stanceFoot === 'right')) ||
          (!leftHealthy && (weightL > 0.6 || fw.stanceFoot === 'left'));
        groundedLegSupportCap = loadingBrokenStance
          ? clamp(weightedCap, 0.36, 0.72)
          : clamp(Math.max(0.75, weightedCap), 0.72, 1.0);
      }
    }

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
    const maxVertSupport =
      rig.totalMass *
      (groundedLegSupportCap < 0.7
        ? 14.5 * groundedLegSupportCap
        : 26.0 * groundedLegSupportCap);
    const vertForce = clamp(
      (gravityComp +
        effectiveHeightErr * 2800 * sc.massRatio -
        pVel.y * 280 * sc.massRatio -
        extraUpDamp) *
        balanceFactor *
        groundedLegSupportCap,
      minVertForce,
      maxVertSupport,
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
    let horizForce = clampMagVec3(
      { x: vxErr * moveGain, y: 0, z: vzErr * moveGain },
      580 *
        sc.massRatio *
        Math.max(0.75, strengthScale) *
        frictionTraction *
        Math.max(0.4, balanceFactor) *
        Math.max(0.28, legMobility.speedScale * stanceLegPush),
    );
    if (support.comOutsideDist > 0.02 * sc.legScale && desiredSpeed > 0.1) {
      const outDot =
        horizForce.x * support.outDirXZ.x + horizForce.z * support.outDirXZ.z;
      if (outDot > 0) {
        const outGate = clamp(
          1 - (support.comOutsideDist - 0.02 * sc.legScale) / (0.11 * sc.legScale),
          0,
          1,
        );
        const restrain = (1 - outGate) * outDot;
        horizForce = {
          x: horizForce.x - support.outDirXZ.x * restrain,
          y: 0,
          z: horizForce.z - support.outDirXZ.z * restrain,
        };
      }
    }

    pelvis.applyImpulse(
      {
        x: horizForce.x * 0.75 * dt,
        y: vertForce * 0.72 * dt,
        z: horizForce.z * 0.75 * dt,
      },
      true,
    );
    abdomen.applyImpulse(
      {
        x: horizForce.x * 0.1 * dt,
        y: vertForce * 0.11 * dt,
        z: horizForce.z * 0.1 * dt,
      },
      true,
    );
    chest.applyImpulse(
      {
        x: horizForce.x * 0.15 * dt,
        y: vertForce * 0.17 * dt,
        z: horizForce.z * 0.15 * dt,
      },
      true,
    );

    // Equal-and-opposite ground reaction impulses split into grounded non-swinging foot(s)
    const leftIsStance = fw.stanceFoot === 'left';
    const pushLeft = leftFootGrounded && (!fw.isStepping || leftIsStance);
    const pushRight = rightFootGrounded && (!fw.isStepping || !leftIsStance);
    const pushCount = (pushLeft ? 1 : 0) + (pushRight ? 1 : 0);
    const applyLeftGrf = pushCount > 0 ? pushLeft : leftFootGrounded;
    const applyRightGrf = pushCount > 0 ? pushRight : rightFootGrounded;
    const grfShare = 1 / Math.max(1, pushCount > 0 ? pushCount : groundedFeet);
    const grfImpulse: Vec3 = {
      x: -0.65 * horizForce.x * dt * grfShare,
      y: -0.45 * Math.max(0, vertForce) * dt * grfShare,
      z: -0.65 * horizForce.z * dt * grfShare,
    };
    if (applyLeftGrf) {
      footLBody.applyImpulse(grfImpulse, true);
    }
    if (applyRightGrf) {
      footRBody.applyImpulse(grfImpulse, true);
    }

    // Coulomb-limited floor traction resistance after GRF (zero artificial velocity clamp on floorFriction < 0.28)
    if (gripMask > 0.01) {
      const normalPerFoot = Math.max(rig.totalMass * 4.5, Math.max(0, vertForce) * grfShare);
      const maxCoulombImp = floorFriction * normalPerFoot * dt * gripMask;
      const dampGroundedFoot = (fBody: RAPIER.RigidBody) => {
        const fv = fBody.linvel();
        if (Math.hypot(fv.x, fv.z) > 0.008) {
          const fm = fBody.mass();
          const stopImp = clampMagVec3({ x: -fv.x * fm, y: 0, z: -fv.z * fm }, maxCoulombImp);
          fBody.applyImpulse(stopImp, true);
        }
      };
      if (applyLeftGrf) {
        dampGroundedFoot(footLBody);
      }
      if (applyRightGrf) {
        dampGroundedFoot(footRBody);
      }
      const stanceGrounded = leftIsStance ? leftFootGrounded : rightFootGrounded;
      if (stanceGrounded) {
        const stanceBody = leftIsStance ? footLBody : footRBody;
        const stancePos = stanceBody.translation();
        const dxAnchor = fw.stanceWorldPos.x - stancePos.x;
        const dzAnchor = fw.stanceWorldPos.z - stancePos.z;
        const anchorErr = Math.hypot(dxAnchor, dzAnchor);
        if (anchorErr > 0.004 && anchorErr < 0.22 * sc.legScale) {
          const gripK = 105 * sc.massRatio * gripMask * clamp(floorFriction, 0.3, 1.4);
          const pinCap = 65 * sc.massRatio * gripMask;
          const fxPin = clamp(dxAnchor * gripK, -pinCap, pinCap);
          const fzPin = clamp(dzAnchor * gripK, -pinCap, pinCap);
          stanceBody.applyImpulse({ x: fxPin * dt, y: 0, z: fzPin * dt }, true);
        }
      }
    }

    // Real locomotion mechanical work using 80ms low-pass filtered pelvis velocity
    // (filters quiet-standing 240Hz contact chatter while preserving true strides/footwork)
    const velAlpha = 1 - Math.exp(-dt / 0.08);
    rig.smoothedPelvisVelXZ.x += (pVel.x - rig.smoothedPelvisVelXZ.x) * velAlpha;
    rig.smoothedPelvisVelXZ.z += (pVel.z - rig.smoothedPelvisVelXZ.z) * velAlpha;
    const macroSpeed = Math.hypot(rig.smoothedPelvisVelXZ.x, rig.smoothedPelvisVelXZ.z);
    gaitMacroSpeed = macroSpeed;
    const pLocomotionRaw =
      horizForce.x * rig.smoothedPelvisVelXZ.x + horizForce.z * rig.smoothedPelvisVelXZ.z;
    const pLocomotion =
      macroSpeed > 0.24
        ? (Math.max(0, pLocomotionRaw) * 0.55 +
            0.55 * rig.totalMass * (macroSpeed - 0.24) * (macroSpeed - 0.24)) *
          prostheticGaitMult
        : 0;
    substepMechanicalWatts += pLocomotion;
    if (prostheticGaitMult > 1 && macroSpeed > 0.24) {
      substepExtraMetabolicWatts += (prostheticGaitMult - 1) * (rig.totalMass * 2.6 * macroSpeed);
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
    const horizU = Math.sin(Math.PI * 0.5 * u);
    const swingLift = fw.isStepping
      ? (0.145 + Math.min(0.055, desiredSpeed * 0.02)) * sc.legScale * Math.sin(Math.PI * u)
      : 0;
    const swingWorld: Vec3 = fw.isStepping
      ? {
          x: fw.swingStartPos.x + (fw.swingTargetPos.x - fw.swingStartPos.x) * horizU,
          y:
            fw.swingStartPos.y +
            (fw.swingTargetPos.y - fw.swingStartPos.y) * smoothU +
            swingLift,
          z: fw.swingStartPos.z + (fw.swingTargetPos.z - fw.swingStartPos.z) * horizU,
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
    spine: {
      x: effectiveAction.torsoLeanPitch * 0.45,
      y: effectiveAction.torsoTwistYaw * 0.45,
      z: (effectiveAction.torsoLateralBend ?? 0) * 0.45,
    },
    thoracicSpine: {
      x: effectiveAction.torsoLeanPitch * 0.55,
      y: effectiveAction.torsoTwistYaw * 0.55,
      z: (effectiveAction.torsoLateralBend ?? 0) * 0.55,
    },
    clavicleL: { x: 0, y: 0, z: 0.03 },
    clavicleR: { x: 0, y: 0, z: -0.03 },
    neck: { x: -effectiveAction.torsoLeanPitch * 0.35, y: -effectiveAction.torsoTwistYaw * 0.4, z: 0 },
    hipL: ikL.hip,
    kneeL: ikL.knee,
    ankleL: ikL.ankle,
    hipR: ikR.hip,
    kneeR: ikR.knee,
    ankleR: ikR.ankle,
  };

  // 4. Collect Distal Arm + Weapon Mass/CoM Chains for Internal Joint-Space Gravity Torques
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
  const clavicleRBody = rig.parts.clavicleR;
  const handLBody = rig.parts.handL;
  const handLPos = handLBody.translation();
  const handLRot: Quat = handLBody.rotation();
  const lowerArmLBody = rig.parts.lowerArmL;
  const upperArmLBody = rig.parts.upperArmL;
  const clavicleLBody = rig.parts.clavicleL;
  const weaponComWorld =
    heldMass > 0
      ? addVec3(handRPos, rotateVec3ByQuat(heldComInHand, handRRot))
      : handRPos;

  interface DistalMassPoint {
    mass: number;
    com: Vec3;
  }
  const segPoint = (b: RAPIER.RigidBody): DistalMassPoint => ({
    mass: b.mass(),
    com: b.worldCom(),
  });
  const pHandR = segPoint(handRBody);
  const pLowerArmR = segPoint(lowerArmRBody);
  const pUpperArmR = segPoint(upperArmRBody);
  const pClavicleR = segPoint(clavicleRBody);
  const pExtraWeapon: DistalMassPoint[] =
    heldMass > 0 && handRBody.mass() < rig.partSpecs.handR.mass + heldMass * 0.5
      ? [{ mass: heldMass, com: weaponComWorld }]
      : [];

  const pHandL = segPoint(handLBody);
  const pLowerArmL = segPoint(lowerArmLBody);
  const pUpperArmL = segPoint(upperArmLBody);
  const pClavicleL = segPoint(clavicleLBody);
  const pExtraShield: DistalMassPoint[] =
    heldShieldMass > 0 && handLBody.mass() < rig.partSpecs.handL.mass + heldShieldMass * 0.5
      ? [
          {
            mass: heldShieldMass,
            com: addVec3(handLPos, rotateVec3ByQuat({ x: 0, y: -0.075, z: 0 }, handLRot)),
          },
        ]
      : [];

  const armDistalChain: Partial<Record<JointName, DistalMassPoint[]>> = {
    wristR: [pHandR, ...pExtraWeapon],
    elbowR: [pLowerArmR, pHandR, ...pExtraWeapon],
    shoulderR: [pUpperArmR, pLowerArmR, pHandR, ...pExtraWeapon],
    clavicleR: [pClavicleR, pUpperArmR, pLowerArmR, pHandR, ...pExtraWeapon],
    wristL: [pHandL, ...pExtraShield],
    elbowL: [pLowerArmL, pHandL, ...pExtraShield],
    shoulderL: [pUpperArmL, pLowerArmL, pHandL, ...pExtraShield],
    clavicleL: [pClavicleL, pUpperArmL, pLowerArmL, pHandL, ...pExtraShield],
  };

  // Analytical 2-bone left-arm IK (with sternoclavicular protraction) when gripping a two-handed weapon
  const autoClavicleLEuler =
    offhandGripActive && offhandTargetWorld && alive && !rig.isKnockedDown
      ? computeClavicleProtractionTarget(rig, offhandTargetWorld)
      : null;

  const clavicleLPos = rig.parts.clavicleL.translation();
  const clavicleLRot: Quat = rig.parts.clavicleL.rotation();
  const leftArmIK =
    offhandGripActive && offhandTargetWorld && alive && !rig.isKnockedDown
      ? solveAnalyticalLeftArmIK(
          addVec3(
            clavicleLPos,
            rotateVec3ByQuat(rig.jointSpecs.shoulderL.anchorParent, clavicleLRot),
          ),
          offhandTargetWorld,
          clavicleLRot,
          sc.upperArmLen,
          sc.lowerArmHandLen,
        )
      : null;

  // 5. Joint-Space Quaternion PD Torques + Hill-Type Envelopes + Pathologies/Prostheses
  const stressTremor = computeStressTremorEuler(phys, bioMod.acidosisTremorRad);
  for (let jIdx = rig.jointSpecList.length - 1; jIdx >= 0; jIdx--) {
    const jSpec = rig.jointSpecList[jIdx];
    const parentBody = rig.parts[jSpec.parent];
    const childBody = rig.parts[jSpec.child];
    const jInertia = jSpec.inertiaRatio ?? 1.0;

    const qParent: Quat = parentBody.rotation();
    const qChild: Quat = childBody.rotation();
    const qParentConj = quatConjugate(qParent);
    const relAngVel = subVec3(childBody.angvel(), parentBody.angvel());
    const wEff = getReducedWorldInvInertia(childBody, parentBody);
    const worldAxis =
      jSpec.kind === 'revolute' && jSpec.axis
        ? rotateVec3ByQuat(jSpec.axis, qParent)
        : null;

    // Lee et al. passive-spring prosthesis replaces active muscular torque on prosthetic lower limb/forearm
    const prosth = getJointProstheticSpec(jSpec.name, phys.conditions);
    if (prosth.isProsthetic) {
      const qRestRel = quatFromEulerXYZ(prosth.restAngle, 0, 0);
      const qRestWorld = quatMultiply(qParent, qRestRel);
      const pErr = quatDeltaRotationVector(qChild, qRestWorld);
      let pKp = Math.min(260 * jInertia, prosth.kp * jInertia);
      const pKd = Math.min(6.5 * jInertia, prosth.kd * jInertia);
      const pErrMag = lenVec3(pErr);
      if (pErrMag > 1e-5) {
        const errDir = scaleVec3(pErr, 1 / pErrMag);
        const iEffErr = 1 / Math.max(1e-5, quadFormSymMat3(wEff, errDir));
        pKp = Math.min(pKp, (0.45 * iEffErr) / (dt * dt));
      }
      let pTorque: Vec3 = scaleVec3(pErr, pKp);
      if (worldAxis) {
        pTorque = scaleVec3(worldAxis, dotVec3(pTorque, worldAxis));
      }
      const clampedProsth = clampMagVec3(pTorque, jSpec.maxTorque * 1.15);
      const pDampRaw = worldAxis
        ? computeSemiImplicitDampImpulse1D(worldAxis, relAngVel, pKd, wEff, dt)
        : computeSemiImplicitDampImpulse3D(relAngVel, pKd, pKd, pKd, null, wEff, dt);
      const pDampImp = clampMagVec3(pDampRaw, jSpec.maxTorque * 1.15 * dt);
      const pImp = addVec3(scaleVec3(clampedProsth, dt), pDampImp);
      childBody.applyTorqueImpulse(pImp, true);
      parentBody.applyTorqueImpulse({ x: -pImp.x, y: -pImp.y, z: -pImp.z }, true);
      continue;
    }

    const customTarget = effectiveAction.jointTargets[jSpec.name];
    let euler = customTarget?.eulerXYZ ?? legDefaults[jSpec.name] ?? { x: 0, y: 0, z: 0 };

    if (jSpec.name === 'clavicleL' && !customTarget && autoClavicleLEuler) {
      euler = autoClavicleLEuler;
    } else if (jSpec.name === 'wristR') {
      const rawPitch = (effectiveAction.wristPitch ?? euler.x) + stressTremor.x;
      const rawRoll = (effectiveAction.wristRoll ?? euler.z) + stressTremor.z;
      euler = {
        x: clamp(rawPitch, WRIST_PITCH_LIMIT[0], WRIST_PITCH_LIMIT[1]),
        y: clamp(euler.y + stressTremor.y, WRIST_YAW_LIMIT[0], WRIST_YAW_LIMIT[1]),
        z: clamp(rawRoll, WRIST_ROLL_LIMIT[0], WRIST_ROLL_LIMIT[1]),
      };
    } else if (jSpec.name === 'wristL') {
      euler = {
        x: clamp(euler.x, WRIST_PITCH_LIMIT[0], WRIST_PITCH_LIMIT[1]),
        y: clamp(euler.y, WRIST_YAW_LIMIT[0], WRIST_YAW_LIMIT[1]),
        z: clamp(euler.z, WRIST_ROLL_LIMIT[0], WRIST_ROLL_LIMIT[1]),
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

    // Symmetric L/R gain & stability scaling (weapon-load responsiveness without R-arm torque inflation)
    const hasLeftLoad = offhandGripActive || heldShieldMass > 0;
    const isLoadedArmJoint =
      (heldMass > 0 &&
        (jSpec.name === 'wristR' || jSpec.name === 'elbowR' || jSpec.name === 'shoulderR')) ||
      (hasLeftLoad &&
        (jSpec.name === 'wristL' || jSpec.name === 'elbowL' || jSpec.name === 'shoulderL'));
    const capScale = isLoadedArmJoint ? Math.max(jInertia, 0.72) : jInertia;

    let armKpScale = 1.0;
    let armKdScale = 1.0;
    let kpCap = 999 * capScale;
    let kdCap = 99 * capScale;
    if (jSpec.name === 'wristR' || jSpec.name === 'wristL') {
      const loadMass = jSpec.name === 'wristR' ? heldMass : heldShieldMass;
      const loadInertia = jSpec.name === 'wristR' ? heldInertia : heldShieldMass * 0.04;
      const load = loadMass > 0 ? clamp(loadMass * 0.22 + loadInertia * 0.3, 0, 1.0) : 0;
      armKpScale = 1.0 + load * 0.35;
      armKdScale = 1.0 + load * 0.2;
      kpCap = 120 * capScale;
      kdCap = 4.2 * capScale;
    } else if (jSpec.name === 'elbowR' || jSpec.name === 'elbowL') {
      const loadMass = jSpec.name === 'elbowR' ? heldMass : heldShieldMass;
      const loadInertia = jSpec.name === 'elbowR' ? heldInertia : heldShieldMass * 0.04;
      const load = loadMass > 0 ? clamp(loadMass * 0.22 + loadInertia * 0.3, 0, 1.0) : 0;
      armKpScale = 1.0 + load * 0.35;
      armKdScale = 1.0 + load * 0.2;
      kpCap = 215 * capScale;
      kdCap = 6.0 * capScale;
    } else if (jSpec.name === 'shoulderR' || jSpec.name === 'shoulderL') {
      const loadMass = jSpec.name === 'shoulderR' ? heldMass : heldShieldMass;
      const loadInertia = jSpec.name === 'shoulderR' ? heldInertia : heldShieldMass * 0.04;
      const load = loadMass > 0 ? clamp(loadMass * 0.22 + loadInertia * 0.3, 0, 1.0) : 0;
      armKpScale = 1.0 + load * 0.4;
      armKdScale = 1.0 + load * 0.25;
      kpCap = 285 * capScale;
      kdCap = 9.5 * capScale;
    } else if (jSpec.name === 'clavicleL' || jSpec.name === 'clavicleR') {
      kpCap = 220 * capScale;
      kdCap = 6.5 * capScale;
    } else if (jSpec.name === 'spine' || jSpec.name === 'thoracicSpine') {
      kpCap = 210 * capScale;
      kdCap = 4.4 * capScale;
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
    const aCap = computeJointActivationCap(phys, jSpec.name);
    const weak1HScale =
      options?.forcedWeakOneHanded &&
      (jSpec.name === 'shoulderR' || jSpec.name === 'elbowR' || jSpec.name === 'wristR')
        ? 0.58
        : 1.0;
    const activeCapacity = clamp(aCap * weak1HScale, 0.03, 1.18);
    const gainWeakScale = Math.min(1.0, activeCapacity);

    const isSwingLegJoint =
      fw.isStepping &&
      ((fw.stanceFoot === 'left' && (jSpec.name === 'hipR' || jSpec.name === 'kneeR')) ||
        (fw.stanceFoot === 'right' && (jSpec.name === 'hipL' || jSpec.name === 'kneeL')));
    const baseKp =
      (useDefaultIKGain ? jSpec.kp : customKpScaled) *
      stiffnessScale *
      kpGripMult *
      gainWeakScale *
      (isSwingLegJoint ? 1.35 : 1.0);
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
        : !customTarget && jSpec.name === 'hipL'
          ? ikL.hipQuat
          : !customTarget && jSpec.name === 'hipR'
            ? ikR.hipQuat
            : quatFromEulerXYZ(euler.x, euler.y, euler.z);
    const qWorldTarget = quatMultiply(qParent, qRelTarget);
    const rotErr = quatDeltaRotationVector(qChild, qWorldTarget);

    // Compute stiffness torque (pure elastic spring term; angular velocity damping is semi-implicit below)
    const isSymmetricWrist = jSpec.name === 'wristL' || jSpec.name === 'wristR';
    let wristPitchKd = localKd;
    let wristYawKd = localKd;
    let wristRollKd = localKd;
    let stiffTorque: Vec3;

    if (isSymmetricWrist) {
      const localErr = rotateVec3ByQuat(rotErr, qParentConj);
      const yawKp = Math.min(130 * capScale, localKp * 1.15);
      wristYawKd = Math.min(4.5 * capScale, localKd * 1.08);
      const rollKp = Math.min(95 * capScale, localKp * 0.82);
      wristRollKd = Math.min(3.1 * capScale, localKd * 0.72);
      wristPitchKd = localKd;

      const exW = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyW = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezW = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const maxKpX = (0.45 / Math.max(1e-5, quadFormSymMat3(wEff, exW))) / (dt * dt);
      const maxKpY = (0.45 / Math.max(1e-5, quadFormSymMat3(wEff, eyW))) / (dt * dt);
      const maxKpZ = (0.45 / Math.max(1e-5, quadFormSymMat3(wEff, ezW))) / (dt * dt);

      const tx = localErr.x * Math.min(localKp, maxKpX);
      const ty = localErr.y * Math.min(yawKp, maxKpY);
      const tz = localErr.z * Math.min(rollKp, maxKpZ);
      stiffTorque = rotateVec3ByQuat({ x: tx, y: ty, z: tz }, qParent);
    } else {
      const errMag = lenVec3(rotErr);
      let effKp = localKp;
      if (errMag > 1e-5) {
        const errDir = scaleVec3(rotErr, 1 / errMag);
        const iEffErr = 1 / Math.max(1e-5, quadFormSymMat3(wEff, errDir));
        effKp = Math.min(localKp, (0.45 * iEffErr) / (dt * dt));
      }
      stiffTorque = scaleVec3(rotErr, effKp);
    }

    // Internal Jacobian-Transpose Gravity Compensation Torque (r_distal x (0, +m*g, 0))
    // Added BEFORE real maxT clamping and billed straight to isometric ATP!
    let activeDemand = stiffTorque;
    const distalPoints = armDistalChain[jSpec.name];
    if (distalPoints && alive && !rig.isKnockedDown) {
      const gravCompScale = clamp(stiffnessScale, 0.1, 1.0) * (isSoftenedOffhandWrist ? 0.35 : 1.0);
      const jointWorldPos = addVec3(
        parentBody.translation(),
        rotateVec3ByQuat(jSpec.anchorParent, qParent),
      );
      let tauGx = 0;
      let tauGz = 0;
      for (const dp of distalPoints) {
        if (dp.mass <= 0) continue;
        const dx = dp.com.x - jointWorldPos.x;
        const dz = dp.com.z - jointWorldPos.z;
        const mg = dp.mass * 9.81;
        tauGx += -dz * mg;
        tauGz += dx * mg;
      }
      let gravTorque: Vec3 = {
        x: tauGx * gravCompScale,
        y: 0,
        z: tauGz * gravCompScale,
      };
      if (worldAxis) {
        gravTorque = scaleVec3(worldAxis, dotVec3(gravTorque, worldAxis));
      }
      activeDemand = addVec3(activeDemand, gravTorque);
    }

    // Scoped inward-normal torque damping only during brief high-speed body/armor impact arrest
    if (
      rig.weaponArrestTimer > 0 &&
      (jSpec.name === 'shoulderR' || jSpec.name === 'elbowR' || jSpec.name === 'wristR')
    ) {
      const jointWorldPos = addVec3(
        parentBody.translation(),
        rotateVec3ByQuat(jSpec.anchorParent, qParent),
      );
      const armVec = subVec3(heldMass > 0 ? weaponComWorld : handRPos, jointWorldPos);
      // (tau x armVec) . (-n) == tau . (n x armVec)
      const inAxisRaw = crossVec3(rig.weaponArrestNormal, armVec);
      const inAxisLen = lenVec3(inAxisRaw);
      if (inAxisLen > 1e-4) {
        const uIn = scaleVec3(inAxisRaw, 1 / inAxisLen);
        const inwardComp = dotVec3(activeDemand, uIn);
        if (inwardComp > 0) {
          activeDemand = subVec3(activeDemand, scaleVec3(uIn, inwardComp * 0.75));
        }
      }
    }

    if (worldAxis) {
      activeDemand = scaleVec3(worldAxis, dotVec3(activeDemand, worldAxis));
    }

    // Hill-Type Force-Velocity f_v(q_dot), Force-Length f_l(q), and Passive Elasticity f_p(q)
    const qRelCur = quatMultiply(qParentConj, qChild);
    const curLocalRot = quatDeltaRotationVector({ x: 0, y: 0, z: 0, w: 1 }, qRelCur);
    const qCur =
      jSpec.kind === 'revolute' && jSpec.axis
        ? dotVec3(curLocalRot, jSpec.axis)
        : curLocalRot.x;
    const rom = getEffectiveJointRom(jSpec.name, phys.conditions);

    const tMag = Math.hypot(activeDemand.x, activeDemand.y, activeDemand.z);
    const concentricSpeed =
      tMag > 1e-4 ? dotVec3(relAngVel, scaleVec3(activeDemand, 1 / tMag)) : 0;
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
      activeCapacity *
      bioMod.burstTorqueScale *
      fV *
      fL;
    const activeTorque = clampMagVec3(activeDemand, maxT);

    // Semi-implicit relative angular velocity damping impulse (unconditionally non-inverting on minimal inertias)
    const rawDampImp = worldAxis
      ? computeSemiImplicitDampImpulse1D(worldAxis, relAngVel, localKd, wEff, dt)
      : isSymmetricWrist
        ? computeSemiImplicitDampImpulse3D(
            relAngVel,
            wristPitchKd,
            wristYawKd,
            wristRollKd,
            qParent,
            wEff,
            dt,
          )
        : computeSemiImplicitDampImpulse3D(
            relAngVel,
            localKd,
            localKd,
            localKd,
            null,
            wEff,
            dt,
          );
    const dampTorqueCap = Math.max(maxT * 1.45, jSpec.maxTorque * 0.25 * dampingScale) * dt;
    const dampImp = clampMagVec3(rawDampImp, dampTorqueCap);

    let totalTorque = activeTorque;

    // Accumulate real joint metabolic power:
    //  - Concentric positive work (torque · angVel > 0) -> divided by 0.25 inside stepBioenergetics
    //  - Eccentric braking work (torque · angVel < 0) -> divided by 1.25 (ECCENTRIC_EFFICIENCY)
    //  - Isometric muscle holding cost (c_iso * |torque|, including internal gravity compensation!)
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
      const isSpineJoint = jSpec.name === 'spine' || jSpec.name === 'thoracicSpine';
      const isClavicleJoint = jSpec.name === 'clavicleL' || jSpec.name === 'clavicleR';
      const isWristJoint = jSpec.name === 'wristL' || jSpec.name === 'wristR';
      const isElbowJoint = jSpec.name === 'elbowL' || jSpec.name === 'elbowR';
      const isShoulderJoint = jSpec.name === 'shoulderL' || jSpec.name === 'shoulderR';

      const gaitMult =
        gaitMacroSpeed > 0.24 && (isPosturalLegJoint || isSpineJoint)
          ? prostheticGaitMult
          : 1.0;
      const deadband = isPosturalLegJoint ? 2.4 : isSpineJoint ? 0.75 : 0.22;
      const macroAngSpd = Math.hypot(sv.x, sv.y, sv.z);
      if (macroAngSpd > deadband) {
        const excessRatio = (macroAngSpd - deadband) / macroAngSpd;
        const rawPower = dotVec3(activeTorque, sv);
        const weight = isPosturalLegJoint ? 0.14 : isSpineJoint ? 0.65 : 1.0;
        if (rawPower > 0) {
          // Concentric work (cost / 0.25 inside stepBioenergetics)
          substepMechanicalWatts += rawPower * excessRatio * weight * gaitMult;
        } else if (rawPower < 0) {
          // Eccentric braking work (cost / 1.25)
          substepExtraMetabolicWatts +=
            (-rawPower * excessRatio * weight * gaitMult) / ECCENTRIC_EFFICIENCY;
        }
      }

      // Isometric muscle holding power (c_iso * |torque| above quiet neutral baseline)
      const activeTMag = Math.hypot(activeTorque.x, activeTorque.y, activeTorque.z);
      const isoBaseTorque = isPosturalLegJoint
        ? 42
        : isSpineJoint
          ? 30
          : isWristJoint
            ? 3.5
            : isElbowJoint
              ? 7.0
              : isShoulderJoint
                ? 12.0
                : isClavicleJoint
                  ? 14.0
                  : 12;
      const excessIsoT = Math.max(0, activeTMag - isoBaseTorque * sc.massRatio);
      const cIso = isWristJoint
        ? 2.0
        : isElbowJoint
          ? 1.9
          : isShoulderJoint
            ? 1.8
            : isClavicleJoint
              ? 1.4
              : isSpineJoint
                ? 0.95
                : 0.22;
      if (excessIsoT > 0) {
        substepExtraMetabolicWatts += excessIsoT * cIso * gaitMult;
      }
    }

    // Hard 3-Axis Passive Anatomical Ligament Limits & Velocity Damping.
    // CRITICAL: Passive ligaments NEVER scale by stiffnessScale, activeCapacity, or alive —
    // they stay 100% active even under fractures, concussions, or complete unconsciousness!
    const localRelVel = rotateVec3ByQuat(relAngVel, qParentConj);
    const applyStabilizedAxisStop = (
      angle: number,
      vel: number,
      minLim: number,
      maxLim: number,
      kLin: number,
      kQuad: number,
      kDamp: number,
      axisWorld: Vec3,
    ): number => {
      if (angle <= maxLim && angle >= minLim) return 0;
      const iEffAxis = 1 / Math.max(1e-5, quadFormSymMat3(wEff, axisWorld));
      const maxSpringT = (0.45 * iEffAxis) / (dt * dt);
      const maxDampT = (0.85 * iEffAxis) / dt;
      if (angle > maxLim) {
        const over = angle - maxLim;
        const outVel = Math.max(0, vel);
        const spring = Math.min(kLin * over + kQuad * over * over, maxSpringT * over);
        const damp = Math.min(kDamp * outVel, maxDampT * outVel);
        return -(spring + damp);
      }
      const over = minLim - angle;
      const outVel = Math.max(0, -vel);
      const spring = Math.min(kLin * over + kQuad * over * over, maxSpringT * over);
      const damp = Math.min(kDamp * outVel, maxDampT * outVel);
      return spring + damp;
    };

    if (jSpec.name === 'neck') {
      // Hard cervical ligament bounds: pitch [-0.55, 0.65], roll [-0.45, 0.45], yaw [-0.85, 0.85]
      const neckScale = Math.max(0.55, jInertia);
      const exN = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyN = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezN = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const txL = applyStabilizedAxisStop(curLocalRot.x, localRelVel.x, -0.55, 0.65, 220 * neckScale, 420 * neckScale, 2.8 * neckScale, exN);
      const tyL = applyStabilizedAxisStop(curLocalRot.y, localRelVel.y, -0.85, 0.85, 190 * neckScale, 360 * neckScale, 2.4 * neckScale, eyN);
      const tzL = applyStabilizedAxisStop(curLocalRot.z, localRelVel.z, -0.45, 0.45, 220 * neckScale, 420 * neckScale, 2.8 * neckScale, ezN);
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
      const exS = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyS = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezS = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const txL = applyStabilizedAxisStop(curLocalRot.x, localRelVel.x, -0.45, 0.55, 180 * spScale, 300 * spScale, 1.6 * spScale, exS);
      const tyL = applyStabilizedAxisStop(curLocalRot.y, localRelVel.y, -0.55, 0.55, 160 * spScale, 260 * spScale, 1.5 * spScale, eyS);
      const tzL = applyStabilizedAxisStop(curLocalRot.z, localRelVel.z, -0.45, 0.45, 180 * spScale, 300 * spScale, 1.6 * spScale, ezS);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(200, jSpec.maxTorque * 1.6) * spScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'thoracicSpine') {
      const thScale = Math.max(0.65, jInertia);
      const exT = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyT = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezT = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const txL = applyStabilizedAxisStop(curLocalRot.x, localRelVel.x, -0.45, 0.55, 195 * thScale, 320 * thScale, 2.0 * thScale, exT);
      const tyL = applyStabilizedAxisStop(curLocalRot.y, localRelVel.y, -0.65, 0.65, 175 * thScale, 290 * thScale, 1.8 * thScale, eyT);
      const tzL = applyStabilizedAxisStop(curLocalRot.z, localRelVel.z, -0.45, 0.45, 195 * thScale, 320 * thScale, 2.0 * thScale, ezT);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(200, jSpec.maxTorque * 1.6) * thScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'wristL' || jSpec.name === 'wristR') {
      // Stiff symmetric passive ulnar/radial/flexion/pronation ligament stops
      const wrScale = Math.max(0.55, jInertia);
      const exW = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyW = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezW = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const txL = applyStabilizedAxisStop(
        curLocalRot.x,
        localRelVel.x,
        WRIST_PITCH_LIMIT[0],
        WRIST_PITCH_LIMIT[1],
        130 * wrScale,
        240 * wrScale,
        2.2 * wrScale,
        exW,
      );
      const tyL = applyStabilizedAxisStop(
        curLocalRot.y,
        localRelVel.y,
        WRIST_YAW_LIMIT[0],
        WRIST_YAW_LIMIT[1],
        150 * wrScale,
        280 * wrScale,
        2.4 * wrScale,
        eyW,
      );
      const tzL = applyStabilizedAxisStop(
        curLocalRot.z,
        localRelVel.z,
        WRIST_ROLL_LIMIT[0],
        WRIST_ROLL_LIMIT[1],
        115 * wrScale,
        210 * wrScale,
        2.0 * wrScale,
        ezW,
      );
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(85, jSpec.maxTorque * 2.5) * wrScale;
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
        const dirWorld = rotateVec3ByQuat(dir, qParent);
        const iEffDir = 1 / Math.max(1e-5, quadFormSymMat3(wEff, dirWorld));
        const outVel = Math.max(0, dotVec3(localRelVel, dir));
        const spring = Math.min(
          (180 * over + 280 * over * over) * shScale,
          ((0.45 * iEffDir) / (dt * dt)) * over,
        );
        const damp = Math.min(3.0 * outVel * shScale, ((0.85 * iEffDir) / dt) * outVel);
        const mag = Math.min(Math.max(140, jSpec.maxTorque * 1.5) * shScale, spring + damp);
        const ligLocal = scaleVec3(dir, -mag);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'hipL' || jSpec.name === 'hipR') {
      const hpScale = Math.max(0.65, jInertia);
      const exH = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
      const eyH = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
      const ezH = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
      const txL = applyStabilizedAxisStop(curLocalRot.x, localRelVel.x, -1.85, 1.05, 200 * hpScale, 300 * hpScale, 4.0 * hpScale, exH);
      const tyL = applyStabilizedAxisStop(curLocalRot.y, localRelVel.y, -0.95, 0.95, 160 * hpScale, 240 * hpScale, 3.2 * hpScale, eyH);
      const tzL = applyStabilizedAxisStop(curLocalRot.z, localRelVel.z, -1.05, 1.05, 160 * hpScale, 240 * hpScale, 3.2 * hpScale, ezH);
      if (Math.abs(txL) + Math.abs(tyL) + Math.abs(tzL) > 1e-4) {
        const ligCap = Math.max(190, jSpec.maxTorque * 1.5) * hpScale;
        const ligLocal = clampMagVec3({ x: txL, y: tyL, z: tzL }, ligCap);
        totalTorque = addVec3(totalTorque, rotateVec3ByQuat(ligLocal, qParent));
      }
    } else if (jSpec.name === 'elbowL' || jSpec.name === 'elbowR') {
      const elScale = Math.max(0.55, jInertia);
      const elVel = jSpec.axis ? dotVec3(localRelVel, jSpec.axis) : localRelVel.x;
      if (worldAxis) {
        const tLig = applyStabilizedAxisStop(qCur, elVel, -2.45, 0.08, 190 * elScale, 300 * elScale, 2.8 * elScale, worldAxis);
        if (Math.abs(tLig) > 1e-4) {
          const clampedLig = clamp(tLig, -jSpec.maxTorque * 1.6 * elScale, jSpec.maxTorque * 1.6 * elScale);
          totalTorque = addVec3(totalTorque, scaleVec3(worldAxis, clampedLig));
        }
      }
    } else if (jSpec.name === 'kneeL' || jSpec.name === 'kneeR') {
      const knScale = Math.max(0.65, jInertia);
      const knVel = jSpec.axis ? dotVec3(localRelVel, jSpec.axis) : localRelVel.x;
      if (worldAxis) {
        const tLig = applyStabilizedAxisStop(qCur, knVel, -0.08, 2.35, 220 * knScale, 340 * knScale, 3.8 * knScale, worldAxis);
        if (Math.abs(tLig) > 1e-4) {
          const clampedLig = clamp(tLig, -jSpec.maxTorque * 1.6 * knScale, jSpec.maxTorque * 1.6 * knScale);
          totalTorque = addVec3(totalTorque, scaleVec3(worldAxis, clampedLig));
        }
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

    const imp = addVec3(scaleVec3(totalTorque, dt), dampImp);
    childBody.applyTorqueImpulse(imp, true);
    parentBody.applyTorqueImpulse({ x: -imp.x, y: -imp.y, z: -imp.z }, true);
  }

  // Post-loop sternoclavicular ligament stop pass (uses W_eff after shoulder impulses update clavicle angvel)
  for (const clavName of ['clavicleL', 'clavicleR'] as const) {
    const clavSpec = rig.jointSpecs[clavName];
    const parentBody = rig.parts[clavSpec.parent];
    const childBody = rig.parts[clavName];
    const qParent: Quat = parentBody.rotation();
    const qChild: Quat = childBody.rotation();
    const qParentConj = quatConjugate(qParent);
    const curLocalRot = quatDeltaRotationVector(
      { x: 0, y: 0, z: 0, w: 1 },
      quatMultiply(qParentConj, qChild),
    );
    const relAngVel = subVec3(childBody.angvel(), parentBody.angvel());
    const localRelVel = rotateVec3ByQuat(relAngVel, qParentConj);

    const isLeft = clavName === 'clavicleL';
    const yMin = isLeft ? -0.35 : -0.17;
    const yMax = isLeft ? 0.17 : 0.35;
    const zMin = isLeft ? -0.05 : -0.37;
    const zMax = isLeft ? 0.37 : 0.05;

    const ex = rotateVec3ByQuat({ x: 1, y: 0, z: 0 }, qParent);
    const ey = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qParent);
    const ez = rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, qParent);
    const wEff = getReducedWorldInvInertia(childBody, parentBody);
    const shSpec = isLeft ? rig.jointSpecs.shoulderL : rig.jointSpecs.shoulderR;
    const ligCap = Math.max(420, shSpec.maxTorque * 3.2);

    const computeClavAxisImpulse = (
      axisWorld: Vec3,
      angle: number,
      vel: number,
      minLim: number,
      maxLim: number,
    ): Vec3 | null => {
      if (angle <= maxLim && angle >= minLim) return null;
      const iEff = 1 / Math.max(1e-5, quadFormSymMat3(wEff, axisWorld));
      const channelVelCap = (0.35 * (maxLim - minLim)) / dt;
      if (angle > maxLim) {
        const over = angle - maxLim;
        const slope = over > 0.05 ? 0.95 : 0.65;
        const velCap = Math.min(over > 0.05 ? 22.0 : 16.0, channelVelCap);
        const targetVel = -Math.min((slope * over) / dt, velCap);
        const deltaV = vel - targetVel;
        if (deltaV <= 0) return null;
        const jMag = Math.min(iEff * deltaV, ligCap * dt);
        return scaleVec3(axisWorld, -jMag);
      }
      const over = minLim - angle;
      const slope = over > 0.05 ? 0.95 : 0.65;
      const velCap = Math.min(over > 0.05 ? 22.0 : 16.0, channelVelCap);
      const targetVel = Math.min((slope * over) / dt, velCap);
      const deltaV = targetVel - vel;
      if (deltaV <= 0) return null;
      const jMag = Math.min(iEff * deltaV, ligCap * dt);
      return scaleVec3(axisWorld, jMag);
    };

    let jClav: Vec3 = { x: 0, y: 0, z: 0 };
    const jx = computeClavAxisImpulse(ex, curLocalRot.x, localRelVel.x, -0.035, 0.035);
    if (jx) jClav = addVec3(jClav, jx);
    const jy = computeClavAxisImpulse(ey, curLocalRot.y, localRelVel.y, yMin, yMax);
    if (jy) jClav = addVec3(jClav, jy);
    const jz = computeClavAxisImpulse(ez, curLocalRot.z, localRelVel.z, zMin, zMax);
    if (jz) jClav = addVec3(jClav, jz);

    if (lenVec3(jClav) > 1e-6) {
      const jClamped = clampMagVec3(jClav, ligCap * dt);
      childBody.applyTorqueImpulse(jClamped, true);
      parentBody.applyTorqueImpulse(
        { x: -jClamped.x, y: -jClamped.y, z: -jClamped.z },
        true,
      );
    }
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

  // 5. Numerical Safety Clamp across all 18 rigid bodies (prevents explosions / NaNs)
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
  for (const jSpec of rig.jointSpecList) {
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
