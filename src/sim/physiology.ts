// 100% Headless 3-Pillar Real Incapacitation Physiology, Hill-Type Joint Actuators,
// 9-Region Anatomical Pathologies (Contracture / Passive-Spring Prosthesis),
// Poiseuille Clinical Hemodynamics, Contact-Point CNS Shock, Composure, Visceral Shock & Sepsis Risk.
// ZERO arcade HP counters. Zero React/DOM/Three.js imports.

import { armorScalarToMaterial } from './armor';
import { clamp, crossVec3, lenVec3, normalizeVec3, subVec3 } from './math';
import type {
  ArmorMaterialProfile,
  BodyPartName,
  HitType,
  JointName,
  Vec3,
} from './types';

export type AnatomicalRegion =
  | 'head'
  | 'chest'
  | 'abdomen'
  | 'clavicleL'
  | 'clavicleR'
  | 'armL'
  | 'armR'
  | 'legL'
  | 'legR';

export const ANATOMICAL_REGIONS: readonly AnatomicalRegion[] = [
  'head',
  'chest',
  'abdomen',
  'clavicleL',
  'clavicleR',
  'armL',
  'armR',
  'legL',
  'legR',
] as const;

export type IncapacitationReason =
  | 'NONE'
  | 'HEMORRHAGIC_COLLAPSE'
  | 'CNS_KNOCKOUT'
  | 'STRUCTURAL_COLLAPSE';

export type EraMedicalTech = 'premodern' | 'modern';

export const BLOOD_ML_PER_KG = 70; // ~5,250 mL for a 75 kg adult
export const HEMODYNAMIC_STRESS_FRACTION = 0.85; // ATLS Class II stress & mild torque degradation (15% loss)
export const HEMODYNAMIC_SEVERE_FRACTION = 0.70; // ATLS Class III severe motor/vision impairment (30% loss)
export const HEMORRHAGIC_COLLAPSE_FRACTION = 0.62; // ATLS Class III-IV hypovolemic syncope / upright collapse (38% loss)
export const HEMORRHAGIC_DEATH_FRACTION = 0.50; // Clinical exsanguination death (50% blood loss)
export const MAX_CARDIAC_BLEED_ML_PER_SEC = 140; // Cardiac-bounded ceiling for 75 kg human
export const DEFAULT_COMPOSURE = 0.55;
export const CNS_KNOCKOUT_THRESHOLD = 0.92; // immediate neurological KO

export type GripMode = 'auto' | 'one_handed' | 'two_handed';

export type AnatomicalConditionKind = 'contracture' | 'prosthetic';

export interface AnatomicalCondition {
  kind: AnatomicalConditionKind;
  /** Target joint (required for contracture; optional override for prosthetic) */
  joint?: JointName;
  /** Target limb region (primarily for lower-leg or forearm prosthetic) */
  region?: AnatomicalRegion;
  /** Fraction of normal ROM preserved for contracture (e.g. 0.45..0.75, default 0.55) */
  romScale?: number;
  /** Shifted passive rest angle offset in radians for contracture or prosthetic neutral pose */
  restAngleOffset?: number;
  /** Passive spring stiffness kp for prosthetic (or contracture passive pull) */
  springKp?: number;
  /** Optional explicit damping kd override (defaults to critical damping 2 * sqrt(kp * I_eff)) */
  springKd?: number;
}

export interface LimbPhysiologyState {
  integrity: number; // [0..1], 1 = healthy
  softTissueIntegrity: number; // [0..1], musculo-tendon integrity decoupled from bone fracture
  fractured: boolean;
  /** Active Poiseuille-scaled blood loss from this region in mL/s */
  bleedRateMlPerSec: number;
  arterialBleedRateMlPerSec: number;
  venousBleedRateMlPerSec: number;
  hasOpenWound: boolean;
  prosthetic: boolean;
}

export interface InitialPhysiologyConfig {
  regions?: Partial<
    Record<
      AnatomicalRegion | 'torso',
      Partial<
        Pick<
          LimbPhysiologyState,
          | 'integrity'
          | 'softTissueIntegrity'
          | 'fractured'
          | 'bleedRateMlPerSec'
          | 'arterialBleedRateMlPerSec'
          | 'venousBleedRateMlPerSec'
          | 'hasOpenWound'
        > & {
          /** Legacy fraction-per-sec field migrated cleanly to bleedRateMlPerSec */
          bleedContribution?: number;
        }
      >
    >
  >;
  /** Initial blood volume in mL */
  bloodVolumeMl?: number;
  /** Initial blood fraction in [0..1] */
  bloodFraction?: number;
  /** Legacy normalized blood fraction field migrated cleanly */
  bloodVolume?: number;
  /** Initial active bleed rate in mL/s */
  bleedRateMlPerSec?: number;
  arterialBleedRateMlPerSec?: number;
  venousBleedRateMlPerSec?: number;
  /** Legacy normalized fraction/s bleed rate field migrated cleanly */
  bleedRate?: number;
  /** Initial CNS concussion shock in [0..1] */
  cnsShock?: number;
  stress?: number;
  composure?: number;
  encounterThreat?: number;
  concussionTimer?: number;
  conditions?: AnatomicalCondition[];
}

export interface WoundSummary {
  fractures: AnatomicalRegion[];
  lacerationCount: number;
  bloodLostMl: number;
  bloodLostFraction: number;
  peakHeadG: number;
  disabledLimbs: AnatomicalRegion[];
  estimatedHealingDays: number;
  sepsisRisk: number;
  projectedMortalityRisk: number;
  fatal: boolean;
  incapacitationReason: IncapacitationReason;
}

export interface PhysiologyObservation {
  armRIntegrity: number;
  armLIntegrity: number;
  minLegIntegrity: number;
  bloodFraction: number;
  bleedRateMlPerSec: number;
  cnsShock: number; // [0..1]
  consciousness: number; // [0..1] derived from bloodFraction & cnsShock
  stress: number;
  concussed: number; // [0..1]
  regionIntegrity: Record<AnatomicalRegion, number>;
  regionFractured: Record<AnatomicalRegion, boolean>;
  visceralShock: number;
}

export interface PhysiologySnapshot {
  regions: Record<AnatomicalRegion, LimbPhysiologyState>;
  bloodVolumeMl: number;
  maxBloodVolumeMl: number;
  bloodFraction: number;
  bleedRateMlPerSec: number;
  arterialBleedRateMlPerSec: number;
  venousBleedRateMlPerSec: number;
  totalBloodLostMl: number;
  cnsShock: number;
  peakHeadG: number;
  lastHeadG: number;
  lastHeadRotAccelRadS2: number;
  consciousness: number;
  stress: number;
  composure: number;
  concussionTimer: number;
  visceralShock: number;
  visceralKnockdownTimer: number;
  hemorrhagicCollapse: boolean;
  cnsKnockout: boolean;
  structuralCollapse: boolean;
  incapacitationReason: IncapacitationReason;
  adrenalineState: 'calm' | 'focused' | 'tunnel_vision';
}

export interface PhysiologyState {
  regions: Record<AnatomicalRegion, LimbPhysiologyState>;
  /** Maximum circulating blood volume (~70 mL/kg -> ~5,250 mL for 75 kg adult) */
  maxBloodVolumeMl: number;
  /** Current circulating blood volume in mL */
  bloodVolumeMl: number;
  /** Normalized bloodFraction = bloodVolumeMl / maxBloodVolumeMl in [0..1] */
  bloodFraction: number;
  /** Total active Poiseuille-scaled blood loss rate in mL/s */
  bleedRateMlPerSec: number;
  arterialBleedRateMlPerSec: number;
  venousBleedRateMlPerSec: number;
  /** Cumulative blood lost in mL this bout */
  totalBloodLostMl: number;
  /** Acute neurological/concussion shock in [0..1]; >= 0.92 triggers CNS_KNOCKOUT */
  cnsShock: number;
  /** Peak linear head acceleration (g) suffered this bout */
  peakHeadG: number;
  /** Most recent head linear acceleration (g) */
  lastHeadG: number;
  /** Most recent head rotational acceleration (rad/s^2) */
  lastHeadRotAccelRadS2: number;
  /** Read-only derived fighting consciousness in [0, 1] (from bloodFraction & cnsShock; ZERO HP counter) */
  consciousness: number;
  /** Pillar 2 failure: bloodFraction < 0.62 */
  hemorrhagicCollapse: boolean;
  /** Pillar 3 failure: cnsShock >= 0.92 */
  cnsKnockout: boolean;
  /** Pillar 1 failure: both legs failed or spine/neck/chest catastrophic structural failure */
  structuralCollapse: boolean;
  /** Active incapacitation cause */
  incapacitationReason: IncapacitationReason;
  stress: number; // [0..1], 0.20..0.65 moderate adrenaline boost, > 0.70 extreme stress
  composure: number; // [0..1], threat stress moderation
  concussionTimer: number; // seconds remaining of acute post-concussion impairment
  visceralShock: number; // [0..1] autonomic abdominal / solar-plexus shock
  visceralKnockdownTimer: number; // seconds remaining of temporary visceral knockdown
  conditions: AnatomicalCondition[];
  lacerationCount: number;
  bleedStarted: boolean;
  criticalBleedEmitted: boolean;
  tremorPhase: number;
}

export interface TraumaInput {
  bodyPart: BodyPartName;
  hitType: HitType;
  /** Physical impact trauma severity / kinetic intensity (NOT an HP decrement!) */
  damage: number;
  impulse: number;
  impactEnergyJ?: number;
  armorRating: number;
  armorMaterial?: ArmorMaterialProfile;
  boneFragility: number;
  isMaceHead?: boolean;
  isSpearhead?: boolean;
  isPaddedGlove?: boolean;
  isBareFist?: boolean;
  /** Head linear G-force (computed by damage.ts on head strikes) */
  headG?: number;
  /** Head rotational acceleration in rad/s^2 */
  headRotAccelRadS2?: number;
  /** Precomputed CNS shock increment in [0..1] */
  cnsShockDelta?: number;
  /** Head rigid-body mass in kg for fallback kinematics */
  headMassKg?: number;
  contactPoint?: Vec3;
  headCenterPos?: Vec3;
  impulseVector?: Vec3;
}

export interface TraumaOutcome {
  region: AnatomicalRegion;
  integrityDelta: number;
  fracturedNow: boolean;
  bleedAddedMlPerSec: number;
  bleedStartedNow: boolean;
  criticalBleedNow: boolean;
  concussedNow: boolean;
  concussionDuration: number;
  headG: number;
  headRotAccelRadS2: number;
  cnsShockDelta: number;
  cnsKnockoutNow: boolean;
  structuralCollapseNow: boolean;
  hemorrhagicCollapseNow: boolean;
  visceralKnockdownNow: boolean;
  stumpShockTransferred: boolean;
  stumpStaggerScale: number;
}

const REGION_BONE_YIELD_J: Record<AnatomicalRegion, number> = {
  clavicleL: 52,
  clavicleR: 52,
  armR: 72,
  armL: 72,
  head: 85,
  legR: 105,
  legL: 105,
  chest: 115,
  abdomen: 150,
};

export const JOINT_ROM_BOUNDS: Record<JointName, readonly [number, number]> = {
  spine: [-0.45, 0.55],
  thoracicSpine: [-0.45, 0.55],
  clavicleL: [-0.45, 0.45],
  clavicleR: [-0.45, 0.45],
  neck: [-0.7, 0.7],
  shoulderL: [-2.65, 1.55],
  elbowL: [-2.45, 0.08],
  wristL: [-0.95, 0.95],
  shoulderR: [-2.65, 1.55],
  elbowR: [-2.45, 0.08],
  wristR: [-0.85, 0.85],
  hipL: [-1.55, 1.15],
  kneeL: [-0.08, 2.35],
  ankleL: [-0.75, 0.75],
  hipR: [-1.55, 1.15],
  kneeR: [-0.08, 2.35],
  ankleR: [-0.75, 0.75],
};

export const JOINT_PEAK_SPEED_RAD_S: Record<JointName, number> = {
  spine: 15.0,
  thoracicSpine: 15.0,
  clavicleL: 14.0,
  clavicleR: 14.0,
  neck: 16.0,
  shoulderL: 22.0,
  elbowL: 24.0,
  wristL: 28.0,
  shoulderR: 22.0,
  elbowR: 24.0,
  wristR: 28.0,
  hipL: 18.0,
  kneeL: 20.0,
  ankleL: 22.0,
  hipR: 18.0,
  kneeR: 20.0,
  ankleR: 22.0,
};

export function bodyPartToRegion(part: BodyPartName | 'torso'): AnatomicalRegion {
  switch (part) {
    case 'upperArmR':
    case 'lowerArmR':
    case 'handR':
      return 'armR';
    case 'upperArmL':
    case 'lowerArmL':
    case 'handL':
      return 'armL';
    case 'thighR':
    case 'shinR':
    case 'footR':
      return 'legR';
    case 'thighL':
    case 'shinL':
    case 'footL':
      return 'legL';
    case 'head':
      return 'head';
    case 'clavicleL':
      return 'clavicleL';
    case 'clavicleR':
      return 'clavicleR';
    case 'abdomen':
    case 'pelvis':
      return 'abdomen';
    case 'chest':
    case 'torso':
    default:
      return 'chest';
  }
}

export function jointToRegion(joint: JointName): AnatomicalRegion {
  switch (joint) {
    case 'shoulderR':
    case 'elbowR':
    case 'wristR':
      return 'armR';
    case 'shoulderL':
    case 'elbowL':
    case 'wristL':
      return 'armL';
    case 'hipR':
    case 'kneeR':
    case 'ankleR':
      return 'legR';
    case 'hipL':
    case 'kneeL':
    case 'ankleL':
      return 'legL';
    case 'neck':
      return 'head';
    case 'clavicleL':
      return 'clavicleL';
    case 'clavicleR':
      return 'clavicleR';
    case 'spine':
      return 'abdomen';
    case 'thoracicSpine':
    default:
      return 'chest';
  }
}

/**
 * Evaluates Pillar 1 (Structural Failure):
 *  - Both legs fractured or structurally destroyed (unable to stand)
 *  - Catastrophic neck/skull or thoracic structural crush
 */
export function evaluateStructuralCollapse(phys: PhysiologyState): boolean {
  const { legL, legR, chest, head } = phys.regions;
  const legLFailed = !legL.prosthetic && (legL.fractured || legL.integrity <= 0.15);
  const legRFailed = !legR.prosthetic && (legR.fractured || legR.integrity <= 0.15);
  if (legLFailed && legRFailed) return true;

  const spineOrChestCrushed = chest.fractured && chest.integrity <= 0.12;
  const neckOrSkullCrushed = head.fractured && head.integrity <= 0.12;
  return spineOrChestCrushed || neckOrSkullCrushed;
}

/**
 * Strictly derived fighting consciousness in [0, 1] computed solely from
 * Hemodynamic bloodFraction (0.62..0.85 ATLS window), Neurological cnsShock, and acute visceral incapacitation.
 */
export function computeConsciousness(phys: PhysiologyState): number {
  if (
    phys.hemorrhagicCollapse ||
    phys.cnsKnockout ||
    phys.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION
  ) {
    return 0;
  }
  const bloodClarity = clamp(
    (phys.bloodFraction - HEMORRHAGIC_COLLAPSE_FRACTION) /
      (HEMODYNAMIC_STRESS_FRACTION - HEMORRHAGIC_COLLAPSE_FRACTION),
    0,
    1,
  );
  const cnsClarity = clamp(1 - phys.cnsShock / CNS_KNOCKOUT_THRESHOLD, 0, 1);
  const base = clamp(Math.min(bloodClarity, cnsClarity), 0, 1);
  return phys.visceralKnockdownTimer > 0.05 ? Math.min(base, 0.45) : base;
}

export function resolveIncapacitationReason(phys: PhysiologyState): IncapacitationReason {
  if (phys.cnsKnockout || phys.cnsShock >= CNS_KNOCKOUT_THRESHOLD) {
    return 'CNS_KNOCKOUT';
  }
  if (phys.hemorrhagicCollapse || phys.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION) {
    return 'HEMORRHAGIC_COLLAPSE';
  }
  if (phys.structuralCollapse || evaluateStructuralCollapse(phys)) {
    return 'STRUCTURAL_COLLAPSE';
  }
  return 'NONE';
}

export function isPhysiologicallyIncapacitated(phys: PhysiologyState): boolean {
  return resolveIncapacitationReason(phys) !== 'NONE';
}

export function syncDerivedPhysiologyFlags(phys: PhysiologyState): void {
  phys.bloodFraction =
    phys.maxBloodVolumeMl > 1e-6
      ? clamp(phys.bloodVolumeMl / phys.maxBloodVolumeMl, 0, 1)
      : 0;
  if (phys.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION) {
    phys.hemorrhagicCollapse = true;
  }
  if (phys.cnsShock >= CNS_KNOCKOUT_THRESHOLD) {
    phys.cnsKnockout = true;
  }
  if (evaluateStructuralCollapse(phys)) {
    phys.structuralCollapse = true;
  }
  phys.incapacitationReason = resolveIncapacitationReason(phys);
  phys.consciousness = computeConsciousness(phys);
}

export function computeInitialBoutStress(
  encounterThreat: number,
  composure = DEFAULT_COMPOSURE,
): number {
  return clamp(Math.max(0, encounterThreat) * (1 - clamp(composure, 0, 1)), 0, 0.95);
}

export function cloneAnatomicalConditions(
  conditions?: AnatomicalCondition[] | null,
): AnatomicalCondition[] {
  if (!conditions || conditions.length === 0) return [];
  return conditions.map((c) => ({ ...c }));
}

export function cloneInitialPhysiology(
  init?: InitialPhysiologyConfig | null,
): InitialPhysiologyConfig | undefined {
  if (!init) return undefined;
  const regionsCopy: InitialPhysiologyConfig['regions'] = {};
  if (init.regions) {
    for (const r of ANATOMICAL_REGIONS) {
      if (init.regions[r]) {
        regionsCopy[r] = { ...init.regions[r] };
      }
    }
    if (init.regions.torso) {
      regionsCopy.torso = { ...init.regions.torso };
    }
  }
  return {
    regions: init.regions ? regionsCopy : undefined,
    bloodVolumeMl: init.bloodVolumeMl,
    bloodFraction: init.bloodFraction,
    bloodVolume: init.bloodVolume,
    bleedRateMlPerSec: init.bleedRateMlPerSec,
    arterialBleedRateMlPerSec: init.arterialBleedRateMlPerSec,
    venousBleedRateMlPerSec: init.venousBleedRateMlPerSec,
    bleedRate: init.bleedRate,
    cnsShock: init.cnsShock,
    stress: init.stress,
    composure: init.composure,
    encounterThreat: init.encounterThreat,
    concussionTimer: init.concussionTimer,
    conditions: init.conditions ? cloneAnatomicalConditions(init.conditions) : undefined,
  };
}

export function createPhysiologyState(
  initial?: InitialPhysiologyConfig,
  profileConditions?: AnatomicalCondition[],
  massKg = 75,
  options?: { composure?: number; encounterThreat?: number },
): PhysiologyState {
  const safeMass = Math.max(25, Number.isFinite(massKg) ? massKg : 75);
  const maxBloodVolumeMl = safeMass * BLOOD_ML_PER_KG;
  const volScale = maxBloodVolumeMl / 5250;
  const maxAllowedBleed = MAX_CARDIAC_BLEED_ML_PER_SEC * volScale;

  const mergedConditions: AnatomicalCondition[] = [
    ...cloneAnatomicalConditions(profileConditions),
    ...cloneAnatomicalConditions(initial?.conditions),
  ];

  const prostheticRegions = new Set<AnatomicalRegion>();
  for (const cond of mergedConditions) {
    if (cond.kind === 'prosthetic') {
      if (cond.region) {
        const reg =
          (cond.region as string) === 'torso' ? 'chest' : cond.region;
        prostheticRegions.add(reg);
      } else if (cond.joint) {
        prostheticRegions.add(jointToRegion(cond.joint));
      }
    }
  }

  const initialBloodMl =
    initial?.bloodVolumeMl !== undefined
      ? clamp(initial.bloodVolumeMl, 0, maxBloodVolumeMl)
      : initial?.bloodFraction !== undefined
        ? clamp(initial.bloodFraction, 0, 1) * maxBloodVolumeMl
        : initial?.bloodVolume !== undefined
          ? clamp(initial.bloodVolume, 0, 1) * maxBloodVolumeMl
          : maxBloodVolumeMl;
  const bloodFraction = clamp(initialBloodMl / maxBloodVolumeMl, 0, 1);
  const pressureScale = Math.pow(Math.max(0.1, bloodFraction), 1.5);

  const makeRegion = (r: AnatomicalRegion): LimbPhysiologyState => {
    const initR =
      initial?.regions?.[r] ?? (r === 'chest' ? initial?.regions?.torso : undefined);
    const prosthetic = prostheticRegions.has(r);
    const integrity = clamp(initR?.integrity ?? 1.0, 0, 1);
    const softTissueIntegrity = clamp(initR?.softTissueIntegrity ?? integrity, 0, 1);
    const regionBleedTotal =
      initR?.bleedRateMlPerSec !== undefined
        ? Math.max(0, initR.bleedRateMlPerSec)
        : initR?.bleedContribution !== undefined
          ? Math.max(0, initR.bleedContribution * maxBloodVolumeMl)
          : 0;
    const regionArt = prosthetic
      ? 0
      : initR?.arterialBleedRateMlPerSec !== undefined
        ? Math.max(0, initR.arterialBleedRateMlPerSec)
        : regionBleedTotal >= 15
          ? regionBleedTotal
          : 0;
    const regionVen = prosthetic
      ? 0
      : initR?.venousBleedRateMlPerSec !== undefined
        ? Math.max(0, initR.venousBleedRateMlPerSec)
        : initR?.arterialBleedRateMlPerSec === undefined && regionBleedTotal < 15
          ? regionBleedTotal
          : 0;
    return {
      integrity,
      softTissueIntegrity,
      fractured: prosthetic ? false : Boolean(initR?.fractured),
      arterialBleedRateMlPerSec: regionArt,
      venousBleedRateMlPerSec: regionVen,
      bleedRateMlPerSec: (regionArt + regionVen) * pressureScale,
      hasOpenWound: prosthetic ? false : Boolean(initR?.hasOpenWound || regionArt + regionVen > 0),
      prosthetic,
    };
  };

  const regions: Record<AnatomicalRegion, LimbPhysiologyState> = {
    head: makeRegion('head'),
    chest: makeRegion('chest'),
    abdomen: makeRegion('abdomen'),
    clavicleL: makeRegion('clavicleL'),
    clavicleR: makeRegion('clavicleR'),
    armL: makeRegion('armL'),
    armR: makeRegion('armR'),
    legL: makeRegion('legL'),
    legR: makeRegion('legR'),
  };

  let sumArtMl = 0;
  let sumVenMl = 0;
  for (const r of ANATOMICAL_REGIONS) {
    sumArtMl += regions[r].arterialBleedRateMlPerSec;
    sumVenMl += regions[r].venousBleedRateMlPerSec;
  }

  const explicitTotalMl =
    initial?.bleedRateMlPerSec !== undefined
      ? Math.max(0, initial.bleedRateMlPerSec)
      : initial?.bleedRate !== undefined
        ? Math.max(0, initial.bleedRate * maxBloodVolumeMl)
        : 0;
  const rawArtMl =
    initial?.arterialBleedRateMlPerSec !== undefined
      ? Math.max(0, initial.arterialBleedRateMlPerSec)
      : sumArtMl > 0
        ? sumArtMl
        : explicitTotalMl >= 15
          ? explicitTotalMl
          : 0;
  const rawVenMl =
    initial?.venousBleedRateMlPerSec !== undefined
      ? Math.max(0, initial.venousBleedRateMlPerSec)
      : sumVenMl > 0
        ? sumVenMl
        : explicitTotalMl > 0 && explicitTotalMl < 15
          ? explicitTotalMl
          : 0;

  const arterialBleedRateMlPerSec = clamp(rawArtMl, 0, maxAllowedBleed);
  const venousBleedRateMlPerSec = clamp(
    rawVenMl,
    0,
    Math.max(0, maxAllowedBleed - arterialBleedRateMlPerSec),
  );
  const bleedRateMlPerSec = (arterialBleedRateMlPerSec + venousBleedRateMlPerSec) * pressureScale;
  const cnsShock = clamp(initial?.cnsShock ?? 0, 0, 1);

  const composure = clamp(initial?.composure ?? options?.composure ?? DEFAULT_COMPOSURE, 0, 1);
  const encounterThreat = Math.max(
    0,
    initial?.encounterThreat ?? options?.encounterThreat ?? 0,
  );
  const initialStress =
    initial?.stress !== undefined
      ? clamp(initial.stress, 0, 1)
      : computeInitialBoutStress(encounterThreat, composure);

  const state: PhysiologyState = {
    regions,
    maxBloodVolumeMl,
    bloodVolumeMl: initialBloodMl,
    bloodFraction,
    bleedRateMlPerSec,
    arterialBleedRateMlPerSec,
    venousBleedRateMlPerSec,
    totalBloodLostMl: Math.max(0, maxBloodVolumeMl - initialBloodMl),
    cnsShock,
    peakHeadG: 0,
    lastHeadG: 0,
    lastHeadRotAccelRadS2: 0,
    consciousness: 1.0,
    hemorrhagicCollapse: bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION,
    cnsKnockout: cnsShock >= CNS_KNOCKOUT_THRESHOLD,
    structuralCollapse: false,
    incapacitationReason: 'NONE',
    stress: initialStress,
    composure,
    concussionTimer: Math.max(0, initial?.concussionTimer ?? 0),
    visceralShock: 0,
    visceralKnockdownTimer: 0,
    conditions: mergedConditions,
    lacerationCount: arterialBleedRateMlPerSec + venousBleedRateMlPerSec > 5 ? 1 : 0,
    bleedStarted: arterialBleedRateMlPerSec + venousBleedRateMlPerSec > 5,
    criticalBleedEmitted:
      arterialBleedRateMlPerSec >= 35 * volScale ||
      bloodFraction < HEMODYNAMIC_SEVERE_FRACTION,
    tremorPhase: 0,
  };
  syncDerivedPhysiologyFlags(state);
  return state;
}

/**
 * Hill-type active force-velocity multiplier f_v(q_dot).
 * Concentric (desiredTorque · angVel > 0): decays hyperbolically toward 0.14 as |q_dot| -> vMax.
 * Eccentric (desiredTorque · angVel < 0, opposing velocity / braking): rises smoothly 1.0 -> 1.22x
 * for realistic defensive parry resistance and impact absorption.
 */
export function computeHillForceVelocity(
  concentricSpeedRadS: number,
  vMaxRadS: number,
): number {
  const safeVMax = Math.max(3.5, vMaxRadS);
  if (concentricSpeedRadS >= 0) {
    const vNorm = clamp(concentricSpeedRadS / safeVMax, 0, 1.25);
    if (vNorm >= 1.0) return 0.14;
    const hill = (1 - vNorm) / (1 + 0.85 * vNorm);
    return clamp(0.14 + 0.86 * hill, 0.14, 1.0);
  }
  const eccNorm = clamp(-concentricSpeedRadS / safeVMax, 0, 1.25);
  return clamp(1.0 + 0.22 * (eccNorm / (0.28 + eccNorm)), 1.0, 1.22);
}

/**
 * Hill-type active force-length multiplier f_l(q).
 */
export function computeHillForceLength(
  q: number,
  minLim: number,
  maxLim: number,
): number {
  const span = Math.max(0.2, maxLim - minLim);
  const mid = 0.5 * (minLim + maxLim);
  const halfSpan = 0.5 * span;
  const normDist = Math.abs(q - mid) / halfSpan;
  if (normDist <= 0.72) return 1.0;
  const excess = clamp((normDist - 0.72) / 0.45, 0, 1.25);
  return clamp(1.0 - 0.16 * excess * excess, 0.72, 1.0);
}

/**
 * Smooth passive elastic restoring torque f_p(q) near & past anatomical joint angle limits.
 */
export function computePassiveElasticTorque(
  q: number,
  minLim: number,
  maxLim: number,
  stiffness = 28,
): number {
  const span = Math.max(0.2, maxLim - minLim);
  const margin = Math.min(0.08, span * 0.08);
  const upperStart = maxLim - margin;
  const lowerStart = minLim + margin;

  if (q > upperStart) {
    const pen = q - upperStart;
    return -stiffness * pen * (1 + 3.2 * pen);
  }
  if (q < lowerStart) {
    const pen = lowerStart - q;
    return stiffness * pen * (1 + 3.2 * pen);
  }
  return 0;
}

export function getEffectiveJointRom(
  joint: JointName,
  conditions: AnatomicalCondition[],
): {
  minLim: number;
  maxLim: number;
  restAngle: number;
  contracted: boolean;
  contractureKp: number;
} {
  const [baseMin, baseMax] = JOINT_ROM_BOUNDS[joint];
  let minLim = baseMin;
  let maxLim = baseMax;
  let restAngle = 0.5 * (baseMin + baseMax);
  let contracted = false;
  let contractureKp = 28;

  for (const cond of conditions) {
    if (cond.kind === 'contracture' && cond.joint === joint) {
      contracted = true;
      const romScale = clamp(cond.romScale ?? 0.55, 0.25, 0.9);
      const offset = cond.restAngleOffset ?? 0.25;
      const halfSpan = 0.5 * (baseMax - baseMin) * romScale;
      const shiftedMid = clamp(
        restAngle + offset,
        baseMin + halfSpan * 0.5,
        baseMax - halfSpan * 0.5,
      );
      minLim = Math.max(baseMin, shiftedMid - halfSpan);
      maxLim = Math.min(baseMax, shiftedMid + halfSpan);
      restAngle = shiftedMid;
      contractureKp = Math.max(28, cond.springKp ?? 48);
    }
  }

  return { minLim, maxLim, restAngle, contracted, contractureKp };
}

export function getJointProstheticSpec(
  joint: JointName,
  conditions: AnatomicalCondition[],
): {
  isProsthetic: boolean;
  restAngle: number;
  kp: number;
  kd: number;
} {
  const region = jointToRegion(joint);
  const isLowerLimbJoint =
    joint === 'kneeL' ||
    joint === 'ankleL' ||
    joint === 'kneeR' ||
    joint === 'ankleR' ||
    joint === 'elbowL' ||
    joint === 'wristL' ||
    joint === 'elbowR' ||
    joint === 'wristR';

  for (const cond of conditions) {
    if (cond.kind !== 'prosthetic') continue;
    const matchesJoint = cond.joint === joint;
    const matchesRegion =
      cond.region === region && (cond.joint === undefined ? isLowerLimbJoint : false);
    if (matchesJoint || matchesRegion) {
      const kp = clamp(cond.springKp ?? 135, 35, 280);
      const kd = clamp(cond.springKd ?? 2.0 * Math.sqrt(kp * 0.14), 4, 42);
      const defaultRest =
        joint === 'kneeL' || joint === 'kneeR'
          ? 0.14
          : joint === 'elbowL' || joint === 'elbowR'
            ? -0.75
            : 0;
      return {
        isProsthetic: true,
        restAngle: defaultRest + (cond.restAngleOffset ?? 0),
        kp,
        kd,
      };
    }
  }

  return { isProsthetic: false, restAngle: 0, kp: 0, kd: 0 };
}

export interface AdrenalineModifiers {
  state: 'calm' | 'focused' | 'tunnel_vision';
  torqueMultiplier: number;
  reactionDelayMultiplier: number;
  tunnelVisionNoiseStd: number;
  tremorAmplitudeRad: number;
}

export function computeAdrenalineModifiers(phys: PhysiologyState): AdrenalineModifiers {
  const s = clamp(phys.stress, 0, 1);
  if (s >= 0.7) {
    const excess = clamp((s - 0.7) / 0.3, 0, 1);
    return {
      state: 'tunnel_vision',
      torqueMultiplier: 1.04 - 0.14 * excess,
      reactionDelayMultiplier: 0.94 + 0.24 * excess,
      tunnelVisionNoiseStd: 0.12 + 0.28 * excess,
      tremorAmplitudeRad: 0.02 + 0.042 * excess,
    };
  }
  if (s >= 0.2) {
    return {
      state: 'focused',
      torqueMultiplier: 1.1,
      reactionDelayMultiplier: 0.88,
      tunnelVisionNoiseStd: 0,
      tremorAmplitudeRad: 0,
    };
  }
  return {
    state: 'calm',
    torqueMultiplier: 1.0,
    reactionDelayMultiplier: 1.0,
    tunnelVisionNoiseStd: 0,
    tremorAmplitudeRad: 0,
  };
}

export function computeStressTremorEuler(
  phys: PhysiologyState,
  acidosisTremorRad = 0,
  phaseOverride?: number,
): Vec3 {
  const mod = computeAdrenalineModifiers(phys);
  const totalAmp = clamp(mod.tremorAmplitudeRad + Math.max(0, acidosisTremorRad), 0, 0.075);
  if (totalAmp <= 1e-5) {
    return { x: 0, y: 0, z: 0 };
  }
  const p = phaseOverride ?? phys.tremorPhase;
  return {
    x: clamp(Math.sin(p * 17.3) * totalAmp, -0.075, 0.075),
    y: clamp(Math.sin(p * 23.1 + 1.1) * totalAmp * 0.65, -0.055, 0.055),
    z: clamp(Math.cos(p * 19.7 + 0.4) * totalAmp, -0.075, 0.075),
  };
}

/**
 * Hemodynamic motor performance multiplier from clinical ATLS bloodFraction:
 *  - >= 0.85: 1.00 (ATLS Class I compensated)
 *  - 0.70..0.85: 0.62..1.00 (ATLS Class II hemodynamic stress)
 *  - 0.62..0.70: 0.28..0.62 (ATLS Class III severe motor/vision impairment)
 *  - < 0.62: 0.03 (HEMORRHAGIC_COLLAPSE — hypovolemic syncope)
 */
export function computeBloodPerformanceFactor(bloodFraction: number): number {
  const b = clamp(bloodFraction, 0, 1);
  if (b < HEMORRHAGIC_COLLAPSE_FRACTION) return 0.03;
  if (b >= HEMODYNAMIC_STRESS_FRACTION) return 1.0;
  if (b >= HEMODYNAMIC_SEVERE_FRACTION) {
    const t =
      (b - HEMODYNAMIC_SEVERE_FRACTION) /
      (HEMODYNAMIC_STRESS_FRACTION - HEMODYNAMIC_SEVERE_FRACTION);
    return 0.62 + 0.38 * t;
  }
  const t =
    (b - HEMORRHAGIC_COLLAPSE_FRACTION) /
    (HEMODYNAMIC_SEVERE_FRACTION - HEMORRHAGIC_COLLAPSE_FRACTION);
  return 0.28 + 0.34 * t;
}

/**
 * Effective active torque capacity multiplier a_cap in [0.03..1.18] for a given anatomical region,
 * combining localized limb integrity, bone fracture penalty, visceral shock, blood loss,
 * CNS concussion shock dip, and adrenaline focus boost.
 */
export function computeRegionActivationCap(
  phys: PhysiologyState,
  region: AnatomicalRegion,
): number {
  if (isPhysiologicallyIncapacitated(phys)) {
    return 0.03;
  }
  const rState = phys.regions[region];
  const bloodFactor = computeBloodPerformanceFactor(phys.bloodFraction);
  const adrenaline = computeAdrenalineModifiers(phys);
  const cnsFactor =
    phys.cnsShock > 0.12
      ? clamp(1.0 - phys.cnsShock * 0.42, 0.48, 1.0)
      : phys.concussionTimer > 0.02
        ? 0.82
        : 1.0;
  const visceralFactor = phys.visceralKnockdownTimer > 0.05 ? 0.18 : 1.0;

  const integrityFactor = rState.prosthetic
    ? 1.0
    : clamp(0.38 + 0.62 * rState.integrity, 0.28, 1.0);
  // Clavicle fracture cuts torque by 60% (0.40x); long bones/core cut by 70% (0.30x)
  const fractureFactor = rState.fractured
    ? region === 'clavicleL' || region === 'clavicleR'
      ? 0.4
      : 0.3
    : 1.0;

  return clamp(
    integrityFactor *
      fractureFactor *
      bloodFactor *
      cnsFactor *
      visceralFactor *
      adrenaline.torqueMultiplier,
    0.03,
    1.18,
  );
}

/**
 * Joint-level activation cap: routes clavicle fractures cleanly to drop both the clavicle
 * and attached shoulder torque ceilings by -60%.
 */
export function computeJointActivationCap(
  phys: PhysiologyState,
  joint: JointName,
): number {
  let cap = computeRegionActivationCap(phys, jointToRegion(joint));
  if (joint === 'shoulderR' && phys.regions.clavicleR.fractured) {
    cap *= 0.4;
  } else if (joint === 'shoulderL' && phys.regions.clavicleL.fractured) {
    cap *= 0.4;
  }
  return clamp(cap, 0.03, 1.18);
}

/**
 * Lee et al. (2019): +20% metabolic gait cost per prosthetic lower limb.
 */
export function computeProstheticLocomotionMultiplier(phys: PhysiologyState): number {
  const legProsthetics =
    (phys.regions.legL.prosthetic ? 1 : 0) + (phys.regions.legR.prosthetic ? 1 : 0);
  return 1 + 0.2 * legProsthetics;
}

/**
 * Stress-induced analgesia dampens acute pain-flinch stagger on superficial non-fracturing
 * cuts by up to 45% when stress >= 0.25, leaving fractures, concussions, and visceral shock unmasked.
 */
export function computeAnalgesiaStaggerMultiplier(
  phys: PhysiologyState,
  outcome: TraumaOutcome,
  hitType: HitType,
): number {
  if (phys.stress < 0.25) return 1.0;
  if (hitType !== 'CUT' && hitType !== 'THRUST') return 1.0;
  const rState = phys.regions[outcome.region];
  if (
    outcome.fracturedNow ||
    rState.fractured ||
    rState.softTissueIntegrity <= 0.55 ||
    outcome.concussedNow ||
    outcome.cnsKnockoutNow ||
    outcome.visceralKnockdownNow ||
    phys.concussionTimer > 0.05 ||
    phys.cnsShock > 0.18
  ) {
    return 1.0;
  }
  const stressT = clamp((phys.stress - 0.25) / 0.55, 0, 1);
  return 1.0 - 0.45 * stressT;
}

export function computeEffectiveReactionDelayMs(
  baseDelayMs: number,
  phys: PhysiologyState,
  acidosisDelayMs = 0,
): number {
  const adrenaline = computeAdrenalineModifiers(phys);
  const bloodPenalty =
    phys.bloodFraction < HEMODYNAMIC_SEVERE_FRACTION
      ? 1.24 + (HEMODYNAMIC_SEVERE_FRACTION - phys.bloodFraction) * 1.4
      : phys.bloodFraction < HEMODYNAMIC_STRESS_FRACTION
        ? 1.0 + (HEMODYNAMIC_STRESS_FRACTION - phys.bloodFraction) * 1.2
        : 1.0;
  const cnsPenalty =
    phys.cnsShock > 0.15
      ? 1.0 + phys.cnsShock * 0.55
      : phys.concussionTimer > 0.05
        ? 1.24
        : 1.0;
  return Math.round(
    clamp(
      baseDelayMs * adrenaline.reactionDelayMultiplier * bloodPenalty * cnsPenalty +
        Math.max(0, acidosisDelayMs),
      35,
      520,
    ),
  );
}

export function computeLegMobilityFactors(phys: PhysiologyState): {
  speedScale: number;
  leftPushScale: number;
  rightPushScale: number;
  limpAsymmetry: number; // [-1..1], negative = limping on left, positive = limping on right
} {
  if (isPhysiologicallyIncapacitated(phys) || phys.visceralKnockdownTimer > 0.05) {
    return { speedScale: 0.08, leftPushScale: 0.05, rightPushScale: 0.05, limpAsymmetry: 0 };
  }

  const legFactor = (r: LimbPhysiologyState): number => {
    if (r.prosthetic) return 0.88;
    const base = 0.45 + 0.55 * r.integrity;
    return r.fractured ? base * 0.38 : base;
  };

  const leftPushScale = clamp(legFactor(phys.regions.legL), 0.18, 1.0);
  const rightPushScale = clamp(legFactor(phys.regions.legR), 0.18, 1.0);
  const bloodFactor = computeBloodPerformanceFactor(phys.bloodFraction);
  const cnsFactor = phys.cnsShock > 0.15 ? clamp(1 - phys.cnsShock * 0.35, 0.55, 1.0) : 1.0;
  const minLeg = Math.min(leftPushScale, rightPushScale);
  const avgLeg = 0.5 * (leftPushScale + rightPushScale);
  const speedScale = clamp((0.55 * minLeg + 0.45 * avgLeg) * bloodFactor * cnsFactor, 0.2, 1.0);
  const limpAsymmetry = clamp(leftPushScale - rightPushScale, -1, 1);

  return { speedScale, leftPushScale, rightPushScale, limpAsymmetry };
}

export function isLeftArmFunctionalForGrip(phys?: PhysiologyState | null): boolean {
  if (!phys) return true;
  if (isPhysiologicallyIncapacitated(phys)) return false;
  if (phys.visceralKnockdownTimer > 0.05) return false;
  const armL = phys.regions.armL;
  if (armL.prosthetic) return false;
  return !armL.fractured && !phys.regions.clavicleL.fractured && armL.integrity > 0.35;
}

export function addStressSpike(phys: PhysiologyState, delta: number): void {
  if (!Number.isFinite(delta) || delta <= 0) return;
  phys.stress = clamp(phys.stress + delta, 0, 1);
}

/**
 * Contact-point 3D rotational torque (r x J_imp) + material-honest pulse duration CNS shock.
 * Brain tissue BrIC shear is independent of skull boneFragility; onset ~45 g linear or ~3,500 rad/s^2 rotational.
 */
export function computeHeadShockFromImpact(params: {
  hitType: HitType;
  impactSpeed?: number;
  impulse: number;
  damage: number;
  armorRating: number;
  armorMaterial?: ArmorMaterialProfile;
  boneFragility?: number;
  isMaceHead?: boolean;
  isPaddedGlove?: boolean;
  isBareFist?: boolean;
  isEnvironmental?: boolean;
  headMassKg?: number;
  contactPoint?: Vec3;
  headCenterPos?: Vec3;
  impulseVector?: Vec3;
}): { headG: number; headRotAccelRadS2: number; cnsShockDelta: number } {
  const headMass = Math.max(2.5, params.headMassKg ?? 4.8);
  const armor = clamp(params.armorRating, 0, 0.98);
  const paddingFactor = clamp(
    params.armorMaterial?.paddingFactor ?? armor * 0.45,
    0,
    0.85,
  );
  const isBlunt =
    Boolean(params.isMaceHead) ||
    params.hitType === 'BLUNT' ||
    params.hitType === 'FLAT_SLAP';

  const baseDtImpact = params.isPaddedGlove
    ? 0.018
    : params.isBareFist
      ? 0.006
      : params.isMaceHead ||
          params.isEnvironmental ||
          params.hitType === 'FLAT_SLAP' ||
          params.hitType === 'CUT' ||
          params.hitType === 'THRUST' ||
          params.hitType === 'ARMOR_DEFLECT'
        ? 0.003
        : 0.0035;
  const dtImpact = baseDtImpact * (1 + paddingFactor * 1.4);

  const hasExplicitLeverImpulse =
    Boolean(params.contactPoint && params.headCenterPos) &&
    params.impulse > 0 &&
    params.impactSpeed === undefined;
  const estSpeed = params.impactSpeed ?? Math.max(1.5, params.impulse * 0.36);
  const rawImpulse = hasExplicitLeverImpulse
    ? params.impulse
    : Math.max(
        params.impulse,
        estSpeed * (params.isMaceHead ? 1.8 : isBlunt ? 1.25 : 0.95),
      );

  const linTransfer = params.isMaceHead
    ? 1 - paddingFactor * 0.25
    : isBlunt
      ? 1 - paddingFactor * 0.3
      : params.hitType === 'ARMOR_DEFLECT'
        ? 0.42
        : 1 - paddingFactor * 0.4;
  const rotTransfer = params.isMaceHead
    ? 1 - paddingFactor * 0.16
    : isBlunt
      ? 1 - paddingFactor * 0.2
      : 0.72;

  const effImpulse = rawImpulse * linTransfer;
  const linearAccelMS2 = effImpulse / (headMass * dtImpact);
  const headG = linearAccelMS2 / 9.81;

  const headInertia = headMass * 0.0046;
  let headRotAccelRadS2: number;
  if (params.contactPoint && params.headCenterPos) {
    const rawLever = subVec3(params.contactPoint, params.headCenterPos);
    const leverLen = lenVec3(rawLever);
    const clampedLever =
      leverLen > 0.14
        ? {
            x: (rawLever.x / leverLen) * 0.14,
            y: (rawLever.y / leverLen) * 0.14,
            z: (rawLever.z / leverLen) * 0.14,
          }
        : rawLever;
    const jDir =
      params.impulseVector && lenVec3(params.impulseVector) > 1e-4
        ? normalizeVec3(params.impulseVector)
        : leverLen > 1e-4
          ? normalizeVec3({ x: -clampedLever.x, y: -clampedLever.y, z: -clampedLever.z })
          : { x: 0, y: 0, z: -1 };
    const jMag = rawImpulse * rotTransfer;
    const jVec: Vec3 = { x: jDir.x * jMag, y: jDir.y * jMag, z: jDir.z * jMag };
    const torqueImpulse = crossVec3(clampedLever, jVec);
    headRotAccelRadS2 = lenVec3(torqueImpulse) / (headInertia * dtImpact);
  } else {
    headRotAccelRadS2 = (rawImpulse * rotTransfer * 0.055) / (headInertia * dtImpact);
  }

  // Clinical concussion onset (~45g linear OR ~3,500 rad/s^2 rotational); independent of skull boneFragility
  const gTerm = Math.max(0, (headG - 45) / 50);
  const rotTerm = Math.max(0, (headRotAccelRadS2 - 3500) / 4000);
  const combined = 0.3 * gTerm + 0.7 * rotTerm + 0.25 * Math.max(gTerm, rotTerm);
  const cnsShockDelta = combined > 0.03 ? clamp(combined, 0, 1.0) : 0;

  return { headG, headRotAccelRadS2, cnsShockDelta };
}

export function applyTraumaToPhysiology(
  phys: PhysiologyState,
  input: TraumaInput,
): TraumaOutcome {
  const region = bodyPartToRegion(input.bodyPart);
  const rState = phys.regions[region];
  const fragility = clamp(input.boneFragility || 1.0, 0.4, 2.5);
  const armor = clamp(input.armorRating || 0, 0, 0.98);
  const dmg = Math.max(0, input.damage);
  const imp = Math.max(0, input.impulse);

  let integrityDelta = 0;
  let fracturedNow = false;
  let bleedAddedMlPerSec = 0;
  let bleedStartedNow = false;
  let criticalBleedNow = false;
  let concussedNow = false;
  let concussionDuration = 0;
  let headG = 0;
  let headRotAccelRadS2 = 0;
  let cnsShockDelta = 0;
  let cnsKnockoutNow = false;
  let structuralCollapseNow = false;
  let hemorrhagicCollapseNow = false;
  let visceralKnockdownNow = false;

  if (dmg <= 0.1 && imp <= 1.0 && (input.headG ?? 0) < 15) {
    return {
      region,
      integrityDelta,
      fracturedNow,
      bleedAddedMlPerSec,
      bleedStartedNow,
      criticalBleedNow,
      concussedNow,
      concussionDuration,
      headG,
      headRotAccelRadS2,
      cnsShockDelta,
      cnsKnockoutNow,
      structuralCollapseNow,
      hemorrhagicCollapseNow,
      visceralKnockdownNow,
      stumpShockTransferred: false,
      stumpStaggerScale: 0,
    };
  }

  // Prosthetic limb absorbs mechanical impacts without biological fracture or bleeding;
  // heavy blunt impulses (> 6 N·s) transfer 35% shock as stump stress/stagger.
  if (rState.prosthetic) {
    const isBluntImpact =
      input.hitType === 'BLUNT' ||
      input.hitType === 'FLAT_SLAP' ||
      Boolean(input.isMaceHead);
    const stumpShockTransferred = isBluntImpact && imp > 6;
    if (stumpShockTransferred) {
      addStressSpike(phys, clamp((dmg * 0.0085 + imp * 0.009) * 0.35, 0.02, 0.16));
    }
    return {
      region,
      integrityDelta: 0,
      fracturedNow: false,
      bleedAddedMlPerSec: 0,
      bleedStartedNow: false,
      criticalBleedNow: false,
      concussedNow: false,
      concussionDuration: 0,
      headG: 0,
      headRotAccelRadS2: 0,
      cnsShockDelta: 0,
      cnsKnockoutNow: false,
      structuralCollapseNow: false,
      hemorrhagicCollapseNow: false,
      visceralKnockdownNow: false,
      stumpShockTransferred,
      stumpStaggerScale: stumpShockTransferred ? 0.35 : 0,
    };
  }

  // Adrenaline stress spike on receiving any real biological trauma
  addStressSpike(phys, clamp(dmg * 0.0085 + imp * 0.006, 0.03, 0.28));

  const prevStructural = phys.structuralCollapse;
  const prevCnsKO = phys.cnsKnockout;
  const prevHemorrhagic = phys.hemorrhagicCollapse;

  // 1. Localized soft-tissue integrity degradation (decoupled from bone fracture)
  const traumaScale =
    input.hitType === 'BLUNT' ? 0.014 : input.hitType === 'THRUST' ? 0.013 : 0.014;
  integrityDelta = clamp(
    (dmg * traumaScale + imp * 0.004) * (0.85 + 0.15 * fragility),
    0.01,
    0.65,
  );
  rState.softTissueIntegrity = clamp(rState.softTissueIntegrity - integrityDelta, 0.05, 1.0);
  rState.integrity = clamp(rState.integrity - integrityDelta, 0.05, 1.0);
  if ((input.hitType === 'CUT' || input.hitType === 'THRUST') && dmg >= 10 && armor < 0.75) {
    rState.hasOpenWound = true;
  }

  // Single-impact bone yield energy check (ZERO integrity <= 0.22 hallucinated fractures!)
  const bluntMat = input.armorMaterial ?? armorScalarToMaterial(armor);
  const estMass = input.isMaceHead ? 1.65 : 1.35;
  const estVel = Math.max(1.5, imp / (input.isMaceHead ? 1.45 : 1.35));
  const rawEnergyJ =
    input.impactEnergyJ ?? 0.5 * estMass * estVel * estVel + dmg * 1.4;
  if (!rState.fractured) {
    const armorFactor = (1 - bluntMat.bluntResist * 0.55) * (1 - bluntMat.paddingFactor * 0.35);
    const typeBoneCoupling = input.isMaceHead
      ? 1.65
      : input.hitType === 'BLUNT'
        ? 1.2
        : input.hitType === 'CUT'
          ? rawEnergyJ >= 55 && imp >= 10
            ? 0.85
            : 0
          : input.hitType === 'THRUST'
            ? rawEnergyJ >= 120
              ? 0.25
              : 0
            : input.hitType === 'FLAT_SLAP'
              ? 0.55
              : 0;
    const boneLoadJ = rawEnergyJ * typeBoneCoupling * armorFactor;
    const boneYieldJ = REGION_BONE_YIELD_J[region] / fragility;
    if (boneLoadJ >= boneYieldJ) {
      rState.fractured = true;
      rState.integrity = Math.min(rState.integrity, 0.32);
      fracturedNow = true;
      addStressSpike(phys, 0.22);
    }
  }

  // Unarmored abdomen visceral / solar-plexus shock (>= 35 J post-armor triggers 5-10 s knockdown)
  if (
    region === 'abdomen' &&
    (input.hitType === 'BLUNT' || input.hitType === 'FLAT_SLAP' || Boolean(input.isMaceHead))
  ) {
    const transmittedEnergyJ =
      rawEnergyJ * (1 - bluntMat.bluntResist) * (1 - bluntMat.paddingFactor * 0.45);
    if (transmittedEnergyJ >= 35) {
      const visceralDelta = clamp(0.68 + (transmittedEnergyJ - 35) * 0.012, 0.68, 1.0);
      phys.visceralShock = clamp(phys.visceralShock + visceralDelta, 0, 1);
      addStressSpike(phys, 0.25);
      if (phys.visceralShock >= 0.65) {
        const kdDur = clamp(5.0 + (transmittedEnergyJ - 35) * 0.1, 5.0, 10.0);
        phys.visceralKnockdownTimer = Math.max(phys.visceralKnockdownTimer, kdDur);
        visceralKnockdownNow = true;
      }
    }
  }

  // 2. Pillar 3 — Neurological / CNS Shock from contact-point rotational & linear kinematics
  if (region === 'head') {
    if (input.headG !== undefined && input.cnsShockDelta !== undefined) {
      headG = input.headG;
      headRotAccelRadS2 = input.headRotAccelRadS2 ?? 0;
      cnsShockDelta = input.cnsShockDelta;
    } else {
      const kin = computeHeadShockFromImpact({
        hitType: input.hitType,
        impulse: imp,
        damage: dmg,
        armorRating: armor,
        armorMaterial: input.armorMaterial,
        isMaceHead: input.isMaceHead,
        isPaddedGlove: input.isPaddedGlove,
        isBareFist: input.isBareFist,
        headMassKg: input.headMassKg,
        contactPoint: input.contactPoint,
        headCenterPos: input.headCenterPos,
        impulseVector: input.impulseVector,
      });
      headG = kin.headG;
      headRotAccelRadS2 = kin.headRotAccelRadS2;
      cnsShockDelta = kin.cnsShockDelta;
    }

    phys.lastHeadG = headG;
    phys.lastHeadRotAccelRadS2 = headRotAccelRadS2;
    if (headG > phys.peakHeadG) {
      phys.peakHeadG = headG;
    }

    if (cnsShockDelta > 0.02) {
      phys.cnsShock = clamp(phys.cnsShock + cnsShockDelta, 0, 1);
      if (phys.cnsShock >= 0.18 || headG >= 45 || headRotAccelRadS2 >= 3500) {
        const dur = clamp(1.5 + phys.cnsShock * 2.5, 1.5, 4.0);
        phys.concussionTimer = Math.max(phys.concussionTimer, dur);
        concussedNow = true;
        concussionDuration = dur;
      }
      if (phys.cnsShock >= CNS_KNOCKOUT_THRESHOLD && !prevCnsKO) {
        phys.cnsKnockout = true;
        cnsKnockoutNow = true;
      }
    }
  }

  // 3. Pillar 2 — Cardiac-Bounded Arterial & Venous Bleeding (mL/s)
  const isEdged = input.hitType === 'CUT' || input.hitType === 'THRUST';
  if (isEdged && armor < 0.7 && dmg >= 8) {
    const volScale = phys.maxBloodVolumeMl / 5250;
    const armorBleedMask = clamp(1 - armor * 0.7, 0.25, 1.0);
    const thrustMult = input.hitType === 'THRUST' ? (input.isSpearhead ? 1.28 : 1.15) : 1.0;
    const severityT = clamp((dmg - 8) / 36, 0, 1);
    const isVitalTrunk = region === 'chest' || region === 'head' || region === 'abdomen';

    let arterialAdd = 0;
    let venousAdd = 0;
    if (isVitalTrunk && (dmg >= 20 || (input.hitType === 'THRUST' && dmg >= 15))) {
      // Catastrophic thoracic / neck / abdominal arterial breach: 45–85 mL/s
      const baseArterial = (45 + 40 * severityT) * clamp(thrustMult, 1, 1.15);
      arterialAdd = clamp(baseArterial, 45, 85) * armorBleedMask * volScale;
      venousAdd = (5 + 5 * severityT) * armorBleedMask * volScale;
    } else if (!isVitalTrunk && (dmg >= 22 || (input.hitType === 'THRUST' && dmg >= 16))) {
      // Major limb / clavicular arterial laceration: 15–35 mL/s
      const baseArterial = 15 + 20 * severityT;
      arterialAdd = clamp(baseArterial, 15, 35) * armorBleedMask * volScale;
      venousAdd = (4 + 6 * severityT) * armorBleedMask * volScale;
    } else {
      // Non-arterial flesh laceration: 3–12 mL/s
      venousAdd = clamp(3 + 9 * severityT, 3, 12) * armorBleedMask * volScale;
    }

    const prevBaseBleed = phys.arterialBleedRateMlPerSec + phys.venousBleedRateMlPerSec;
    const maxTotalBleed = MAX_CARDIAC_BLEED_ML_PER_SEC * volScale;
    const headroom = Math.max(0, maxTotalBleed - prevBaseBleed);
    const appliedArterial = Math.min(arterialAdd, headroom);
    const appliedVenous = Math.min(venousAdd, Math.max(0, headroom - appliedArterial));
    bleedAddedMlPerSec = appliedArterial + appliedVenous;

    const pressureScale = Math.pow(Math.max(0.1, phys.bloodFraction), 1.5);
    rState.arterialBleedRateMlPerSec += appliedArterial;
    rState.venousBleedRateMlPerSec += appliedVenous;
    rState.bleedRateMlPerSec =
      (rState.arterialBleedRateMlPerSec + rState.venousBleedRateMlPerSec) * pressureScale;
    phys.arterialBleedRateMlPerSec = Math.min(
      maxTotalBleed,
      phys.arterialBleedRateMlPerSec + appliedArterial,
    );
    phys.venousBleedRateMlPerSec = Math.min(
      Math.max(0, maxTotalBleed - phys.arterialBleedRateMlPerSec),
      phys.venousBleedRateMlPerSec + appliedVenous,
    );
    phys.bleedRateMlPerSec =
      (phys.arterialBleedRateMlPerSec + phys.venousBleedRateMlPerSec) * pressureScale;
    phys.lacerationCount += 1;

    const newBaseBleed = phys.arterialBleedRateMlPerSec + phys.venousBleedRateMlPerSec;
    if (!phys.bleedStarted && prevBaseBleed <= 5 && newBaseBleed > 10 * volScale) {
      phys.bleedStarted = true;
      bleedStartedNow = true;
    }
    if (
      !phys.criticalBleedEmitted &&
      (phys.arterialBleedRateMlPerSec >= 35 * volScale ||
        phys.bloodFraction < HEMODYNAMIC_SEVERE_FRACTION)
    ) {
      phys.criticalBleedEmitted = true;
      criticalBleedNow = true;
    }
  }

  syncDerivedPhysiologyFlags(phys);
  if (phys.structuralCollapse && !prevStructural) {
    structuralCollapseNow = true;
  }
  if (phys.hemorrhagicCollapse && !prevHemorrhagic) {
    hemorrhagicCollapseNow = true;
  }

  return {
    region,
    integrityDelta,
    fracturedNow,
    bleedAddedMlPerSec,
    bleedStartedNow,
    criticalBleedNow,
    concussedNow,
    concussionDuration,
    headG,
    headRotAccelRadS2,
    cnsShockDelta,
    cnsKnockoutNow,
    structuralCollapseNow,
    hemorrhagicCollapseNow,
    visceralKnockdownNow,
    stumpShockTransferred: false,
    stumpStaggerScale: 1.0,
  };
}

export function stepPhysiology(
  phys: PhysiologyState,
  dt: number,
  context: { inDanger: boolean; isAttacking: boolean },
): {
  criticalBleedTriggered: boolean;
  collapsedNow: boolean;
} {
  let criticalBleedTriggered = false;
  let collapsedNow = false;

  phys.tremorPhase += dt;

  // 1. Venous clotting + Poiseuille arterial pressure decay
  const volScale = phys.maxBloodVolumeMl / 5250;
  const maxTotalBleed = MAX_CARDIAC_BLEED_ML_PER_SEC * volScale;
  const clotDecay = Math.exp(-0.018 * dt);
  const pressureScale = Math.pow(Math.max(0.1, phys.bloodFraction), 1.5);

  let sumArt = 0;
  let sumVen = 0;
  for (const r of ANATOMICAL_REGIONS) {
    const reg = phys.regions[r];
    if (reg.prosthetic) {
      reg.arterialBleedRateMlPerSec = 0;
      reg.venousBleedRateMlPerSec = 0;
      reg.bleedRateMlPerSec = 0;
      continue;
    }
    if (reg.venousBleedRateMlPerSec > 0) {
      reg.venousBleedRateMlPerSec *= clotDecay;
      if (reg.venousBleedRateMlPerSec < 0.05) reg.venousBleedRateMlPerSec = 0;
    }
    reg.bleedRateMlPerSec =
      (reg.arterialBleedRateMlPerSec + reg.venousBleedRateMlPerSec) * pressureScale;
    sumArt += reg.arterialBleedRateMlPerSec;
    sumVen += reg.venousBleedRateMlPerSec;
  }

  if (sumArt + sumVen > 1e-4) {
    phys.arterialBleedRateMlPerSec = Math.min(maxTotalBleed, sumArt);
    phys.venousBleedRateMlPerSec = Math.min(
      Math.max(0, maxTotalBleed - phys.arterialBleedRateMlPerSec),
      sumVen,
    );
  } else if (phys.arterialBleedRateMlPerSec + phys.venousBleedRateMlPerSec > 1e-4) {
    phys.venousBleedRateMlPerSec *= clotDecay;
    if (phys.venousBleedRateMlPerSec < 0.05) phys.venousBleedRateMlPerSec = 0;
  }

  const baseBleedMlPerSec = Math.min(
    maxTotalBleed,
    phys.arterialBleedRateMlPerSec + phys.venousBleedRateMlPerSec,
  );
  const effectiveBleedMlPerSec = baseBleedMlPerSec * pressureScale;
  phys.bleedRateMlPerSec = effectiveBleedMlPerSec;

  if (effectiveBleedMlPerSec > 1e-3 && phys.bloodVolumeMl > 0) {
    const drainedMl = Math.min(phys.bloodVolumeMl, effectiveBleedMlPerSec * dt);
    phys.bloodVolumeMl = clamp(phys.bloodVolumeMl - drainedMl, 0, phys.maxBloodVolumeMl);
    phys.totalBloodLostMl = clamp(
      phys.totalBloodLostMl + drainedMl,
      0,
      phys.maxBloodVolumeMl,
    );
    phys.bloodFraction =
      phys.maxBloodVolumeMl > 1e-6
        ? clamp(phys.bloodVolumeMl / phys.maxBloodVolumeMl, 0, 1)
        : 0;

    // Update effective bleed rates immediately after volume step
    const nextPressureScale = Math.pow(Math.max(0.1, phys.bloodFraction), 1.5);
    phys.bleedRateMlPerSec = baseBleedMlPerSec * nextPressureScale;
    for (const r of ANATOMICAL_REGIONS) {
      const reg = phys.regions[r];
      if (!reg.prosthetic) {
        reg.bleedRateMlPerSec =
          (reg.arterialBleedRateMlPerSec + reg.venousBleedRateMlPerSec) * nextPressureScale;
      }
    }

    if (!phys.criticalBleedEmitted && phys.bloodFraction < HEMODYNAMIC_SEVERE_FRACTION) {
      phys.criticalBleedEmitted = true;
      criticalBleedTriggered = true;
    }
    if (!phys.hemorrhagicCollapse && phys.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION) {
      phys.hemorrhagicCollapse = true;
      collapsedNow = true;
    }
  }

  // 2. Acute CNS Shock, Concussion & Visceral Shock decay
  if (!phys.cnsKnockout && phys.cnsShock > 0) {
    const decayRate = phys.cnsShock > 0.5 ? 0.23 : 0.34;
    phys.cnsShock = Math.max(0, phys.cnsShock - decayRate * dt);
  }
  if (phys.concussionTimer > 0) {
    phys.concussionTimer = Math.max(0, phys.concussionTimer - dt);
  }
  if (phys.visceralKnockdownTimer > 0) {
    phys.visceralKnockdownTimer = Math.max(0, phys.visceralKnockdownTimer - dt);
  }
  if (phys.visceralShock > 0) {
    const vDecay = phys.visceralKnockdownTimer > 0 ? 0.08 : 0.22;
    phys.visceralShock = Math.max(0, phys.visceralShock - vDecay * dt);
  }

  // 3. Slow Catecholamine stress evolution (-0.015/s decay, elevated under ATLS Class II+ shock)
  const hypovolemicStress = phys.bloodFraction < HEMODYNAMIC_STRESS_FRACTION ? 0.06 : 0;
  const bleedingStress = phys.bleedRateMlPerSec > 25 * volScale ? 0.035 : 0;
  if (context.inDanger || context.isAttacking || bleedingStress > 0 || hypovolemicStress > 0) {
    const riseRate =
      (context.inDanger ? 0.055 : 0) +
      (context.isAttacking ? 0.025 : 0) +
      bleedingStress +
      hypovolemicStress;
    phys.stress = clamp(phys.stress + riseRate * dt, 0, 1);
  } else {
    phys.stress = clamp(phys.stress - 0.015 * dt, 0, 1);
  }

  syncDerivedPhysiologyFlags(phys);

  return { criticalBleedTriggered, collapsedNow };
}

export function summarizeWounds(
  phys: PhysiologyState,
  eraMedicalTech: EraMedicalTech = 'premodern',
): WoundSummary {
  const fractures: AnatomicalRegion[] = [];
  const disabledLimbs: AnatomicalRegion[] = [];
  let healingDays = 0;
  let sepsisSurvival = 1.0;

  const isModern = eraMedicalTech === 'modern';

  for (const r of ANATOMICAL_REGIONS) {
    const st = phys.regions[r];
    if (st.prosthetic) continue;
    if (st.fractured) {
      fractures.push(r);
      disabledLimbs.push(r);
      if (r === 'legL' || r === 'legR') {
        healingDays += 63;
      } else if (r === 'armL' || r === 'armR' || r === 'head' || r === 'abdomen') {
        healingDays += 56;
      } else {
        // clavicleL, clavicleR, chest ribs
        healingDays += 38;
      }
      if (st.hasOpenWound) {
        sepsisSurvival *= 1 - (isModern ? 0.05 : 0.48);
      }
    } else if (st.integrity < 0.42 || st.softTissueIntegrity < 0.5) {
      disabledLimbs.push(r);
      healingDays += 18;
    } else if (st.integrity < 0.78 || st.hasOpenWound) {
      healingDays += 8;
    }

    if (st.hasOpenWound && !st.fractured) {
      let regionSepsis = 0;
      if (r === 'abdomen') {
        regionSepsis = isModern ? 0.06 : 0.58;
      } else if (r === 'chest') {
        regionSepsis = isModern ? 0.05 : 0.45;
      } else if (st.softTissueIntegrity < 0.6) {
        regionSepsis = isModern ? 0.025 : 0.22;
      } else {
        regionSepsis = isModern ? 0.012 : 0.12;
      }
      sepsisSurvival *= 1 - regionSepsis;
    }
  }

  if (phys.lacerationCount > 0 && healingDays < 6) {
    healingDays += phys.lacerationCount * 7;
  }

  const bloodLostFraction = clamp(1 - phys.bloodFraction, 0, 1);
  const bloodLostMl = Math.max(0, phys.maxBloodVolumeMl - phys.bloodVolumeMl);
  if (bloodLostFraction > 0.15) {
    healingDays += Math.round(bloodLostFraction * 24);
  }
  if (phys.cnsKnockout || phys.cnsShock >= CNS_KNOCKOUT_THRESHOLD) {
    healingDays += 21;
  } else if (phys.peakHeadG >= 45 || phys.concussionTimer > 0.05) {
    healingDays += phys.peakHeadG >= 75 ? 14 : 7;
  }

  const sepsisRisk = clamp(1 - sepsisSurvival, 0, 1);
  const volScale = phys.maxBloodVolumeMl / 5250;
  const normArterialMlS = phys.arterialBleedRateMlPerSec / Math.max(0.4, volScale);
  let exsanguinationRisk = 0;
  if (phys.bloodFraction < HEMORRHAGIC_DEATH_FRACTION) {
    exsanguinationRisk = 1.0;
  } else {
    if (normArterialMlS > 20) {
      exsanguinationRisk = Math.max(
        exsanguinationRisk,
        clamp(0.42 + (normArterialMlS - 20) * 0.011, 0.42, 0.99),
      );
    }
    if (phys.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION) {
      exsanguinationRisk = Math.max(
        exsanguinationRisk,
        clamp(0.55 + (HEMORRHAGIC_COLLAPSE_FRACTION - phys.bloodFraction) * 3.5, 0.55, 0.99),
      );
    }
  }
  const projectedMortalityRisk = clamp(
    1 - (1 - exsanguinationRisk) * (1 - sepsisRisk * 0.85),
    0,
    1,
  );

  const incapacitationReason = resolveIncapacitationReason(phys);
  const fatal =
    phys.hemorrhagicCollapse ||
    phys.bloodFraction < HEMORRHAGIC_DEATH_FRACTION ||
    (phys.structuralCollapse &&
      (phys.regions.head.fractured || phys.regions.chest.fractured)) ||
    projectedMortalityRisk >= 0.85;

  return {
    fractures,
    lacerationCount: phys.lacerationCount,
    bloodLostMl: Math.round(bloodLostMl),
    bloodLostFraction,
    peakHeadG: Number(phys.peakHeadG.toFixed(1)),
    disabledLimbs,
    estimatedHealingDays: healingDays,
    sepsisRisk: Number(sepsisRisk.toFixed(3)),
    projectedMortalityRisk: Number(projectedMortalityRisk.toFixed(3)),
    fatal,
    incapacitationReason,
  };
}

export function toPhysiologyObservation(phys: PhysiologyState): PhysiologyObservation {
  const regionIntegrity = {} as Record<AnatomicalRegion, number>;
  const regionFractured = {} as Record<AnatomicalRegion, boolean>;
  for (const r of ANATOMICAL_REGIONS) {
    regionIntegrity[r] = phys.regions[r].integrity;
    regionFractured[r] = phys.regions[r].fractured;
  }
  return {
    armRIntegrity: phys.regions.armR.integrity,
    armLIntegrity: phys.regions.armL.integrity,
    minLegIntegrity: Math.min(phys.regions.legL.integrity, phys.regions.legR.integrity),
    bloodFraction: phys.bloodFraction,
    bleedRateMlPerSec: phys.bleedRateMlPerSec,
    cnsShock: phys.cnsShock,
    consciousness: phys.consciousness,
    stress: phys.stress,
    concussed: clamp(Math.max(phys.cnsShock, phys.concussionTimer / 2.2), 0, 1),
    regionIntegrity,
    regionFractured,
    visceralShock: phys.visceralShock,
  };
}

export function toPhysiologySnapshot(phys: PhysiologyState): PhysiologySnapshot {
  const adrenaline = computeAdrenalineModifiers(phys);
  const regionsCopy = {} as Record<AnatomicalRegion, LimbPhysiologyState>;
  for (const r of ANATOMICAL_REGIONS) {
    regionsCopy[r] = { ...phys.regions[r] };
  }
  return {
    regions: regionsCopy,
    bloodVolumeMl: Math.round(phys.bloodVolumeMl),
    maxBloodVolumeMl: Math.round(phys.maxBloodVolumeMl),
    bloodFraction: phys.bloodFraction,
    bleedRateMlPerSec: Number(phys.bleedRateMlPerSec.toFixed(1)),
    arterialBleedRateMlPerSec: Number(phys.arterialBleedRateMlPerSec.toFixed(1)),
    venousBleedRateMlPerSec: Number(phys.venousBleedRateMlPerSec.toFixed(1)),
    totalBloodLostMl: Math.round(phys.totalBloodLostMl),
    cnsShock: phys.cnsShock,
    peakHeadG: Number(phys.peakHeadG.toFixed(1)),
    lastHeadG: Number(phys.lastHeadG.toFixed(1)),
    lastHeadRotAccelRadS2: Math.round(phys.lastHeadRotAccelRadS2),
    consciousness: phys.consciousness,
    stress: phys.stress,
    composure: phys.composure,
    concussionTimer: phys.concussionTimer,
    visceralShock: phys.visceralShock,
    visceralKnockdownTimer: phys.visceralKnockdownTimer,
    hemorrhagicCollapse: phys.hemorrhagicCollapse,
    cnsKnockout: phys.cnsKnockout,
    structuralCollapse: phys.structuralCollapse,
    incapacitationReason: phys.incapacitationReason,
    adrenalineState: adrenaline.state,
  };
}
