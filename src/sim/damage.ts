// Pure physics-based impact energy (E_k Joules), double-edged false-edge & draw-cut evaluation,
// flat-steel blunt trauma, 3-channel material armor mechanics, and head G-force / rotational CNS shock.
// ZERO arcade HP subtraction: impact severity feeds localized tissue integrity, fractures,
// vital arterial bleeding, and head linear/rotational CNS shock.

import { armorMaterialToScalar, armorScalarToMaterial } from './armor';
import { clamp, dotVec3, lenVec3, normalizeVec3, rotateVec3ByQuat } from './math';
import {
  applyTraumaToPhysiology,
  computeHeadShockFromImpact,
  type PhysiologyState,
  type TraumaOutcome,
} from './physiology';
import type {
  ArmorMaterialProfile,
  BodyPartName,
  HitType,
  Quat,
  Ruleset,
  Vec3,
} from './types';

export interface BladeHitInput {
  weaponRotation: Quat;
  weaponVelocityAtContact: Vec3;
  targetVelocityAtContact: Vec3;
  contactNormal: Vec3;
  contactImpulse: number;
  isBladed: boolean;
  isDoubleEdged?: boolean;
  isSpearhead?: boolean;
  isMaceHead?: boolean;
  armorPenetration?: number;
  isShaft?: boolean;
  isTrainingSteel?: boolean;
  weaponEffectiveMassKg?: number;
  bodyPart: BodyPartName;
  partDamageMultiplier: number;
  armorRating: number;
  armorMaterial?: ArmorMaterialProfile;
  ruleset: Ruleset;
  boneFragility?: number;
  headMassKg?: number;
  contactPoint?: Vec3;
  headCenterPos?: Vec3;
  impulseVector?: Vec3;
  isPaddedGlove?: boolean;
  isBareFist?: boolean;
}

export interface HitEvaluationResult {
  hitType: HitType;
  /** Physical kinetic impact severity / trauma energy score (NEVER subtracted from an HP pool!) */
  damage: number;
  staggerDuration: number;
  staggerStiffnessFactor: number;
  impactSpeed: number;
  edgeAlignment: number;
  axialAlignment: number;
  impulse: number;
  /** Real effective kinetic + slice impact energy in Joules (E_k) */
  impactEnergyJ: number;
  /** Linear head acceleration in G-forces (non-zero on head strikes, including through plate helmets) */
  headG: number;
  /** Rotational head angular acceleration in rad/s^2 */
  headRotAccelRadS2: number;
  /** Acute CNS shock increment in [0..1] */
  cnsShockDelta: number;
  label: string;
  heavy: boolean;
  isScoringHit: boolean;
}

// Local blade axes: +Y = blade length axis, +Z = true edge normal, +X = flat side normal
export const BLADE_LOCAL_LENGTH_AXIS: Vec3 = { x: 0, y: 1, z: 0 };
export const BLADE_LOCAL_EDGE_NORMAL: Vec3 = { x: 0, y: 0, z: 1 };
export const BLADE_LOCAL_FLAT_NORMAL: Vec3 = { x: 1, y: 0, z: 0 };

export const MIN_CUT_SPEED = 3.2; // m/s (baseline chop reference; draw-cuts cut cleanly at lower inward speed)
export const MIN_EDGE_ALIGNMENT = 0.65;
export const MIN_THRUST_SPEED = 2.6; // m/s
export const MIN_THRUST_ALIGNMENT = 0.65;
export const MIN_BLUNT_SPEED = 2.4; // m/s

const UPPER_BODY_PARTS: ReadonlySet<BodyPartName> = new Set([
  'head',
  'chest',
  'abdomen',
  'clavicleL',
  'clavicleR',
  'upperArmL',
  'upperArmR',
]);

function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function resolveArmorMaterial(input: BladeHitInput): ArmorMaterialProfile {
  if (input.armorMaterial) {
    return input.armorMaterial;
  }
  const rulesetMat = input.ruleset?.armorMaterialMap?.[input.bodyPart];
  if (
    rulesetMat &&
    Math.abs(input.armorRating - armorMaterialToScalar(rulesetMat)) < 0.15
  ) {
    return rulesetMat;
  }
  return armorScalarToMaterial(input.armorRating);
}

function attachHeadKinematics(
  input: BladeHitInput,
  effectivePadding: number,
  base: Omit<HitEvaluationResult, 'headG' | 'headRotAccelRadS2' | 'cnsShockDelta'>,
): HitEvaluationResult {
  if (input.bodyPart !== 'head') {
    return {
      ...base,
      headG: 0,
      headRotAccelRadS2: 0,
      cnsShockDelta: 0,
    };
  }
  const kin = computeHeadShockFromImpact({
    hitType: base.hitType,
    impactSpeed: base.impactSpeed,
    impulse: base.impulse,
    damage: base.damage,
    armorRating: effectivePadding,
    armorMaterial: input.armorMaterial,
    boneFragility: input.boneFragility ?? 1.0,
    isMaceHead: input.isMaceHead,
    isPaddedGlove: input.isPaddedGlove,
    isBareFist: input.isBareFist,
    headMassKg: input.headMassKg,
    contactPoint: input.contactPoint,
    headCenterPos: input.headCenterPos,
    impulseVector: input.impulseVector,
  });
  return {
    ...base,
    headG: kin.headG,
    headRotAccelRadS2: kin.headRotAccelRadS2,
    cnsShockDelta: kin.cnsShockDelta,
  };
}

export function evaluateCombatHit(input: BladeHitInput): HitEvaluationResult {
  const relVel: Vec3 = {
    x: input.weaponVelocityAtContact.x - input.targetVelocityAtContact.x,
    y: input.weaponVelocityAtContact.y - input.targetVelocityAtContact.y,
    z: input.weaponVelocityAtContact.z - input.targetVelocityAtContact.z,
  };
  const impactSpeed = lenVec3(relVel);
  const velDir = impactSpeed > 1e-5 ? normalizeVec3(relVel) : { x: 0, y: 0, z: 0 };

  const hasNormal = lenVec3(input.contactNormal) > 1e-4;
  // contactNormal points outward from struck target toward incoming weapon
  const outNormal = hasNormal
    ? normalizeVec3(input.contactNormal)
    : { x: -velDir.x, y: -velDir.y, z: -velDir.z };
  const inwardSpeed = Math.max(
    0,
    -(relVel.x * outNormal.x + relVel.y * outNormal.y + relVel.z * outNormal.z),
  );

  const worldBladeAxis = normalizeVec3(
    rotateVec3ByQuat(BLADE_LOCAL_LENGTH_AXIS, input.weaponRotation),
  );
  const worldEdgeNormal = normalizeVec3(
    rotateVec3ByQuat(BLADE_LOCAL_EDGE_NORMAL, input.weaponRotation),
  );
  const worldFlatNormal = normalizeVec3(
    rotateVec3ByQuat(BLADE_LOCAL_FLAT_NORMAL, input.weaponRotation),
  );

  // Decompose velocity in blade cross-section (+Z true edge vs +X flat) & along +Y blade axis (draw-cut / thrust)
  const sliceSpeed = Math.abs(dotVec3(relVel, worldBladeAxis));
  const axialAlignment = impactSpeed > 1e-4 ? dotVec3(velDir, worldBladeAxis) : 0;
  const bladeNormalDot = Math.abs(dotVec3(worldBladeAxis, outNormal));

  const velOnEdge = dotVec3(relVel, worldEdgeNormal);
  const velOnFlat = dotVec3(relVel, worldFlatNormal);
  const perpSpeed = Math.hypot(velOnEdge, velOnFlat);
  const signedEdgeAlign = perpSpeed > 1e-4 ? velOnEdge / perpSpeed : 0;
  const isDoubleEdged = input.isDoubleEdged ?? true;
  const effectiveEdgeAlign = isDoubleEdged
    ? Math.abs(signedEdgeAlign)
    : signedEdgeAlign;

  const mat = resolveArmorMaterial(input);
  const headPaddingScalar = clamp(
    mat.paddingFactor * 0.85 + mat.bluntResist * 0.15,
    0,
    0.95,
  );
  const upperBodyBlocked =
    input.ruleset.upperBodyOnly && !UPPER_BODY_PARTS.has(input.bodyPart);

  // Effective kinetic mass at contact (weapon inertia + committed hand/arm behind the strike)
  const mEff = Math.max(
    0.25,
    input.weaponEffectiveMassKg ??
      (input.isMaceHead
        ? 1.65
        : input.isSpearhead
          ? 1.45
          : input.isBladed
            ? 1.25
            : input.isShaft
              ? 0.95
              : 1.6),
  );
  const inwardEnergyJ = 0.5 * mEff * inwardSpeed * inwardSpeed;

  const isDrawCutEligible =
    input.isBladed &&
    !input.isShaft &&
    !input.isTrainingSteel &&
    perpSpeed >= 0.15 &&
    effectiveEdgeAlign > MIN_EDGE_ALIGNMENT &&
    sliceSpeed >= 1.2 &&
    (inwardSpeed > 0.5 || input.contactImpulse > 1.2);
  const sliceEnergyJ = isDrawCutEligible
    ? 0.5 *
      mEff *
      sliceSpeed *
      sliceSpeed *
      0.85 *
      clamp(0.45 + inwardSpeed * 0.45 + input.contactImpulse * 0.18, 0.35, 1.25)
    : 0;
  const impactEnergyJ = inwardEnergyJ + sliceEnergyJ;

  // 1. Bladed Weapons & Spearheads (Axial Thrusts, True/False-Edge Cuts, Draw-Cuts & Blunt Flat Strikes)
  if (input.isBladed && !input.isShaft && !input.isTrainingSteel) {
    const thrustAlignThresh = input.isSpearhead ? 0.58 : 0.72;
    const isThrustPose =
      axialAlignment >= thrustAlignThresh &&
      bladeNormalDot >= 0.45 &&
      inwardSpeed >= 1.2;

    if (isThrustPose) {
      const yieldRamp = smoothstep(4.0, 20.0, inwardEnergyJ);
      const spearMult = input.isSpearhead ? 1.18 : 1.0;
      const rawThrust =
        yieldRamp *
        (6.5 + 3.4 * Math.pow(Math.max(0, inwardEnergyJ - 3.5), 0.72)) *
        spearMult *
        input.partDamageMultiplier;
      const thrustTransmission = Math.pow(Math.max(0, 1 - mat.thrustResist), 1.35);
      const damage = Math.min(95, rawThrust * thrustTransmission);

      if (mat.thrustResist >= 0.78 && damage < 4.5) {
        return attachHeadKinematics(input, headPaddingScalar, {
          hitType: 'ARMOR_DEFLECT',
          damage: 0,
          staggerDuration: inwardEnergyJ > 35 ? 0.2 : 0.08,
          staggerStiffnessFactor: 0.78,
          impactSpeed,
          edgeAlignment: 0,
          axialAlignment,
          impulse: input.contactImpulse,
          impactEnergyJ: inwardEnergyJ,
          label: `ARMOR DEFLECT (${Math.round(mat.thrustResist * 100)}% thrust plate)`,
          heavy: false,
          isScoringHit: false,
        });
      }

      const heavy = damage >= 24;
      return attachHeadKinematics(input, headPaddingScalar, {
        hitType: 'THRUST',
        damage,
        staggerDuration: heavy ? 0.58 : damage > 4 ? 0.28 : 0.1,
        staggerStiffnessFactor: heavy ? 0.3 : 0.58,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment,
        impulse: input.contactImpulse,
        impactEnergyJ: inwardEnergyJ,
        label: `${input.isSpearhead ? 'SPEAR THRUST' : 'THRUST'} ${inwardEnergyJ.toFixed(0)} J | ${inwardSpeed.toFixed(1)} m/s`,
        heavy,
        isScoringHit: !upperBodyBlocked && damage >= 5.0,
      });
    }

    // Channel 2: Edge-aligned chop OR tangential draw-cut slicing (Schneiden)
    const canCutFromChop =
      perpSpeed >= 0.45 &&
      effectiveEdgeAlign > MIN_EDGE_ALIGNMENT &&
      inwardSpeed >= 1.2 &&
      axialAlignment < 0.78;
    if (canCutFromChop || isDrawCutEligible) {
      const alignFactor = smoothstep(0.6, 0.95, effectiveEdgeAlign);
      const yieldRamp = smoothstep(3.0, 18.0, impactEnergyJ);
      const rawCut =
        yieldRamp *
        alignFactor *
        (6.0 + 3.1 * Math.pow(Math.max(0, impactEnergyJ - 2.5), 0.72)) *
        input.partDamageMultiplier;
      const cutTransmission = Math.pow(Math.max(0, 1 - mat.cutResist), 1.25);
      const damage = Math.min(95, rawCut * cutTransmission);

      if (mat.cutResist >= 0.9 && mat.rigidity >= 0.75 && damage < 3.5) {
        return attachHeadKinematics(input, headPaddingScalar, {
          hitType: 'ARMOR_DEFLECT',
          damage: 0,
          staggerDuration: impactEnergyJ > 35 ? 0.24 : 0.1,
          staggerStiffnessFactor: 0.76,
          impactSpeed,
          edgeAlignment: effectiveEdgeAlign,
          axialAlignment,
          impulse: input.contactImpulse,
          impactEnergyJ,
          label: `ARMOR DEFLECT | ${impactEnergyJ.toFixed(0)} J`,
          heavy: false,
          isScoringHit: false,
        });
      }

      const heavy = damage >= 25;
      const cutKind =
        inwardSpeed < 2.2 && sliceSpeed >= 1.8
          ? 'DRAW-CUT'
          : signedEdgeAlign < -MIN_EDGE_ALIGNMENT
            ? 'FALSE-EDGE CUT'
            : 'CUT';

      return attachHeadKinematics(input, headPaddingScalar, {
        hitType: 'CUT',
        damage,
        staggerDuration: heavy ? 0.58 : damage > 4 ? 0.3 : 0.12,
        staggerStiffnessFactor: heavy ? 0.3 : 0.58,
        impactSpeed,
        edgeAlignment: effectiveEdgeAlign,
        axialAlignment,
        impulse: input.contactImpulse,
        impactEnergyJ,
        label: `${cutKind} ${Math.round(effectiveEdgeAlign * 100)}% edge | ${impactEnergyJ.toFixed(0)} J`,
        heavy,
        isScoringHit: !upperBodyBlocked && damage >= 4.5,
      });
    }

    // Channel 3: Flat-of-the-blade steel impact (0 cutting/bleed trauma, genuine blunt E_k shock!)
    if (inwardSpeed >= 1.2) {
      const flatEnergyJ = inwardEnergyJ * 0.62;
      const yieldRamp = smoothstep(10.0, 38.0, flatEnergyJ);
      const bluntTransmission = (1 - mat.bluntResist) * (1 - mat.paddingFactor * 0.35);
      const damage = Math.min(
        42,
        yieldRamp *
          (4.5 + 1.45 * Math.pow(Math.max(0, flatEnergyJ - 8.0), 0.72)) *
          bluntTransmission *
          input.partDamageMultiplier,
      );
      const effectiveImpulse = Math.max(input.contactImpulse, inwardSpeed * mEff * 1.1);
      return attachHeadKinematics(input, headPaddingScalar, {
        hitType: 'FLAT_SLAP',
        damage,
        staggerDuration: damage >= 8 ? 0.28 : 0.12,
        staggerStiffnessFactor: damage >= 8 ? 0.58 : 0.82,
        impactSpeed,
        edgeAlignment: effectiveEdgeAlign,
        axialAlignment,
        impulse: effectiveImpulse,
        impactEnergyJ: flatEnergyJ,
        label: `FLAT STRIKE · ${damage.toFixed(1)} blunt (${flatEnergyJ.toFixed(0)} J)`,
        heavy: damage >= 14,
        isScoringHit: false,
      });
    }

    return attachHeadKinematics(input, headPaddingScalar, {
      hitType: 'FLAT_SLAP',
      damage: 0,
      staggerDuration: 0,
      staggerStiffnessFactor: 1,
      impactSpeed,
      edgeAlignment: effectiveEdgeAlign,
      axialAlignment,
      impulse: input.contactImpulse,
      impactEnergyJ,
      label: 'LIGHT CONTACT',
      heavy: false,
      isScoringHit: false,
    });
  }

  // 2. Blunt Trauma Channel (War Mace, Wooden Shaft, Bare Fists & Boxing Gloves)
  const effectiveImpulse = Math.max(
    input.contactImpulse,
    inwardSpeed * (input.isMaceHead ? 2.35 : 2.1),
  );
  if (inwardSpeed < 1.0 && effectiveImpulse < 3.5) {
    return attachHeadKinematics(input, headPaddingScalar, {
      hitType: 'BLUNT',
      damage: 0,
      staggerDuration: 0,
      staggerStiffnessFactor: 1,
      impactSpeed,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: effectiveImpulse,
      impactEnergyJ: inwardEnergyJ,
      label: 'GRAZE',
      heavy: false,
      isScoringHit: false,
    });
  }

  const yieldRamp = smoothstep(
    input.isMaceHead ? 10.0 : 12.0,
    input.isMaceHead ? 36.0 : 42.0,
    inwardEnergyJ,
  );
  const bluntTransmission = (1 - mat.bluntResist) * (1 - mat.paddingFactor * 0.35);
  const focusMult = input.isMaceHead
    ? 1.35
    : input.isShaft
      ? 0.72
      : input.isTrainingSteel
        ? 0.65
        : 0.82;
  const rawBlunt =
    yieldRamp *
    (6.0 + 1.85 * Math.pow(Math.max(0, inwardEnergyJ - 9.0), 0.76)) *
    focusMult *
    bluntTransmission *
    input.partDamageMultiplier;

  const damage = upperBodyBlocked
    ? Math.min(5, rawBlunt * 0.25)
    : input.isShaft
      ? Math.min(20, rawBlunt)
      : Math.min(68, rawBlunt);

  // Rigid plate still transfers strong balance/stagger disruption & helmet rotational G-shock against war maces
  const maceShockActive = Boolean(input.isMaceHead && inwardEnergyJ >= 20.0);
  const heavy =
    !input.isShaft && (damage >= 16 || maceShockActive || effectiveImpulse >= 12.0);
  const staggerDuration = input.isMaceHead
    ? maceShockActive
      ? clamp(0.45 + inwardEnergyJ * 0.006, 0.45, 0.85)
      : clamp(0.18 + inwardEnergyJ * 0.01, 0.18, 0.45)
    : heavy
      ? 0.5
      : input.isShaft
        ? 0.14
        : 0.22;
  const staggerStiffnessFactor = input.isMaceHead
    ? maceShockActive
      ? 0.25
      : 0.48
    : heavy
      ? 0.35
      : input.isShaft
        ? 0.8
        : 0.65;

  const baseEval = attachHeadKinematics(input, headPaddingScalar, {
    hitType: 'BLUNT',
    damage,
    staggerDuration,
    staggerStiffnessFactor,
    impactSpeed,
    edgeAlignment: 0,
    axialAlignment: 0,
    impulse: effectiveImpulse,
    impactEnergyJ: inwardEnergyJ,
    label: input.isMaceHead
      ? `MACE CRUSH ${inwardEnergyJ.toFixed(0)} J | ${inwardSpeed.toFixed(1)} m/s`
      : input.isShaft
        ? `SHAFT STRIKE ${inwardEnergyJ.toFixed(0)} J | ${inwardSpeed.toFixed(1)} m/s`
        : input.isTrainingSteel
          ? `FEDER HIT ${inwardEnergyJ.toFixed(0)} J | ${inwardSpeed.toFixed(1)} m/s`
          : `IMPACT ${inwardEnergyJ.toFixed(0)} J | ${inwardSpeed.toFixed(1)} m/s`,
    heavy,
    isScoringHit: false,
  });

  return {
    ...baseEval,
    isScoringHit:
      !input.isShaft &&
      !upperBodyBlocked &&
      ((input.isTrainingSteel ? damage >= 5.0 : damage >= 6.0) ||
        maceShockActive ||
        baseEval.headG >= 35),
  };
}

/**
 * Bridges a resolved physics hit into localized anatomical limb trauma, bone fractures,
 * real head linear/rotational CNS shock, and vital hemodynamic bleeding.
 */
export function evaluateHitPhysiologicalTrauma(
  phys: PhysiologyState,
  params: {
    bodyPart: BodyPartName;
    hitType: HitType;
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
    headG?: number;
    headRotAccelRadS2?: number;
    cnsShockDelta?: number;
    headMassKg?: number;
    contactPoint?: Vec3;
    headCenterPos?: Vec3;
    impulseVector?: Vec3;
  },
): TraumaOutcome {
  return applyTraumaToPhysiology(phys, params);
}
