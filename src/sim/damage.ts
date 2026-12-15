// Pure physics-based impact severity, edge alignment, thrust, blunt, armor zone,
// and real head G-force / rotational acceleration CNS shock evaluator.
// ZERO arcade HP subtraction: impact severity feeds localized tissue integrity, fractures,
// vital arterial bleeding, and head linear/rotational CNS shock.

import { dotVec3, lenVec3, normalizeVec3, rotateVec3ByQuat } from './math';
import {
  applyTraumaToPhysiology,
  computeHeadShockFromImpact,
  type PhysiologyState,
  type TraumaOutcome,
} from './physiology';
import type { BodyPartName, HitType, Quat, Ruleset, Vec3 } from './types';

export interface BladeHitInput {
  weaponRotation: Quat;
  weaponVelocityAtContact: Vec3;
  targetVelocityAtContact: Vec3;
  contactNormal: Vec3;
  contactImpulse: number;
  isBladed: boolean;
  isSpearhead?: boolean;
  isMaceHead?: boolean;
  armorPenetration?: number;
  isShaft?: boolean;
  bodyPart: BodyPartName;
  partDamageMultiplier: number;
  armorRating: number;
  ruleset: Ruleset;
  boneFragility?: number;
  headMassKg?: number;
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

// Local blade axes: +Y = blade length axis, +Z = true edge normal
export const BLADE_LOCAL_LENGTH_AXIS: Vec3 = { x: 0, y: 1, z: 0 };
export const BLADE_LOCAL_EDGE_NORMAL: Vec3 = { x: 0, y: 0, z: 1 };

export const MIN_CUT_SPEED = 3.2; // m/s
export const MIN_EDGE_ALIGNMENT = 0.65;
export const MIN_THRUST_SPEED = 2.6; // m/s
export const MIN_THRUST_ALIGNMENT = 0.65;
export const MIN_BLUNT_SPEED = 2.4; // m/s

const UPPER_BODY_PARTS: ReadonlySet<BodyPartName> = new Set([
  'head',
  'torso',
  'upperArmL',
  'upperArmR',
]);

function attachHeadKinematics(
  input: BladeHitInput,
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
    armorRating: input.armorRating,
    boneFragility: input.boneFragility ?? 1.0,
    isMaceHead: input.isMaceHead,
    headMassKg: input.headMassKg,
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
  const velDir = normalizeVec3(relVel);

  const worldBladeAxis = normalizeVec3(
    rotateVec3ByQuat(BLADE_LOCAL_LENGTH_AXIS, input.weaponRotation),
  );
  const worldEdgeNormal = normalizeVec3(
    rotateVec3ByQuat(BLADE_LOCAL_EDGE_NORMAL, input.weaponRotation),
  );

  // Exact edge alignment: dot(normalize(relativeImpactVel), worldEdgeNormal)
  const edgeAlignment = dotVec3(velDir, worldEdgeNormal);
  // Axial thrust alignment along +Y blade length
  const axialAlignment = dotVec3(velDir, worldBladeAxis);

  const upperBodyBlocked =
    input.ruleset.upperBodyOnly && !UPPER_BODY_PARTS.has(input.bodyPart);

  // 1. Bladed Weapons & Spearheads (Cuts, Thrusts, Flat Slaps, Armor Deflections)
  if (input.isBladed && !input.isShaft) {
    const thrustSpeedThresh = input.isSpearhead ? 2.1 : MIN_THRUST_SPEED;
    const thrustAlignThresh = input.isSpearhead ? 0.55 : MIN_THRUST_ALIGNMENT;
    // Check Thrust first when blade/spearhead motion is strongly axial along +Y
    if (
      impactSpeed > thrustSpeedThresh &&
      axialAlignment > thrustAlignThresh &&
      (input.isSpearhead || axialAlignment >= edgeAlignment)
    ) {
      if (input.armorRating >= 0.7) {
        const bluntBleed =
          input.contactImpulse > 8 ? Math.min(6, input.contactImpulse * 0.25) : 0;
        return attachHeadKinematics(input, {
          hitType: 'ARMOR_DEFLECT',
          damage: bluntBleed,
          staggerDuration: bluntBleed > 2 ? 0.22 : 0.08,
          staggerStiffnessFactor: 0.75,
          impactSpeed,
          edgeAlignment,
          axialAlignment,
          impulse: input.contactImpulse,
          label: `ARMOR DEFLECT (${Math.round(input.armorRating * 100)}% plate)`,
          heavy: false,
          isScoringHit: false,
        });
      }

      const spearThrustMultiplier = input.isSpearhead ? 1.42 : 1.0;
      const rawThrust =
        (16 + (impactSpeed - thrustSpeedThresh) * 5.2) *
        axialAlignment *
        spearThrustMultiplier *
        input.partDamageMultiplier *
        input.ruleset.thrustLethality *
        (1 - input.armorRating * 0.55);

      const damage = Math.max(4, Math.min(92, rawThrust));
      const heavy = damage >= 24;
      return attachHeadKinematics(input, {
        hitType: 'THRUST',
        damage,
        staggerDuration: heavy ? 0.58 : 0.3,
        staggerStiffnessFactor: heavy ? 0.3 : 0.58,
        impactSpeed,
        edgeAlignment,
        axialAlignment,
        impulse: input.contactImpulse,
        label: `${input.isSpearhead ? 'SPEAR THRUST' : 'THRUST'} ${Math.round(axialAlignment * 100)}% axial | ${impactSpeed.toFixed(1)} m/s`,
        heavy,
        isScoringHit: !upperBodyBlocked && damage >= 12,
      });
    }

    // Check Edge-Aligned Cut
    if (impactSpeed > MIN_CUT_SPEED && edgeAlignment > MIN_EDGE_ALIGNMENT) {
      if (input.armorRating >= 0.7) {
        // Plate armor turns away slashes; high-impulse concussive shock still transfers to helmet/head
        const concussive =
          input.contactImpulse > 12 ? Math.min(12, (input.contactImpulse - 10) * 0.8) : 0;
        return attachHeadKinematics(input, {
          hitType: 'ARMOR_DEFLECT',
          damage: concussive,
          staggerDuration: concussive > 4 ? 0.35 : 0.12,
          staggerStiffnessFactor: concussive > 4 ? 0.55 : 0.82,
          impactSpeed,
          edgeAlignment,
          axialAlignment,
          impulse: input.contactImpulse,
          label: `ARMOR DEFLECT | ${impactSpeed.toFixed(1)} m/s`,
          heavy: false,
          isScoringHit: false,
        });
      }

      const alignmentQuality = (edgeAlignment - MIN_EDGE_ALIGNMENT) / (1 - MIN_EDGE_ALIGNMENT);
      const rawCut =
        (18 + (impactSpeed - MIN_CUT_SPEED) * 4.8) *
        (0.75 + 0.55 * alignmentQuality) *
        input.partDamageMultiplier *
        input.ruleset.cutLethality *
        (1 - input.armorRating * 0.7);

      const damage = Math.max(5, Math.min(90, rawCut));
      const heavy = damage >= 25;
      return attachHeadKinematics(input, {
        hitType: 'CUT',
        damage,
        staggerDuration: heavy ? 0.58 : 0.32,
        staggerStiffnessFactor: heavy ? 0.3 : 0.58,
        impactSpeed,
        edgeAlignment,
        axialAlignment,
        impulse: input.contactImpulse,
        label: `CUT ${Math.round(edgeAlignment * 100)}% edge | ${impactSpeed.toFixed(1)} m/s`,
        heavy,
        isScoringHit: !upperBodyBlocked && damage >= 12,
      });
    }

    // Flat slap or glancing blow -> near-zero impact severity
    if (impactSpeed > 1.8) {
      const slapDmg = input.contactImpulse > 14 ? 1.5 : 0;
      return attachHeadKinematics(input, {
        hitType: 'FLAT_SLAP',
        damage: slapDmg,
        staggerDuration: 0.1,
        staggerStiffnessFactor: 0.85,
        impactSpeed,
        edgeAlignment,
        axialAlignment,
        impulse: input.contactImpulse,
        label: `FLAT SLAP · ${Math.max(0, Math.round(edgeAlignment * 100))}% edge`,
        heavy: false,
        isScoringHit: false,
      });
    }

    return attachHeadKinematics(input, {
      hitType: 'FLAT_SLAP',
      damage: 0,
      staggerDuration: 0,
      staggerStiffnessFactor: 1,
      impactSpeed,
      edgeAlignment,
      axialAlignment,
      impulse: input.contactImpulse,
      label: 'LIGHT CONTACT',
      heavy: false,
      isScoringHit: false,
    });
  }

  // 2. Heavy Flanged War Mace: high blunt armor penetration & crushing head G-force through plate!
  if (input.isMaceHead) {
    const effectiveImpulse = Math.max(input.contactImpulse, impactSpeed * 2.35);
    if (impactSpeed < 1.9 && effectiveImpulse < 4.5) {
      return attachHeadKinematics(input, {
        hitType: 'BLUNT',
        damage: 0,
        staggerDuration: 0,
        staggerStiffnessFactor: 1,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse: effectiveImpulse,
        label: 'GRAZE',
        heavy: false,
        isScoringHit: false,
      });
    }

    const penetration = Math.max(0, Math.min(1, input.armorPenetration ?? 0.84));
    const effectiveArmor = input.armorRating * (1 - penetration);
    const armorMitigation = 1 - effectiveArmor;
    const rawMace =
      (11 + Math.max(0, impactSpeed - 1.9) * 5.2 + effectiveImpulse * 0.68) *
      input.partDamageMultiplier *
      input.ruleset.bluntLethality *
      armorMitigation;

    const damage = upperBodyBlocked
      ? Math.min(6, rawMace * 0.3)
      : Math.max(5, Math.min(68, rawMace));
    const heavy = damage >= 18 || impactSpeed >= 5.2 || effectiveImpulse >= 12.0;

    return attachHeadKinematics(input, {
      hitType: 'BLUNT',
      damage,
      staggerDuration: heavy ? 0.58 : 0.34,
      staggerStiffnessFactor: heavy ? 0.28 : 0.46,
      impactSpeed,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: effectiveImpulse,
      label: `MACE CRUSH ${effectiveImpulse.toFixed(1)} N·s | ${impactSpeed.toFixed(1)} m/s`,
      heavy,
      isScoringHit: !upperBodyBlocked && damage >= 11,
    });
  }

  // 3. Unarmed / Blunt Impact (Boxing gloves, shield bash, pommel shove, wooden shaft)
  const effectiveImpulse = Math.max(input.contactImpulse, impactSpeed * 2.2);
  if (impactSpeed < MIN_BLUNT_SPEED && effectiveImpulse < 5.5) {
    return attachHeadKinematics(input, {
      hitType: 'BLUNT',
      damage: 0,
      staggerDuration: 0,
      staggerStiffnessFactor: 1,
      impactSpeed,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: effectiveImpulse,
      label: 'GRAZE',
      heavy: false,
      isScoringHit: false,
    });
  }

  const armorMitigation = 1 - input.armorRating * 0.45;
  const shaftFactor = input.isShaft ? 0.45 : 1.0;
  const rawBlunt =
    (6 + Math.max(0, impactSpeed - MIN_BLUNT_SPEED) * 3.1 + effectiveImpulse * 0.42) *
    input.partDamageMultiplier *
    input.ruleset.bluntLethality *
    armorMitigation *
    shaftFactor;

  const damage = upperBodyBlocked
    ? Math.min(4, rawBlunt * 0.25)
    : input.isShaft
      ? Math.max(1.5, Math.min(18, rawBlunt))
      : Math.max(3, Math.min(55, rawBlunt));
  const heavy = !input.isShaft && (damage >= 18 || effectiveImpulse >= 16);

  return attachHeadKinematics(input, {
    hitType: 'BLUNT',
    damage,
    staggerDuration: heavy ? 0.52 : input.isShaft ? 0.14 : 0.24,
    staggerStiffnessFactor: heavy ? 0.35 : input.isShaft ? 0.8 : 0.65,
    impactSpeed,
    edgeAlignment: 0,
    axialAlignment: 0,
    impulse: effectiveImpulse,
    label: input.isShaft
      ? `SHAFT STRIKE ${effectiveImpulse.toFixed(1)} N·s | ${impactSpeed.toFixed(1)} m/s`
      : `IMPACT ${effectiveImpulse.toFixed(1)} N·s | ${impactSpeed.toFixed(1)} m/s`,
    heavy,
    isScoringHit: !input.isShaft && !upperBodyBlocked && damage >= 9,
  });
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
    armorRating: number;
    boneFragility: number;
    isMaceHead?: boolean;
    isSpearhead?: boolean;
    headG?: number;
    headRotAccelRadS2?: number;
    cnsShockDelta?: number;
    headMassKg?: number;
  },
): TraumaOutcome {
  return applyTraumaToPhysiology(phys, params);
}
