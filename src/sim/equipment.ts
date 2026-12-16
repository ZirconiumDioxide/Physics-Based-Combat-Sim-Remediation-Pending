// Parametric weapon & gear factory with Compound Grip While Held (zero hilt flex),
// anti-tunneling thickened blade cores, selective own-CORE collision, two-handed compliant PD
// off-hand grips, 2.2m spears/polearms, flanged maces, steel bucklers, and physical disarms.

import type RAPIER from '@dimforge/rapier3d-compat';
import type { BioenergeticsState } from './bioenergetics';
import {
  type ColliderMeta,
  getFighterWeaponCollisionGroups,
  resolveFighterSlot,
} from './collisionGroups';
import { addVec3, clamp, crossVec3, dotVec3, lenVec3, normalizeVec3, rotateVec3ByQuat, subVec3 } from './math';
import type { MorphologyProfile } from './morphology';
import {
  isLeftArmFunctionalForGrip,
  type GripMode,
  type PhysiologyState,
} from './physiology';
import type { FighterId, Quat, TeamId, Vec3, WeaponPresetId, WeaponSpec } from './types';

export const WEAPON_SPECS: Record<WeaponPresetId, WeaponSpec> = {
  arming_sword: {
    id: 'arming_sword',
    label: 'Messer / Arming Sword',
    mass: 1.12,
    bladeLength: 0.78,
    bladeWidth: 0.048,
    bladeThickness: 0.012,
    hiltLength: 0.18,
    crossguardWidth: 0.22,
    centerOfMassY: 0.14,
    isBladed: true,
    isDoubleEdged: true,
    isTwoHanded: false,
    hasShield: false,
    optimalRange: 1.38,
  },
  longsword: {
    id: 'longsword',
    label: 'Two-Handed Longsword',
    mass: 1.5,
    bladeLength: 0.97,
    bladeWidth: 0.044,
    bladeThickness: 0.011,
    hiltLength: 0.28,
    crossguardWidth: 0.29,
    centerOfMassY: 0.16,
    isBladed: true,
    isDoubleEdged: true,
    isTwoHanded: true,
    offhandAnchorY: -0.2,
    offhandGripOffset: { x: 0, y: -0.2, z: 0 },
    hasShield: false,
    optimalRange: 1.65,
  },
  federschwert: {
    id: 'federschwert',
    label: 'Federschwert (Blunted 2H)',
    mass: 1.5,
    bladeLength: 0.97,
    bladeWidth: 0.044,
    bladeThickness: 0.011,
    hiltLength: 0.28,
    crossguardWidth: 0.29,
    centerOfMassY: 0.16,
    isBladed: false,
    isDoubleEdged: false,
    isTrainingSteel: true,
    isBluntWeapon: false,
    isTwoHanded: true,
    offhandAnchorY: -0.2,
    offhandGripOffset: { x: 0, y: -0.2, z: 0 },
    hasShield: false,
    optimalRange: 1.65,
  },
  spear: {
    id: 'spear',
    label: 'Spear / Polearm (2H)',
    mass: 1.8,
    bladeLength: 0.34,
    shaftLength: 1.86,
    spearheadLength: 0.34,
    bladeWidth: 0.056,
    bladeThickness: 0.014,
    hiltLength: 1.86,
    crossguardWidth: 0.06,
    centerOfMassY: 0.38,
    isBladed: true,
    isDoubleEdged: true,
    isTwoHanded: true,
    isPolearm: true,
    offhandAnchorY: 0.65,
    offhandGripOffset: { x: 0, y: 0.65, z: 0 },
    hasShield: false,
    optimalRange: 2.18,
  },
  sword_buckler: {
    id: 'sword_buckler',
    label: 'Sword & Buckler',
    mass: 1.1,
    bladeLength: 0.76,
    bladeWidth: 0.046,
    bladeThickness: 0.012,
    hiltLength: 0.18,
    crossguardWidth: 0.21,
    centerOfMassY: 0.13,
    isBladed: true,
    isDoubleEdged: true,
    isTwoHanded: false,
    hasShield: true,
    shieldRadius: 0.175, // 0.35 m diameter steel buckler
    shieldMass: 1.25,
    shieldArmorRating: 0.95,
    optimalRange: 1.34,
  },
  mace: {
    id: 'mace',
    label: 'Flanged War Mace',
    mass: 1.5,
    bladeLength: 0.52,
    bladeWidth: 0.09,
    bladeThickness: 0.09,
    hiltLength: 0.2,
    crossguardWidth: 0.055,
    centerOfMassY: 0.42,
    isBladed: false,
    isDoubleEdged: false,
    isBluntWeapon: true,
    armorPenetration: 0.28,
    isTwoHanded: false,
    hasShield: false,
    optimalRange: 1.24,
  },
  unarmed: {
    id: 'unarmed',
    label: 'Unarmed (Bare-Knuckle)',
    mass: 0,
    bladeLength: 0,
    bladeWidth: 0,
    bladeThickness: 0,
    hiltLength: 0,
    crossguardWidth: 0,
    centerOfMassY: 0,
    isBladed: false,
    isDoubleEdged: false,
    isPaddedGlove: false,
    isTwoHanded: false,
    hasShield: false,
    optimalRange: 0.72,
  },
  unarmed_bare: {
    id: 'unarmed_bare',
    label: 'Bare-Knuckle Fists',
    mass: 0,
    bladeLength: 0,
    bladeWidth: 0,
    bladeThickness: 0,
    hiltLength: 0,
    crossguardWidth: 0,
    centerOfMassY: 0,
    isBladed: false,
    isDoubleEdged: false,
    isPaddedGlove: false,
    isTwoHanded: false,
    hasShield: false,
    optimalRange: 0.72,
  },
  boxing_gloves: {
    id: 'boxing_gloves',
    label: 'Boxing Gloves (12 oz)',
    mass: 0.68,
    bladeLength: 0,
    bladeWidth: 0,
    bladeThickness: 0,
    hiltLength: 0,
    crossguardWidth: 0,
    centerOfMassY: 0,
    isBladed: false,
    isDoubleEdged: false,
    isPaddedGlove: true,
    isTwoHanded: false,
    hasShield: false,
    optimalRange: 0.78,
  },
};

export const WEAPON_LIST: WeaponSpec[] = Object.values(WEAPON_SPECS);

export function getWeaponSpec(id: WeaponPresetId): WeaponSpec {
  return WEAPON_SPECS[id];
}

export function isUnarmedPreset(id: WeaponPresetId): boolean {
  return id === 'unarmed' || id === 'unarmed_bare' || id === 'boxing_gloves';
}

export function isPaddedGlovePreset(id: WeaponPresetId): boolean {
  return id === 'boxing_gloves' || Boolean(WEAPON_SPECS[id]?.isPaddedGlove);
}

export function isHeldPrimaryWeapon(spec: WeaponSpec): boolean {
  return spec.isBladed || Boolean(spec.isBluntWeapon) || Boolean(spec.isTrainingSteel);
}

/**
 * Physical overall weapon length (meters) for loadout-scaled spawn separation & reach estimation.
 */
export function getWeaponTotalLength(spec: WeaponSpec): number {
  if (!isHeldPrimaryWeapon(spec)) return 0;
  if (spec.isPolearm) {
    return (spec.shaftLength ?? 1.86) + (spec.spearheadLength ?? 0.34);
  }
  return spec.bladeLength + spec.hiltLength;
}

/**
 * Computes weapon inertia demand relative to dominant-arm strength & height scale:
 *   oneHandRatio = (weapon.mass * weapon.length) / (muscleStrengthScale * heightScale)
 * Values < 1.05 allow effortless one-handed wielding of a standard two-handed sword
 * (e.g., an Ogre wielding a human longsword).
 */
export function computeWeaponOneHandRatio(
  spec: WeaponSpec,
  profile?: Partial<MorphologyProfile> | null,
): number {
  const length = getWeaponTotalLength(spec);
  const strength = Math.max(0.5, profile?.muscleStrengthScale ?? 1.0);
  const height = Math.max(0.6, profile?.heightScale ?? 1.0);
  return (spec.mass * length) / (strength * height);
}

/**
 * Strength-adaptive and health-aware two-handed grip decision:
 * - Always requires armL to be functional (!armL.fractured && armL.integrity > 0.35).
 * - Non-2H weapons stay 1H.
 * - Spear stays 2H by default (shaft leverage geometry) unless armL is disabled or gripMode='one_handed'.
 * - Longsword uses 1H effortlessly when oneHandRatio < 1.05 (unless gripMode='two_handed').
 */
export function shouldUseTwoHands(
  spec: WeaponSpec,
  profile?: Partial<MorphologyProfile> | null,
  physiology?: PhysiologyState | null,
  gripMode?: GripMode,
): boolean {
  if (!spec.isTwoHanded) return false;
  if (!isLeftArmFunctionalForGrip(physiology)) return false;

  const effectiveMode: GripMode = gripMode ?? profile?.gripMode ?? 'auto';
  if (effectiveMode === 'one_handed') return false;
  if (effectiveMode === 'two_handed') return true;

  if (spec.isPolearm) return true;
  const oneHandRatio = computeWeaponOneHandRatio(spec, profile);
  return oneHandRatio >= 1.05;
}

/**
 * True when a fighter is forced to wield a heavy two-handed weapon one-handed
 * (e.g., armL fractured/disabled mid-bout while lacking ogre-level strength),
 * incurring reduced swing torque & slower recovery.
 */
export function isForcedWeakOneHanded(
  spec: WeaponSpec,
  profile?: Partial<MorphologyProfile> | null,
  physiology?: PhysiologyState | null,
  offhandGripActive = false,
): boolean {
  if (!spec.isTwoHanded || offhandGripActive) return false;
  if (spec.isPolearm) return true;
  return computeWeaponOneHandRatio(spec, profile) >= 1.05;
}

export interface WeaponWorldTransform {
  position: Vec3;
  rotation: Quat;
  linvel: Vec3;
  angvel: Vec3;
}

export interface WeaponBladeSegment {
  hilt: Vec3;
  tip: Vec3;
  rotation: Quat;
  linvel: Vec3;
  angvel: Vec3;
  radius: number;
}

export interface EquippedWeaponRig {
  fighterId: FighterId;
  team: TeamId;
  slotIndex: number;
  spec: WeaponSpec;
  massScale: number;
  /** True while weapon colliders are compound-attached directly to handR (zero hilt flex). */
  attachedToHand: boolean;
  /** Weapon origin offset in handR local space while compound-attached. */
  gripOffset: Vec3;
  /** Weapon orientation in handR local space while compound-attached. */
  gripQuat: Quat;
  /** Active carrier RigidBody: handR while held, or dynamically spawned looseBody when disarmed. */
  bladeBody: RAPIER.RigidBody | null;
  /** Separate loose dynamic RigidBody created ONLY when physically disarmed (null while held). */
  looseBody: RAPIER.RigidBody | null;
  bladeColliders: RAPIER.Collider[];
  /** Always null under compound grip; retained for schema compatibility. */
  handJoint: RAPIER.ImpulseJoint | null;
  shieldBody: RAPIER.RigidBody | null;
  shieldCollider: RAPIER.Collider | null;
  shieldJoint: RAPIER.ImpulseJoint | null;
  /** True when buckler cylinder collider is compound-attached directly onto handL. */
  shieldAttachedToHand: boolean;
  /** Buckler center offset in handL local space while compound-attached. */
  shieldOffset: Vec3;
  /** Buckler face orientation (+Z = outward normal) in handL local space while compound-attached. */
  shieldQuat: Quat;
  gloveColliders: RAPIER.Collider[];
  disarmed: boolean;
  offhandGripActive: boolean;
  accumulatedStress: number;
  lastExternalImpulseDir: Vec3;
  /** Total held weapon mass (kg) for inertia-scaled PD & gravity compensation. */
  weaponTotalMass: number;
  /** Held weapon center-of-mass vector in handR local coordinates (m). */
  weaponComInHand: Vec3;
  /** Held weapon center-of-mass vector in weapon local coordinates (m). */
  weaponComInWeapon: Vec3;
  /** Approximate rotational inertia (kg·m^2) about handR wrist for critical damping. */
  weaponEffectiveInertia: number;
}

const SWORD_GRIP_LOCAL_OFFSET: Vec3 = { x: 0, y: -0.05, z: 0.03 };
const SWORD_GRIP_LOCAL_QUAT: Quat = {
  x: Math.sin(1.95 * 0.5),
  y: 0,
  z: 0,
  w: Math.cos(1.95 * 0.5),
};
const SPEAR_GRIP_LOCAL_OFFSET: Vec3 = { x: 0, y: -0.04, z: 0.04 };
const SPEAR_GRIP_LOCAL_QUAT: Quat = {
  x: Math.sin(1.88 * 0.5),
  y: 0,
  z: 0,
  w: Math.cos(1.88 * 0.5),
};
// Buckler sits out past the knuckles (-Y in handL local frame) rotated +90 deg around X
// so the flat circular buckler face (+Z in shield local space) points straight out of the fist
// along the forward punch direction (-Y of handL) instead of upward like a tray!
const SHIELD_GRIP_LOCAL_OFFSET: Vec3 = { x: 0, y: -0.075, z: 0 };
const SHIELD_GRIP_LOCAL_QUAT: Quat = {
  x: Math.SQRT1_2,
  y: 0,
  z: 0,
  w: Math.SQRT1_2,
};

function mulQuat(a: Quat, b: Quat): Quat {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

function getGripFrame(spec: WeaponSpec): {
  offset: Vec3;
  quat: Quat;
  weaponAnchor: Vec3;
  originInHand: Vec3;
} {
  const offset = spec.isPolearm ? SPEAR_GRIP_LOCAL_OFFSET : SWORD_GRIP_LOCAL_OFFSET;
  const quat = spec.isPolearm ? SPEAR_GRIP_LOCAL_QUAT : SWORD_GRIP_LOCAL_QUAT;
  const weaponAnchor = spec.isPolearm
    ? { x: 0, y: -0.1, z: 0 }
    : { x: 0, y: -0.04, z: 0 };
  // Weapon origin p_w = 0 in handR local frame:
  // p_hand(p_w) = offset + rotate(p_w - weaponAnchor, quat) = originInHand + rotate(p_w, quat)
  const negAnchor = { x: -weaponAnchor.x, y: -weaponAnchor.y, z: -weaponAnchor.z };
  const originInHand = addVec3(offset, rotateVec3ByQuat(negAnchor, quat));
  return { offset, quat, weaponAnchor, originInHand };
}

interface WeaponColliderBlueprint {
  kind: 'blade' | 'spearhead' | 'macehead' | 'shaft' | 'crossguard' | 'hilt';
  collideWithOwnCore: boolean;
  localPosInWeapon: Vec3;
  mass: number;
  friction: number;
  restitution: number;
  activeEvents: boolean;
  contactThreshold: number;
  shape:
    | { type: 'cuboid'; hx: number; hy: number; hz: number }
    | { type: 'cylinder'; hh: number; r: number };
}

function buildWeaponColliderBlueprints(
  spec: WeaponSpec,
  effectiveMassScale: number,
): WeaponColliderBlueprint[] {
  const totalMass = spec.mass * effectiveMassScale;

  if (spec.isPolearm) {
    // Spear / Polearm (~1.8 kg, 2.2 m total: 1.42 kg ash wood shaft + 0.38 kg steel spearhead)
    const shaftLen = spec.shaftLength ?? 1.86;
    const headLen = spec.spearheadLength ?? 0.34;
    const shaftCenterY = 0.31; // butt at -0.62m, spearhead socket at +1.24m
    const headCenterY = shaftCenterY + shaftLen * 0.5 + headLen * 0.5;
    const headMassFrac = 0.38 / 1.8;
    const shaftMassFrac = 1 - headMassFrac;

    return [
      {
        kind: 'shaft',
        collideWithOwnCore: true,
        localPosInWeapon: { x: 0, y: shaftCenterY, z: 0 },
        mass: totalMass * shaftMassFrac,
        friction: 0.42,
        restitution: 0.18,
        activeEvents: true,
        contactThreshold: 0.3,
        shape: { type: 'cylinder', hh: shaftLen * 0.5, r: 0.022 },
      },
      {
        kind: 'spearhead',
        collideWithOwnCore: true,
        localPosInWeapon: { x: 0, y: headCenterY, z: 0 },
        mass: totalMass * headMassFrac,
        friction: 0.24,
        restitution: 0.2,
        activeEvents: true,
        contactThreshold: 0.15,
        // Slender spearhead paired with deterministic swept-segment anti-tunneling
        shape: {
          type: 'cuboid',
          hx: 0.014,
          hy: headLen * 0.5,
          hz: Math.max(0.022, spec.bladeWidth * 0.52),
        },
      },
    ];
  }

  if (spec.isBluntWeapon) {
    // Weighted Flanged War Mace (~1.5 kg, 0.72 m total)
    const haftLen = 0.5;
    const haftCenterY = 0.19;
    const headCenterY = 0.51;

    return [
      {
        kind: 'shaft',
        collideWithOwnCore: false,
        localPosInWeapon: { x: 0, y: haftCenterY, z: 0 },
        mass: totalMass * 0.28,
        friction: 0.45,
        restitution: 0.18,
        activeEvents: true,
        contactThreshold: 0.25,
        shape: { type: 'cylinder', hh: haftLen * 0.5, r: 0.024 },
      },
      {
        kind: 'macehead',
        collideWithOwnCore: true,
        localPosInWeapon: { x: 0, y: headCenterY, z: 0 },
        mass: totalMass * 0.72,
        friction: 0.36,
        restitution: 0.26,
        activeEvents: true,
        contactThreshold: 0.15,
        shape: { type: 'cylinder', hh: 0.068, r: 0.052 },
      },
    ];
  }

  // Swords (Arming Sword, Longsword, Sword & Buckler):
  // True historical Point of Balance (~0.13-0.16 m ahead of grip) using steel pommel counterweight
  // + crossguard + distal-tapered 2-segment slender blade (strong 45% + foible 55%).
  const guardY = spec.hiltLength * 0.35;
  const strongLen = spec.bladeLength * 0.45;
  const strongCenterY = guardY + strongLen * 0.5;
  const foibleLen = spec.bladeLength * 0.55;
  const foibleCenterY = guardY + strongLen + foibleLen * 0.5;
  const pommelY = spec.isTwoHanded ? -0.22 : -0.14;
  const hiltCenterY = spec.isTwoHanded ? -0.05 : -0.03;

  return [
    {
      kind: 'blade',
      collideWithOwnCore: true,
      localPosInWeapon: { x: 0, y: strongCenterY, z: 0 },
      mass: totalMass * 0.39,
      friction: 0.28,
      restitution: 0.22,
      activeEvents: true,
      contactThreshold: 0.2,
      shape: {
        type: 'cuboid',
        hx: 0.014,
        hy: strongLen * 0.5,
        hz: Math.max(0.022, spec.bladeWidth * 0.52),
      },
    },
    {
      kind: 'blade',
      collideWithOwnCore: true,
      localPosInWeapon: { x: 0, y: foibleCenterY, z: 0 },
      mass: totalMass * 0.11,
      friction: 0.26,
      restitution: 0.22,
      activeEvents: true,
      contactThreshold: 0.2,
      shape: {
        type: 'cuboid',
        hx: 0.013,
        hy: foibleLen * 0.5,
        hz: Math.max(0.018, spec.bladeWidth * 0.42),
      },
    },
    {
      kind: 'crossguard',
      collideWithOwnCore: false,
      localPosInWeapon: { x: 0, y: guardY, z: 0 },
      mass: totalMass * 0.15,
      friction: 0.35,
      restitution: 0.2,
      activeEvents: true,
      contactThreshold: 0.2,
      shape: { type: 'cuboid', hx: 0.018, hy: 0.018, hz: spec.crossguardWidth * 0.5 },
    },
    {
      kind: 'hilt',
      collideWithOwnCore: false,
      localPosInWeapon: { x: 0, y: hiltCenterY, z: 0 },
      mass: totalMass * 0.1,
      friction: 0.5,
      restitution: 0.15,
      activeEvents: false,
      contactThreshold: 0.5,
      shape: { type: 'cylinder', hh: spec.hiltLength * 0.42, r: 0.019 },
    },
    {
      kind: 'hilt',
      collideWithOwnCore: false,
      localPosInWeapon: { x: 0, y: pommelY, z: 0 },
      mass: totalMass * 0.25,
      friction: 0.42,
      restitution: 0.22,
      activeEvents: true,
      contactThreshold: 0.3,
      shape: { type: 'cylinder', hh: 0.022, r: 0.026 },
    },
  ];
}

function createWeaponCollidersOnBody(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  targetBody: RAPIER.RigidBody,
  fighterId: FighterId,
  slotIndex: number,
  team: TeamId,
  spec: WeaponSpec,
  effectiveMassScale: number,
  disarmed: boolean,
  originInBody: Vec3,
  rotInBody: Quat,
  colliderRegistry: Map<number, ColliderMeta>,
): {
  colliders: RAPIER.Collider[];
  totalMass: number;
  comInBody: Vec3;
  comInWeapon: Vec3;
  effectiveInertia: number;
} {
  const blueprints = buildWeaponColliderBlueprints(spec, effectiveMassScale);
  const activeEventsFlag =
    rapier.ActiveEvents.COLLISION_EVENTS |
    rapier.ActiveEvents.CONTACT_FORCE_EVENTS;

  const colliders: RAPIER.Collider[] = [];
  let totalMass = 0;
  let comX = 0;
  let comY = 0;
  let comZ = 0;
  let wComX = 0;
  let wComY = 0;
  let wComZ = 0;
  let effectiveInertia = 0;

  for (const bp of blueprints) {
    const desc =
      bp.shape.type === 'cuboid'
        ? rapier.ColliderDesc.cuboid(bp.shape.hx, bp.shape.hy, bp.shape.hz)
        : rapier.ColliderDesc.cylinder(bp.shape.hh, bp.shape.r);

    const localPos = addVec3(originInBody, rotateVec3ByQuat(bp.localPosInWeapon, rotInBody));
    const groups = getFighterWeaponCollisionGroups(
      slotIndex,
      disarmed,
      bp.collideWithOwnCore,
    );

    desc
      .setTranslation(localPos.x, localPos.y, localPos.z)
      .setRotation(rotInBody)
      .setMass(bp.mass)
      .setFriction(bp.friction)
      .setRestitution(bp.restitution)
      .setCollisionGroups(groups);

    if (bp.activeEvents || disarmed) {
      desc
        .setActiveEvents(activeEventsFlag)
        .setContactForceEventThreshold(bp.contactThreshold);
    }

    const col = world.createCollider(desc, targetBody);
    colliderRegistry.set(col.handle, {
      kind: bp.kind,
      fighterId,
      team,
      slotIndex,
      weaponPreset: spec.id,
      isTrippable: disarmed ? true : undefined,
    });
    colliders.push(col);

    totalMass += bp.mass;
    comX += localPos.x * bp.mass;
    comY += localPos.y * bp.mass;
    comZ += localPos.z * bp.mass;
    wComX += bp.localPosInWeapon.x * bp.mass;
    wComY += bp.localPosInWeapon.y * bp.mass;
    wComZ += bp.localPosInWeapon.z * bp.mass;

    const rSq =
      localPos.x * localPos.x +
      localPos.y * localPos.y +
      localPos.z * localPos.z;
    const lenHalf = bp.shape.type === 'cuboid' ? bp.shape.hy : bp.shape.hh;
    // Parallel-axis theorem: I = m * (r^2 + (2*L)^2 / 12) = m * (r^2 + L^2 / 3)
    effectiveInertia += bp.mass * (rSq + (lenHalf * lenHalf) / 3);
  }

  targetBody.recomputeMassPropertiesFromColliders();

  const invMass = totalMass > 1e-6 ? 1 / totalMass : 0;
  return {
    colliders,
    totalMass,
    comInBody: { x: comX * invMass, y: comY * invMass, z: comZ * invMass },
    comInWeapon: { x: wComX * invMass, y: wComY * invMass, z: wComZ * invMass },
    effectiveInertia,
  };
}

/**
 * Returns the weapon's true world-space origin, orientation, linear velocity, and angular velocity
 * for both compound-gripped (held on handR) and disarmed (loose dynamic RigidBody) weapons.
 */
export function getWeaponWorldTransform(
  rig: EquippedWeaponRig,
): WeaponWorldTransform | null {
  if (!rig.bladeBody) return null;

  if (rig.attachedToHand) {
    const hPos = rig.bladeBody.translation();
    const hRot = rig.bladeBody.rotation();
    const hQuat: Quat = { x: hRot.x, y: hRot.y, z: hRot.z, w: hRot.w };
    const hLin = rig.bladeBody.linvel();
    const hAng = rig.bladeBody.angvel();

    const worldRot = mulQuat(hQuat, rig.gripQuat);
    const worldOffset = rotateVec3ByQuat(rig.gripOffset, hQuat);
    const worldPos = addVec3(hPos, worldOffset);
    const worldLin = addVec3(hLin, crossVec3(hAng, worldOffset));

    return {
      position: worldPos,
      rotation: worldRot,
      linvel: worldLin,
      angvel: { x: hAng.x, y: hAng.y, z: hAng.z },
    };
  }

  const bPos = rig.bladeBody.translation();
  const bRot = rig.bladeBody.rotation();
  const bLin = rig.bladeBody.linvel();
  const bAng = rig.bladeBody.angvel();
  return {
    position: { x: bPos.x, y: bPos.y, z: bPos.z },
    rotation: { x: bRot.x, y: bRot.y, z: bRot.z, w: bRot.w },
    linvel: { x: bLin.x, y: bLin.y, z: bLin.z },
    angvel: { x: bAng.x, y: bAng.y, z: bAng.z },
  };
}

/**
 * Returns weapon local +Y tip offset (meters from weapon origin).
 */
export function getWeaponTipLocalY(spec: WeaponSpec): number {
  if (spec.isPolearm) {
    const shaftLen = spec.shaftLength ?? 1.86;
    const headLen = spec.spearheadLength ?? 0.34;
    return 0.31 + shaftLen * 0.5 + headLen;
  }
  if (spec.isBluntWeapon) {
    return 0.58;
  }
  if (spec.bladeLength > 0) {
    return spec.hiltLength * 0.35 + spec.bladeLength;
  }
  return 0;
}

/**
 * Returns the true world-space striking tip of a held primary weapon (or fallback hand pos if unarmed/disarmed).
 */
export function getWeaponTipWorldPos(
  rig: EquippedWeaponRig,
  fallbackHandPos?: Vec3,
): Vec3 {
  if (rig.disarmed || !rig.attachedToHand || !isHeldPrimaryWeapon(rig.spec)) {
    return fallbackHandPos ? { ...fallbackHandPos } : { x: 0, y: 0, z: 0 };
  }
  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) {
    return fallbackHandPos ? { ...fallbackHandPos } : { x: 0, y: 0, z: 0 };
  }
  const tipOffset = rotateVec3ByQuat(
    { x: 0, y: getWeaponTipLocalY(rig.spec), z: 0 },
    wTransform.rotation,
  );
  return addVec3(wTransform.position, tipOffset);
}

/**
 * Returns the true world-space linear velocity of the held weapon's tip (v + omega x r).
 */
export function getWeaponTipWorldVel(
  rig: EquippedWeaponRig,
  fallbackHandVel?: Vec3,
): Vec3 {
  if (rig.disarmed || !rig.attachedToHand || !isHeldPrimaryWeapon(rig.spec)) {
    return fallbackHandVel ? { ...fallbackHandVel } : { x: 0, y: 0, z: 0 };
  }
  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) {
    return fallbackHandVel ? { ...fallbackHandVel } : { x: 0, y: 0, z: 0 };
  }
  const tipOffset = rotateVec3ByQuat(
    { x: 0, y: getWeaponTipLocalY(rig.spec), z: 0 },
    wTransform.rotation,
  );
  return addVec3(wTransform.linvel, crossVec3(wTransform.angvel, tipOffset));
}

/**
 * Returns unit weapon longitudinal axis (+Y local) and primary edge axis (+Z local) in world space.
 */
export function getWeaponWorldAxisAndEdge(
  rig: EquippedWeaponRig,
): { axis: Vec3; edgeNormal: Vec3 } | null {
  if (rig.disarmed || !rig.attachedToHand || !isHeldPrimaryWeapon(rig.spec)) return null;
  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) return null;
  return {
    axis: normalizeVec3(rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, wTransform.rotation)),
    edgeNormal: normalizeVec3(rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, wTransform.rotation)),
  };
}

/**
 * Returns the world-space blade/head segment endpoints [hilt, tip] for swept-segment
 * anti-tunneling detection on slender swords, spears, and maces.
 */
export function getWeaponBladeSegmentWorld(
  rig: EquippedWeaponRig,
): WeaponBladeSegment | null {
  if (rig.disarmed || !rig.attachedToHand) return null;
  if (!isHeldPrimaryWeapon(rig.spec)) return null;
  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) return null;

  let localStartY: number;
  let localEndY: number;
  let radius: number;

  if (rig.spec.isPolearm) {
    const shaftLen = rig.spec.shaftLength ?? 1.86;
    const headLen = rig.spec.spearheadLength ?? 0.34;
    const socketY = 0.31 + shaftLen * 0.5;
    localStartY = socketY;
    localEndY = socketY + headLen;
    radius = Math.max(0.022, rig.spec.bladeWidth * 0.52);
  } else if (rig.spec.isBluntWeapon) {
    localStartY = 0.44;
    localEndY = 0.58;
    radius = 0.052;
  } else {
    const guardY = rig.spec.hiltLength * 0.35;
    localStartY = guardY;
    localEndY = guardY + rig.spec.bladeLength;
    radius = Math.max(0.022, rig.spec.bladeWidth * 0.52);
  }

  const hilt = addVec3(
    wTransform.position,
    rotateVec3ByQuat({ x: 0, y: localStartY, z: 0 }, wTransform.rotation),
  );
  const tip = addVec3(
    wTransform.position,
    rotateVec3ByQuat({ x: 0, y: localEndY, z: 0 }, wTransform.rotation),
  );
  return {
    hilt,
    tip,
    rotation: wTransform.rotation,
    linvel: wTransform.linvel,
    angvel: wTransform.angvel,
    radius,
  };
}

/**
 * Exact closest-points distance between two finite 3D line segments [a0, a1] and [b0, b1].
 */
export function closestPointsBetweenSegments(
  a0: Vec3,
  a1: Vec3,
  b0: Vec3,
  b1: Vec3,
): { distSq: number; pointA: Vec3; pointB: Vec3; s: number; t: number } {
  const d1 = subVec3(a1, a0);
  const d2 = subVec3(b1, b0);
  const r = subVec3(a0, b0);
  const a = dotVec3(d1, d1);
  const e = dotVec3(d2, d2);
  const f = dotVec3(d2, r);

  let s = 0;
  let t = 0;
  if (a <= 1e-8 && e <= 1e-8) {
    return { distSq: dotVec3(r, r), pointA: { ...a0 }, pointB: { ...b0 }, s: 0, t: 0 };
  }
  if (a <= 1e-8) {
    s = 0;
    t = clamp(f / e, 0, 1);
  } else {
    const c = dotVec3(d1, r);
    if (e <= 1e-8) {
      t = 0;
      s = clamp(-c / a, 0, 1);
    } else {
      const b = dotVec3(d1, d2);
      const denom = a * e - b * b;
      s = denom !== 0 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }

  const pointA = { x: a0.x + d1.x * s, y: a0.y + d1.y * s, z: a0.z + d1.z * s };
  const pointB = { x: b0.x + d2.x * t, y: b0.y + d2.y * t, z: b0.z + d2.z * t };
  const diff = subVec3(pointA, pointB);
  return { distSq: dotVec3(diff, diff), pointA, pointB, s, t };
}

/**
 * Deterministic swept-segment anti-tunneling detector checking the interpolated blade swath
 * [prevHilt, prevTip] -> [currHilt, currTip] against a capsule/segment [targetA, targetB].
 */
export function detectSweptBladeSegmentHit(
  prevBlade: { hilt: Vec3; tip: Vec3 },
  currBlade: { hilt: Vec3; tip: Vec3 },
  targetA: Vec3,
  targetB: Vec3,
  combinedRadius: number,
): {
  hit: boolean;
  hitT: number;
  bladeT: number;
  contactPoint: Vec3;
  contactNormal: Vec3;
  bladePoint: Vec3;
  dist: number;
} | null {
  const maxSq = combinedRadius * combinedRadius;
  const lerpVec = (p: Vec3, q: Vec3, u: number): Vec3 => ({
    x: p.x + (q.x - p.x) * u,
    y: p.y + (q.y - p.y) * u,
    z: p.z + (q.z - p.z) * u,
  });

  const steps = 6;
  for (let i = 1; i <= steps; i++) {
    const u = i / steps;
    const h = lerpVec(prevBlade.hilt, currBlade.hilt, u);
    const tip = lerpVec(prevBlade.tip, currBlade.tip, u);
    const closest = closestPointsBetweenSegments(h, tip, targetA, targetB);
    if (closest.distSq <= maxSq) {
      const dist = Math.sqrt(closest.distSq);
      const diff = subVec3(closest.pointA, closest.pointB);
      const normal =
        dist > 1e-5
          ? { x: diff.x / dist, y: diff.y / dist, z: diff.z / dist }
          : normalizeVec3(subVec3(prevBlade.tip, currBlade.tip));
      return {
        hit: true,
        hitT: u,
        bladeT: closest.s,
        contactPoint: closest.pointB,
        contactNormal: normal,
        bladePoint: closest.pointA,
        dist,
      };
    }
  }
  return null;
}

/**
 * Returns the world-space position of a two-handed weapon's explicit off-hand grip point
 * (`longsword`: lower grip/pommel ~0.20m below handR; `spear`: forward shaft ~0.65m ahead of anchor).
 */
export function getWeaponOffhandGripWorldPos(rig: EquippedWeaponRig): Vec3 | null {
  if (!rig.spec.isTwoHanded || rig.disarmed || !rig.attachedToHand) return null;
  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) return null;
  const localAnchor: Vec3 = rig.spec.offhandGripOffset ?? {
    x: 0,
    y: rig.spec.offhandAnchorY ?? -0.2,
    z: 0,
  };
  return addVec3(wTransform.position, rotateVec3ByQuat(localAnchor, wTransform.rotation));
}

/**
 * Returns the held buckler's world transform whether compound-attached to handL or standalone.
 */
export function getShieldWorldTransform(
  rig: EquippedWeaponRig,
): WeaponWorldTransform | null {
  if (!rig.shieldBody) return null;
  if (rig.shieldAttachedToHand) {
    const hPos = rig.shieldBody.translation();
    const hRot = rig.shieldBody.rotation();
    const hQuat: Quat = { x: hRot.x, y: hRot.y, z: hRot.z, w: hRot.w };
    const hLin = rig.shieldBody.linvel();
    const hAng = rig.shieldBody.angvel();

    const worldRot = mulQuat(hQuat, rig.shieldQuat);
    const worldOffset = rotateVec3ByQuat(rig.shieldOffset, hQuat);
    const worldPos = addVec3(hPos, worldOffset);
    const worldLin = addVec3(hLin, crossVec3(hAng, worldOffset));
    return {
      position: worldPos,
      rotation: worldRot,
      linvel: worldLin,
      angvel: { x: hAng.x, y: hAng.y, z: hAng.z },
    };
  }
  const sPos = rig.shieldBody.translation();
  const sRot = rig.shieldBody.rotation();
  const sLin = rig.shieldBody.linvel();
  const sAng = rig.shieldBody.angvel();
  return {
    position: { x: sPos.x, y: sPos.y, z: sPos.z },
    rotation: { x: sRot.x, y: sRot.y, z: sRot.z, w: sRot.w },
    linvel: { x: sLin.x, y: sLin.y, z: sLin.z },
    angvel: { x: sAng.x, y: sAng.y, z: sAng.z },
  };
}

/**
 * Returns the unit outward surface normal of the held steel buckler face (+Z in shield frame).
 */
export function getBucklerWorldNormal(rig: EquippedWeaponRig): Vec3 | null {
  const tf = getShieldWorldTransform(rig);
  if (!tf) return null;
  return rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, tf.rotation);
}

/**
 * Effective disarm resistance threshold scaled by 1.9x whenever both hands grip a 2H weapon,
 * degraded on right-arm fracture/trauma, critical blood loss, or severe ATP-PCr depletion.
 */
export function getEffectiveDisarmThreshold(
  rig: EquippedWeaponRig,
  baseDisarmThreshold: number,
  physiology?: PhysiologyState | null,
  bioenergetics?: BioenergeticsState | null,
): number {
  let thresh = baseDisarmThreshold;
  if (rig.spec.isTwoHanded && rig.offhandGripActive && !rig.disarmed) {
    thresh *= 1.9;
  }
  if (physiology) {
    const armR = physiology.regions.armR;
    if (armR.fractured) {
      thresh *= 0.35; // -65% disarm resistance on right-arm fracture!
    } else if (armR.integrity < 0.75) {
      thresh *= 0.65 + 0.35 * (armR.integrity / 0.75);
    }
    if (
      physiology.hemorrhagicCollapse ||
      physiology.cnsKnockout ||
      physiology.bloodFraction < 0.5
    ) {
      thresh *= 0.25;
    }
  }
  if (bioenergetics) {
    thresh *= clamp(0.55 + 0.45 * bioenergetics.atpPcrFraction, 0.55, 1.0);
  }
  return thresh;
}

export function attachEquipmentToFighter(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  fighterId: FighterId,
  preset: WeaponPresetId,
  handR: RAPIER.RigidBody,
  handL: RAPIER.RigidBody,
  colliderRegistry: Map<number, ColliderMeta>,
  massScale = 1.0,
  initialTwoHanded?: boolean,
  slotMeta?: { slotIndex?: number; team?: TeamId },
): EquippedWeaponRig {
  const spec = getWeaponSpec(preset);
  const effectiveMassScale = Math.max(0.5, Math.min(2.0, massScale));
  const grip = getGripFrame(spec);
  const slotIndex = slotMeta?.slotIndex ?? resolveFighterSlot(fighterId);
  const team: TeamId =
    slotMeta?.team ?? (String(fighterId).startsWith('red') ? 'red' : 'blue');

  const rig: EquippedWeaponRig = {
    fighterId,
    team,
    slotIndex,
    spec,
    massScale: effectiveMassScale,
    attachedToHand: false,
    gripOffset: { ...grip.originInHand },
    gripQuat: { ...grip.quat },
    bladeBody: null,
    looseBody: null,
    bladeColliders: [],
    handJoint: null,
    shieldBody: null,
    shieldCollider: null,
    shieldJoint: null,
    shieldAttachedToHand: false,
    shieldOffset: { x: 0, y: 0, z: 0 },
    shieldQuat: { x: 0, y: 0, z: 0, w: 1 },
    gloveColliders: [],
    disarmed: false,
    offhandGripActive: initialTwoHanded ?? spec.isTwoHanded,
    accumulatedStress: 0,
    lastExternalImpulseDir: { x: 0, y: 1, z: 0 },
    weaponTotalMass: 0,
    weaponComInHand: { x: 0, y: 0, z: 0 },
    weaponComInWeapon: { x: 0, y: 0, z: 0 },
    weaponEffectiveInertia: 0,
  };

  // Unarmed split: bare-knuckle compact fist (0.048 m) vs 12 oz padded boxing gloves (0.085 m)
  if (isUnarmedPreset(preset)) {
    const isGloved = isPaddedGlovePreset(preset);
    const fistRadius = isGloved ? 0.085 : 0.048;
    const fistMass = (isGloved ? 0.34 : 0.02) * effectiveMassScale;
    const gloveGroups = getFighterWeaponCollisionGroups(slotIndex, false, false);
    for (const [handBody, partName] of [
      [handR, 'handR'] as const,
      [handL, 'handL'] as const,
    ]) {
      handBody.enableCcd(true);
      const fistDesc = rapier.ColliderDesc.ball(fistRadius)
        .setMass(fistMass)
        .setFriction(isGloved ? 0.65 : 0.55)
        .setRestitution(isGloved ? 0.28 : 0.16)
        .setCollisionGroups(gloveGroups)
        .setActiveEvents(
          rapier.ActiveEvents.COLLISION_EVENTS |
            rapier.ActiveEvents.CONTACT_FORCE_EVENTS,
        )
        .setContactForceEventThreshold(0.5);
      const gloveCol = world.createCollider(fistDesc, handBody);
      colliderRegistry.set(gloveCol.handle, {
        kind: 'fist',
        fighterId,
        team,
        slotIndex,
        bodyPart: partName,
        weaponPreset: preset,
      });
      rig.gloveColliders.push(gloveCol);
      handBody.recomputeMassPropertiesFromColliders();
    }
    return rig;
  }

  // Compound Grip While Held: attach all weapon colliders directly onto handR with CCD enabled!
  // Zero hilt flex, zero mass-ratio joint lag, and Rapier automatically updates handR's combined
  // mass, center of mass, and rotational inertia tensor!
  handR.enableCcd(true);
  const built = createWeaponCollidersOnBody(
    rapier,
    world,
    handR,
    fighterId,
    slotIndex,
    team,
    spec,
    effectiveMassScale,
    false,
    rig.gripOffset,
    rig.gripQuat,
    colliderRegistry,
  );
  rig.bladeColliders = built.colliders;
  rig.bladeBody = handR;
  rig.attachedToHand = true;
  rig.weaponTotalMass = built.totalMass;
  rig.weaponComInHand = built.comInBody;
  rig.weaponComInWeapon = built.comInWeapon;
  rig.weaponEffectiveInertia = built.effectiveInertia;

  // Compound Circular Cylindrical Steel Buckler (0.35 m diameter) directly on handL (zero joint flex)
  if (spec.hasShield && spec.shieldRadius) {
    const shieldGroups = getFighterWeaponCollisionGroups(slotIndex, false, false);
    const activeEvents =
      rapier.ActiveEvents.COLLISION_EVENTS |
      rapier.ActiveEvents.CONTACT_FORCE_EVENTS;

    handL.enableCcd(true);
    // Rapier cylinder has symmetry axis along +Y; Rx(180 deg) aligns face normal with handL -Y punch axis
    const shieldColDesc = rapier.ColliderDesc.cylinder(0.018, spec.shieldRadius)
      .setTranslation(
        SHIELD_GRIP_LOCAL_OFFSET.x,
        SHIELD_GRIP_LOCAL_OFFSET.y,
        SHIELD_GRIP_LOCAL_OFFSET.z,
      )
      .setRotation({ x: 1, y: 0, z: 0, w: 0 })
      .setMass((spec.shieldMass ?? 1.25) * effectiveMassScale)
      .setFriction(0.34)
      .setRestitution(0.38)
      .setCollisionGroups(shieldGroups)
      .setActiveEvents(activeEvents)
      .setContactForceEventThreshold(0.2);

    const shieldCol = world.createCollider(shieldColDesc, handL);
    colliderRegistry.set(shieldCol.handle, {
      kind: 'shield',
      fighterId,
      team,
      slotIndex,
      weaponPreset: preset,
    });
    handL.recomputeMassPropertiesFromColliders();

    rig.shieldBody = handL;
    rig.shieldCollider = shieldCol;
    rig.shieldJoint = null;
    rig.shieldAttachedToHand = true;
    rig.shieldOffset = { ...SHIELD_GRIP_LOCAL_OFFSET };
    rig.shieldQuat = { ...SHIELD_GRIP_LOCAL_QUAT };
  }

  return rig;
}

/**
 * Compliant two-handed spring-damper off-hand grip force (Longsword pommel / Spear forward shaft).
 * Applies equal-and-opposite clamped PD attraction impulses between handL and the local grip anchor
 * in weapon world space (applied onto handR while compound-gripped), giving authentic two-handed
 * leverage & rotational stability without closed-chain rigid weld explosions.
 */
export function applyTwoHandedOffhandGrip(
  rig: EquippedWeaponRig,
  handL: RAPIER.RigidBody,
  dt: number,
  allowTwoHanded = true,
): boolean {
  if (!rig.spec.isTwoHanded || rig.disarmed || !rig.bladeBody || !rig.attachedToHand) {
    rig.offhandGripActive = false;
    return false;
  }
  if (!allowTwoHanded) {
    rig.offhandGripActive = false;
    return false;
  }

  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) return false;

  const localAnchor: Vec3 = rig.spec.offhandGripOffset ?? {
    x: 0,
    y: rig.spec.offhandAnchorY ?? -0.2,
    z: 0,
  };
  const worldOffset = rotateVec3ByQuat(localAnchor, wTransform.rotation);
  const anchorPos = addVec3(wTransform.position, worldOffset);

  const handPos = handL.translation();
  const posErr = subVec3(anchorPos, handPos);
  const dist = lenVec3(posErr);

  // If grip was released by a heavy collision, allow natural re-grip when off-hand returns near anchor
  const reacquireDist = rig.spec.isPolearm ? 0.36 : 0.28;
  if (!rig.offhandGripActive) {
    if (dist <= reacquireDist) {
      rig.offhandGripActive = true;
    } else {
      return false;
    }
  }

  // Automatic grip break only if off-hand is forcefully wrenched far beyond natural arm reach
  const breakDist = rig.spec.isPolearm ? 1.15 : 0.85;
  if (dist > breakDist) {
    rig.offhandGripActive = false;
    return false;
  }

  const anchorVel = addVec3(wTransform.linvel, crossVec3(wTransform.angvel, worldOffset));
  const handVel = handL.linvel();
  const velErr = subVec3(anchorVel, handVel);

  const kp = rig.spec.isPolearm ? 880 : 1080;
  const kd = rig.spec.isPolearm ? 38 : 44;
  const maxForce = rig.spec.isPolearm ? 200 : 250;

  let fx = posErr.x * kp + velErr.x * kd;
  let fy = posErr.y * kp + velErr.y * kd;
  let fz = posErr.z * kp + velErr.z * kd;
  const fMag = Math.hypot(fx, fy, fz);
  if (fMag > maxForce) {
    const scale = maxForce / fMag;
    fx *= scale;
    fy *= scale;
    fz *= scale;
  }

  const ix = fx * dt;
  const iy = fy * dt;
  const iz = fz * dt;

  // Equal and opposite impulses preserve momentum & create genuine two-handed lever torque on handR+weapon
  handL.applyImpulse({ x: ix, y: iy, z: iz }, true);
  rig.bladeBody.applyImpulseAtPoint(
    { x: -ix, y: -iy, z: -iz },
    anchorPos,
    true,
  );
  return true;
}

export const DISARM_REF_LEVER_ARM_M = 0.45;

/**
 * Instantaneous lever-torque disarm evaluator:
 * Computes wrench angular impulse (externalImpulse * leverArmM) against the fighter's instantaneous
 * grip resistance (N·m·s), without accumulating across separated light contacts.
 */
export function evaluateLeverTorqueDisarm(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  rig: EquippedWeaponRig,
  colliderRegistry: Map<number, ColliderMeta>,
  externalImpulse: number,
  leverArmM: number,
  baseDisarmThreshold: number,
  knockDirection: Vec3,
  physiology?: PhysiologyState | null,
  bioenergetics?: BioenergeticsState | null,
): boolean {
  if (rig.disarmed || !rig.attachedToHand || !rig.bladeBody) return false;
  if (!Number.isFinite(externalImpulse) || externalImpulse <= 0) return false;

  const effectiveLever = Math.max(0.08, Number.isFinite(leverArmM) ? leverArmM : DISARM_REF_LEVER_ARM_M);
  const wrenchAngularImpulse = externalImpulse * effectiveLever;
  const gripResistanceNmS =
    getEffectiveDisarmThreshold(rig, baseDisarmThreshold, physiology, bioenergetics) *
    DISARM_REF_LEVER_ARM_M;

  rig.accumulatedStress = wrenchAngularImpulse / DISARM_REF_LEVER_ARM_M;
  rig.lastExternalImpulseDir = {
    x: knockDirection.x,
    y: knockDirection.y,
    z: knockDirection.z,
  };

  if (wrenchAngularImpulse < gripResistanceNmS) return false;
  const disarmed = triggerPhysicalDisarm(
    rapier,
    world,
    rig,
    colliderRegistry,
    knockDirection,
  );
  if (disarmed) {
    rig.accumulatedStress = 0;
  }
  return disarmed;
}

/**
 * Records a single-contact external impulse without cross-strike accumulation (deprecated HP-bar semantics removed).
 */
export function accumulateWeaponContactImpulse(
  rig: EquippedWeaponRig,
  externalImpulse: number,
  knockDirection: Vec3,
): void {
  if (rig.disarmed || !rig.attachedToHand || !rig.bladeBody) return;
  if (!Number.isFinite(externalImpulse) || externalImpulse <= 0) return;
  rig.accumulatedStress = externalImpulse;
  rig.lastExternalImpulseDir = {
    x: knockDirection.x,
    y: knockDirection.y,
    z: knockDirection.z,
  };
}

/**
 * Decay transient weapon stress reading smoothly over time.
 */
export function decayWeaponStress(rig: EquippedWeaponRig, dt: number): void {
  if (rig.accumulatedStress > 0) {
    rig.accumulatedStress = Math.max(0, rig.accumulatedStress - dt * 16.0);
  }
}

/**
 * Instantaneous single-impulse disarm check (delegates cleanly via getEffectiveDisarmThreshold).
 */
export function checkDisarm(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  rig: EquippedWeaponRig,
  colliderRegistry: Map<number, ColliderMeta>,
  disarmThreshold: number,
  knockDirection?: Vec3,
  physiology?: PhysiologyState | null,
  bioenergetics?: BioenergeticsState | null,
): boolean {
  if (rig.disarmed || !rig.attachedToHand || !rig.bladeBody) return false;
  const effectiveThreshold = getEffectiveDisarmThreshold(
    rig,
    disarmThreshold,
    physiology,
    bioenergetics,
  );
  if (rig.accumulatedStress < effectiveThreshold) return false;
  const dir = knockDirection ?? rig.lastExternalImpulseDir;
  const disarmed = triggerPhysicalDisarm(
    rapier,
    world,
    rig,
    colliderRegistry,
    dir,
  );
  if (disarmed) {
    rig.accumulatedStress = 0;
  }
  return disarmed;
}

/**
 * Physically disarms a fighter by detaching the compound weapon colliders from handR and
 * spawning a separate loose dynamic RigidBody conserving exact linear/angular momentum
 * with a bounded contact-separation delta (zero pinball sky-launch impulses).
 */
export function triggerPhysicalDisarm(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  rig: EquippedWeaponRig,
  colliderRegistry: Map<number, ColliderMeta>,
  knockDirection: Vec3,
): boolean {
  if (rig.disarmed || !rig.attachedToHand || !rig.bladeBody) return false;

  const wTransform = getWeaponWorldTransform(rig);
  if (!wTransform) return false;

  // 1. Detach & remove compound weapon colliders from handR
  for (const col of rig.bladeColliders) {
    colliderRegistry.delete(col.handle);
    world.removeCollider(col, true);
  }
  rig.bladeColliders = [];
  rig.bladeBody.recomputeMassPropertiesFromColliders();

  // 2. Spawn loose dynamic weapon RigidBody at the exact world transform & velocity
  const looseBodyDesc = rapier.RigidBodyDesc.dynamic()
    .setTranslation(wTransform.position.x, wTransform.position.y, wTransform.position.z)
    .setRotation(wTransform.rotation)
    .setLinvel(wTransform.linvel.x, wTransform.linvel.y, wTransform.linvel.z)
    .setAngvel(wTransform.angvel)
    .setLinearDamping(rig.spec.isPolearm ? 0.3 : 0.25)
    .setAngularDamping(rig.spec.isPolearm ? 0.48 : 0.35)
    .setCcdEnabled(true);
  const looseBody = world.createRigidBody(looseBodyDesc);

  const identity: Quat = { x: 0, y: 0, z: 0, w: 1 };
  const built = createWeaponCollidersOnBody(
    rapier,
    world,
    looseBody,
    rig.fighterId,
    rig.slotIndex,
    rig.team,
    rig.spec,
    rig.massScale,
    true,
    { x: 0, y: 0, z: 0 },
    identity,
    colliderRegistry,
  );

  // Bounded momentum-conserving contact separation delta (<= 0.90 m/s total, y <= +0.50 m/s)
  const kLen = lenVec3(knockDirection);
  const nDir: Vec3 =
    kLen > 1e-4
      ? { x: knockDirection.x / kLen, y: knockDirection.y / kLen, z: knockDirection.z / kLen }
      : { x: 0, y: 0.2, z: 0 };
  const sepMag = 0.65;
  let dx = nDir.x * sepMag;
  let dy = clamp(nDir.y * 0.45, -0.35, 0.5);
  let dz = nDir.z * sepMag;
  const totalDelta = Math.hypot(dx, dy, dz);
  if (totalDelta > 0.9) {
    const scale = 0.9 / totalDelta;
    dx *= scale;
    dy *= scale;
    dz *= scale;
  }

  const knockAngDelta: Vec3 = {
    x: clamp((nDir.z || 0.4) * 2.2, -3.2, 3.2),
    y: clamp(1.2, -3.2, 3.2),
    z: clamp(-(nDir.x || 0.4) * 2.2, -3.2, 3.2),
  };

  looseBody.recomputeMassPropertiesFromColliders();
  looseBody.setLinvel(
    {
      x: wTransform.linvel.x + dx,
      y: wTransform.linvel.y + dy,
      z: wTransform.linvel.z + dz,
    },
    true,
  );
  looseBody.setAngvel(
    {
      x: wTransform.angvel.x + knockAngDelta.x,
      y: wTransform.angvel.y + knockAngDelta.y,
      z: wTransform.angvel.z + knockAngDelta.z,
    },
    true,
  );

  rig.looseBody = looseBody;
  rig.bladeBody = looseBody;
  rig.bladeColliders = built.colliders;
  rig.attachedToHand = false;
  rig.handJoint = null;
  rig.disarmed = true;
  rig.offhandGripActive = false;

  return true;
}

/**
 * Fast, zero-leak in-place reset of equipped weapons & shields, including destroying any
 * loose disarmed weapon RigidBody and cleanly re-attaching compound colliders onto handR.
 */
export function resetEquipmentInPlace(
  rapier: typeof RAPIER,
  world: RAPIER.World,
  rig: EquippedWeaponRig,
  handR: RAPIER.RigidBody,
  handL: RAPIER.RigidBody,
  colliderRegistry: Map<number, ColliderMeta>,
  initialTwoHanded?: boolean,
): void {
  const zero = { x: 0, y: 0, z: 0 };
  rig.accumulatedStress = 0;
  rig.lastExternalImpulseDir = { x: 0, y: 1, z: 0 };
  rig.offhandGripActive = initialTwoHanded ?? rig.spec.isTwoHanded;

  const isWeaponized = !isUnarmedPreset(rig.spec.id);
  if (isWeaponized && (rig.disarmed || !rig.attachedToHand || rig.looseBody)) {
    // Destroy loose body & unregister its colliders (zero WASM leaks!)
    for (const col of rig.bladeColliders) {
      colliderRegistry.delete(col.handle);
    }
    rig.bladeColliders = [];
    if (rig.looseBody) {
      world.removeRigidBody(rig.looseBody);
      rig.looseBody = null;
    }

    // Re-attach compound weapon colliders directly onto handR
    handR.enableCcd(true);
    const built = createWeaponCollidersOnBody(
      rapier,
      world,
      handR,
      rig.fighterId,
      rig.slotIndex,
      rig.team,
      rig.spec,
      rig.massScale,
      false,
      rig.gripOffset,
      rig.gripQuat,
      colliderRegistry,
    );
    rig.bladeColliders = built.colliders;
    rig.bladeBody = handR;
    rig.attachedToHand = true;
    rig.disarmed = false;
    rig.weaponTotalMass = built.totalMass;
    rig.weaponComInHand = built.comInBody;
    rig.weaponComInWeapon = built.comInWeapon;
    rig.weaponEffectiveInertia = built.effectiveInertia;
  }

  if (rig.shieldBody && !rig.shieldAttachedToHand) {
    const handLPos = handL.translation();
    const handLRot = handL.rotation();
    const handLQuat: Quat = {
      x: handLRot.x,
      y: handLRot.y,
      z: handLRot.z,
      w: handLRot.w,
    };
    const shieldPos = addVec3(
      handLPos,
      rotateVec3ByQuat(SHIELD_GRIP_LOCAL_OFFSET, handLQuat),
    );
    const shieldRot = mulQuat(handLQuat, SHIELD_GRIP_LOCAL_QUAT);

    rig.shieldBody.setTranslation(shieldPos, true);
    rig.shieldBody.setRotation(shieldRot, true);
    rig.shieldBody.setLinvel(zero, true);
    rig.shieldBody.setAngvel(zero, true);
    rig.shieldBody.resetForces(true);
    rig.shieldBody.resetTorques(true);
  }
}
