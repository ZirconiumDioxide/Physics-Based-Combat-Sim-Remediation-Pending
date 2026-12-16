// Collision group bitmasks and collider metadata registry for Rapier3D
// Supports up to 4 concurrent fighters (slots 0..3) using 15 of Rapier's 16 collision bits:
//   bit 0: ARENA (static floors, walls, pillars, curbs)
//   bit 1: PROPS (crates, barrels, tables, trippable cobblestones)
//   bit 2: DISARMED_WEAPON (loose weapons on the floor — collides with all fighters' feet/bodies)
//   bits 3..14: 3 bits per fighter slot s in {0,1,2,3}: CORE(s), ARM(s), WEAPON(s)
// Each fighter's own limbs never self-collide (while preserving selective own-blade vs own-CORE
// collision from M3.6), and every fighter collides physically with ALL other fighters (enemies & allies!).

import type { BodyPartName, FighterId, TeamId, WeaponPresetId } from './types';

export const MAX_FIGHTER_SLOTS = 4;

export const GROUP_ARENA = 1 << 0;
export const GROUP_PROPS = 1 << 1;
export const GROUP_DISARMED_WEAPON = 1 << 2;
/** Dedicated non-adjacent shin-to-shin self-collision bit (bit 15) so shinL/shinR never clip through each other. */
export const GROUP_SHIN = 1 << 15;

export function getSlotCoreGroup(slotIndex: number): number {
  const s = Math.max(0, Math.min(MAX_FIGHTER_SLOTS - 1, Math.floor(slotIndex)));
  return 1 << (3 + s * 3 + 0);
}

export function getSlotArmGroup(slotIndex: number): number {
  const s = Math.max(0, Math.min(MAX_FIGHTER_SLOTS - 1, Math.floor(slotIndex)));
  return 1 << (3 + s * 3 + 1);
}

export function getSlotWeaponGroup(slotIndex: number): number {
  const s = Math.max(0, Math.min(MAX_FIGHTER_SLOTS - 1, Math.floor(slotIndex)));
  return 1 << (3 + s * 3 + 2);
}

// Legacy named constants for slot 0 ('red') and slot 1 ('blue')
export const GROUP_RED_CORE = getSlotCoreGroup(0);
export const GROUP_RED_ARM = getSlotArmGroup(0);
export const GROUP_RED_WEAPON = getSlotWeaponGroup(0);
export const GROUP_BLUE_CORE = getSlotCoreGroup(1);
export const GROUP_BLUE_ARM = getSlotArmGroup(1);
export const GROUP_BLUE_WEAPON = getSlotWeaponGroup(1);

export const GROUP_RED_BODY = GROUP_RED_CORE | GROUP_RED_ARM;
export const GROUP_BLUE_BODY = GROUP_BLUE_CORE | GROUP_BLUE_ARM;
export const GROUP_ALL = 0xffff;

const ALL_SLOTS_MASK =
  getSlotCoreGroup(0) |
  getSlotArmGroup(0) |
  getSlotWeaponGroup(0) |
  getSlotCoreGroup(1) |
  getSlotArmGroup(1) |
  getSlotWeaponGroup(1) |
  getSlotCoreGroup(2) |
  getSlotArmGroup(2) |
  getSlotWeaponGroup(2) |
  getSlotCoreGroup(3) |
  getSlotArmGroup(3) |
  getSlotWeaponGroup(3);

export function getOtherFightersMask(slotIndex: number): number {
  const ownMask =
    getSlotCoreGroup(slotIndex) |
    getSlotArmGroup(slotIndex) |
    getSlotWeaponGroup(slotIndex);
  return ALL_SLOTS_MASK & ~ownMask;
}

export function resolveFighterSlot(fighterIdOrSlot: FighterId | number): number {
  if (typeof fighterIdOrSlot === 'number') {
    return Math.max(0, Math.min(MAX_FIGHTER_SLOTS - 1, Math.floor(fighterIdOrSlot)));
  }
  if (fighterIdOrSlot === 'red') return 0;
  if (fighterIdOrSlot === 'blue') return 1;
  if (fighterIdOrSlot === 'red_2' || fighterIdOrSlot === 'blue_2') return 2;
  if (fighterIdOrSlot === 'blue_3' || fighterIdOrSlot === 'red_3') return 3;
  // Deterministic fallback hash for arbitrary custom IDs
  let h = 0;
  for (let i = 0; i < fighterIdOrSlot.length; i++) {
    h = (h * 31 + fighterIdOrSlot.charCodeAt(i)) | 0;
  }
  return Math.abs(h) % MAX_FIGHTER_SLOTS;
}

const ARM_PARTS: ReadonlySet<BodyPartName> = new Set<BodyPartName>([
  'upperArmL',
  'lowerArmL',
  'handL',
  'upperArmR',
  'lowerArmR',
  'handR',
]);

const DISTAL_ARM_PARTS: ReadonlySet<BodyPartName> = new Set<BodyPartName>([
  'lowerArmL',
  'handL',
  'lowerArmR',
  'handR',
]);

const UPPER_CORE_PARTS: ReadonlySet<BodyPartName> = new Set<BodyPartName>([
  'head',
]);

export function isArmBodyPart(partName?: BodyPartName): boolean {
  return partName !== undefined && ARM_PARTS.has(partName);
}

/**
 * Pack 16-bit membership mask and 16-bit filter mask into Rapier's 32-bit interaction group.
 */
export function makeCollisionGroups(membership: number, filter: number): number {
  return (((membership & 0xffff) << 16) | (filter & 0xffff)) >>> 0;
}

export function getFighterBodyCollisionGroups(
  fighterIdOrSlot: FighterId | number,
  partName?: BodyPartName,
): number {
  const slot = resolveFighterSlot(fighterIdOrSlot);
  const isArm = isArmBodyPart(partName);
  const otherFighters = getOtherFightersMask(slot);

  if (isArm) {
    // Upper arms ignore own CORE so shoulders never jam; distal forearm/hand segments
    // collide with own torso & head (non-adjacent) to eliminate arm-through-chest clipping!
    const isDistalArm = partName !== undefined && DISTAL_ARM_PARTS.has(partName);
    const armFilter =
      GROUP_ARENA |
      GROUP_PROPS |
      GROUP_DISARMED_WEAPON |
      otherFighters |
      (isDistalArm ? getSlotCoreGroup(slot) : 0);
    return makeCollisionGroups(getSlotArmGroup(slot), armFilter);
  }

  const isUpperCore = partName !== undefined && UPPER_CORE_PARTS.has(partName);
  const isShin = partName === 'shinL' || partName === 'shinR';

  // Core (pelvis, abdomen, chest, clavicles, head, legs) collides with own held weapon blade/spear-shaft (when enabled),
  // head collides with own distal forearms/hands, shinL <-> shinR collide via GROUP_SHIN,
  // and all parts collide with ALL other fighters, arena, props, and loose disarmed weapons.
  const membership = getSlotCoreGroup(slot) | (isShin ? GROUP_SHIN : 0);
  const filter =
    GROUP_ARENA |
    GROUP_PROPS |
    GROUP_DISARMED_WEAPON |
    otherFighters |
    getSlotWeaponGroup(slot) |
    (isUpperCore ? getSlotArmGroup(slot) : 0) |
    (isShin ? GROUP_SHIN : 0);
  return makeCollisionGroups(membership, filter);
}

/**
 * Weapon collision groups.
 * - Held primary blades (`collideWithOwnCore = true`) collide with own CORE (chest/abdomen/clavicles/head/pelvis/legs)
 *   to block blade-through-own-torso clipping while ignoring own ARM.
 * - Hilts, crossguards, shields, and boxing gloves ignore own CORE so close guards never jam.
 * - Disarmed loose weapons move to GROUP_DISARMED_WEAPON and collide with ALL fighters & arena/props
 *   so fighters can trip over dropped weapons on the ground!
 */
export function getFighterWeaponCollisionGroups(
  fighterIdOrSlot: FighterId | number,
  disarmed = false,
  collideWithOwnCore = false,
): number {
  const slot = resolveFighterSlot(fighterIdOrSlot);
  if (disarmed) {
    return makeCollisionGroups(
      GROUP_DISARMED_WEAPON,
      GROUP_ARENA | GROUP_PROPS | GROUP_DISARMED_WEAPON | ALL_SLOTS_MASK,
    );
  }

  const otherFighters = getOtherFightersMask(slot);
  const filter =
    GROUP_ARENA |
    GROUP_PROPS |
    GROUP_DISARMED_WEAPON |
    otherFighters |
    (collideWithOwnCore ? getSlotCoreGroup(slot) : 0);
  return makeCollisionGroups(getSlotWeaponGroup(slot), filter);
}

export function getArenaCollisionGroups(): number {
  return makeCollisionGroups(GROUP_ARENA, GROUP_ALL);
}

export function getPropCollisionGroups(): number {
  return makeCollisionGroups(GROUP_PROPS, GROUP_ALL);
}

export interface ColliderMeta {
  kind:
    | 'limb'
    | 'blade'
    | 'spearhead'
    | 'macehead'
    | 'shaft'
    | 'crossguard'
    | 'hilt'
    | 'shield'
    | 'fist'
    | 'arena'
    | 'prop';
  fighterId?: FighterId;
  team?: TeamId;
  slotIndex?: number;
  bodyPart?: BodyPartName;
  weaponPreset?: WeaponPresetId;
  propId?: string;
  isTrippable?: boolean;
}
