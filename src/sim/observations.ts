// Physically grounded observation pipeline:
// - Head-gaze visual cone (<= 35 deg fovea, 35..100 deg periphery, > 100 deg blind rear)
// - 2D analytical wall/pillar line-of-sight occlusion + coarse rear/occluded auditory cues
// - Visual delay buffer (160-320 ms+ baseline with CNS/acidosis modulation), including oppYielded & armor
// - Biologically distinct ~70 ms somatosensory tactile (Fuhlen) buffer
// - Deterministic seeded Box-Muller Gaussian uncertainty + true peripheral tunnel vision + CNS/hypovolemic blur
// - 8-ray egocentric obstacle clearance fan + escape doorway bearing

import { sampleArenaHeightAt } from './arenas';
import { armorMaterialToScalar, BARE_SKIN_MATERIAL } from './armor';
import { getConflictProfile } from './bioEconomics';
import { toBioenergeticsObservation } from './bioenergetics';
import { resolveFighterSlot } from './collisionGroups';
import {
  type EquippedWeaponRig,
  getWeaponTipWorldPos,
  getWeaponTipWorldVel,
  getWeaponWorldAxisAndEdge,
  getWeaponWorldTransform,
  isHeldPrimaryWeapon,
} from './equipment';
import { type HumanoidRig, readJointAngles } from './humanoid';
import { clamp, dotVec3, lenVec3, normalizeVec3, rotateVec3ByQuat, subVec3 } from './math';
import {
  ANATOMICAL_REGIONS,
  isPhysiologicallyIncapacitated,
  toPhysiologyObservation,
} from './physiology';
import type {
  ArenaConfig,
  ArmorMaterialMap,
  ArmorMaterialProfile,
  AudioPresenceCue,
  BodyPartName,
  CoPlayerObservation,
  EntityObservation,
  FighterId,
  HeightmapObservation,
  ObservableSocialCues,
  Observation,
  OpponentArmorSummary,
  ProprioObservation,
  RulesetId,
  Vec3,
  WeaponPresetId,
} from './types';

type ArmorMapLike = Partial<Record<BodyPartName, ArmorMaterialProfile>> | ArmorMaterialMap;

export const TACTILE_DELAY_SEC = 0.07;
const FOVEA_HALF_ANGLE_RAD = (35 * Math.PI) / 180;
const TUNNEL_FOVEA_ANGLE_RAD = (30 * Math.PI) / 180;
const PERIPHERAL_MAX_ANGLE_RAD = (100 * Math.PI) / 180;
const OBSTACLE_RAY_MAX_M = 4.5;
const MAX_VISUAL_BUFFER_SEC = 0.75;
const MAX_TACTILE_BUFFER_SEC = 0.65;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeStepRng(
  worldSeed: number,
  fighterSlot: number,
  stepIndex: number,
  channelTag = 0,
): () => number {
  let h = (worldSeed ^ 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (fighterSlot + 1), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (stepIndex + 17), 0xc2b2ae35) >>> 0;
  h = (h ^ Math.imul(channelTag + 31, 0x27d4eb2f)) >>> 0;
  return mulberry32(h);
}

function sampleGaussian(rng: () => number): number {
  const u1 = clamp(rng(), 1e-7, 1 - 1e-7);
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Heading-aligned local horizontal frame:
 * localZ = forward (+sinYaw, +cosYaw), localX = left (+cosYaw, -sinYaw), localY = up.
 */
function toHeadingLocal(v: Vec3, yaw: number): Vec3 {
  const s = Math.sin(yaw);
  const c = Math.cos(yaw);
  return {
    x: v.x * c - v.z * s,
    y: v.y,
    z: v.x * s + v.z * c,
  };
}

function computeHeadGazeXZ(selfRig: HumanoidRig): { x: number; z: number } {
  const hRot = selfRig.parts.head.rotation();
  const fwd = rotateVec3ByQuat(
    { x: 0, y: 0, z: 1 },
    { x: hRot.x, y: hRot.y, z: hRot.z, w: hRot.w },
  );
  const hLen = Math.hypot(fwd.x, fwd.z);
  if (hLen > 0.15) {
    return { x: fwd.x / hLen, z: fwd.z / hLen };
  }
  return { x: Math.sin(selfRig.facingYaw), z: Math.cos(selfRig.facingYaw) };
}

function segmentIntersectsAABB2D(
  ax: number,
  az: number,
  bx: number,
  bz: number,
  minX: number,
  maxX: number,
  minZ: number,
  maxZ: number,
): boolean {
  const dx = bx - ax;
  const dz = bz - az;
  let tMin = 0;
  let tMax = 1;

  if (Math.abs(dx) < 1e-8) {
    if (ax < minX || ax > maxX) return false;
  } else {
    const invDx = 1 / dx;
    let t1 = (minX - ax) * invDx;
    let t2 = (maxX - ax) * invDx;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return false;
  }

  if (Math.abs(dz) < 1e-8) {
    if (az < minZ || az > maxZ) return false;
  } else {
    const invDz = 1 / dz;
    let t1 = (minZ - az) * invDz;
    let t2 = (maxZ - az) * invDz;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return false;
  }

  return tMax > 0.01 && tMin < 0.99;
}

function rayDistanceAABB2D(
  ox: number,
  oz: number,
  dx: number,
  dz: number,
  minX: number,
  maxX: number,
  minZ: number,
  maxZ: number,
  maxRange: number,
): number {
  let tMin = 0;
  let tMax = maxRange;

  if (Math.abs(dx) < 1e-8) {
    if (ox < minX || ox > maxX) return maxRange;
  } else {
    const invDx = 1 / dx;
    let t1 = (minX - ox) * invDx;
    let t2 = (maxX - ox) * invDx;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return maxRange;
  }

  if (Math.abs(dz) < 1e-8) {
    if (oz < minZ || oz > maxZ) return maxRange;
  } else {
    const invDz = 1 / dz;
    let t1 = (minZ - oz) * invDz;
    let t2 = (maxZ - oz) * invDz;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return maxRange;
  }

  if (tMax <= 0) return maxRange;
  return tMin >= 0 ? Math.min(tMin, maxRange) : maxRange;
}

function isLineOfSightOccluded(arena: ArenaConfig, originPos: Vec3, targetPos: Vec3): boolean {
  const minEyeY = Math.min(originPos.y, targetPos.y) - 0.15;
  const maxEyeY = Math.max(originPos.y, targetPos.y) + 0.15;
  for (const box of arena.staticBoxes) {
    if (box.kind !== 'pillar' && box.kind !== 'wall') continue;
    const boxTop = box.position.y + box.halfExtents.y;
    const boxBot = box.position.y - box.halfExtents.y;
    if (boxTop < minEyeY || boxBot > maxEyeY) continue;
    if (
      segmentIntersectsAABB2D(
        originPos.x,
        originPos.z,
        targetPos.x,
        targetPos.z,
        box.position.x - box.halfExtents.x,
        box.position.x + box.halfExtents.x,
        box.position.z - box.halfExtents.z,
        box.position.z + box.halfExtents.z,
      )
    ) {
      return true;
    }
  }
  return false;
}

function computeTargetVisibility(
  arena: ArenaConfig,
  selfHeadPos: Vec3,
  gazeXZ: { x: number; z: number },
  targetPos: Vec3,
): { isVisible: boolean; visibility: number; gazeAngleRad: number } {
  const dx = targetPos.x - selfHeadPos.x;
  const dz = targetPos.z - selfHeadPos.z;
  const hDist = Math.hypot(dx, dz);
  if (hDist < 0.05) {
    return { isVisible: true, visibility: 1.0, gazeAngleRad: 0 };
  }
  const cosAngle = clamp((dx * gazeXZ.x + dz * gazeXZ.z) / hDist, -1, 1);
  const gazeAngleRad = Math.acos(cosAngle);

  if (gazeAngleRad > PERIPHERAL_MAX_ANGLE_RAD) {
    return { isVisible: false, visibility: 0, gazeAngleRad };
  }
  if (isLineOfSightOccluded(arena, selfHeadPos, targetPos)) {
    return { isVisible: false, visibility: 0, gazeAngleRad };
  }
  if (gazeAngleRad <= FOVEA_HALF_ANGLE_RAD) {
    return { isVisible: true, visibility: 1.0, gazeAngleRad };
  }
  const periT = clamp(
    (gazeAngleRad - FOVEA_HALF_ANGLE_RAD) /
      (PERIPHERAL_MAX_ANGLE_RAD - FOVEA_HALF_ANGLE_RAD),
    0,
    1,
  );
  return {
    isVisible: true,
    visibility: clamp(1.0 - 0.75 * periT, 0.25, 1.0),
    gazeAngleRad,
  };
}

function computeObstacleRays8(
  arena: ArenaConfig,
  selfPos: Vec3,
  facingYaw: number,
  dynamicPropStates: Array<{
    id: string;
    kind: string;
    pos: Vec3;
    vel: Vec3;
    isTrippable?: boolean;
    halfExtents?: Vec3;
    radius?: number;
  }>,
): number[] {
  const rays: number[] = [];
  const waistY = selfPos.y;
  const propSpecLookup = new Map<string, { hx: number; hz: number; isTrippable?: boolean }>();
  for (const dp of arena.dynamicProps) {
    propSpecLookup.set(dp.id, {
      hx: dp.radius ?? dp.halfExtents.x,
      hz: dp.radius ?? dp.halfExtents.z,
      isTrippable: dp.isTrippable,
    });
  }

  for (let k = 0; k < 8; k++) {
    const angle = facingYaw + k * (Math.PI * 0.25);
    const dx = Math.sin(angle);
    const dz = Math.cos(angle);
    let minDist = OBSTACLE_RAY_MAX_M;

    for (const box of arena.staticBoxes) {
      if (box.kind !== 'pillar' && box.kind !== 'wall') continue;
      const boxTop = box.position.y + box.halfExtents.y;
      const boxBot = box.position.y - box.halfExtents.y;
      if (boxTop < waistY - 0.45 || boxBot > waistY + 0.9) continue;
      const d = rayDistanceAABB2D(
        selfPos.x,
        selfPos.z,
        dx,
        dz,
        box.position.x - box.halfExtents.x,
        box.position.x + box.halfExtents.x,
        box.position.z - box.halfExtents.z,
        box.position.z + box.halfExtents.z,
        OBSTACLE_RAY_MAX_M,
      );
      if (d < minDist) minDist = d;
    }

    for (const prop of dynamicPropStates) {
      const specInfo = propSpecLookup.get(prop.id);
      const isTrippable = prop.isTrippable ?? specInfo?.isTrippable ?? false;
      if (isTrippable) continue;
      const hx = prop.radius ?? prop.halfExtents?.x ?? specInfo?.hx ?? 0.32;
      const hz = prop.radius ?? prop.halfExtents?.z ?? specInfo?.hz ?? 0.32;
      const d = rayDistanceAABB2D(
        selfPos.x,
        selfPos.z,
        dx,
        dz,
        prop.pos.x - hx,
        prop.pos.x + hx,
        prop.pos.z - hz,
        prop.pos.z + hz,
        OBSTACLE_RAY_MAX_M,
      );
      if (d < minDist) minDist = d;
    }

    rays.push(clamp(minDist / OBSTACLE_RAY_MAX_M, 0, 1));
  }
  return rays;
}

function computeEscapeExitBearing(
  arena: ArenaConfig,
  selfPos: Vec3,
  facingYaw: number,
): [number, number, number] {
  let targetWorld: Vec3 | null = null;
  let bestDist = Number.POSITIVE_INFINITY;

  if (arena.escapeExits && arena.escapeExits.length > 0) {
    for (const ex of arena.escapeExits) {
      const d = Math.hypot(ex.position.x - selfPos.x, ex.position.z - selfPos.z);
      if (d < bestDist) {
        bestDist = d;
        targetWorld = ex.position;
      }
    }
  } else {
    // Open-perimeter arena: shortest vector to playable boundary
    const hw = arena.playableHalfWidth;
    const hd = arena.playableHalfDepth;
    const candidates: Array<{ x: number; z: number }> = [
      { x: -hw, z: selfPos.z },
      { x: hw, z: selfPos.z },
      { x: selfPos.x, z: -hd },
      { x: selfPos.x, z: hd },
    ];
    for (const c of candidates) {
      const d = Math.hypot(c.x - selfPos.x, c.z - selfPos.z);
      if (d < bestDist) {
        bestDist = d;
        targetWorld = { x: c.x, y: selfPos.y, z: c.z };
      }
    }
  }

  if (!targetWorld) return [0, 1, 1];
  const delta = subVec3(targetWorld, selfPos);
  const local = toHeadingLocal(delta, facingYaw);
  const horiz = Math.hypot(local.x, local.z);
  if (horiz < 1e-4) return [0, 1, 0];
  return [local.x / horiz, local.z / horiz, clamp(horiz / 10.0, 0, 1)];
}

function buildOpponentArmorSummary(
  armorMap: ArmorMapLike | undefined,
  oppWeapon: EquippedWeaponRig,
): OpponentArmorSummary {
  const hasShield = Boolean(
    oppWeapon.spec.hasShield && oppWeapon.shieldAttachedToHand && oppWeapon.shieldCollider,
  );
  if (!armorMap) {
    return {
      headPlate: 0,
      chestPlate: 0,
      abdomenPlate: 0,
      limbPlate: 0,
      hasShield,
    };
  }
  const headPlate = armorMaterialToScalar(armorMap.head ?? BARE_SKIN_MATERIAL);
  const chestPlate = armorMaterialToScalar(armorMap.chest ?? BARE_SKIN_MATERIAL);
  const abdomenPlate = armorMaterialToScalar(armorMap.abdomen ?? BARE_SKIN_MATERIAL);
  const limbPlate =
    (armorMaterialToScalar(armorMap.upperArmR ?? BARE_SKIN_MATERIAL) +
      armorMaterialToScalar(armorMap.lowerArmR ?? BARE_SKIN_MATERIAL) +
      armorMaterialToScalar(armorMap.thighR ?? BARE_SKIN_MATERIAL) +
      armorMaterialToScalar(armorMap.shinR ?? BARE_SKIN_MATERIAL)) *
    0.25;
  return { headPlate, chestPlate, abdomenPlate, limbPlate, hasShield };
}

interface RawCoPlayerFrame {
  id: FighterId;
  team: 'red' | 'blue';
  isAlly: boolean;
  alive: boolean;
  staggered: boolean;
  worldPelvisPos: Vec3;
  worldPelvisVel: Vec3;
  worldHeadPos: Vec3;
  worldForwardXZ: { x: number; z: number };
  worldWeaponTipPos: Vec3;
  integrityMin: number;
  reachRatio: number;
}

interface DelayedVisualSnapshot {
  time: number;
  oppPelvisPos: Vec3;
  oppPelvisVel: Vec3;
  oppTorsoPos: Vec3;
  oppHeadPos: Vec3;
  oppWeaponPos: Vec3 | null;
  oppWeaponVel: Vec3 | null;
  oppWeaponTipPos: Vec3 | null;
  oppWeaponTipVel: Vec3 | null;
  oppAlive: boolean;
  oppYielded: boolean;
  oppHasWeapon: boolean;
  oppArmorSummary: OpponentArmorSummary;
  oppMorphology: { heightScale: number; armLengthScale: number; massRatio: number };
  nearbyProps: Array<{ id: string; kind: string; pos: Vec3; vel: Vec3; isTrippable?: boolean }>;
  coPlayersRaw: RawCoPlayerFrame[];
  nearestTrippable?: [number, number, number];
}

interface TactileSample {
  time: number;
  force: Vec3;
}

export class ObservationBuilder {
  private delayBuffers = new Map<FighterId, DelayedVisualSnapshot[]>();
  private tactileHistory = new Map<FighterId, TactileSample[]>();
  private tactileCurrentForce = new Map<FighterId, Vec3>();
  private lastVisibleOppPos = new Map<FighterId, Vec3>();
  private lastRecordedTime = 0;

  public reset(): void {
    this.delayBuffers.clear();
    this.tactileHistory.clear();
    this.tactileCurrentForce.clear();
    this.lastVisibleOppPos.clear();
    this.lastRecordedTime = 0;
  }

  public recordImmediateBladeContactForce(
    fighterId: FighterId,
    force: Vec3,
    simTime?: number,
  ): void {
    const t = simTime ?? this.lastRecordedTime;
    this.lastRecordedTime = Math.max(this.lastRecordedTime, t);

    const prev = this.tactileCurrentForce.get(fighterId) ?? { x: 0, y: 0, z: 0 };
    const nextMag = lenVec3(force);
    const prevMag = lenVec3(prev);
    const cur = nextMag >= prevMag ? { ...force } : { ...prev };
    this.tactileCurrentForce.set(fighterId, cur);

    let ring = this.tactileHistory.get(fighterId);
    if (!ring) {
      ring = [];
      this.tactileHistory.set(fighterId, ring);
    }
    if (ring.length > 0 && Math.abs(ring[ring.length - 1].time - t) < 1e-6) {
      ring[ring.length - 1].force = { ...cur };
    } else {
      ring.push({ time: t, force: { ...cur } });
    }
    const cutoff = t - MAX_TACTILE_BUFFER_SEC;
    while (ring.length > 2 && ring[1].time < cutoff) {
      ring.shift();
    }
  }

  public decayContactForces(simTime?: number): void {
    const t = simTime ?? this.lastRecordedTime;
    for (const [id, f] of this.tactileCurrentForce.entries()) {
      const mag = lenVec3(f);
      const nextForce =
        mag < 0.5
          ? { x: 0, y: 0, z: 0 }
          : { x: f.x * 0.55, y: f.y * 0.55, z: f.z * 0.55 };
      this.tactileCurrentForce.set(id, nextForce);

      let ring = this.tactileHistory.get(id);
      if (!ring) {
        ring = [];
        this.tactileHistory.set(id, ring);
      }
      if (ring.length === 0 || t > ring[ring.length - 1].time + 1e-6) {
        ring.push({ time: t, force: { ...nextForce } });
        const cutoff = t - MAX_TACTILE_BUFFER_SEC;
        while (ring.length > 2 && ring[1].time < cutoff) {
          ring.shift();
        }
      }
    }
  }

  private sampleDelayedTactileForce(fighterId: FighterId, simTime: number): Vec3 {
    const ring = this.tactileHistory.get(fighterId);
    if (!ring || ring.length === 0) {
      return { x: 0, y: 0, z: 0 };
    }
    const targetTime = simTime - TACTILE_DELAY_SEC;
    if (targetTime + 1e-6 < ring[0].time) {
      return { x: 0, y: 0, z: 0 };
    }

    let matched = ring[0];
    for (let i = 1; i < ring.length; i++) {
      if (ring[i].time <= targetTime + 1e-6) {
        matched = ring[i];
      } else {
        break;
      }
    }

    const age = targetTime - matched.time;
    if (age <= 0.08) {
      return { ...matched.force };
    }
    const fade = Math.exp(-(age - 0.08) * 14);
    if (fade < 0.01) return { x: 0, y: 0, z: 0 };
    return {
      x: matched.force.x * fade,
      y: matched.force.y * fade,
      z: matched.force.z * fade,
    };
  }

  public buildObservation(params: {
    simTime: number;
    visualDelayMs: number;
    effectiveVisualDelayMs?: number;
    selfRig: HumanoidRig;
    selfWeapon: EquippedWeaponRig;
    oppRig: HumanoidRig;
    oppWeapon: EquippedWeaponRig;
    allFighters?: Array<{
      rig: HumanoidRig;
      weapon: EquippedWeaponRig;
      armorMaterialMap?: ArmorMapLike;
    }>;
    arena: ArenaConfig;
    rulesetId: RulesetId;
    weaponPreset: WeaponPresetId;
    dynamicPropStates: Array<{
      id: string;
      kind: string;
      pos: Vec3;
      vel: Vec3;
      isTrippable?: boolean;
      halfExtents?: Vec3;
      radius?: number;
    }>;
    disarmedFloorWeapons?: Array<{ id: string; pos: Vec3; vel: Vec3 }>;
    oppArmorMaterialMap?: ArmorMapLike;
    socialCues?: ObservableSocialCues;
    worldSeed?: number;
    stepIndex?: number;
  }): Observation {
    const {
      simTime,
      visualDelayMs,
      effectiveVisualDelayMs,
      selfRig,
      selfWeapon,
      oppRig,
      oppWeapon,
      allFighters,
      arena,
      rulesetId,
      weaponPreset,
      dynamicPropStates,
      disarmedFloorWeapons = [],
      oppArmorMaterialMap,
      socialCues,
      worldSeed = 1337,
      stepIndex = Math.round(simTime * 30),
    } = params;

    this.lastRecordedTime = Math.max(this.lastRecordedTime, simTime);
    const selfId = selfRig.fighterId;
    const slotIndex = resolveFighterSlot(selfId);

    // 1. Immediate Self Proprioception + ~70 ms Tactile Fuhlen
    const pPos = selfRig.parts.pelvis.translation();
    const pVel = selfRig.parts.pelvis.linvel();
    const pRot = selfRig.parts.pelvis.rotation();
    const chestRot = selfRig.parts.chest.rotation();
    const torsoUp = rotateVec3ByQuat(
      { x: 0, y: 1, z: 0 },
      { x: chestRot.x, y: chestRot.y, z: chestRot.z, w: chestRot.w },
    );

    const sampleGround = (x: number, z: number) => sampleArenaHeightAt(arena, x, z);
    const footLPos = selfRig.parts.footL.translation();
    const footRPos = selfRig.parts.footR.translation();
    const footLGrounded = footLPos.y - 0.045 - sampleGround(footLPos.x, footLPos.z) < 0.14;
    const footRGrounded = footRPos.y - 0.045 - sampleGround(footRPos.x, footRPos.z) < 0.14;
    const groundedFeet = (footLGrounded ? 1 : 0) + (footRGrounded ? 1 : 0);

    const hasPrimaryWeapon =
      !selfWeapon.disarmed &&
      selfWeapon.attachedToHand &&
      isHeldPrimaryWeapon(selfWeapon.spec);
    const hasOffhandItem = Boolean(
      (selfWeapon.spec.hasShield &&
        selfWeapon.shieldAttachedToHand &&
        selfWeapon.shieldCollider) ||
        selfWeapon.offhandGripActive,
    );
    const selfWTransform =
      !selfWeapon.disarmed && selfWeapon.attachedToHand
        ? getWeaponWorldTransform(selfWeapon)
        : null;
    const selfWeaponAxis = getWeaponWorldAxisAndEdge(selfWeapon);
    const tactileForce = this.sampleDelayedTactileForce(selfId, simTime);

    const proprio: ProprioObservation = {
      pelvisPos: { x: pPos.x, y: pPos.y, z: pPos.z },
      pelvisVel: { x: pVel.x, y: pVel.y, z: pVel.z },
      pelvisQuat: { x: pRot.x, y: pRot.y, z: pRot.z, w: pRot.w },
      torsoUpY: torsoUp.y,
      facingYaw: selfRig.facingYaw,
      consciousness: selfRig.physiology.consciousness,
      staggerRemaining: selfRig.staggerTimer,
      stiffnessScale: clamp(1 - selfRig.staggerTimer * 1.1, 0.35, 1),
      weaponHeld: hasPrimaryWeapon || hasOffhandItem,
      hasPrimaryWeapon,
      hasOffhandItem,
      weaponPos: selfWTransform ? { ...selfWTransform.position } : null,
      weaponVel: selfWTransform ? { ...selfWTransform.linvel } : null,
      weaponAxisWorld: selfWeaponAxis ? { ...selfWeaponAxis.axis } : null,
      weaponEdgeNormalWorld: selfWeaponAxis ? { ...selfWeaponAxis.edgeNormal } : null,
      bladeContactForce: tactileForce,
      bladeContactMagnitude: lenVec3(tactileForce),
      jointAngles: readJointAngles(selfRig),
      groundedFeet,
      morphology: {
        heightScale: selfRig.morphology.heightScale,
        armLengthScale: selfRig.morphology.armLengthScale,
        legLengthScale: selfRig.morphology.legLengthScale,
        torsoBulk: selfRig.morphology.torsoBulk,
        massRatio: selfRig.metrics.massRatio,
        vo2Max: selfRig.morphology.vo2Max,
        reactionDelayMs: selfRig.morphology.reactionDelayMs,
        metabolicCostRate: selfRig.metrics.metabolicCostRate,
      },
      physiology: toPhysiologyObservation(selfRig.physiology),
      bioenergetics: toBioenergeticsObservation(selfRig.bioenergetics),
    };

    // 2. Egocentric Terrain Heightmap (9x9 around own pelvis) + Obstacle Rays + Escape Bearing
    const gridSize = 9;
    const cellSpacing = 0.35;
    const heights: number[] = new Array(gridSize * gridSize);
    const sinY = Math.sin(selfRig.facingYaw);
    const cosY = Math.cos(selfRig.facingYaw);
    let idx = 0;
    for (let gz = -4; gz <= 4; gz++) {
      const lz = gz * cellSpacing;
      for (let gx = -4; gx <= 4; gx++) {
        const lx = gx * cellSpacing;
        const wx = pPos.x + lx * cosY + lz * sinY;
        const wz = pPos.z - lx * sinY + lz * cosY;
        heights[idx++] = sampleGround(wx, wz) - arena.floorY;
      }
    }
    const terrainHeightmap: HeightmapObservation = {
      origin: { x: pPos.x, y: arena.floorY, z: pPos.z },
      yaw: selfRig.facingYaw,
      gridSize,
      cellSpacing,
      heights,
    };

    const obstacleRays8 = computeObstacleRays8(
      arena,
      proprio.pelvisPos,
      selfRig.facingYaw,
      dynamicPropStates,
    );
    const escapeExitBearing = computeEscapeExitBearing(
      arena,
      proprio.pelvisPos,
      selfRig.facingYaw,
    );

    // 3. Snapshot True World External State -> Push into Fighter Visual Delay Ring
    const oppPelvis = oppRig.parts.pelvis.translation();
    const oppPelvisVel = oppRig.parts.pelvis.linvel();
    const oppChest = oppRig.parts.chest.translation();
    const oppHead = oppRig.parts.head.translation();
    const oppHasWeapon =
      !oppWeapon.disarmed &&
      oppWeapon.attachedToHand &&
      isHeldPrimaryWeapon(oppWeapon.spec);
    const oppWTransform =
      !oppWeapon.disarmed && oppWeapon.attachedToHand
        ? getWeaponWorldTransform(oppWeapon)
        : null;
    const oppHandRPos = oppRig.parts.handR.translation();
    const oppHandRVel = oppRig.parts.handR.linvel();
    const oppWeaponTipPos = oppHasWeapon
      ? getWeaponTipWorldPos(oppWeapon, oppHandRPos)
      : null;
    const oppWeaponTipVel = oppHasWeapon
      ? getWeaponTipWorldVel(oppWeapon, oppHandRVel)
      : null;
    const oppAlive =
      !isPhysiologicallyIncapacitated(oppRig.physiology) &&
      !oppRig.escaped &&
      oppRig.combatStatus !== 'INCAPACITATED' &&
      oppRig.combatStatus !== 'RINGED_OUT';

    const rosterList = allFighters ?? [{ rig: oppRig, weapon: oppWeapon }];
    const coPlayersRaw: RawCoPlayerFrame[] = [];
    for (const entry of rosterList) {
      if (entry.rig.fighterId === selfId) continue;
      if (coPlayersRaw.length >= 3) break;
      const other = entry.rig;
      const op = other.parts.pelvis.translation();
      const ov = other.parts.pelvis.linvel();
      const oh = other.parts.head.translation();
      const oHand = other.parts.handR.translation();
      const oTip = getWeaponTipWorldPos(entry.weapon, oHand);

      let integrityMin = 1;
      for (const regionName of ANATOMICAL_REGIONS) {
        integrityMin = Math.min(integrityMin, other.physiology.regions[regionName].integrity);
      }
      const otherAlive =
        !isPhysiologicallyIncapacitated(other.physiology) &&
        !other.escaped &&
        other.combatStatus !== 'INCAPACITATED' &&
        other.combatStatus !== 'RINGED_OUT';

      coPlayersRaw.push({
        id: other.fighterId,
        team: other.team,
        isAlly: other.team === selfRig.team,
        alive: otherAlive,
        staggered: other.staggerTimer > 0.05,
        worldPelvisPos: { x: op.x, y: op.y, z: op.z },
        worldPelvisVel: { x: ov.x, y: ov.y, z: ov.z },
        worldHeadPos: { x: oh.x, y: oh.y, z: oh.z },
        worldForwardXZ: { x: Math.sin(other.facingYaw), z: Math.cos(other.facingYaw) },
        worldWeaponTipPos: oTip,
        integrityMin,
        reachRatio: other.morphology.heightScale * other.morphology.armLengthScale,
      });
    }

    // Closest trippable hazard (cobblestone or disarmed weapon) visible/unoccluded
    let nearestTrippable: [number, number, number] | undefined;
    let bestTripDist = 8.0;
    const selfHeadPosNow = selfRig.parts.head.translation();
    const tripCandidates: Array<{ pos: Vec3 }> = [];
    for (const dp of dynamicPropStates) {
      if (dp.isTrippable) tripCandidates.push({ pos: dp.pos });
    }
    for (const dw of disarmedFloorWeapons) {
      tripCandidates.push({ pos: dw.pos });
    }
    for (const tc of tripCandidates) {
      const local = toHeadingLocal(subVec3(tc.pos, proprio.pelvisPos), selfRig.facingYaw);
      const d = Math.hypot(local.x, local.z);
      if (d < bestTripDist) {
        if (d > 1.2 && isLineOfSightOccluded(arena, selfHeadPosNow, tc.pos)) continue;
        bestTripDist = d;
        nearestTrippable = [local.x, local.z, d];
      }
    }

    const snap: DelayedVisualSnapshot = {
      time: simTime,
      oppPelvisPos: { x: oppPelvis.x, y: oppPelvis.y, z: oppPelvis.z },
      oppPelvisVel: { x: oppPelvisVel.x, y: oppPelvisVel.y, z: oppPelvisVel.z },
      oppTorsoPos: { x: oppChest.x, y: oppChest.y, z: oppChest.z },
      oppHeadPos: { x: oppHead.x, y: oppHead.y, z: oppHead.z },
      oppWeaponPos: oppWTransform ? { ...oppWTransform.position } : null,
      oppWeaponVel: oppWTransform ? { ...oppWTransform.linvel } : null,
      oppWeaponTipPos: oppWeaponTipPos ? { ...oppWeaponTipPos } : null,
      oppWeaponTipVel: oppWeaponTipVel ? { ...oppWeaponTipVel } : null,
      oppAlive,
      oppYielded: oppRig.yielded,
      oppHasWeapon,
      oppArmorSummary: buildOpponentArmorSummary(oppArmorMaterialMap, oppWeapon),
      oppMorphology: {
        heightScale: oppRig.morphology.heightScale,
        armLengthScale: oppRig.morphology.armLengthScale,
        massRatio: oppRig.metrics.massRatio,
      },
      nearbyProps: dynamicPropStates.slice(0, 12).map((p) => ({
        id: p.id,
        kind: p.kind,
        pos: { ...p.pos },
        vel: { ...p.vel },
        isTrippable: p.isTrippable,
      })),
      coPlayersRaw,
      nearestTrippable,
    };

    let buffer = this.delayBuffers.get(selfId);
    if (!buffer) {
      buffer = [];
      this.delayBuffers.set(selfId, buffer);
    }
    if (buffer.length > 0 && Math.abs(buffer[buffer.length - 1].time - simTime) < 1e-6) {
      buffer[buffer.length - 1] = snap;
    } else {
      buffer.push(snap);
    }
    const keepAfter = simTime - MAX_VISUAL_BUFFER_SEC;
    while (buffer.length > 2 && buffer[1].time < keepAfter) {
      buffer.shift();
    }

    const delayMs = effectiveVisualDelayMs ?? visualDelayMs;
    const targetVisTime = Math.max(0, simTime - delayMs * 0.001);
    let delayed = buffer[0];
    for (let i = 1; i < buffer.length; i++) {
      if (buffer[i].time <= targetVisTime + 1e-6) {
        delayed = buffer[i];
      } else {
        break;
      }
    }

    // 4. Evaluate Head-Gaze Visual Field, Wall/Pillar LOS Occlusion & Sensory Uncertainty
    const selfHeadPos = {
      x: selfHeadPosNow.x,
      y: selfHeadPosNow.y,
      z: selfHeadPosNow.z,
    };
    const gazeXZ = computeHeadGazeXZ(selfRig);
    const oppVis = computeTargetVisibility(
      arena,
      selfHeadPos,
      gazeXZ,
      delayed.oppHeadPos,
    );

    const stress = clamp(selfRig.physiology.stress, 0, 1);
    const cnsShock = clamp(selfRig.physiology.cnsShock, 0, 1);
    const bloodFraction = clamp(selfRig.physiology.bloodFraction, 0, 1);

    const highStressFactor = stress >= 0.7 ? clamp((stress - 0.7) / 0.3, 0, 1) : 0;
    const cnsImpair = cnsShock > 0.15 ? clamp((cnsShock - 0.15) / 0.85, 0, 1) : 0;
    const hypoImpair =
      bloodFraction < 0.7 ? clamp((0.7 - bloodFraction) / 0.3, 0, 1) : 0;
    const globalImpair = Math.max(cnsImpair, hypoImpair);
    const globalPosStd = globalImpair * 0.18;
    const globalVelStd = globalImpair * 0.75;

    const computeAngularUncertainty = (gazeAngleRad: number, visibility: number) => {
      let tunnelPosStd = 0.002;
      let tunnelVelStd = 0.008;
      if (gazeAngleRad > TUNNEL_FOVEA_ANGLE_RAD) {
        if (gazeAngleRad > FOVEA_HALF_ANGLE_RAD) {
          const periT = clamp(
            (gazeAngleRad - FOVEA_HALF_ANGLE_RAD) /
              (PERIPHERAL_MAX_ANGLE_RAD - FOVEA_HALF_ANGLE_RAD),
            0.15,
            1.0,
          );
          tunnelPosStd =
            (0.015 + (0.14 + 0.30 * highStressFactor) * (0.2 + 0.8 * highStressFactor)) *
            periT +
            (1 - visibility) * 0.03;
          tunnelVelStd =
            (0.06 + (0.55 + 1.05 * highStressFactor) * (0.2 + 0.8 * highStressFactor)) *
            periT;
        } else {
          // 30..35 deg transition band
          tunnelPosStd = 0.004 + 0.012 * highStressFactor;
          tunnelVelStd = 0.015 + 0.045 * highStressFactor;
        }
      } else if (highStressFactor > 0) {
        tunnelPosStd = 0.003 + 0.004 * highStressFactor;
        tunnelVelStd = 0.01 + 0.015 * highStressFactor;
      }
      return {
        posStd: tunnelPosStd + globalPosStd,
        velStd: tunnelVelStd + globalVelStd,
      };
    };

    const oppRng = makeStepRng(worldSeed, slotIndex, stepIndex, 101);
    const noiseVec = (v: Vec3, std: number, r: () => number): Vec3 => {
      if (std <= 1e-6) return { ...v };
      return {
        x: v.x + sampleGaussian(r) * std,
        y: v.y + sampleGaussian(r) * (std * 0.45),
        z: v.z + sampleGaussian(r) * std,
      };
    };

    let outOppPelvisPos: Vec3;
    let outOppPelvisVel: Vec3;
    let outOppTorsoPos: Vec3;
    let outOppHeadPos: Vec3;
    let outOppWeaponPos: Vec3 | null = null;
    let outOppWeaponVel: Vec3 | null = null;
    let outOppWeaponTipPos: Vec3 | null = null;
    let outOppWeaponTipVel: Vec3 | null = null;
    let outOppYielded = false;
    let outOppHasWeapon = false;
    let outOppArmorSummary: OpponentArmorSummary = {
      headPlate: 0,
      chestPlate: 0,
      abdomenPlate: 0,
      limbPlate: 0,
      hasShield: false,
    };

    if (oppVis.isVisible) {
      this.lastVisibleOppPos.set(selfId, { ...delayed.oppPelvisPos });
      const { posStd, velStd } = computeAngularUncertainty(
        oppVis.gazeAngleRad,
        oppVis.visibility,
      );
      outOppPelvisPos = noiseVec(delayed.oppPelvisPos, posStd, oppRng);
      outOppPelvisVel = noiseVec(delayed.oppPelvisVel, velStd, oppRng);
      outOppTorsoPos = noiseVec(delayed.oppTorsoPos, posStd * 0.9, oppRng);
      outOppHeadPos = noiseVec(delayed.oppHeadPos, posStd * 0.9, oppRng);
      outOppWeaponPos = delayed.oppWeaponPos
        ? noiseVec(delayed.oppWeaponPos, posStd * 1.1, oppRng)
        : null;
      outOppWeaponVel = delayed.oppWeaponVel
        ? noiseVec(delayed.oppWeaponVel, velStd * 1.15, oppRng)
        : null;
      outOppWeaponTipPos = delayed.oppWeaponTipPos
        ? noiseVec(delayed.oppWeaponTipPos, posStd * 1.15, oppRng)
        : null;
      outOppWeaponTipVel = delayed.oppWeaponTipVel
        ? noiseVec(delayed.oppWeaponTipVel, velStd * 1.2, oppRng)
        : null;
      outOppYielded = delayed.oppYielded;
      outOppHasWeapon = delayed.oppHasWeapon;
      outOppArmorSummary = { ...delayed.oppArmorSummary };
    } else {
      const lastSeen = this.lastVisibleOppPos.get(selfId);
      outOppPelvisPos = lastSeen ? { ...lastSeen } : { ...delayed.oppPelvisPos };
      outOppPelvisVel = { x: 0, y: 0, z: 0 };
      outOppTorsoPos = {
        x: outOppPelvisPos.x,
        y: outOppPelvisPos.y + 0.35,
        z: outOppPelvisPos.z,
      };
      outOppHeadPos = {
        x: outOppPelvisPos.x,
        y: outOppPelvisPos.y + 0.65,
        z: outOppPelvisPos.z,
      };
    }

    // 5. Delay & Occlusion/Uncertainty-Filter CoPlayers
    const coPlayers: CoPlayerObservation[] = [];
    for (let ci = 0; ci < delayed.coPlayersRaw.length; ci++) {
      const rawCp = delayed.coPlayersRaw[ci];
      const cpRng = makeStepRng(worldSeed, slotIndex, stepIndex, 300 + ci * 37);
      const cpVis = computeTargetVisibility(
        arena,
        selfHeadPos,
        gazeXZ,
        rawCp.worldHeadPos,
      );

      // Under severe stress tunnel vision (>70% stress), extreme peripheral (>75 deg) flankers can drop out
      const extremePeripheryDrop =
        cpVis.isVisible &&
        highStressFactor > 0.35 &&
        cpVis.gazeAngleRad > (75 * Math.PI) / 180 &&
        cpRng() < highStressFactor * 0.45;
      const effectiveVisible = cpVis.isVisible && !extremePeripheryDrop;

      const worldRel = subVec3(rawCp.worldPelvisPos, proprio.pelvisPos);
      const localRel = toHeadingLocal(worldRel, selfRig.facingYaw);

      if (!effectiveVisible) {
        const token14 = new Array(14).fill(0);
        coPlayers.push({
          id: rawCp.id,
          team: rawCp.team,
          isAlly: rawCp.isAlly,
          alive: rawCp.alive,
          staggered: false,
          isVisible: false,
          visibility: 0,
          gazeAngleRad: cpVis.gazeAngleRad,
          relPos: localRel,
          relVelXZ: [0, 0],
          facingDot: 0,
          weaponTipRel: { x: 0, y: 0, z: 0 },
          integrityMin: 1,
          reachRatio: rawCp.reachRatio,
          worldPelvisPos: { ...rawCp.worldPelvisPos },
          token14,
        });
      } else {
        const { posStd, velStd } = computeAngularUncertainty(
          cpVis.gazeAngleRad,
          cpVis.visibility,
        );
        const noisyRelPos = noiseVec(localRel, posStd, cpRng);
        const relVelLocal = toHeadingLocal(
          subVec3(rawCp.worldPelvisVel, proprio.pelvisVel),
          selfRig.facingYaw,
        );
        const noisyRelVel = noiseVec(relVelLocal, velStd, cpRng);
        const localTip = toHeadingLocal(
          subVec3(rawCp.worldWeaponTipPos, proprio.pelvisPos),
          selfRig.facingYaw,
        );
        const noisyTip = noiseVec(localTip, posStd * 1.15, cpRng);

        const toSelfXZ = normalizeVec3({
          x: proprio.pelvisPos.x - rawCp.worldPelvisPos.x,
          y: 0,
          z: proprio.pelvisPos.z - rawCp.worldPelvisPos.z,
        });
        const facingDot = dotVec3(
          { x: rawCp.worldForwardXZ.x, y: 0, z: rawCp.worldForwardXZ.z },
          toSelfXZ,
        );
        const token14 = [
          clamp(noisyRelPos.x / 5.0, -1, 1),
          clamp(noisyRelPos.y / 2.0, -1, 1),
          clamp(noisyRelPos.z / 5.0, -1, 1),
          clamp(noisyRelVel.x / 4.0, -1, 1),
          clamp(noisyRelVel.z / 4.0, -1, 1),
          clamp(facingDot, -1, 1),
          clamp(noisyTip.x / 5.0, -1, 1),
          clamp(noisyTip.y / 2.0, -1, 1),
          clamp(noisyTip.z / 5.0, -1, 1),
          rawCp.isAlly ? 1 : -1,
          rawCp.alive ? 1 : -1,
          rawCp.staggered ? 1 : -1,
          clamp(rawCp.integrityMin, 0, 1),
          clamp((rawCp.reachRatio - 1.0) * 1.5, -1.5, 1.5),
        ];
        coPlayers.push({
          id: rawCp.id,
          team: rawCp.team,
          isAlly: rawCp.isAlly,
          alive: rawCp.alive,
          staggered: rawCp.staggered,
          isVisible: true,
          visibility: cpVis.visibility,
          gazeAngleRad: cpVis.gazeAngleRad,
          relPos: noisyRelPos,
          relVelXZ: [noisyRelVel.x, noisyRelVel.z],
          facingDot,
          weaponTipRel: noisyTip,
          integrityMin: rawCp.integrityMin,
          reachRatio: rawCp.reachRatio,
          worldPelvisPos: noiseVec(rawCp.worldPelvisPos, posStd, cpRng),
          token14,
        });
      }
    }

    // 6. Coarse Rear / Occluded Auditory Cue (zero weapon pose fidelity!)
    let audioPresence: AudioPresenceCue = {
      bearingSin: 0,
      bearingCos: 1,
      distNorm: 1,
      intensity: 0,
    };
    for (const entry of rosterList) {
      if (entry.rig.fighterId === selfId) continue;
      const oRig = entry.rig;
      const oAlive =
        !isPhysiologicallyIncapacitated(oRig.physiology) &&
        !oRig.escaped &&
        oRig.combatStatus !== 'INCAPACITATED' &&
        oRig.combatStatus !== 'RINGED_OUT';
      if (!oAlive) continue;

      const oHead = oRig.parts.head.translation();
      const visCheck = computeTargetVisibility(arena, selfHeadPos, gazeXZ, oHead);
      if (visCheck.isVisible) continue;

      const oPos = oRig.parts.pelvis.translation();
      const oVel = oRig.parts.pelvis.linvel();
      const bodySpeed = lenVec3(oVel);
      const oHandVel = oRig.parts.handR.linvel();
      const wTipSpeed = lenVec3(getWeaponTipWorldVel(entry.weapon, oHandVel));
      const delta = subVec3(oPos, selfHeadPos);
      const dist = lenVec3(delta);
      const isCloseClash = dist < 5.0 && wTipSpeed > 3.2;
      const isBriskMove = dist < 10.0 && bodySpeed > 1.2;

      if (!isCloseClash && !isBriskMove) continue;
      const rawStrength = Math.max(bodySpeed, wTipSpeed * 0.55);
      const intensity = clamp(
        ((rawStrength - 1.0) / 4.0) * (1 - dist / 10.5),
        0.15,
        1.0,
      );
      if (intensity > audioPresence.intensity) {
        const local = toHeadingLocal(delta, selfRig.facingYaw);
        const hDist = Math.max(0.01, Math.hypot(local.x, local.z));
        audioPresence = {
          bearingSin: local.x / hDist,
          bearingCos: local.z / hDist,
          distNorm: clamp(dist / 10.0, 0, 1),
          intensity,
        };
      }
    }

    // Filter props under visual uncertainty & occlusion
    const filteredProps = delayed.nearbyProps.map((prop, pi) => {
      const propVis = computeTargetVisibility(arena, selfHeadPos, gazeXZ, prop.pos);
      if (!propVis.isVisible) {
        return {
          ...prop,
          pos: { ...prop.pos },
          vel: { x: 0, y: 0, z: 0 },
        };
      }
      const pRng = makeStepRng(worldSeed, slotIndex, stepIndex, 700 + pi * 19);
      const { posStd, velStd } = computeAngularUncertainty(
        propVis.gazeAngleRad,
        propVis.visibility,
      );
      return {
        ...prop,
        pos: noiseVec(prop.pos, posStd, pRng),
        vel: noiseVec(prop.vel, velStd, pRng),
      };
    });

    const entities: EntityObservation = {
      opponentPelvisPos: outOppPelvisPos,
      opponentPelvisVel: outOppPelvisVel,
      opponentTorsoPos: outOppTorsoPos,
      opponentHeadPos: outOppHeadPos,
      opponentWeaponPos: outOppWeaponPos,
      opponentWeaponVel: outOppWeaponVel,
      opponentWeaponTipPos: outOppWeaponTipPos,
      opponentWeaponTipVel: outOppWeaponTipVel,
      opponentVisible: oppVis.isVisible,
      opponentVisibility: oppVis.visibility,
      opponentGazeAngleRad: oppVis.gazeAngleRad,
      opponentAlive: delayed.oppAlive,
      opponentYielded: outOppYielded,
      opponentHasWeapon: outOppHasWeapon,
      opponentArmorSummary: outOppArmorSummary,
      audioPresence,
      opponentMorphology: delayed.oppMorphology,
      nearbyProps: filteredProps,
      coPlayers,
      nearestTrippable: delayed.nearestTrippable,
    };

    return {
      fighterId: selfId,
      team: selfRig.team,
      timestamp: simTime,
      visualDelayMs,
      proprio,
      terrainHeightmap,
      entities,
      coPlayers,
      nearestTrippable: delayed.nearestTrippable,
      obstacleRays8,
      escapeExitBearing,
      socialCues,
      weaponPreset,
      rulesetId,
      arenaBounds: {
        halfWidth: arena.playableHalfWidth,
        halfDepth: arena.playableHalfDepth,
        floorY: arena.floorY,
      },
      ownConflictWeights: (() => {
        const cw = getConflictProfile(selfRig.conflictLevel ?? 'lethal').weights;
        return [cw.prize, cw.injury, cw.death, cw.energy, cw.restraint];
      })(),
      selfYielded: selfRig.yielded,
      oppYielded: outOppYielded,
    };
  }
}
