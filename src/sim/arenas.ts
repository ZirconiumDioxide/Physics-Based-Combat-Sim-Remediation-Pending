// Pluggable arena presets with static cover, elevated ring-out platform, and dynamic props

import { getWeaponSpec, getWeaponTotalLength } from './equipment';
import type {
  ArenaConfig,
  ArenaId,
  FighterId,
  FighterSpawnSpec,
  MatchFormat,
  Vec3,
  WeaponPresetId,
} from './types';

export const ARENAS: Record<ArenaId, ArenaConfig> = {
  flat_duel: {
    id: 'flat_duel',
    name: 'Flat Duel Floor',
    description: 'Clean 8m × 8m dueling piste for pure footwork, measure, and blade-mechanics verification.',
    floorY: 0,
    playableHalfWidth: 4.0,
    playableHalfDepth: 4.0,
    spawnDistance: 1.72,
    staticBoxes: [
      {
        id: 'duel_floor',
        kind: 'floor',
        position: { x: 0, y: -0.25, z: 0 },
        halfExtents: { x: 24, y: 0.25, z: 24 },
        friction: 1.1,
        restitution: 0.05,
      },
    ],
    dynamicProps: [],
  },

  pillars_obstacles: {
    id: 'pillars_obstacles',
    name: 'Pillars & Low Obstacles',
    description: 'Four stone pillars for line-of-sight cover plus stepped plinths for elevation footwork.',
    floorY: 0,
    playableHalfWidth: 5.0,
    playableHalfDepth: 5.0,
    spawnDistance: 2.2,
    staticBoxes: [
      {
        id: 'duel_floor',
        kind: 'floor',
        position: { x: 0, y: -0.25, z: 0 },
        halfExtents: { x: 24, y: 0.25, z: 24 },
        friction: 1.1,
        restitution: 0.05,
      },
      {
        id: 'pillar_nw',
        kind: 'pillar',
        position: { x: -2.4, y: 1.4, z: -2.2 },
        halfExtents: { x: 0.42, y: 1.4, z: 0.42 },
        friction: 0.7,
        restitution: 0.1,
      },
      {
        id: 'pillar_ne',
        kind: 'pillar',
        position: { x: 2.4, y: 1.4, z: -2.2 },
        halfExtents: { x: 0.42, y: 1.4, z: 0.42 },
        friction: 0.7,
        restitution: 0.1,
      },
      {
        id: 'pillar_sw',
        kind: 'pillar',
        position: { x: -2.4, y: 1.4, z: 2.2 },
        halfExtents: { x: 0.42, y: 1.4, z: 0.42 },
        friction: 0.7,
        restitution: 0.1,
      },
      {
        id: 'pillar_se',
        kind: 'pillar',
        position: { x: 2.4, y: 1.4, z: 2.2 },
        halfExtents: { x: 0.42, y: 1.4, z: 0.42 },
        friction: 0.7,
        restitution: 0.1,
      },
      {
        id: 'step_north',
        kind: 'step',
        position: { x: 0, y: 0.1, z: -2.5 },
        halfExtents: { x: 1.25, y: 0.1, z: 0.55 },
        friction: 1.0,
        restitution: 0.05,
      },
      {
        id: 'step_south',
        kind: 'step',
        position: { x: 0, y: 0.1, z: 2.5 },
        halfExtents: { x: 1.25, y: 0.1, z: 0.55 },
        friction: 1.0,
        restitution: 0.05,
      },
    ],
    dynamicProps: [],
  },

  elevated_ring: {
    id: 'elevated_ring',
    name: 'Elevated Ring-Out Platform',
    description: 'Raised 6.4m × 6.4m stone dais suspended 1.2m above the lower courtyard floor.',
    floorY: 1.2,
    playableHalfWidth: 3.2,
    playableHalfDepth: 3.2,
    ringOutYThreshold: 0.55,
    ringOutRadius: 3.55,
    spawnDistance: 2.0,
    staticBoxes: [
      {
        id: 'lower_courtyard',
        kind: 'floor',
        position: { x: 0, y: -0.25, z: 0 },
        halfExtents: { x: 26, y: 0.25, z: 26 },
        friction: 0.9,
        restitution: 0.05,
      },
      {
        id: 'ring_platform',
        kind: 'platform',
        position: { x: 0, y: 0.6, z: 0 },
        halfExtents: { x: 3.2, y: 0.6, z: 3.2 },
        friction: 1.15,
        restitution: 0.05,
      },
    ],
    dynamicProps: [],
  },

  interactive_props: {
    id: 'interactive_props',
    name: 'Interactive Props Arena',
    description: 'Knockable dynamic wooden crates, banded oak barrels, and a tavern trestle table with real mass and friction.',
    floorY: 0,
    playableHalfWidth: 4.5,
    playableHalfDepth: 4.5,
    spawnDistance: 2.1,
    staticBoxes: [
      {
        id: 'duel_floor',
        kind: 'floor',
        position: { x: 0, y: -0.25, z: 0 },
        halfExtents: { x: 24, y: 0.25, z: 24 },
        friction: 1.1,
        restitution: 0.05,
      },
    ],
    dynamicProps: [
      {
        id: 'table_center_n',
        kind: 'table',
        position: { x: 0, y: 0.42, z: -1.65 },
        halfExtents: { x: 0.85, y: 0.42, z: 0.4 },
        mass: 24,
        friction: 0.72,
        restitution: 0.12,
      },
      {
        id: 'crate_1',
        kind: 'crate',
        position: { x: -1.6, y: 0.32, z: 1.45 },
        halfExtents: { x: 0.32, y: 0.32, z: 0.32 },
        mass: 11,
        friction: 0.68,
        restitution: 0.15,
      },
      {
        id: 'crate_2',
        kind: 'crate',
        position: { x: -1.62, y: 0.96, z: 1.45 },
        halfExtents: { x: 0.3, y: 0.3, z: 0.3 },
        mass: 8,
        friction: 0.68,
        restitution: 0.15,
      },
      {
        id: 'crate_3',
        kind: 'crate',
        position: { x: 1.85, y: 0.32, z: 1.35 },
        halfExtents: { x: 0.32, y: 0.32, z: 0.32 },
        mass: 11,
        friction: 0.68,
        restitution: 0.15,
      },
      {
        id: 'barrel_1',
        kind: 'barrel',
        position: { x: -2.15, y: 0.46, z: -0.8 },
        halfExtents: { x: 0.28, y: 0.46, z: 0.28 },
        radius: 0.28,
        halfHeight: 0.46,
        mass: 14,
        friction: 0.6,
        restitution: 0.18,
      },
      {
        id: 'barrel_2',
        kind: 'barrel',
        position: { x: 2.15, y: 0.46, z: -0.75 },
        halfExtents: { x: 0.28, y: 0.46, z: 0.28 },
        radius: 0.28,
        halfHeight: 0.46,
        mass: 14,
        friction: 0.6,
        restitution: 0.18,
      },
      {
        id: 'props_cobble_1',
        kind: 'cobblestone',
        position: { x: -0.55, y: 0.045, z: 0.72 },
        halfExtents: { x: 0.13, y: 0.045, z: 0.11 },
        mass: 2.4,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'props_cobble_2',
        kind: 'cobblestone',
        position: { x: 0.65, y: 0.05, z: -0.72 },
        halfExtents: { x: 0.14, y: 0.05, z: 0.12 },
        mass: 2.9,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'props_cobble_3',
        kind: 'cobblestone',
        position: { x: 0.0, y: 0.044, z: 1.55 },
        halfExtents: { x: 0.12, y: 0.044, z: 0.11 },
        mass: 1.9,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
    ],
  },

  courtyard_ambush: {
    id: 'courtyard_ambush',
    name: 'Courtyard Ambush',
    description:
      '10m × 10m stone-walled courtyard with a 1.8m west escape doorway, 2 pillars, a knockable 4-legged table, 2 oak barrels, and 5 trippable cobblestones.',
    floorY: 0,
    playableHalfWidth: 5.0,
    playableHalfDepth: 5.0,
    spawnDistance: 2.35,
    escapeExits: [
      { id: 'west_courtyard_doorway', position: { x: -5.0, y: 0, z: 0 }, width: 1.8 },
    ],
    staticBoxes: [
      {
        id: 'duel_floor',
        kind: 'floor',
        position: { x: 0, y: -0.25, z: 0 },
        halfExtents: { x: 24, y: 0.25, z: 24 },
        friction: 1.05,
        restitution: 0.05,
      },
      {
        id: 'courtyard_pillar_nw',
        kind: 'pillar',
        position: { x: -2.6, y: 1.45, z: -2.75 },
        halfExtents: { x: 0.36, y: 1.45, z: 0.36 },
        friction: 0.72,
        restitution: 0.12,
      },
      {
        id: 'courtyard_pillar_se',
        kind: 'pillar',
        position: { x: 2.6, y: 1.45, z: 2.75 },
        halfExtents: { x: 0.36, y: 1.45, z: 0.36 },
        friction: 0.72,
        restitution: 0.12,
      },
      // Enclosing 2.4 m tall stone perimeter walls leaving a 1.8 m west Escape Doorway (z in [-0.9, +0.9])
      {
        id: 'courtyard_wall_east',
        kind: 'wall',
        position: { x: 5.15, y: 1.2, z: 0 },
        halfExtents: { x: 0.15, y: 1.2, z: 5.3 },
        friction: 0.75,
        restitution: 0.1,
      },
      {
        id: 'courtyard_wall_north',
        kind: 'wall',
        position: { x: 0, y: 1.2, z: -5.15 },
        halfExtents: { x: 5.0, y: 1.2, z: 0.15 },
        friction: 0.75,
        restitution: 0.1,
      },
      {
        id: 'courtyard_wall_south',
        kind: 'wall',
        position: { x: 0, y: 1.2, z: 5.15 },
        halfExtents: { x: 5.0, y: 1.2, z: 0.15 },
        friction: 0.75,
        restitution: 0.1,
      },
      {
        id: 'courtyard_wall_west_n',
        kind: 'wall',
        position: { x: -5.15, y: 1.2, z: -3.1 },
        halfExtents: { x: 0.15, y: 1.2, z: 2.2 },
        friction: 0.75,
        restitution: 0.1,
      },
      {
        id: 'courtyard_wall_west_s',
        kind: 'wall',
        position: { x: -5.15, y: 1.2, z: 3.1 },
        halfExtents: { x: 0.15, y: 1.2, z: 2.2 },
        friction: 0.75,
        restitution: 0.1,
      },
    ],
    dynamicProps: [
      {
        id: 'courtyard_table',
        kind: 'table',
        position: { x: 0.0, y: 0.42, z: -2.85 },
        halfExtents: { x: 0.82, y: 0.42, z: 0.38 },
        mass: 22,
        friction: 0.7,
        restitution: 0.12,
      },
      {
        id: 'courtyard_barrel_sw',
        kind: 'barrel',
        position: { x: -3.05, y: 0.46, z: 2.55 },
        halfExtents: { x: 0.28, y: 0.46, z: 0.28 },
        radius: 0.28,
        halfHeight: 0.46,
        mass: 14,
        friction: 0.6,
        restitution: 0.18,
      },
      {
        id: 'courtyard_barrel_ne',
        kind: 'barrel',
        position: { x: 3.15, y: 0.46, z: -2.45 },
        halfExtents: { x: 0.28, y: 0.46, z: 0.28 },
        radius: 0.28,
        halfHeight: 0.46,
        mass: 14,
        friction: 0.6,
        restitution: 0.18,
      },
      // 5 deterministic trippable ankle-height cobblestones (0.08–0.11m tall, 1.8–3.3 kg)
      {
        id: 'cobble_lane_n',
        kind: 'cobblestone',
        position: { x: -0.05, y: 0.048, z: 0.78 },
        halfExtents: { x: 0.14, y: 0.048, z: 0.11 },
        mass: 2.6,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'cobble_lane_s',
        kind: 'cobblestone',
        position: { x: 0.05, y: 0.045, z: -0.82 },
        halfExtents: { x: 0.13, y: 0.045, z: 0.11 },
        mass: 2.2,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'cobble_flank_ne',
        kind: 'cobblestone',
        position: { x: 0.75, y: 0.054, z: 1.95 },
        halfExtents: { x: 0.15, y: 0.054, z: 0.12 },
        mass: 3.3,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'cobble_flank_se',
        kind: 'cobblestone',
        position: { x: 0.82, y: 0.042, z: -1.95 },
        halfExtents: { x: 0.12, y: 0.042, z: 0.11 },
        mass: 1.9,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
      {
        id: 'cobble_west_lane',
        kind: 'cobblestone',
        position: { x: -1.85, y: 0.05, z: 1.65 },
        halfExtents: { x: 0.14, y: 0.05, z: 0.12 },
        mass: 2.8,
        friction: 0.88,
        restitution: 0.08,
        isTrippable: true,
      },
    ],
  },
};

export const ARENA_LIST: ArenaConfig[] = Object.values(ARENAS);

export function getArena(id: ArenaId): ArenaConfig {
  return ARENAS[id] ?? ARENAS.flat_duel;
}

/**
 * Analytical walkable ground height query at world (x, z) — excludes pillars and enclosing walls
 * so vertical obstacles never corrupt foot-plant or pelvis height targets.
 */
export function sampleArenaHeightAt(arena: ArenaConfig, x: number, z: number): number {
  let maxY = -10;
  for (const box of arena.staticBoxes) {
    if (box.kind !== 'floor' && box.kind !== 'platform' && box.kind !== 'step') {
      continue;
    }
    const minX = box.position.x - box.halfExtents.x;
    const maxX = box.position.x + box.halfExtents.x;
    const minZ = box.position.z - box.halfExtents.z;
    const maxZ = box.position.z + box.halfExtents.z;
    if (x >= minX && x <= maxX && z >= minZ && z <= maxZ) {
      const topY = box.position.y + box.halfExtents.y;
      if (topY > maxY) {
        maxY = topY;
      }
    }
  }
  return maxY > -9 ? maxY : arena.floorY;
}

/**
 * Computes weapon-reach + morphology-reach-scaled spawn separation clamped cleanly inside the
 * arena's safe span so long weapons (longsword, spear) and giant fighters (Ogre) never spawn
 * already intersecting or in immediate frame-0 contact.
 */
export function computeDynamicSpawnDistance(
  arena: ArenaConfig,
  redLoadout: WeaponPresetId,
  blueLoadout: WeaponPresetId,
  redMorphology?: { heightScale: number; armLengthScale: number },
  blueMorphology?: { heightScale: number; armLengthScale: number },
): number {
  const redLen = getWeaponTotalLength(getWeaponSpec(redLoadout));
  const blueLen = getWeaponTotalLength(getWeaponSpec(blueLoadout));
  const maxWeaponLength = Math.max(redLen, blueLen);
  const redReachFactor = redMorphology
    ? redMorphology.heightScale * redMorphology.armLengthScale
    : 1.0;
  const blueReachFactor = blueMorphology
    ? blueMorphology.heightScale * blueMorphology.armLengthScale
    : 1.0;
  const extraArmReach =
    Math.max(0, redReachFactor - 1.0) * 0.65 +
    Math.max(0, blueReachFactor - 1.0) * 0.65;
  const safeMargin = arena.id === 'elevated_ring' ? 1.05 : 0.9;
  const arenaSafeSpan = Math.max(2.0, arena.playableHalfWidth * 2 - safeMargin * 2);
  const desired = Math.max(2.0, maxWeaponLength * 1.45 + 1.1 + extraArmReach);
  return Math.min(arenaSafeSpan, desired);
}

export interface FighterSpawnTransform {
  id: FighterId;
  position: Vec3;
  yaw: number;
}

/**
 * Computes weapon- and reach-scaled multi-fighter spawn transforms for 1v1, 1v2, 1v3, and 2v2.
 * Guarantees reach-safe separation so no fighter limbs or weapons intersect on Frame 0.
 */
export function computeMultiFighterSpawns(
  arena: ArenaConfig,
  roster: FighterSpawnSpec[],
  matchFormat: MatchFormat,
  jitterDist = 0,
  jitterZ = 0,
): FighterSpawnTransform[] {
  const redSpecs = roster.filter((f) => f.team === 'red');
  const blueSpecs = roster.filter((f) => f.team === 'blue');

  let maxCrossDist = arena.spawnDistance;
  for (const r of redSpecs) {
    for (const b of blueSpecs) {
      const d = computeDynamicSpawnDistance(
        arena,
        r.loadout,
        b.loadout,
        r.morphology,
        b.morphology,
      );
      if (d > maxCrossDist) maxCrossDist = d;
    }
  }

  const maxX = Math.max(1.2, arena.playableHalfWidth - 0.72);
  const maxZ = Math.max(1.2, arena.playableHalfDepth - 0.72);
  const clampCoord = (v: number, lim: number) => Math.max(-lim, Math.min(lim, v));

  const safeDist = Math.min(maxX * 1.85, maxCrossDist) + jitterDist;
  const halfDist = safeDist * 0.5;

  const outMap = new Map<FighterId, FighterSpawnTransform>();

  if (roster.length <= 2 && matchFormat === '1v1') {
    const r0 = redSpecs[0] ?? roster[0];
    const b0 = blueSpecs[0] ?? roster[1];
    if (r0) {
      outMap.set(r0.id, {
        id: r0.id,
        position: {
          x: clampCoord(-halfDist + (r0.spawnOffset?.x ?? 0), maxX),
          y: arena.floorY,
          z: clampCoord(jitterZ + (r0.spawnOffset?.z ?? 0), maxZ),
        },
        yaw: Math.PI * 0.5,
      });
    }
    if (b0) {
      outMap.set(b0.id, {
        id: b0.id,
        position: {
          x: clampCoord(halfDist + (b0.spawnOffset?.x ?? 0), maxX),
          y: arena.floorY,
          z: clampCoord(-jitterZ + (b0.spawnOffset?.z ?? 0), maxZ),
        },
        yaw: -Math.PI * 0.5,
      });
    }
  } else if (redSpecs.length === 1 && blueSpecs.length === 2) {
    // 1v2: Red faces two Blue fighters arranged in an angled flanking arc (±35°)
    const r0 = redSpecs[0];
    const rx = clampCoord(-safeDist * 0.4 + (r0.spawnOffset?.x ?? 0), maxX);
    const rz = clampCoord(jitterZ + (r0.spawnOffset?.z ?? 0), maxZ);
    outMap.set(r0.id, {
      id: r0.id,
      position: { x: rx, y: arena.floorY, z: rz },
      yaw: Math.PI * 0.5,
    });

    const angles = [(-35 * Math.PI) / 180, (35 * Math.PI) / 180];
    const arcRadius = Math.max(safeDist, 2.45);
    blueSpecs.forEach((b, idx) => {
      const ang = angles[idx] ?? 0;
      const bx = clampCoord(rx + Math.cos(ang) * arcRadius + (b.spawnOffset?.x ?? 0), maxX);
      const bz = clampCoord(rz + Math.sin(ang) * arcRadius + (b.spawnOffset?.z ?? 0), maxZ);
      const yaw = Math.atan2(rx - bx, rz - bz);
      outMap.set(b.id, {
        id: b.id,
        position: { x: bx, y: arena.floorY, z: bz },
        yaw,
      });
    });
  } else if (redSpecs.length === 1 && blueSpecs.length >= 3) {
    // 1v3: Red faces three Blue fighters in a wider arc (-55°, 0°, +55°)
    const r0 = redSpecs[0];
    const rx = clampCoord(-safeDist * 0.45 + (r0.spawnOffset?.x ?? 0), maxX);
    const rz = clampCoord(jitterZ + (r0.spawnOffset?.z ?? 0), maxZ);
    outMap.set(r0.id, {
      id: r0.id,
      position: { x: rx, y: arena.floorY, z: rz },
      yaw: Math.PI * 0.5,
    });

    const angles = [(-55 * Math.PI) / 180, 0, (55 * Math.PI) / 180];
    const arcRadius = Math.max(safeDist, 2.6);
    blueSpecs.forEach((b, idx) => {
      const ang = angles[idx] ?? 0;
      const bx = clampCoord(rx + Math.cos(ang) * arcRadius + (b.spawnOffset?.x ?? 0), maxX);
      const bz = clampCoord(rz + Math.sin(ang) * arcRadius + (b.spawnOffset?.z ?? 0), maxZ);
      const yaw = Math.atan2(rx - bx, rz - bz);
      outMap.set(b.id, {
        id: b.id,
        position: { x: bx, y: arena.floorY, z: bz },
        yaw,
      });
    });
  } else {
    // 2v2: Paired team lines (±1.1m lateral spacing) facing across reach-safe separation
    const lateralHalf = 1.1;
    redSpecs.forEach((r, idx) => {
      const zBase =
        redSpecs.length === 1
          ? jitterZ
          : (idx === 0 ? -lateralHalf : lateralHalf) + jitterZ;
      const rx = clampCoord(-halfDist + (r.spawnOffset?.x ?? 0), maxX);
      const rz = clampCoord(zBase + (r.spawnOffset?.z ?? 0), maxZ);
      outMap.set(r.id, {
        id: r.id,
        position: { x: rx, y: arena.floorY, z: rz },
        yaw: Math.PI * 0.5,
      });
    });
    blueSpecs.forEach((b, idx) => {
      const zBase =
        blueSpecs.length === 1
          ? -jitterZ
          : (idx === 0 ? -lateralHalf : lateralHalf) - jitterZ;
      const bx = clampCoord(halfDist + (b.spawnOffset?.x ?? 0), maxX);
      const bz = clampCoord(zBase + (b.spawnOffset?.z ?? 0), maxZ);
      outMap.set(b.id, {
        id: b.id,
        position: { x: bx, y: arena.floorY, z: bz },
        yaw: -Math.PI * 0.5,
      });
    });
  }

  // Push any spawn gently clear of static pillars if an explicit offset lands near one
  const pillarBoxes = arena.staticBoxes.filter((b) => b.kind === 'pillar');
  for (const tf of outMap.values()) {
    for (const pillar of pillarBoxes) {
      const dx = tf.position.x - pillar.position.x;
      const dz = tf.position.z - pillar.position.z;
      const minClear = Math.max(pillar.halfExtents.x, pillar.halfExtents.z) + 0.55;
      const dist = Math.hypot(dx, dz);
      if (dist < minClear) {
        const nx = dist > 1e-4 ? dx / dist : 1;
        const nz = dist > 1e-4 ? dz / dist : 0;
        tf.position.x = clampCoord(pillar.position.x + nx * minClear, maxX);
        tf.position.z = clampCoord(pillar.position.z + nz * minClear, maxZ);
      }
    }
  }

  return roster.map(
    (f) =>
      outMap.get(f.id) ?? {
        id: f.id,
        position: { x: 0, y: arena.floorY, z: 0 },
        yaw: f.team === 'red' ? Math.PI * 0.5 : -Math.PI * 0.5,
      },
  );
}

