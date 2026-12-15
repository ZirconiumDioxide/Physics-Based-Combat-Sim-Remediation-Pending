// Fixed-size normalized Float32Array observation encoder preserving 150ms visual delay
// on opponent entities while keeping proprioception & blade contact forces (Fühlen) immediate.

import type { Observation, Vec3 } from '../sim/types';

export const OBS_DIM = 49;

function clamp1(x: number): number {
  if (!Number.isFinite(x)) return 0;
  return x < -1 ? -1 : x > 1 ? 1 : x;
}

/**
 * Transform a world-space vector into the fighter's heading-aligned local horizontal frame:
 * localZ = forward (+sinYaw, +cosYaw), localX = left (+cosYaw, -sinYaw), localY = up.
 */
function toHeadingLocal(v: Vec3, sinYaw: number, cosYaw: number): [number, number, number] {
  const localX = v.x * cosYaw - v.z * sinYaw;
  const localZ = v.x * sinYaw + v.z * cosYaw;
  return [localX, v.y, localZ];
}

export class ObsEncoder {
  public readonly dim = OBS_DIM;
  private buffer = new Float32Array(OBS_DIM);

  /**
   * Encodes an Observation into a fixed-size Float32Array (reused buffer for zero GC churn).
   * If `out` is provided, writes directly into `out`.
   */
  public encode(obs: Observation, out?: Float32Array): Float32Array {
    const dst = out ?? this.buffer;
    const p = obs.proprio;
    const e = obs.entities;

    const sinY = Math.sin(p.facingYaw);
    const cosY = Math.cos(p.facingYaw);

    let i = 0;

    // --- 1. Immediate Proprioception (19 features) ---
    // Pelvis height relative to arena floor & uprightness
    dst[i++] = clamp1((p.pelvisPos.y - obs.arenaBounds.floorY - 0.96) * 2.0);
    dst[i++] = clamp1(p.torsoUpY);

    // Local linear velocity (forward, lateral, vertical)
    const [vx, vy, vz] = toHeadingLocal(p.pelvisVel, sinY, cosY);
    dst[i++] = clamp1(vx / 3.5);
    dst[i++] = clamp1(vy / 3.5);
    dst[i++] = clamp1(vz / 3.5);

    // Consciousness, stagger, grounded feet, primary weapon & off-hand item presence (for mid-fight disarm adaptation!)
    dst[i++] = clamp1((p.consciousness ?? 1.0) * 2 - 1);
    dst[i++] = clamp1(p.staggerRemaining * 2.0);
    dst[i++] = clamp1(p.groundedFeet * 0.5);
    dst[i++] = p.hasPrimaryWeapon ? 1 : -1;
    dst[i++] = p.hasOffhandItem ? 1 : -1;

    // Immediate tactile blade-on-blade / weapon contact forces (Fühlen — ZERO visual delay!)
    const [fx, fy, fz] = toHeadingLocal(p.bladeContactForce, sinY, cosY);
    dst[i++] = clamp1(fx / 250);
    dst[i++] = clamp1(fy / 250);
    dst[i++] = clamp1(fz / 250);
    dst[i++] = clamp1(Math.tanh(p.bladeContactMagnitude / 220));

    // Own weapon relative position to pelvis (immediate proprioception)
    if (p.weaponPos) {
      const relW = {
        x: p.weaponPos.x - p.pelvisPos.x,
        y: p.weaponPos.y - p.pelvisPos.y,
        z: p.weaponPos.z - p.pelvisPos.z,
      };
      const [wx, wy, wz] = toHeadingLocal(relW, sinY, cosY);
      dst[i++] = clamp1(wx / 1.2);
      dst[i++] = clamp1(wy / 1.2);
      dst[i++] = clamp1(wz / 1.2);
    } else {
      dst[i++] = 0;
      dst[i++] = 0;
      dst[i++] = 0;
    }

    // Dominant arm joint proprioception (shoulderR x, elbowR x)
    const shR = p.jointAngles.shoulderR;
    const elR = p.jointAngles.elbowR;
    dst[i++] = clamp1((shR?.x ?? 0) / Math.PI);
    dst[i++] = clamp1((elR?.x ?? 0) / Math.PI);

    // --- 2. Delayed Visual Opponent State (150ms buffered, 15 features) ---
    const oppDelta: Vec3 = {
      x: e.opponentPelvisPos.x - p.pelvisPos.x,
      y: e.opponentPelvisPos.y - p.pelvisPos.y,
      z: e.opponentPelvisPos.z - p.pelvisPos.z,
    };
    const [ox, oy, oz] = toHeadingLocal(oppDelta, sinY, cosY);
    const oppDist = Math.hypot(ox, oz);
    const relAngle = Math.atan2(ox, oz);

    dst[i++] = clamp1(ox / 4.0);
    dst[i++] = clamp1(oy / 1.5);
    dst[i++] = clamp1(oz / 4.0);
    dst[i++] = clamp1((oppDist - 1.4) / 2.5);
    dst[i++] = Math.sin(relAngle);
    dst[i++] = Math.cos(relAngle);

    // Opponent relative velocity
    const [ovx, ovy, ovz] = toHeadingLocal(e.opponentPelvisVel, sinY, cosY);
    dst[i++] = clamp1(ovx / 3.5);
    dst[i++] = clamp1(ovy / 3.5);
    dst[i++] = clamp1(ovz / 3.5);

    // Opponent weapon position & speed relative to self pelvis
    if (e.opponentWeaponPos) {
      const oppWDelta = {
        x: e.opponentWeaponPos.x - p.pelvisPos.x,
        y: e.opponentWeaponPos.y - p.pelvisPos.y,
        z: e.opponentWeaponPos.z - p.pelvisPos.z,
      };
      const [owx, owy, owz] = toHeadingLocal(oppWDelta, sinY, cosY);
      dst[i++] = clamp1(owx / 2.5);
      dst[i++] = clamp1(owy / 1.8);
      dst[i++] = clamp1(owz / 2.5);
    } else {
      dst[i++] = 0;
      dst[i++] = 0;
      dst[i++] = 0;
    }

    if (e.opponentWeaponVel) {
      const speed = Math.hypot(
        e.opponentWeaponVel.x,
        e.opponentWeaponVel.y,
        e.opponentWeaponVel.z,
      );
      dst[i++] = clamp1(speed / 12.0);
    } else {
      dst[i++] = 0;
    }

    dst[i++] = e.opponentIsAttacking ? 1 : -1;
    dst[i++] = e.opponentAlive ? 1 : -1;

    // --- 3. Compact 3x3 Local Terrain Heightmap (9 features) ---
    // Downsample the 9x9 heightmap at stride indices (1, 4, 7) -> 3x3 around fighter
    const hm = obs.terrainHeightmap;
    const baseFloor = obs.arenaBounds.floorY;
    const sampleCoords = [1, 4, 7];
    for (const gz of sampleCoords) {
      for (const gx of sampleCoords) {
        const idx = gz * hm.gridSize + gx;
        const h = hm.heights[idx] ?? baseFloor;
        dst[i++] = clamp1((h - baseFloor) / 1.2);
      }
    }

    // --- 4. Arena Bounds & Nearest Prop Awareness (6 features) ---
    const hw = Math.max(1, obs.arenaBounds.halfWidth);
    const hd = Math.max(1, obs.arenaBounds.halfDepth);
    // Distance to arena edge in world X/Z rotated into heading local frame
    const edgeMarginX = (hw - Math.abs(p.pelvisPos.x)) / hw;
    const edgeMarginZ = (hd - Math.abs(p.pelvisPos.z)) / hd;
    dst[i++] = clamp1(edgeMarginX * 2 - 1);
    dst[i++] = clamp1(edgeMarginZ * 2 - 1);

    // Direction toward arena center in local frame (critical for Ring-Out survival!)
    const [cx, , cz] = toHeadingLocal(
      { x: -p.pelvisPos.x, y: 0, z: -p.pelvisPos.z },
      sinY,
      cosY,
    );
    dst[i++] = clamp1(cx / hw);
    dst[i++] = clamp1(cz / hd);

    // Nearest dynamic prop relative XZ (for Interactive Props Arena)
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
    dst[i++] = clamp1(nearX);
    dst[i++] = clamp1(nearZ);

    // Pad any remaining slots safely (guaranteed i === OBS_DIM = 48)
    while (i < OBS_DIM) {
      dst[i++] = 0;
    }

    return dst;
  }
}
