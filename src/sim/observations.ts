// Future-proof RL observation builder with configurable visual latency buffer (default 150ms),
// dynamic N-fighter support (up to 4 fighters), 14D co-player attention tokens, and trippable hazard cues.

import { sampleArenaHeightAt } from './arenas';
import { getConflictWeightVector } from './bioEconomics';
import {
  type EquippedWeaponRig,
  getWeaponWorldTransform,
} from './equipment';
import {
  computeHumanoidGroundStatus,
  type HumanoidRig,
  readJointAngles,
} from './humanoid';
import { clamp, lenVec3, rotateVec3ByQuat } from './math';
import { toBioenergeticsObservation } from './bioenergetics';
import {
  computeAdrenalineModifiers,
  HEMODYNAMIC_SEVERE_FRACTION,
  isPhysiologicallyIncapacitated,
  toPhysiologyObservation,
} from './physiology';
import type {
  ArenaConfig,
  CoPlayerObservation,
  EntityObservation,
  FighterId,
  HeightmapObservation,
  Observation,
  ProprioObservation,
  RulesetId,
  Vec3,
  WeaponPresetId,
} from './types';

interface DelayedEntityFrame {
  timestamp: number;
  entities: EntityObservation;
}

const ZERO_VEC: Vec3 = { x: 0, y: 0, z: 0 };

function toHeadingLocalXZ(dx: number, dz: number, sinY: number, cosY: number): [number, number] {
  // Forward axis in world space is (sinY, 0, cosY); right axis is (cosY, 0, -sinY)
  const localRight = dx * cosY - dz * sinY;
  const localForward = dx * sinY + dz * cosY;
  return [localRight, localForward];
}

function getWeaponTipWorldPos(rig: HumanoidRig, weapon: EquippedWeaponRig): Vec3 {
  const wTransform = getWeaponWorldTransform(weapon);
  if (wTransform && !weapon.disarmed) {
    const tipOffsetY =
      weapon.spec.isPolearm && weapon.spec.shaftLength
        ? weapon.spec.shaftLength * 0.5 + (weapon.spec.spearheadLength ?? 0.28)
        : weapon.spec.bladeLength;
    const tipVec = rotateVec3ByQuat({ x: 0, y: tipOffsetY, z: 0 }, wTransform.rotation);
    return {
      x: wTransform.position.x + tipVec.x,
      y: wTransform.position.y + tipVec.y,
      z: wTransform.position.z + tipVec.z,
    };
  }
  const h = rig.parts.handR.translation();
  return { x: h.x, y: h.y, z: h.z };
}

function getMinRegionalIntegrity(rig: HumanoidRig): number {
  const r = rig.physiology.regions;
  return Math.min(
    r.head.integrity,
    r.torso.integrity,
    r.armL.integrity,
    r.armR.integrity,
    r.legL.integrity,
    r.legR.integrity,
  );
}

export class ObservationBuilder {
  private delayBuffers = new Map<FighterId, DelayedEntityFrame[]>();
  private bladeContactForces = new Map<FighterId, Vec3>();

  public reset(): void {
    this.delayBuffers.clear();
    this.bladeContactForces.clear();
  }

  public recordImmediateBladeContactForce(fighterId: FighterId, force: Vec3): void {
    const cur = this.bladeContactForces.get(fighterId) ?? ZERO_VEC;
    if (lenVec3(force) >= lenVec3(cur)) {
      this.bladeContactForces.set(fighterId, { ...force });
    }
  }

  public decayContactForces(): void {
    for (const key of this.bladeContactForces.keys()) {
      this.bladeContactForces.set(key, { x: 0, y: 0, z: 0 });
    }
  }

  public buildObservation(params: {
    simTime: number;
    visualDelayMs: number;
    effectiveVisualDelayMs?: number;
    selfRig: HumanoidRig;
    selfWeapon: EquippedWeaponRig;
    oppRig: HumanoidRig;
    oppWeapon: EquippedWeaponRig;
    allFighters?: Array<{ rig: HumanoidRig; weapon: EquippedWeaponRig }>;
    arena: ArenaConfig;
    rulesetId: RulesetId;
    weaponPreset: WeaponPresetId;
    dynamicPropStates: Array<{
      id: string;
      kind: string;
      pos: Vec3;
      vel: Vec3;
      isTrippable?: boolean;
    }>;
    disarmedFloorWeapons?: Array<{ id: string; pos: Vec3; vel: Vec3 }>;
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
      disarmedFloorWeapons,
    } = params;

    const sampleGround = (x: number, z: number) => sampleArenaHeightAt(arena, x, z);

    // 1. Immediate Proprioception & Blade-Contact Forces (ZERO visual delay)
    const pelvisPos = selfRig.parts.pelvis.translation();
    const pelvisVel = selfRig.parts.pelvis.linvel();
    const pelvisRot = selfRig.parts.pelvis.rotation();
    const { groundedFeet, torsoUpY } = computeHumanoidGroundStatus(
      selfRig,
      sampleGround,
    );

    const selfWTransform = getWeaponWorldTransform(selfWeapon);
    const hasPrimarySpec =
      selfWeapon.spec.isBladed || Boolean(selfWeapon.spec.isBluntWeapon);
    const hasPrimaryWeapon = hasPrimarySpec ? !selfWeapon.disarmed && !!selfWTransform : false;
    const hasOffhandItem = Boolean(selfWeapon.shieldBody);
    const weaponHeld = hasPrimarySpec ? hasPrimaryWeapon : true;
    const weaponPos = selfWTransform ? selfWTransform.position : selfRig.parts.handR.translation();
    const weaponVel = selfWTransform ? selfWTransform.linvel : selfRig.parts.handR.linvel();

    const contactForce = this.bladeContactForces.get(selfRig.fighterId) ?? ZERO_VEC;
    const proprio: ProprioObservation = {
      pelvisPos: { x: pelvisPos.x, y: pelvisPos.y, z: pelvisPos.z },
      pelvisVel: { x: pelvisVel.x, y: pelvisVel.y, z: pelvisVel.z },
      pelvisQuat: {
        x: pelvisRot.x,
        y: pelvisRot.y,
        z: pelvisRot.z,
        w: pelvisRot.w,
      },
      torsoUpY,
      facingYaw: selfRig.facingYaw,
      consciousness: selfRig.physiology.consciousness,
      staggerRemaining: selfRig.staggerTimer,
      stiffnessScale: selfRig.config.jointStiffnessScale,
      weaponHeld,
      hasPrimaryWeapon,
      hasOffhandItem,
      weaponPos: weaponPos ? { x: weaponPos.x, y: weaponPos.y, z: weaponPos.z } : null,
      weaponVel: weaponVel ? { x: weaponVel.x, y: weaponVel.y, z: weaponVel.z } : null,
      bladeContactForce: { ...contactForce },
      bladeContactMagnitude: lenVec3(contactForce),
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

    // 2. Local 9x9 Terrain Heightmap around fighter in fighter heading frame
    const gridSize = 9;
    const cellSpacing = 0.4;
    const halfSpan = ((gridSize - 1) * cellSpacing) * 0.5;
    const cosY = Math.cos(selfRig.facingYaw);
    const sinY = Math.sin(selfRig.facingYaw);
    const heights: number[] = new Array(gridSize * gridSize);

    let idx = 0;
    for (let gz = 0; gz < gridSize; gz++) {
      const localZ = -halfSpan + gz * cellSpacing;
      for (let gx = 0; gx < gridSize; gx++) {
        const localX = -halfSpan + gx * cellSpacing;
        const worldX = pelvisPos.x + localX * cosY + localZ * sinY;
        const worldZ = pelvisPos.z - localX * sinY + localZ * cosY;
        heights[idx++] = sampleGround(worldX, worldZ);
      }
    }

    const terrainHeightmap: HeightmapObservation = {
      origin: { x: pelvisPos.x, y: arena.floorY, z: pelvisPos.z },
      yaw: selfRig.facingYaw,
      gridSize,
      cellSpacing,
      heights,
    };

    // 3. Current Visual Entity Snapshot -> pushed into delayed ring buffer
    const oppPelvis = oppRig.parts.pelvis.translation();
    const oppVel = oppRig.parts.pelvis.linvel();
    const oppTorso = oppRig.parts.torso.translation();
    const oppHead = oppRig.parts.head.translation();
    const oppWTransform = getWeaponWorldTransform(oppWeapon);
    const oppWPos = oppWTransform ? oppWTransform.position : oppRig.parts.handR.translation();
    const oppWVel = oppWTransform ? oppWTransform.linvel : oppRig.parts.handR.linvel();
    const oppAlive = !isPhysiologicallyIncapacitated(oppRig.physiology);

    // 3b. Multi-Entity Co-Player Tokens (up to 3 other fighters: allies & enemies)
    const rosterList = allFighters ?? [{ rig: oppRig, weapon: oppWeapon }];
    const coPlayers: CoPlayerObservation[] = [];
    for (const entry of rosterList) {
      if (entry.rig.fighterId === selfRig.fighterId) continue;
      if (coPlayers.length >= 3) break;

      const other = entry.rig;
      const op = other.parts.pelvis.translation();
      const ov = other.parts.pelvis.linvel();
      const dx = op.x - pelvisPos.x;
      const dy = op.y - pelvisPos.y;
      const dz = op.z - pelvisPos.z;
      const [relX, relZ] = toHeadingLocalXZ(dx, dz, sinY, cosY);

      const dvx = ov.x - pelvisVel.x;
      const dvz = ov.z - pelvisVel.z;
      const [relVx, relVz] = toHeadingLocalXZ(dvx, dvz, sinY, cosY);

      // Facing alignment dot between other's forward vector and direction from other -> self
      const distHoriz = Math.hypot(dx, dz);
      const toSelfX = distHoriz > 1e-4 ? -dx / distHoriz : 0;
      const toSelfZ = distHoriz > 1e-4 ? -dz / distHoriz : 1;
      const otherFwdX = Math.sin(other.facingYaw);
      const otherFwdZ = Math.cos(other.facingYaw);
      const facingDot = clamp(otherFwdX * toSelfX + otherFwdZ * toSelfZ, -1, 1);

      const tipW = getWeaponTipWorldPos(other, entry.weapon);
      const [tipLocalX, tipLocalZ] = toHeadingLocalXZ(
        tipW.x - pelvisPos.x,
        tipW.z - pelvisPos.z,
        sinY,
        cosY,
      );
      const tipLocalY = tipW.y - pelvisPos.y;

      const isAlly = other.team === selfRig.team;
      const alive = !isPhysiologicallyIncapacitated(other.physiology);
      const staggered = other.staggerTimer > 0.05 || other.tripBalanceTimer > 0.05;
      const integrityMin = clamp(getMinRegionalIntegrity(other), 0, 1);
      const reachRatio = other.morphology.heightScale * other.morphology.armLengthScale;

      const token14 = [
        clamp(relX / 5.0, -2, 2),
        clamp(dy / 2.0, -2, 2),
        clamp(relZ / 5.0, -2, 2),
        clamp(relVx / 4.0, -2, 2),
        clamp(relVz / 4.0, -2, 2),
        facingDot,
        clamp(tipLocalX / 5.0, -2, 2),
        clamp(tipLocalY / 2.5, -2, 2),
        clamp(tipLocalZ / 5.0, -2, 2),
        isAlly ? 1.0 : 0.0,
        alive ? 1.0 : 0.0,
        staggered ? 1.0 : 0.0,
        integrityMin,
        clamp((reachRatio - 1.0) * 1.5, -1.5, 1.5),
      ];

      coPlayers.push({
        id: other.fighterId,
        team: other.team,
        isAlly,
        alive,
        staggered,
        relPos: { x: relX, y: dy, z: relZ },
        relVelXZ: [relVx, relVz],
        facingDot,
        weaponTipRel: { x: tipLocalX, y: tipLocalY, z: tipLocalZ },
        integrityMin,
        reachRatio,
        worldPelvisPos: { x: op.x, y: op.y, z: op.z },
        token14,
      });
    }

    // 3c. Nearest trippable hazard (cobblestones + disarmed weapons lying on the floor)
    let nearestTrippable: [number, number, number] | undefined;
    let bestTripDist = Infinity;
    const considerTrippable = (pos: Vec3) => {
      const dx = pos.x - pelvisPos.x;
      const dz = pos.z - pelvisPos.z;
      const d = Math.hypot(dx, dz);
      if (d < bestTripDist) {
        bestTripDist = d;
        const [lx, lz] = toHeadingLocalXZ(dx, dz, sinY, cosY);
        nearestTrippable = [lx, lz, d];
      }
    };
    for (const p of dynamicPropStates) {
      if (p.isTrippable) {
        considerTrippable(p.pos);
      }
    }
    if (disarmedFloorWeapons) {
      for (const dw of disarmedFloorWeapons) {
        if (dw.pos.y <= arena.floorY + 0.42) {
          considerTrippable(dw.pos);
        }
      }
    }

    const currentEntities: EntityObservation = {
      opponentPelvisPos: { x: oppPelvis.x, y: oppPelvis.y, z: oppPelvis.z },
      opponentPelvisVel: { x: oppVel.x, y: oppVel.y, z: oppVel.z },
      opponentTorsoPos: { x: oppTorso.x, y: oppTorso.y, z: oppTorso.z },
      opponentHeadPos: { x: oppHead.x, y: oppHead.y, z: oppHead.z },
      opponentWeaponPos: oppWPos ? { x: oppWPos.x, y: oppWPos.y, z: oppWPos.z } : null,
      opponentWeaponVel: oppWVel ? { x: oppWVel.x, y: oppWVel.y, z: oppWVel.z } : null,
      opponentIsAttacking: oppRig.lastAction.isAttacking,
      opponentAttackPhase: oppRig.lastAction.attackPhase,
      opponentAlive: oppAlive,
      opponentMorphology: {
        heightScale: oppRig.morphology.heightScale,
        armLengthScale: oppRig.morphology.armLengthScale,
        massRatio: oppRig.metrics.massRatio,
      },
      nearbyProps: dynamicPropStates.map((p) => ({
        id: p.id,
        kind: p.kind,
        pos: { ...p.pos },
        vel: { ...p.vel },
        isTrippable: p.isTrippable,
      })),
      coPlayers,
      nearestTrippable,
    };

    let buffer = this.delayBuffers.get(selfRig.fighterId);
    if (!buffer) {
      buffer = [];
      this.delayBuffers.set(selfRig.fighterId, buffer);
    }
    buffer.push({ timestamp: simTime, entities: currentEntities });

    const sampleDelayMs = effectiveVisualDelayMs ?? visualDelayMs;
    const delaySec = Math.max(0, sampleDelayMs) / 1000;
    const targetTime = simTime - delaySec;

    // Pick the newest frame whose timestamp <= targetTime (simulating visual latency)
    let delayedEntities = buffer[0].entities;
    let pruneCount = 0;
    for (let i = 0; i < buffer.length; i++) {
      if (buffer[i].timestamp <= targetTime) {
        delayedEntities = buffer[i].entities;
        pruneCount = i;
      } else {
        break;
      }
    }
    if (pruneCount > 1) {
      buffer.splice(0, pruneCount - 1);
    }
    if (buffer.length > 180) {
      buffer.splice(0, buffer.length - 180);
    }

    // Apply bounded deterministic observation noise during CNS concussion, severe hypovolemia (<62% blood), or adrenaline tunnel vision
    const adrenaline = computeAdrenalineModifiers(selfRig.physiology);
    const cnsNoise =
      selfRig.physiology.cnsShock > 0.15
        ? selfRig.physiology.cnsShock * 0.24
        : selfRig.physiology.concussionTimer > 0.05
          ? 0.14
          : 0;
    const hypovolemiaNoise =
      selfRig.physiology.bloodFraction < HEMODYNAMIC_SEVERE_FRACTION
        ? (HEMODYNAMIC_SEVERE_FRACTION - selfRig.physiology.bloodFraction) * 1.1
        : 0;
    const noiseAmp = Math.min(
      0.36,
      adrenaline.tunnelVisionNoiseStd * 0.55 + cnsNoise + hypovolemiaNoise,
    );
    let finalEntities = delayedEntities;
    if (noiseAmp > 1e-4) {
      const seedPhase = simTime * 13.7 + (selfRig.slotIndex + 1) * 0.7;
      const jitter = (k: number) => Math.sin(seedPhase * (1 + k * 0.37) + k * 1.9) * noiseAmp;
      finalEntities = {
        ...delayedEntities,
        opponentPelvisPos: {
          x: delayedEntities.opponentPelvisPos.x + jitter(1),
          y: delayedEntities.opponentPelvisPos.y + jitter(2) * 0.35,
          z: delayedEntities.opponentPelvisPos.z + jitter(3),
        },
        opponentTorsoPos: {
          x: delayedEntities.opponentTorsoPos.x + jitter(4),
          y: delayedEntities.opponentTorsoPos.y + jitter(5) * 0.35,
          z: delayedEntities.opponentTorsoPos.z + jitter(6),
        },
        opponentHeadPos: {
          x: delayedEntities.opponentHeadPos.x + jitter(7),
          y: delayedEntities.opponentHeadPos.y + jitter(8) * 0.35,
          z: delayedEntities.opponentHeadPos.z + jitter(9),
        },
        opponentWeaponPos: delayedEntities.opponentWeaponPos
          ? {
              x: delayedEntities.opponentWeaponPos.x + jitter(10) * 1.15,
              y: delayedEntities.opponentWeaponPos.y + jitter(11) * 0.8,
              z: delayedEntities.opponentWeaponPos.z + jitter(12) * 1.15,
            }
          : null,
      };
    }

    return {
      fighterId: selfRig.fighterId,
      team: selfRig.team,
      timestamp: simTime,
      visualDelayMs,
      proprio,
      terrainHeightmap,
      entities: finalEntities,
      coPlayers: finalEntities.coPlayers,
      nearestTrippable: finalEntities.nearestTrippable,
      weaponPreset,
      rulesetId,
      arenaBounds: {
        halfWidth: arena.playableHalfWidth,
        halfDepth: arena.playableHalfDepth,
        floorY: arena.floorY,
      },
      ownConflictWeights: getConflictWeightVector(selfRig.conflictLevel),
      selfYielded: selfRig.yielded,
      oppYielded: oppRig.yielded,
    };
  }
}
