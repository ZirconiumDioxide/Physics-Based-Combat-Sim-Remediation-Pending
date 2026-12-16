// Dynamic 3D Blade-Edge Ribbon Trail System
// Color-codes the swept blade ribbon by real-time edge alignment & tip velocity:
// bright white-gold when edge-aligned for a lethal cut, dim cool blue-gray when flat or slow.

import * as THREE from 'three';
import { getWeaponSpec } from '../sim/equipment';
import type { BodyTransformSnapshot, FighterId } from '../sim/types';

const MAX_SAMPLES = 14;

interface TrailSample {
  tip: THREE.Vector3;
  base: THREE.Vector3;
  r: number;
  g: number;
  b: number;
  intensity: number;
}

class SingleBladeRibbon {
  public readonly mesh: THREE.Mesh;
  private geometry: THREE.BufferGeometry;
  private material: THREE.MeshBasicMaterial;
  private positions: Float32Array;
  private colors: Float32Array;
  private samples: TrailSample[] = [];

  private tmpPos = new THREE.Vector3();
  private tmpQuat = new THREE.Quaternion();
  private tmpTipLocal = new THREE.Vector3();
  private tmpBaseLocal = new THREE.Vector3();
  private tmpTipWorld = new THREE.Vector3();
  private tmpBaseWorld = new THREE.Vector3();
  private tmpEdgeWorld = new THREE.Vector3();
  private tmpAxisWorld = new THREE.Vector3();
  private tmpRel = new THREE.Vector3();
  private tmpLin = new THREE.Vector3();
  private tmpAng = new THREE.Vector3();
  private tmpVel = new THREE.Vector3();

  constructor() {
    this.geometry = new THREE.BufferGeometry();
    const vertCount = MAX_SAMPLES * 2;
    this.positions = new Float32Array(vertCount * 3);
    this.colors = new Float32Array(vertCount * 3);

    const indices: number[] = [];
    for (let i = 0; i < MAX_SAMPLES - 1; i++) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, b, d, c);
    }

    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));
    this.geometry.setIndex(indices);
    this.geometry.setDrawRange(0, 0);

    this.material = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.48,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 5;
  }

  public clear(): void {
    this.samples.length = 0;
    this.geometry.setDrawRange(0, 0);
  }

  public pushSnapshot(snap: BodyTransformSnapshot): { tipSpeed: number } {
    if (snap.disarmed || !snap.weaponPreset) {
      if (this.samples.length > 0) {
        this.samples.pop();
        this.rebuildBuffers();
      }
      return { tipSpeed: 0 };
    }

    const spec = getWeaponSpec(snap.weaponPreset);
    if (!spec.isBladed && !spec.isBluntWeapon && !spec.isTrainingSteel) {
      this.clear();
      return { tipSpeed: 0 };
    }

    this.tmpPos.set(snap.position.x, snap.position.y, snap.position.z);
    this.tmpQuat.set(snap.rotation.x, snap.rotation.y, snap.rotation.z, snap.rotation.w);

    if (spec.isPolearm) {
      const shaftLen = spec.shaftLength ?? 1.86;
      const headLen = spec.spearheadLength ?? 0.34;
      const tipY = 0.31 + shaftLen * 0.5 + headLen;
      this.tmpTipLocal.set(0, tipY, 0);
      this.tmpBaseLocal.set(0, tipY - headLen * 1.15, 0);
    } else if (spec.isBluntWeapon) {
      // Heavy flanged macehead swing arc
      this.tmpTipLocal.set(0, 0.58, 0);
      this.tmpBaseLocal.set(0, 0.42, 0);
    } else {
      const guardY = spec.hiltLength * 0.35;
      const tipY = guardY + spec.bladeLength;
      this.tmpTipLocal.set(0, tipY, 0.02);
      this.tmpBaseLocal.set(0, guardY + spec.bladeLength * 0.62, 0.02);
    }

    this.tmpTipWorld.copy(this.tmpTipLocal).applyQuaternion(this.tmpQuat).add(this.tmpPos);
    this.tmpBaseWorld.copy(this.tmpBaseLocal).applyQuaternion(this.tmpQuat).add(this.tmpPos);

    // Exact tip linear velocity: v_tip = linvel + angvel x r_tip
    this.tmpRel.subVectors(this.tmpTipWorld, this.tmpPos);
    this.tmpLin.set(snap.linvel.x, snap.linvel.y, snap.linvel.z);
    if (snap.angvel) {
      this.tmpAng.set(snap.angvel.x, snap.angvel.y, snap.angvel.z);
      this.tmpVel.crossVectors(this.tmpAng, this.tmpRel).add(this.tmpLin);
    } else {
      this.tmpVel.copy(this.tmpLin);
    }

    const tipSpeed = this.tmpVel.length();
    let edgeAlignment = 0;
    let axialAlignment = 0;
    if (tipSpeed > 0.25) {
      this.tmpVel.multiplyScalar(1 / tipSpeed);
      this.tmpEdgeWorld.set(0, 0, 1).applyQuaternion(this.tmpQuat).normalize();
      this.tmpAxisWorld.set(0, 1, 0).applyQuaternion(this.tmpQuat).normalize();
      edgeAlignment = Math.max(0, this.tmpVel.dot(this.tmpEdgeWorld));
      axialAlignment = Math.max(0, this.tmpVel.dot(this.tmpAxisWorld));
    }

    const lethalQuality = spec.isBluntWeapon
      ? 0.72
      : Math.max(edgeAlignment, spec.isPolearm ? axialAlignment : axialAlignment * 0.85);
    const speedFactor = THREE.MathUtils.clamp((tipSpeed - 1.6) / 6.5, 0, 1);

    let r: number;
    let g: number;
    let b: number;
    let intensity: number;

    if (speedFactor > 0.22 && lethalQuality >= 0.62) {
      // Bright incandescent white-gold when edge/point aligned for a lethal strike!
      const q = THREE.MathUtils.clamp((lethalQuality - 0.62) / 0.38, 0, 1);
      r = 0.96 + 0.04 * q;
      g = 0.72 + 0.22 * q;
      b = 0.28 + 0.52 * q;
      intensity = 0.45 + 0.55 * speedFactor;
    } else if (speedFactor > 0.22 && lethalQuality >= 0.35) {
      // Warm amber for transitional/glancing arcs
      r = 0.82;
      g = 0.52;
      b = 0.24;
      intensity = 0.22 + 0.35 * speedFactor;
    } else {
      // Dim cool blue-gray when flat or slow
      r = 0.3;
      g = 0.44;
      b = 0.64;
      intensity = 0.08 + 0.2 * speedFactor;
    }

    // Avoid degenerate zero-distance ribbons if paused
    if (this.samples.length > 0 && this.samples[0].tip.distanceToSquared(this.tmpTipWorld) < 1e-6) {
      return { tipSpeed };
    }

    this.samples.unshift({
      tip: this.tmpTipWorld.clone(),
      base: this.tmpBaseWorld.clone(),
      r,
      g,
      b,
      intensity,
    });
    if (this.samples.length > MAX_SAMPLES) {
      this.samples.pop();
    }

    this.rebuildBuffers();
    return { tipSpeed };
  }

  private rebuildBuffers(): void {
    const count = this.samples.length;
    if (count < 2) {
      this.geometry.setDrawRange(0, 0);
      return;
    }

    for (let i = 0; i < count; i++) {
      const s = this.samples[i];
      const ageFade = Math.pow(1 - i / (count - 1), 1.65);
      const bright = s.intensity * ageFade;

      const vTip = i * 2;
      const vBase = vTip + 1;

      this.positions[vTip * 3] = s.tip.x;
      this.positions[vTip * 3 + 1] = s.tip.y;
      this.positions[vTip * 3 + 2] = s.tip.z;

      this.positions[vBase * 3] = s.base.x;
      this.positions[vBase * 3 + 1] = s.base.y;
      this.positions[vBase * 3 + 2] = s.base.z;

      this.colors[vTip * 3] = s.r * bright;
      this.colors[vTip * 3 + 1] = s.g * bright;
      this.colors[vTip * 3 + 2] = s.b * bright;

      // Inner base edge fades softer than the leading tip
      this.colors[vBase * 3] = s.r * bright * 0.25;
      this.colors[vBase * 3 + 1] = s.g * bright * 0.25;
      this.colors[vBase * 3 + 2] = s.b * bright * 0.25;
    }

    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.attributes.color.needsUpdate = true;
    this.geometry.setDrawRange(0, (count - 1) * 6);
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}

export class BladeTrailSystem {
  public readonly group = new THREE.Group();
  private ribbons = new Map<string, SingleBladeRibbon>();
  private enabled = true;

  private getOrCreateRibbon(fighterId: FighterId): SingleBladeRibbon {
    let ribbon = this.ribbons.get(fighterId);
    if (!ribbon) {
      ribbon = new SingleBladeRibbon();
      this.ribbons.set(fighterId, ribbon);
      this.group.add(ribbon.mesh);
    }
    return ribbon;
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.group.visible = enabled;
    if (!enabled) {
      this.clear();
    }
  }

  public clear(): void {
    for (const ribbon of this.ribbons.values()) {
      ribbon.clear();
    }
  }

  public updateFromBodies(bodies: BodyTransformSnapshot[]): number {
    if (!this.enabled) return 0;
    let maxTipSpeed = 0;
    const seen = new Set<string>();

    for (const body of bodies) {
      if (body.kind !== 'weapon_blade' || !body.fighterId) continue;
      seen.add(body.fighterId);
      const ribbon = this.getOrCreateRibbon(body.fighterId);
      const { tipSpeed } = ribbon.pushSnapshot(body);
      if (tipSpeed > maxTipSpeed) maxTipSpeed = tipSpeed;
    }

    for (const [id, ribbon] of this.ribbons.entries()) {
      if (!seen.has(id)) {
        ribbon.clear();
      }
    }
    return maxTipSpeed;
  }

  public dispose(): void {
    for (const ribbon of this.ribbons.values()) {
      ribbon.dispose();
    }
    this.ribbons.clear();
  }
}
