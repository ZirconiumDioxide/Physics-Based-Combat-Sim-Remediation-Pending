// Zero-GC pooled spark bursts, live 3D force vector arrows, RL heightmap debug grid, and Web Audio clangs

import * as THREE from 'three';
import type { HeightmapObservation, Vec3 } from '../sim/types';

const MAX_SPARKS = 160;
const _dummy = new THREE.Object3D();
const _color = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);
const _dir = new THREE.Vector3();

interface SparkParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  scale: number;
}

export class SparkPool {
  public readonly mesh: THREE.InstancedMesh;
  private particles: SparkParticle[];
  private cursor = 0;

  constructor() {
    const geo = new THREE.OctahedronGeometry(0.024, 0);
    const mat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
    });
    this.mesh = new THREE.InstancedMesh(geo, mat, MAX_SPARKS);
    this.mesh.frustumCulled = false;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    this.particles = [];
    for (let i = 0; i < MAX_SPARKS; i++) {
      this.particles.push({
        active: false,
        pos: new THREE.Vector3(0, -100, 0),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.35,
        scale: 1,
      });
      _dummy.position.set(0, -100, 0);
      _dummy.scale.set(0, 0, 0);
      _dummy.updateMatrix();
      this.mesh.setMatrixAt(i, _dummy.matrix);
      this.mesh.setColorAt(i, _color.setHex(0xffc95c));
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  public emitBurst(
    origin: Vec3,
    normal: Vec3,
    count: number,
    colorHex: number,
    speed = 5.5,
  ): void {
    _color.setHex(colorHex);
    for (let i = 0; i < count; i++) {
      const p = this.particles[this.cursor];
      this.cursor = (this.cursor + 1) % MAX_SPARKS;

      p.active = true;
      p.age = 0;
      p.life = 0.22 + Math.random() * 0.28;
      p.scale = 0.65 + Math.random() * 1.1;
      p.pos.set(origin.x, origin.y, origin.z);

      const spread = 1.6;
      p.vel.set(
        normal.x * speed * 0.55 + (Math.random() - 0.5) * speed * spread,
        Math.abs(normal.y) * speed * 0.4 + 1.2 + Math.random() * speed * 0.8,
        normal.z * speed * 0.55 + (Math.random() - 0.5) * speed * spread,
      );
      this.mesh.setColorAt(this.cursor, _color);
    }
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  public update(dt: number): void {
    let anyChanged = false;
    for (let i = 0; i < MAX_SPARKS; i++) {
      const p = this.particles[i];
      if (!p.active) continue;
      anyChanged = true;
      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        _dummy.position.set(0, -100, 0);
        _dummy.scale.set(0, 0, 0);
        _dummy.updateMatrix();
        this.mesh.setMatrixAt(i, _dummy.matrix);
        continue;
      }
      p.vel.y -= 11.5 * dt;
      p.pos.addScaledVector(p.vel, dt);
      const t = 1 - p.age / p.life;
      const s = p.scale * t;
      _dummy.position.copy(p.pos);
      _dummy.scale.set(s * 0.6, s * 2.2, s * 0.6);
      if (p.vel.lengthSq() > 0.01) {
        _dir.copy(p.vel).normalize();
        _dummy.quaternion.setFromUnitVectors(_up, _dir);
      }
      _dummy.updateMatrix();
      this.mesh.setMatrixAt(i, _dummy.matrix);
    }
    if (anyChanged) {
      this.mesh.instanceMatrix.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
  }
}

/**
 * Pooled 3D Force Vector Arrows for Blade Binds, Parries, Hits, and Disarms.
 */
export class ForceVectorVisuals {
  public readonly group = new THREE.Group();
  private arrows: Array<{
    root: THREE.Group;
    shaft: THREE.Mesh;
    head: THREE.Mesh;
    mat: THREE.MeshBasicMaterial;
  }> = [];

  constructor(maxArrows = 16) {
    const shaftGeo = new THREE.CylinderGeometry(0.012, 0.012, 1, 8);
    shaftGeo.translate(0, 0.5, 0);
    const headGeo = new THREE.ConeGeometry(0.036, 0.11, 10);
    headGeo.translate(0, 0.055, 0);

    for (let i = 0; i < maxArrows; i++) {
      const mat = new THREE.MeshBasicMaterial({ color: 0xffd166 });
      const root = new THREE.Group();
      const shaft = new THREE.Mesh(shaftGeo, mat);
      const head = new THREE.Mesh(headGeo, mat);
      root.add(shaft, head);
      root.visible = false;
      this.group.add(root);
      this.arrows.push({ root, shaft, head, mat });
    }
  }

  public sync(
    vectors: Array<{
      origin: Vec3;
      vector: Vec3;
      kind: 'parry' | 'hit' | 'disarm';
      ttl: number;
    }>,
    visible: boolean,
  ): void {
    this.group.visible = visible;
    if (!visible) return;

    for (let i = 0; i < this.arrows.length; i++) {
      const arrow = this.arrows[i];
      const item = vectors[i];
      if (!item) {
        arrow.root.visible = false;
        continue;
      }
      _dir.set(item.vector.x, item.vector.y, item.vector.z);
      const len = _dir.length();
      if (len < 0.04) {
        arrow.root.visible = false;
        continue;
      }
      _dir.divideScalar(len);
      arrow.root.visible = true;
      arrow.root.position.set(item.origin.x, item.origin.y, item.origin.z);
      arrow.root.quaternion.setFromUnitVectors(_up, _dir);
      arrow.shaft.scale.set(1, Math.max(0.08, len - 0.09), 1);
      arrow.head.position.set(0, Math.max(0.08, len - 0.09), 0);

      const hex =
        item.kind === 'parry'
          ? 0xffd166
          : item.kind === 'disarm'
            ? 0x38bdf8
            : 0xf43f5e;
      arrow.mat.color.setHex(hex);
    }
  }

  public dispose(): void {
    if (this.arrows.length > 0) {
      this.arrows[0].shaft.geometry.dispose();
      this.arrows[0].head.geometry.dispose();
    }
    for (const a of this.arrows) {
      a.mat.dispose();
    }
  }
}

/**
 * Debug Overlay Visuals: 9x9 RL Terrain Heightmap Grid + Articulated Skeleton Joint Lines.
 */
export class DebugOverlayVisuals {
  public readonly group = new THREE.Group();
  private heightmapMesh: THREE.InstancedMesh;
  private jointLines: THREE.LineSegments;
  private jointPosBuffer: Float32Array;
  private maxSegments = 64;

  constructor() {
    // 81 heightmap grid nodes (9x9)
    const nodeGeo = new THREE.BoxGeometry(0.075, 0.022, 0.075);
    const nodeMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.78,
    });
    this.heightmapMesh = new THREE.InstancedMesh(nodeGeo, nodeMat, 81);
    this.heightmapMesh.frustumCulled = false;
    this.group.add(this.heightmapMesh);

    // Joint target / skeleton link lines
    this.jointPosBuffer = new Float32Array(this.maxSegments * 6);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.jointPosBuffer, 3),
    );
    const lineMat = new THREE.LineBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.85,
      depthTest: false,
    });
    this.jointLines = new THREE.LineSegments(lineGeo, lineMat);
    this.jointLines.frustumCulled = false;
    this.jointLines.renderOrder = 10;
    this.group.add(this.jointLines);

    this.group.visible = false;
  }

  public sync(
    visible: boolean,
    heightmap: HeightmapObservation | null,
    links: Array<{ from: Vec3; to: Vec3 }>,
  ): void {
    this.group.visible = visible;
    if (!visible) return;

    if (heightmap && heightmap.heights.length === 81) {
      const { origin, yaw, gridSize, cellSpacing, heights } = heightmap;
      const halfSpan = ((gridSize - 1) * cellSpacing) * 0.5;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      let idx = 0;
      for (let gz = 0; gz < gridSize; gz++) {
        const localZ = -halfSpan + gz * cellSpacing;
        for (let gx = 0; gx < gridSize; gx++) {
          const localX = -halfSpan + gx * cellSpacing;
          const worldX = origin.x + localX * cosY + localZ * sinY;
          const worldZ = origin.z - localX * sinY + localZ * cosY;
          const h = heights[idx];
          _dummy.position.set(worldX, h + 0.045, worldZ);
          _dummy.rotation.set(0, yaw, 0);
          _dummy.scale.set(1, 1, 1);
          _dummy.updateMatrix();
          this.heightmapMesh.setMatrixAt(idx, _dummy.matrix);

          // Highlight elevated obstacles / drop-offs
          if (h > origin.y + 0.08) _color.setHex(0xf59e0b);
          else if (h < origin.y - 0.15) _color.setHex(0xef4444);
          else _color.setHex(0x38bdf8);
          this.heightmapMesh.setColorAt(idx, _color);
          idx++;
        }
      }
      this.heightmapMesh.instanceMatrix.needsUpdate = true;
      if (this.heightmapMesh.instanceColor) {
        this.heightmapMesh.instanceColor.needsUpdate = true;
      }
    }

    const count = Math.min(links.length, this.maxSegments);
    for (let i = 0; i < count; i++) {
      const base = i * 6;
      this.jointPosBuffer[base] = links[i].from.x;
      this.jointPosBuffer[base + 1] = links[i].from.y;
      this.jointPosBuffer[base + 2] = links[i].from.z;
      this.jointPosBuffer[base + 3] = links[i].to.x;
      this.jointPosBuffer[base + 4] = links[i].to.y;
      this.jointPosBuffer[base + 5] = links[i].to.z;
    }
    this.jointLines.geometry.setDrawRange(0, count * 2);
    (this.jointLines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate =
      true;
  }

  public dispose(): void {
    this.heightmapMesh.geometry.dispose();
    (this.heightmapMesh.material as THREE.Material).dispose();
    this.jointLines.geometry.dispose();
    (this.jointLines.material as THREE.Material).dispose();
  }
}

/**
 * Lightweight 100% procedural Web Audio metallic sword clang / hit impact synthesizer.
 */
export class ProceduralCombatAudio {
  private ctx: AudioContext | null = null;
  public muted = false;

  private ensureContext(): AudioContext | null {
    if (this.muted || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return null;
      this.ctx = new Ctx();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public playEvent(kind: 'PARRY' | 'CUT' | 'THRUST' | 'ARMOR_DEFLECT' | 'DISARM' | 'BLUNT'): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const gain = ctx.createGain();
    gain.connect(ctx.destination);

    if (kind === 'PARRY' || kind === 'ARMOR_DEFLECT' || kind === 'DISARM') {
      // Metallic steel harmonic ring
      const freqs = kind === 'DISARM' ? [920, 1480, 2340] : [1180, 1890, 3120];
      gain.gain.setValueAtTime(kind === 'DISARM' ? 0.14 : 0.09, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      for (const f of freqs) {
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(f * (0.94 + Math.random() * 0.12), now);
        osc.connect(gain);
        osc.start(now);
        osc.stop(now + 0.35);
      }
    } else {
      // Low impact thud + crisp slice transient
      const osc = ctx.createOscillator();
      osc.type = kind === 'BLUNT' ? 'sine' : 'sawtooth';
      osc.frequency.setValueAtTime(kind === 'BLUNT' ? 140 : 280, now);
      osc.frequency.exponentialRampToValueAtTime(48, now + 0.14);
      gain.gain.setValueAtTime(0.11, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
      osc.connect(gain);
      osc.start(now);
      osc.stop(now + 0.17);
    }
  }

  public dispose(): void {
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
