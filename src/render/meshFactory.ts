// Composite 3-12 part procedural 3D meshes for fighters, weapons, armor cues, and arena architecture

import * as THREE from 'three';
import {
  ANATOMICAL_REGIONS,
  bodyPartToRegion,
  type AnatomicalRegion,
} from '../sim/physiology';
import type {
  ArenaConfig,
  BodyTransformSnapshot,
  FighterId,
  TeamId,
} from '../sim/types';
import type { ProceduralTextureSet } from './textures';

export interface FighterColorScheme {
  clothHex: number;
  trimHex: number;
  gloveHex: number;
  uiHex: string;
}

export function getFighterColorScheme(
  fighterId: FighterId,
  team?: TeamId,
): FighterColorScheme {
  const resolvedTeam: TeamId =
    team ?? (fighterId === 'red' || fighterId.startsWith('red') ? 'red' : 'blue');

  if (resolvedTeam === 'red') {
    if (fighterId === 'red_2') {
      return {
        clothHex: 0xa63a2a,
        trimHex: 0xd97553,
        gloveHex: 0x942f22,
        uiHex: '#c95e47',
      };
    }
    return {
      clothHex: 0xc93b32,
      trimHex: 0xe6654e,
      gloveHex: 0xb82925,
      uiHex: '#e05248',
    };
  }

  if (fighterId === 'blue_2') {
    return {
      clothHex: 0x4652c8,
      trimHex: 0x7c87f0,
      gloveHex: 0x3b45ad,
      uiHex: '#6874e8',
    };
  }
  if (fighterId === 'blue_3') {
    return {
      clothHex: 0x1e8094,
      trimHex: 0x4eb8cc,
      gloveHex: 0x186c7d,
      uiHex: '#2ca4bc',
    };
  }
  return {
    clothHex: 0x266bd1,
    trimHex: 0x5ca0f2,
    gloveHex: 0x1e5bbd,
    uiHex: '#468ef2',
  };
}

export interface FighterMaterialBundle {
  baseClothHex: number;
  baseCloth: THREE.MeshStandardMaterial;
  trim: THREE.MeshStandardMaterial;
  glove: THREE.MeshStandardMaterial;
  armor: THREE.MeshPhysicalMaterial;
  cloth: Record<AnatomicalRegion, THREE.MeshStandardMaterial>;
  dark: Record<AnatomicalRegion, THREE.MeshStandardMaterial>;
}

export interface MaterialPalette {
  redCloth: THREE.MeshStandardMaterial;
  redTrim: THREE.MeshStandardMaterial;
  blueCloth: THREE.MeshStandardMaterial;
  blueTrim: THREE.MeshStandardMaterial;
  gambesonDark: THREE.MeshStandardMaterial;
  getFighterMaterials(fighterId: FighterId, team?: TeamId): FighterMaterialBundle;
  leather: THREE.MeshStandardMaterial;
  steelBlade: THREE.MeshPhysicalMaterial;
  steelEdgeHighlight: THREE.MeshStandardMaterial;
  steelDark: THREE.MeshStandardMaterial;
  brass: THREE.MeshStandardMaterial;
  armorPlateRed: THREE.MeshPhysicalMaterial;
  armorPlateBlue: THREE.MeshPhysicalMaterial;
  gloveRed: THREE.MeshStandardMaterial;
  gloveBlue: THREE.MeshStandardMaterial;
  stoneFloor: THREE.MeshStandardMaterial;
  stonePillar: THREE.MeshStandardMaterial;
  stoneTrim: THREE.MeshStandardMaterial;
  woodProp: THREE.MeshStandardMaterial;
  ironBand: THREE.MeshStandardMaterial;
  dispose(): void;
}

export function createMaterialPalette(textures: ProceduralTextureSet): MaterialPalette {
  const redCloth = new THREE.MeshStandardMaterial({
    color: 0xc93b32,
    roughness: 0.84,
    metalness: 0.04,
  });
  const redTrim = new THREE.MeshStandardMaterial({
    color: 0xe6654e,
    roughness: 0.52,
    metalness: 0.15,
  });
  const blueCloth = new THREE.MeshStandardMaterial({
    color: 0x266bd1,
    roughness: 0.84,
    metalness: 0.04,
  });
  const blueTrim = new THREE.MeshStandardMaterial({
    color: 0x5ca0f2,
    roughness: 0.52,
    metalness: 0.15,
  });
  const gambesonDark = new THREE.MeshStandardMaterial({
    color: 0x2a2f38,
    roughness: 0.88,
    metalness: 0.05,
  });
  const leather = new THREE.MeshStandardMaterial({
    color: 0x4b3526,
    roughness: 0.72,
    metalness: 0.08,
  });
  const steelBlade = new THREE.MeshPhysicalMaterial({
    color: 0xdce4ee,
    metalness: 0.94,
    roughness: 0.18,
    roughnessMap: textures.steelRoughness,
    clearcoat: 0.3,
    clearcoatRoughness: 0.2,
  });
  // Bright honed-steel true-edge indicator along +Z of blade
  const steelEdgeHighlight = new THREE.MeshStandardMaterial({
    color: 0xffd57a,
    emissive: 0xd99b26,
    emissiveIntensity: 0.55,
    metalness: 0.85,
    roughness: 0.14,
  });
  const steelDark = new THREE.MeshStandardMaterial({
    color: 0x454c57,
    metalness: 0.82,
    roughness: 0.36,
  });
  const brass = new THREE.MeshStandardMaterial({
    color: 0xc89d4c,
    metalness: 0.88,
    roughness: 0.28,
  });
  const armorPlateRed = new THREE.MeshPhysicalMaterial({
    color: 0xc7d2de,
    metalness: 0.92,
    roughness: 0.22,
    transparent: true,
    opacity: 0.76,
    clearcoat: 0.4,
    emissive: 0x281010,
    emissiveIntensity: 0.12,
  });
  const armorPlateBlue = new THREE.MeshPhysicalMaterial({
    color: 0xc2d1e4,
    metalness: 0.92,
    roughness: 0.22,
    transparent: true,
    opacity: 0.76,
    clearcoat: 0.4,
    emissive: 0x0d1b30,
    emissiveIntensity: 0.14,
  });
  const gloveRed = new THREE.MeshStandardMaterial({
    color: 0xb82925,
    roughness: 0.42,
    metalness: 0.08,
  });
  const gloveBlue = new THREE.MeshStandardMaterial({
    color: 0x1e5bbd,
    roughness: 0.42,
    metalness: 0.08,
  });
  const stoneFloor = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.stoneAlbedo,
    bumpMap: textures.stoneBump,
    bumpScale: 0.02,
    roughness: 0.82,
    metalness: 0.05,
  });
  const stonePillar = new THREE.MeshStandardMaterial({
    color: 0x676f7a,
    bumpMap: textures.stoneBump,
    bumpScale: 0.018,
    roughness: 0.85,
    metalness: 0.04,
  });
  const stoneTrim = new THREE.MeshStandardMaterial({
    color: 0x868d96,
    roughness: 0.68,
    metalness: 0.12,
  });
  const woodProp = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.woodAlbedo,
    bumpMap: textures.woodBump,
    bumpScale: 0.025,
    roughness: 0.78,
    metalness: 0.04,
  });
  const ironBand = new THREE.MeshStandardMaterial({
    color: 0x383e46,
    metalness: 0.82,
    roughness: 0.42,
  });

  const all: THREE.Material[] = [
    redCloth,
    redTrim,
    blueCloth,
    blueTrim,
    gambesonDark,
    leather,
    steelBlade,
    steelEdgeHighlight,
    steelDark,
    brass,
    armorPlateRed,
    armorPlateBlue,
    gloveRed,
    gloveBlue,
    stoneFloor,
    stonePillar,
    stoneTrim,
    woodProp,
    ironBand,
  ];

  const makeRegionMap = (
    baseMat: THREE.MeshStandardMaterial,
  ): Record<AnatomicalRegion, THREE.MeshStandardMaterial> => {
    const map = {} as Record<AnatomicalRegion, THREE.MeshStandardMaterial>;
    for (const region of ANATOMICAL_REGIONS) {
      const cloned = baseMat.clone();
      all.push(cloned);
      map[region] = cloned;
    }
    return map;
  };

  const fighterBundles = new Map<string, FighterMaterialBundle>();

  const getFighterMaterials = (
    fighterId: FighterId,
    team?: TeamId,
  ): FighterMaterialBundle => {
    const resolvedTeam: TeamId =
      team ?? (fighterId === 'red' || fighterId.startsWith('red') ? 'red' : 'blue');
    const key = `${fighterId}:${resolvedTeam}`;
    const existing = fighterBundles.get(key);
    if (existing) return existing;

    const scheme = getFighterColorScheme(fighterId, resolvedTeam);
    const baseCloth =
      fighterId === 'red'
        ? redCloth
        : fighterId === 'blue'
          ? blueCloth
          : new THREE.MeshStandardMaterial({
              color: scheme.clothHex,
              roughness: 0.84,
              metalness: 0.04,
            });
    const trim =
      fighterId === 'red'
        ? redTrim
        : fighterId === 'blue'
          ? blueTrim
          : new THREE.MeshStandardMaterial({
              color: scheme.trimHex,
              roughness: 0.52,
              metalness: 0.15,
            });
    const glove =
      fighterId === 'red'
        ? gloveRed
        : fighterId === 'blue'
          ? gloveBlue
          : new THREE.MeshStandardMaterial({
              color: scheme.gloveHex,
              roughness: 0.42,
              metalness: 0.08,
            });

    if (baseCloth !== redCloth && baseCloth !== blueCloth) all.push(baseCloth);
    if (trim !== redTrim && trim !== blueTrim) all.push(trim);
    if (glove !== gloveRed && glove !== gloveBlue) all.push(glove);

    const bundle: FighterMaterialBundle = {
      baseClothHex: scheme.clothHex,
      baseCloth,
      trim,
      glove,
      armor: resolvedTeam === 'red' ? armorPlateRed : armorPlateBlue,
      cloth: makeRegionMap(baseCloth),
      dark: makeRegionMap(gambesonDark),
    };
    fighterBundles.set(key, bundle);
    return bundle;
  };

  // Pre-seed default 1v1 slots
  getFighterMaterials('red', 'red');
  getFighterMaterials('blue', 'blue');

  return {
    redCloth,
    redTrim,
    blueCloth,
    blueTrim,
    gambesonDark,
    getFighterMaterials,
    leather,
    steelBlade,
    steelEdgeHighlight,
    steelDark,
    brass,
    armorPlateRed,
    armorPlateBlue,
    gloveRed,
    gloveBlue,
    stoneFloor,
    stonePillar,
    stoneTrim,
    woodProp,
    ironBand,
    dispose() {
      for (const m of all) m.dispose();
    },
  };
}

function enableShadows(group: THREE.Object3D, cast = true, receive = true): void {
  group.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      obj.castShadow = cast;
      obj.receiveShadow = receive;
    }
  });
}

/**
 * Build a composite multi-part mesh for each humanoid body part, with toggleable plate armor overlays.
 */
export function buildLimbGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
  armored: boolean,
  hasBoxingGloves: boolean,
): THREE.Group {
  const group = new THREE.Group();
  const fighterId: FighterId = snap.fighterId ?? 'blue';
  const bundle = palette.getFighterMaterials(fighterId, snap.team);
  const part = snap.partName ?? 'chest';
  const region = bodyPartToRegion(part);
  const teamMat = bundle.cloth[region];
  const darkMat = bundle.dark[region];
  const trimMat = bundle.trim;
  const armorMat = bundle.armor;
  const hasPlate = armored && (snap.armorRating ?? 0) >= 0.7;

  switch (part) {
    case 'head': {
      // Composite fencing mask / sallet helmet (4 parts)
      const hood = new THREE.Mesh(
        new THREE.SphereGeometry(0.112, 18, 14),
        darkMat,
      );
      group.add(hood);

      const visor = new THREE.Mesh(
        new THREE.CylinderGeometry(0.095, 0.088, 0.14, 14, 1, false, -Math.PI * 0.42, Math.PI * 0.84),
        hasPlate ? armorMat : palette.steelDark,
      );
      visor.position.set(0, -0.008, 0.035);
      group.add(visor);

      const crest = new THREE.Mesh(
        new THREE.BoxGeometry(0.032, 0.055, 0.21),
        trimMat,
      );
      crest.position.set(0, 0.1, -0.01);
      group.add(crest);

      const bib = new THREE.Mesh(
        new THREE.CylinderGeometry(0.085, 0.115, 0.06, 12),
        teamMat,
      );
      bib.position.set(0, -0.105, 0.02);
      group.add(bib);

      const headScale = (snap.radius ?? 0.115) / 0.115;
      group.scale.setScalar(headScale);
      break;
    }

    case 'chest': {
      // Upper cuirass + gorget collar + leather baldric strap + tabard + optional plate breastplate
      const core = new THREE.Mesh(
        new THREE.BoxGeometry(0.33, 0.25, 0.21),
        teamMat,
      );
      group.add(core);

      const collar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.11, 0.145, 0.055, 14),
        darkMat,
      );
      collar.position.set(0, 0.13, 0.005);
      group.add(collar);

      const strap = new THREE.Mesh(
        new THREE.BoxGeometry(0.345, 0.05, 0.222),
        palette.leather,
      );
      strap.rotation.z = 0.45;
      group.add(strap);

      const trimBand = new THREE.Mesh(
        new THREE.BoxGeometry(0.11, 0.24, 0.218),
        trimMat,
      );
      group.add(trimBand);

      if (hasPlate) {
        const breastplate = new THREE.Mesh(
          new THREE.BoxGeometry(0.35, 0.24, 0.235),
          armorMat,
        );
        breastplate.position.set(0, 0.005, 0.004);
        group.add(breastplate);
      }

      if (snap.halfExtents) {
        group.scale.set(
          snap.halfExtents.x / 0.165,
          snap.halfExtents.y / 0.125,
          snap.halfExtents.z / 0.105,
        );
      }
      break;
    }

    case 'abdomen': {
      // Lower gambeson waist + leather waist belt + brass buckle + optional plate fauld
      const core = new THREE.Mesh(
        new THREE.BoxGeometry(0.29, 0.21, 0.19),
        teamMat,
      );
      group.add(core);

      const belt = new THREE.Mesh(
        new THREE.BoxGeometry(0.305, 0.048, 0.205),
        palette.leather,
      );
      belt.position.set(0, -0.055, 0);
      group.add(belt);

      const buckle = new THREE.Mesh(
        new THREE.BoxGeometry(0.06, 0.056, 0.025),
        trimMat,
      );
      buckle.position.set(0, -0.055, 0.10);
      group.add(buckle);

      const trimBand = new THREE.Mesh(
        new THREE.BoxGeometry(0.10, 0.205, 0.198),
        trimMat,
      );
      group.add(trimBand);

      if (hasPlate) {
        const fauld = new THREE.Mesh(
          new THREE.BoxGeometry(0.31, 0.18, 0.215),
          armorMat,
        );
        fauld.position.set(0, 0.01, 0.003);
        group.add(fauld);
      }

      if (snap.halfExtents) {
        group.scale.set(
          snap.halfExtents.x / 0.145,
          snap.halfExtents.y / 0.105,
          snap.halfExtents.z / 0.095,
        );
      }
      break;
    }

    case 'clavicleL':
    case 'clavicleR': {
      // Anatomical clavicle + scapula yoke + deltoid cap / plate pauldron moving with clavicle body
      const sign = part === 'clavicleL' ? 1 : -1;
      const yoke = new THREE.Mesh(
        new THREE.BoxGeometry(0.17, 0.082, 0.102),
        darkMat,
      );
      group.add(yoke);

      const deltoidCap = new THREE.Mesh(
        new THREE.SphereGeometry(0.056, 12, 10),
        hasPlate ? armorMat : teamMat,
      );
      deltoidCap.position.set(sign * 0.075, 0.005, -0.004);
      group.add(deltoidCap);

      if (hasPlate) {
        const pauldron = new THREE.Mesh(
          new THREE.SphereGeometry(0.078, 12, 10),
          armorMat,
        );
        pauldron.position.set(sign * 0.078, 0.018, -0.004);
        group.add(pauldron);
      }

      if (snap.halfExtents) {
        group.scale.set(
          snap.halfExtents.x / 0.085,
          snap.halfExtents.y / 0.042,
          snap.halfExtents.z / 0.052,
        );
      }
      break;
    }

    case 'pelvis': {
      const hips = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.165, 0.19),
        darkMat,
      );
      group.add(hips);

      const belt = new THREE.Mesh(
        new THREE.BoxGeometry(0.295, 0.05, 0.205),
        palette.leather,
      );
      belt.position.set(0, 0.055, 0);
      group.add(belt);

      const buckle = new THREE.Mesh(
        new THREE.BoxGeometry(0.055, 0.058, 0.025),
        palette.brass,
      );
      buckle.position.set(0, 0.055, 0.105);
      group.add(buckle);

      if (snap.halfExtents) {
        group.scale.set(
          snap.halfExtents.x / 0.14,
          snap.halfExtents.y / 0.085,
          snap.halfExtents.z / 0.095,
        );
      }
      break;
    }

    case 'handL':
    case 'handR': {
      if (hasBoxingGloves) {
        // Composite stitched 12 oz boxing glove (3 parts)
        const gloveMat = bundle.glove;
        const pad = new THREE.Mesh(new THREE.SphereGeometry(0.082, 14, 12), gloveMat);
        pad.scale.set(0.95, 1.08, 1.15);
        group.add(pad);

        const thumb = new THREE.Mesh(new THREE.SphereGeometry(0.038, 10, 10), gloveMat);
        thumb.position.set(snap.partName === 'handR' ? 0.058 : -0.058, -0.01, 0.02);
        group.add(thumb);

        const cuff = new THREE.Mesh(
          new THREE.CylinderGeometry(0.054, 0.05, 0.065, 12),
          darkMat,
        );
        cuff.position.set(0, 0.068, 0);
        group.add(cuff);
      } else {
        const gauntlet = new THREE.Mesh(
          new THREE.SphereGeometry(0.048, 12, 10),
          palette.leather,
        );
        group.add(gauntlet);
        const cuff = new THREE.Mesh(
          new THREE.CylinderGeometry(0.045, 0.04, 0.05, 10),
          armored ? palette.steelDark : darkMat,
        );
        cuff.position.set(0, 0.04, 0);
        group.add(cuff);
      }
      const handScale = (snap.radius ?? 0.046) / 0.046;
      group.scale.setScalar(handScale);
      break;
    }

    case 'footL':
    case 'footR': {
      const sole = new THREE.Mesh(
        new THREE.BoxGeometry(0.11, 0.03, 0.22),
        darkMat,
      );
      sole.position.set(0, -0.02, 0);
      group.add(sole);

      const bootUpper = new THREE.Mesh(
        new THREE.BoxGeometry(0.102, 0.055, 0.19),
        palette.leather,
      );
      bootUpper.position.set(0, 0.015, -0.01);
      group.add(bootUpper);

      const toeCap = new THREE.Mesh(
        new THREE.SphereGeometry(0.048, 10, 8),
        palette.steelDark,
      );
      toeCap.scale.set(1.05, 0.65, 1.1);
      toeCap.position.set(0, 0.005, 0.085);
      group.add(toeCap);

      if (snap.halfExtents) {
        group.scale.set(
          snap.halfExtents.x / 0.055,
          snap.halfExtents.y / 0.036,
          snap.halfExtents.z / 0.11,
        );
      }
      break;
    }

    default: {
      // Articulated limbs (upper/lower arms, thighs, shins) with padded sleeve + joint cops + optional plate
      const r = snap.radius ?? 0.052;
      const h = snap.halfHeight ?? 0.13;
      const isUpper =
        snap.partName === 'upperArmL' ||
        snap.partName === 'upperArmR' ||
        snap.partName === 'thighL' ||
        snap.partName === 'thighR';

      const sleeve = new THREE.Mesh(
        new THREE.CapsuleGeometry(r, h * 2, 6, 12),
        isUpper ? teamMat : darkMat,
      );
      group.add(sleeve);

      const band = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 1.07, r * 1.07, Math.max(0.032, r * 0.85), 12),
        palette.leather,
      );
      band.position.set(0, -h * 0.65, 0);
      group.add(band);

      const jointCop = new THREE.Mesh(
        new THREE.SphereGeometry(r * 1.12, 10, 8),
        palette.steelDark,
      );
      jointCop.position.set(0, h, 0);
      group.add(jointCop);

      if (hasPlate) {
        const plateShell = new THREE.Mesh(
          new THREE.CylinderGeometry(r * 1.24, r * 1.16, h * 1.85, 12),
          armorMat,
        );
        group.add(plateShell);
      }
      break;
    }
  }

  enableShadows(group, true, true);
  return group;
}

/**
 * Build a multi-part metallic HEMA sword with visible +Z true edge highlight, crossguard quillons,
 * cord-wrapped grip, and faceted pommel.
 */
export function buildSwordGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();
  const bladeLen = snap.bladeLength ?? 0.78;
  const hiltLen = snap.hiltLength ?? 0.18;
  const guardW = snap.crossguardWidth ?? 0.22;
  const guardY = hiltLen * 0.35;

  // 1. Main tapered steel blade (+Y = length, +Z = true edge normal)
  const bladeGeo = new THREE.BoxGeometry(0.01, bladeLen * 0.92, 0.044);
  const bladeMesh = new THREE.Mesh(bladeGeo, palette.steelBlade);
  bladeMesh.position.set(0, guardY + bladeLen * 0.46, 0);
  group.add(bladeMesh);

  // 2. Pointed sword tip (+Y apex)
  const tipGeo = new THREE.ConeGeometry(0.022, bladeLen * 0.14, 4);
  tipGeo.scale(0.32, 1, 1.0);
  const tipMesh = new THREE.Mesh(tipGeo, palette.steelBlade);
  tipMesh.position.set(0, guardY + bladeLen * 0.97, 0);
  group.add(tipMesh);

  // 3. Visible True Edge Orientation Highlight along +Z edge!
  const edgeStrip = new THREE.Mesh(
    new THREE.BoxGeometry(0.0045, bladeLen * 0.9, 0.008),
    palette.steelEdgeHighlight,
  );
  edgeStrip.position.set(0, guardY + bladeLen * 0.46, 0.024);
  group.add(edgeStrip);

  // 4. Central dark fuller groove
  const fuller = new THREE.Mesh(
    new THREE.BoxGeometry(0.0115, bladeLen * 0.55, 0.01),
    palette.steelDark,
  );
  fuller.position.set(0, guardY + bladeLen * 0.32, 0);
  group.add(fuller);

  // 5. Crossguard (quillons) along Z plane with flared tips
  const guardBar = new THREE.Mesh(
    new THREE.BoxGeometry(0.024, 0.022, guardW),
    palette.steelDark,
  );
  guardBar.position.set(0, guardY, 0);
  group.add(guardBar);

  const quillonCap1 = new THREE.Mesh(
    new THREE.SphereGeometry(0.017, 10, 8),
    palette.brass,
  );
  quillonCap1.position.set(0, guardY, guardW * 0.5);
  group.add(quillonCap1);

  const quillonCap2 = quillonCap1.clone();
  quillonCap2.position.z = -guardW * 0.5;
  group.add(quillonCap2);

  // 6. Cord-wrapped leather grip
  const grip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.015, 0.014, hiltLen * 0.82, 10),
    palette.leather,
  );
  grip.position.set(0, guardY - hiltLen * 0.45, 0);
  group.add(grip);

  // 7. Faceted steel/brass pommel
  const pommel = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.028, 0),
    palette.getFighterMaterials(snap.fighterId ?? 'blue', snap.team).trim,
  );
  pommel.position.set(0, guardY - hiltLen * 0.92, 0);
  group.add(pommel);

  enableShadows(group, true, false);
  return group;
}

/**
 * Build a 2.2m composite Ash-Shafted Spear / Polearm with steel leaf-shaped spearhead,
 * cross-lugs, iron socket, leather grip wraps, and bronze butt-cap.
 */
export function buildSpearGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();
  const shaftLen = snap.hiltLength ?? 1.86;
  const headLen = snap.bladeLength ?? 0.34;
  const shaftCenterY = 0.31;
  const socketY = shaftCenterY + shaftLen * 0.5;
  const buttY = shaftCenterY - shaftLen * 0.5;
  const teamTrim = palette.getFighterMaterials(snap.fighterId ?? 'blue', snap.team).trim;

  // 1. Turned ash-wood shaft
  const shaft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.016, 0.017, shaftLen, 10),
    palette.woodProp,
  );
  shaft.position.set(0, shaftCenterY, 0);
  group.add(shaft);

  // 2. Two leather grip wraps (dominant rear grip & forward off-hand grip)
  for (const gy of [-0.08, 0.48]) {
    const wrap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.019, 0.019, 0.22, 10),
      palette.leather,
    );
    wrap.position.set(0, gy, 0);
    group.add(wrap);
  }

  // 3. Bronze butt-cap counterweight
  const buttCap = new THREE.Mesh(
    new THREE.ConeGeometry(0.019, 0.06, 8),
    palette.brass,
  );
  buttCap.rotation.x = Math.PI;
  buttCap.position.set(0, buttY - 0.03, 0);
  group.add(buttCap);

  // 4. Iron spearhead socket & team pennant collar
  const socket = new THREE.Mesh(
    new THREE.CylinderGeometry(0.02, 0.018, 0.11, 10),
    palette.ironBand,
  );
  socket.position.set(0, socketY + 0.02, 0);
  group.add(socket);

  const collar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.022, 0.022, 0.035, 10),
    teamTrim,
  );
  collar.position.set(0, socketY - 0.05, 0);
  group.add(collar);

  // 5. Boar-spear stop lugs along Z plane
  const lugs = new THREE.Mesh(
    new THREE.BoxGeometry(0.014, 0.018, 0.095),
    palette.steelDark,
  );
  lugs.position.set(0, socketY + 0.055, 0);
  group.add(lugs);

  // 6. Leaf-bladed steel spearhead + honed edge highlight
  const spearHead = new THREE.Mesh(
    new THREE.ConeGeometry(0.032, headLen, 4),
    palette.steelBlade,
  );
  spearHead.scale.set(0.32, 1, 1.0);
  spearHead.position.set(0, socketY + 0.05 + headLen * 0.5, 0);
  group.add(spearHead);

  const edgeRidge = new THREE.Mesh(
    new THREE.BoxGeometry(0.005, headLen * 0.78, 0.012),
    palette.steelEdgeHighlight,
  );
  edgeRidge.position.set(0, socketY + 0.05 + headLen * 0.42, 0.016);
  group.add(edgeRidge);

  enableShadows(group, true, false);
  return group;
}

/**
 * Build a weighted 0.72m Flanged Steel War Mace with leather grip, iron haft,
 * team collar, 6 radial armor-piercing forged steel flanges, and top finial spike.
 */
export function buildMaceGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();
  const teamTrim = palette.getFighterMaterials(snap.fighterId ?? 'blue', snap.team).trim;

  // 1. Cord-wrapped leather grip
  const grip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.016, 0.015, 0.19, 10),
    palette.leather,
  );
  grip.position.set(0, -0.01, 0);
  group.add(grip);

  // 2. Brass pommel cap
  const pommel = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.025, 0),
    teamTrim,
  );
  pommel.position.set(0, -0.115, 0);
  group.add(pommel);

  // 3. Hand-stop steel ferrule & team accent ring
  const guardRing = new THREE.Mesh(
    new THREE.CylinderGeometry(0.024, 0.024, 0.022, 12),
    palette.steelDark,
  );
  guardRing.position.set(0, 0.095, 0);
  group.add(guardRing);

  // 4. Steel-reinforced octagonal haft
  const haft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.014, 0.015, 0.34, 8),
    palette.ironBand,
  );
  haft.position.set(0, 0.27, 0);
  group.add(haft);

  // 5. Collar below mace head
  const neckCollar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.024, 0.018, 0.036, 10),
    palette.brass,
  );
  neckCollar.position.set(0, 0.44, 0);
  group.add(neckCollar);

  // 6. Central solid steel mace core + 6 forged radial armor-crushing flanges
  const core = new THREE.Mesh(
    new THREE.CylinderGeometry(0.026, 0.024, 0.13, 12),
    palette.steelDark,
  );
  core.position.set(0, 0.52, 0);
  group.add(core);

  const flangeGeo = new THREE.BoxGeometry(0.011, 0.125, 0.046);
  for (let i = 0; i < 6; i++) {
    const angle = (i * Math.PI) / 3;
    const flange = new THREE.Mesh(flangeGeo, palette.steelBlade);
    flange.position.set(Math.sin(angle) * 0.026, 0.52, Math.cos(angle) * 0.026);
    flange.rotation.y = angle;
    group.add(flange);
  }

  // 7. Top finial crown & thrusting spike (brings total length to ~0.72m)
  const finial = new THREE.Mesh(
    new THREE.ConeGeometry(0.022, 0.065, 6),
    palette.steelEdgeHighlight,
  );
  finial.position.set(0, 0.612, 0);
  group.add(finial);

  enableShadows(group, true, false);
  return group;
}

/**
 * Build a composite steel Buckler Shield with central boss and riveted iron rim.
 */
export function buildShieldGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();
  const radius = snap.radius ?? 0.19;
  const faceMat = palette.getFighterMaterials(snap.fighterId ?? 'blue', snap.team).baseCloth;

  const disc = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius * 0.96, 0.02, 22),
    faceMat,
  );
  disc.rotation.x = Math.PI * 0.5;
  group.add(disc);

  const rim = new THREE.Mesh(
    new THREE.TorusGeometry(radius, 0.014, 10, 24),
    palette.steelBlade,
  );
  group.add(rim);

  const boss = new THREE.Mesh(
    new THREE.SphereGeometry(radius * 0.34, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.5),
    palette.steelBlade,
  );
  boss.rotation.x = Math.PI * 0.5;
  boss.position.z = 0.008;
  group.add(boss);

  const grip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.014, 0.014, radius * 0.8, 8),
    palette.leather,
  );
  grip.position.z = -0.025;
  group.add(grip);

  enableShadows(group, true, true);
  return group;
}

/**
 * Build composite dynamic props (crates, oak barrels, tavern trestle table).
 */
export function buildDynamicPropGroup(
  snap: BodyTransformSnapshot,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();

  if (snap.propKind === 'barrel') {
    const r = snap.radius ?? 0.28;
    const h = (snap.halfHeight ?? 0.46) * 2;

    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(r * 0.94, r * 0.94, h, 16),
      palette.woodProp,
    );
    group.add(body);

    for (const yOff of [-h * 0.35, 0, h * 0.35]) {
      const hoop = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.99, r * 0.99, 0.045, 16),
        palette.ironBand,
      );
      hoop.position.y = yOff;
      group.add(hoop);
    }

    const lid = new THREE.Mesh(
      new THREE.CylinderGeometry(r * 0.86, r * 0.86, 0.02, 14),
      palette.leather,
    );
    lid.position.y = h * 0.5 + 0.005;
    group.add(lid);
  } else if (snap.propKind === 'table') {
    const hx = snap.halfExtents?.x ?? 0.85;
    const hy = snap.halfExtents?.y ?? 0.42;
    const hz = snap.halfExtents?.z ?? 0.4;
    const topHalfY = 0.045;
    const legHalfY = Math.max(0.05, (hy * 2 - topHalfY * 2) * 0.5);
    const legX = Math.max(0.08, hx - 0.08);
    const legZ = Math.max(0.06, hz - 0.07);
    const legCenterY = -hy + legHalfY;

    // Thick plank tabletop matching compound top collider
    const top = new THREE.Mesh(
      new THREE.BoxGeometry(hx * 2, topHalfY * 2, hz * 2),
      palette.woodProp,
    );
    top.position.y = hy - topHalfY;
    group.add(top);

    // 4 corner legs + iron corner brackets matching the 4 leg compound colliders
    for (const xSign of [-1, 1]) {
      for (const zSign of [-1, 1]) {
        const leg = new THREE.Mesh(
          new THREE.BoxGeometry(0.09, legHalfY * 2, 0.09),
          palette.woodProp,
        );
        leg.position.set(xSign * legX, legCenterY, zSign * legZ);
        group.add(leg);

        const foot = new THREE.Mesh(
          new THREE.BoxGeometry(0.105, 0.05, 0.105),
          palette.ironBand,
        );
        foot.position.set(xSign * legX, -hy + 0.025, zSign * legZ);
        group.add(foot);
      }
    }

    // Subtle under-top stretcher apron rails
    for (const zSign of [-1, 1]) {
      const rail = new THREE.Mesh(
        new THREE.BoxGeometry(legX * 2, 0.05, 0.035),
        palette.leather,
      );
      rail.position.set(0, hy - topHalfY * 2 - 0.025, zSign * legZ);
      group.add(rail);
    }
  } else if (snap.propKind === 'cobblestone') {
    // 3-part sculpted courtyard cobblestone / loose rubble cluster (trippable ankle hazard)
    const hx = snap.halfExtents?.x ?? 0.13;
    const hy = snap.halfExtents?.y ?? 0.048;
    const hz = snap.halfExtents?.z ?? 0.11;

    const mainStone = new THREE.Mesh(
      new THREE.DodecahedronGeometry(1.0, 0),
      palette.stoneTrim,
    );
    mainStone.scale.set(hx * 0.98, hy * 0.95, hz * 0.96);
    mainStone.rotation.set(0.14, 0.42, 0.08);
    group.add(mainStone);

    const sideStone = new THREE.Mesh(
      new THREE.DodecahedronGeometry(1.0, 0),
      palette.stonePillar,
    );
    sideStone.scale.set(hx * 0.62, hy * 0.78, hz * 0.58);
    sideStone.position.set(hx * 0.42, -hy * 0.14, hz * 0.34);
    sideStone.rotation.set(0.3, 1.15, 0.22);
    group.add(sideStone);

    const wedgeChip = new THREE.Mesh(
      new THREE.BoxGeometry(hx * 1.12, hy * 0.88, hz * 0.82),
      palette.stonePillar,
    );
    wedgeChip.position.set(-hx * 0.22, -hy * 0.2, -hz * 0.18);
    wedgeChip.rotation.y = 0.38;
    group.add(wedgeChip);
  } else {
    // Wooden crate with corner frame battens & cross brace
    const hx = snap.halfExtents?.x ?? 0.32;
    const hy = snap.halfExtents?.y ?? 0.32;
    const hz = snap.halfExtents?.z ?? 0.32;

    const core = new THREE.Mesh(
      new THREE.BoxGeometry(hx * 1.94, hy * 1.94, hz * 1.94),
      palette.woodProp,
    );
    group.add(core);

    const frameTop = new THREE.Mesh(
      new THREE.BoxGeometry(hx * 2.02, 0.06, hz * 2.02),
      palette.leather,
    );
    frameTop.position.y = hy - 0.03;
    group.add(frameTop);

    const frameBot = frameTop.clone();
    frameBot.position.y = -hy + 0.03;
    group.add(frameBot);

    const ironCorner = new THREE.Mesh(
      new THREE.BoxGeometry(hx * 2.04, 0.04, hz * 2.04),
      palette.ironBand,
    );
    group.add(ironCorner);
  }

  enableShadows(group, true, true);
  return group;
}

/**
 * Build static arena geometry + atmospheric fencing salle/courtyard perimeter landmarks
 * so the arena never floats in an empty void.
 */
export function buildArenaGroup(
  arena: ArenaConfig,
  palette: MaterialPalette,
): THREE.Group {
  const group = new THREE.Group();

  // 1. Static physics boxes with composite architectural trims
  for (const box of arena.staticBoxes) {
    const w = box.halfExtents.x * 2;
    const h = box.halfExtents.y * 2;
    const d = box.halfExtents.z * 2;

    if (box.kind === 'floor') {
      const floorMesh = new THREE.Mesh(
        new THREE.BoxGeometry(w, h, d),
        palette.stoneFloor,
      );
      floorMesh.position.set(box.position.x, box.position.y, box.position.z);
      floorMesh.receiveShadow = true;
      group.add(floorMesh);
    } else if (box.kind === 'platform') {
      // Raised Ring-Out Dais: stone slab + beveled bronze rim + stepped pedestal
      const dais = new THREE.Mesh(
        new THREE.BoxGeometry(w, h, d),
        palette.stonePillar,
      );
      dais.position.set(box.position.x, box.position.y, box.position.z);
      dais.castShadow = true;
      dais.receiveShadow = true;
      group.add(dais);

      const topSurface = new THREE.Mesh(
        new THREE.BoxGeometry(w - 0.12, 0.04, d - 0.12),
        palette.stoneFloor,
      );
      topSurface.position.set(box.position.x, box.position.y + box.halfExtents.y + 0.005, box.position.z);
      topSurface.receiveShadow = true;
      group.add(topSurface);

      // Amber hazard ledge perimeter
      const ledgeMat = new THREE.MeshStandardMaterial({
        color: 0xd98a2b,
        roughness: 0.45,
        metalness: 0.45,
      });
      const borderT = 0.12;
      const topY = box.position.y + box.halfExtents.y + 0.022;
      for (const [bx, bz, bw, bd] of [
        [0, d * 0.5 - borderT * 0.5, w, borderT],
        [0, -d * 0.5 + borderT * 0.5, w, borderT],
        [w * 0.5 - borderT * 0.5, 0, borderT, d - borderT * 2],
        [-w * 0.5 + borderT * 0.5, 0, borderT, d - borderT * 2],
      ]) {
        const strip = new THREE.Mesh(
          new THREE.BoxGeometry(bw, 0.02, bd),
          ledgeMat,
        );
        strip.position.set(bx, topY, bz);
        group.add(strip);
      }
    } else if (box.kind === 'pillar') {
      // 3-part classical stone pillar (plinth + column shaft + capital)
      const pillarGroup = new THREE.Group();
      pillarGroup.position.set(box.position.x, box.position.y, box.position.z);

      const shaft = new THREE.Mesh(
        new THREE.CylinderGeometry(box.halfExtents.x * 0.88, box.halfExtents.x * 0.94, h - 0.36, 12),
        palette.stonePillar,
      );
      pillarGroup.add(shaft);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w * 1.04, 0.22, d * 1.04),
        palette.stoneTrim,
      );
      plinth.position.y = -box.halfExtents.y + 0.11;
      pillarGroup.add(plinth);

      const capital = new THREE.Mesh(
        new THREE.BoxGeometry(w * 1.08, 0.22, d * 1.08),
        palette.stoneTrim,
      );
      capital.position.y = box.halfExtents.y - 0.11;
      pillarGroup.add(capital);

      enableShadows(pillarGroup, true, true);
      group.add(pillarGroup);
    } else if (box.kind === 'step') {
      const step = new THREE.Mesh(
        new THREE.BoxGeometry(w, h, d),
        palette.stoneTrim,
      );
      step.position.set(box.position.x, box.position.y, box.position.z);
      step.castShadow = true;
      step.receiveShadow = true;
      group.add(step);
    } else if (box.kind === 'wall') {
      // Ashlar stone courtyard perimeter wall + beveled stone coping cap + base plinth
      const wallGroup = new THREE.Group();
      wallGroup.position.set(box.position.x, box.position.y, box.position.z);

      const core = new THREE.Mesh(
        new THREE.BoxGeometry(w, h, d),
        palette.stonePillar,
      );
      wallGroup.add(core);

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(w + 0.08, 0.22, d + 0.08),
        palette.stoneTrim,
      );
      plinth.position.y = -box.halfExtents.y + 0.11;
      wallGroup.add(plinth);

      const coping = new THREE.Mesh(
        new THREE.BoxGeometry(w + 0.1, 0.14, d + 0.1),
        palette.stoneTrim,
      );
      coping.position.y = box.halfExtents.y + 0.05;
      wallGroup.add(coping);

      enableShadows(wallGroup, true, true);
      group.add(wallGroup);
    }
  }

  // Highlight open escape doorways with crisp stone threshold pavers
  if (arena.escapeExits) {
    const thresholdMat = new THREE.MeshStandardMaterial({
      color: 0xc89d4c,
      roughness: 0.55,
      metalness: 0.25,
    });
    for (const exit of arena.escapeExits) {
      const sill = new THREE.Mesh(
        new THREE.BoxGeometry(0.42, 0.025, exit.width),
        thresholdMat,
      );
      sill.position.set(exit.position.x - 0.1, arena.floorY + 0.014, exit.position.z);
      sill.receiveShadow = true;
      group.add(sill);
    }
  }

  // 2. Dueling Piste Markings (offset >= 0.02m above floorY to avoid coplanar Z-fighting)
  const pisteY = arena.floorY + 0.025;
  const ringRadius = Math.min(arena.playableHalfWidth, arena.playableHalfDepth) - 0.25;
  const ringGeo = new THREE.RingGeometry(ringRadius - 0.06, ringRadius, 48);
  const ringMat = new THREE.MeshStandardMaterial({
    color: 0xc89d4c,
    roughness: 0.55,
    metalness: 0.35,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const ringMesh = new THREE.Mesh(ringGeo, ringMat);
  ringMesh.rotation.x = -Math.PI * 0.5;
  ringMesh.position.y = pisteY;
  group.add(ringMesh);

  // Center en-garde lines for Red (left) and Blue (right)
  const lineMat = new THREE.MeshStandardMaterial({
    color: 0x8f98a6,
    roughness: 0.7,
    metalness: 0.15,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  for (const xPos of [-arena.spawnDistance * 0.5, arena.spawnDistance * 0.5]) {
    const line = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.008, 1.5), lineMat);
    line.position.set(xPos, pisteY, 0);
    group.add(line);
  }

  // 3. Distant Courtyard Perimeter Colonnade & Low Stone Parapet (grounds horizon vista)
  const perimeterR = 13.5;
  const columnCount = 12;
  const colShaftGeo = new THREE.CylinderGeometry(0.32, 0.38, 4.6, 10);
  const colCapGeo = new THREE.BoxGeometry(0.95, 0.35, 0.95);
  const parapetGeo = new THREE.BoxGeometry(6.8, 0.85, 0.55);

  for (let i = 0; i < columnCount; i++) {
    const angle = (i / columnCount) * Math.PI * 2 + Math.PI / columnCount;
    const cx = Math.cos(angle) * perimeterR;
    const cz = Math.sin(angle) * perimeterR;

    const col = new THREE.Mesh(colShaftGeo, palette.stonePillar);
    col.position.set(cx, 2.3, cz);
    group.add(col);

    const cap = new THREE.Mesh(colCapGeo, palette.stoneTrim);
    cap.position.set(cx, 4.75, cz);
    group.add(cap);

    // Low stone parapet wall segment between perimeter columns
    const wallAngle = angle + Math.PI / columnCount;
    const wx = Math.cos(wallAngle) * (perimeterR - 0.15);
    const wz = Math.sin(wallAngle) * (perimeterR - 0.15);
    const wall = new THREE.Mesh(parapetGeo, palette.stonePillar);
    wall.position.set(wx, 0.425, wz);
    wall.rotation.y = -wallAngle + Math.PI * 0.5;
    group.add(wall);
  }

  // Overhead lintel ring tying the outer colonnade into a cohesive historical salle courtyard
  const lintel = new THREE.Mesh(
    new THREE.TorusGeometry(perimeterR, 0.28, 6, 36),
    palette.stoneTrim,
  );
  lintel.rotation.x = Math.PI * 0.5;
  lintel.position.y = 4.95;
  group.add(lintel);

  return group;
}

/**
 * Create a soft radial contact shadow disc for a fighter.
 */
export function createContactShadowMesh(
  textures: ProceduralTextureSet,
  fighterId: FighterId,
  team?: TeamId,
): THREE.Mesh {
  const isRed = (team ?? (fighterId.startsWith('red') ? 'red' : 'blue')) === 'red';
  const mat = new THREE.MeshBasicMaterial({
    map: textures.contactShadow,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
    color: isRed ? 0x261212 : 0x101826,
  });
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(0.58, 20), mat);
  mesh.rotation.x = -Math.PI * 0.5;
  mesh.renderOrder = 2;
  return mesh;
}
