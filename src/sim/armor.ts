// 3-Channel Material Armor System (Cut / Thrust / Blunt + Padding + Shell Rigidity)
// Mapped consistently across all 18 anatomical rig segments with 5 historical coverage presets.

import { clamp } from './math';
import type {
  ArmorMaterialMap,
  ArmorMaterialProfile,
  ArmorPresetId,
  BodyPartName,
} from './types';

export type { ArmorMaterialMap, ArmorMaterialProfile, ArmorPresetId };

const ALL_BODY_PARTS: readonly BodyPartName[] = [
  'pelvis',
  'abdomen',
  'chest',
  'clavicleL',
  'clavicleR',
  'head',
  'upperArmL',
  'lowerArmL',
  'handL',
  'upperArmR',
  'lowerArmR',
  'handR',
  'thighL',
  'shinL',
  'footL',
  'thighR',
  'shinR',
  'footR',
];

function fillUniformMaterial(base: ArmorMaterialProfile): ArmorMaterialMap {
  const out = {} as ArmorMaterialMap;
  for (const part of ALL_BODY_PARTS) {
    out[part] = { ...base };
  }
  return out;
}

function withOverrides(
  base: ArmorMaterialProfile,
  overrides: Partial<Record<BodyPartName, ArmorMaterialProfile>>,
): ArmorMaterialMap {
  const out = fillUniformMaterial(base);
  for (const [part, prof] of Object.entries(overrides) as Array<
    [BodyPartName, ArmorMaterialProfile]
  >) {
    out[part] = { ...prof };
  }
  return out;
}

export const BARE_SKIN_MATERIAL: ArmorMaterialProfile = {
  cutResist: 0,
  thrustResist: 0,
  bluntResist: 0,
  paddingFactor: 0,
  rigidity: 0,
};

export const BARE_SKIN_MAP: ArmorMaterialMap = fillUniformMaterial(BARE_SKIN_MATERIAL);

const LINEN_DOUBLET: ArmorMaterialProfile = {
  cutResist: 0.04,
  thrustResist: 0.02,
  bluntResist: 0.03,
  paddingFactor: 0.05,
  rigidity: 0.02,
};

const GAMBESON_CORE: ArmorMaterialProfile = {
  cutResist: 0.35,
  thrustResist: 0.22,
  bluntResist: 0.38,
  paddingFactor: 0.45,
  rigidity: 0.15,
};

const GAMBESON_HEAD: ArmorMaterialProfile = {
  cutResist: 0.32,
  thrustResist: 0.20,
  bluntResist: 0.36,
  paddingFactor: 0.42,
  rigidity: 0.14,
};

const LIGHT_LEATHER_LIMB: ArmorMaterialProfile = {
  cutResist: 0.24,
  thrustResist: 0.16,
  bluntResist: 0.25,
  paddingFactor: 0.30,
  rigidity: 0.12,
};

const RIVETED_MAIL: ArmorMaterialProfile = {
  cutResist: 0.88,
  thrustResist: 0.38,
  bluntResist: 0.15,
  paddingFactor: 0.20,
  rigidity: 0.25,
};

const MAIL_COIF: ArmorMaterialProfile = {
  cutResist: 0.88,
  thrustResist: 0.40,
  bluntResist: 0.18,
  paddingFactor: 0.24,
  rigidity: 0.28,
};

const MAIL_EXTREMITY_LEATHER: ArmorMaterialProfile = {
  cutResist: 0.45,
  thrustResist: 0.22,
  bluntResist: 0.18,
  paddingFactor: 0.22,
  rigidity: 0.18,
};

const STEEL_PLATE_PRIMARY: ArmorMaterialProfile = {
  cutResist: 0.98,
  thrustResist: 0.95,
  bluntResist: 0.68,
  paddingFactor: 0.30,
  rigidity: 0.95,
};

const STEEL_PLATE_LIMB: ArmorMaterialProfile = {
  cutResist: 0.96,
  thrustResist: 0.92,
  bluntResist: 0.66,
  paddingFactor: 0.26,
  rigidity: 0.92,
};

const GORGET_MAIL_GAP: ArmorMaterialProfile = {
  cutResist: 0.78,
  thrustResist: 0.42,
  bluntResist: 0.28,
  paddingFactor: 0.25,
  rigidity: 0.45,
};

const WAIST_MAIL_GAP: ArmorMaterialProfile = {
  cutResist: 0.42,
  thrustResist: 0.26,
  bluntResist: 0.34,
  paddingFactor: 0.40,
  rigidity: 0.18,
};

export const ARMOR_PRESETS: Record<ArmorPresetId, ArmorMaterialMap> = {
  unarmored: fillUniformMaterial(LINEN_DOUBLET),

  gambeson: withOverrides(GAMBESON_CORE, {
    head: GAMBESON_HEAD,
    handL: LIGHT_LEATHER_LIMB,
    handR: LIGHT_LEATHER_LIMB,
    shinL: LIGHT_LEATHER_LIMB,
    shinR: LIGHT_LEATHER_LIMB,
    footL: LIGHT_LEATHER_LIMB,
    footR: LIGHT_LEATHER_LIMB,
  }),

  mail: withOverrides(RIVETED_MAIL, {
    head: MAIL_COIF,
    handL: MAIL_EXTREMITY_LEATHER,
    handR: MAIL_EXTREMITY_LEATHER,
    shinL: MAIL_EXTREMITY_LEATHER,
    shinR: MAIL_EXTREMITY_LEATHER,
    footL: MAIL_EXTREMITY_LEATHER,
    footR: MAIL_EXTREMITY_LEATHER,
  }),

  half_plate: withOverrides(GAMBESON_CORE, {
    head: STEEL_PLATE_PRIMARY,
    chest: STEEL_PLATE_PRIMARY,
    clavicleL: GORGET_MAIL_GAP,
    clavicleR: GORGET_MAIL_GAP,
    abdomen: WAIST_MAIL_GAP,
    pelvis: WAIST_MAIL_GAP,
    lowerArmL: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    lowerArmR: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    handL: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    handR: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    shinL: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    shinR: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    footL: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
    footR: { cutResist: 0.26, thrustResist: 0.18, bluntResist: 0.26, paddingFactor: 0.32, rigidity: 0.14 },
  }),

  full_plate: withOverrides(STEEL_PLATE_LIMB, {
    head: STEEL_PLATE_PRIMARY,
    chest: STEEL_PLATE_PRIMARY,
    abdomen: {
      cutResist: 0.76,
      thrustResist: 0.34,
      bluntResist: 0.24,
      paddingFactor: 0.26,
      rigidity: 0.25,
    },
    pelvis: {
      cutResist: 0.72,
      thrustResist: 0.28,
      bluntResist: 0.20,
      paddingFactor: 0.24,
      rigidity: 0.22,
    },
    lowerArmL: {
      cutResist: 0.82,
      thrustResist: 0.48,
      bluntResist: 0.42,
      paddingFactor: 0.26,
      rigidity: 0.62,
    },
    lowerArmR: {
      cutResist: 0.82,
      thrustResist: 0.48,
      bluntResist: 0.42,
      paddingFactor: 0.26,
      rigidity: 0.62,
    },
    handL: {
      cutResist: 0.68,
      thrustResist: 0.38,
      bluntResist: 0.38,
      paddingFactor: 0.28,
      rigidity: 0.50,
    },
    handR: {
      cutResist: 0.68,
      thrustResist: 0.38,
      bluntResist: 0.38,
      paddingFactor: 0.28,
      rigidity: 0.50,
    },
  }),
};

export function getArmorPreset(id: ArmorPresetId): ArmorMaterialMap {
  const src = ARMOR_PRESETS[id] ?? ARMOR_PRESETS.unarmored;
  const copy = {} as ArmorMaterialMap;
  for (const part of ALL_BODY_PARTS) {
    copy[part] = { ...src[part] };
  }
  return copy;
}

/**
 * Scalar summary of a 3-channel ArmorMaterialProfile for HUD/Three.js shading and physiology interop.
 */
export function armorMaterialToScalar(profile: ArmorMaterialProfile): number {
  return clamp(
    profile.cutResist * 0.4 +
      profile.thrustResist * 0.3 +
      profile.bluntResist * 0.2 +
      profile.rigidity * 0.1,
    0,
    1,
  );
}

/**
 * Converts a 18-part ArmorMaterialMap into a scalar map matching `Ruleset.armorMap`.
 */
export function armorMaterialMapToScalarMap(
  map: ArmorMaterialMap,
): Record<BodyPartName, number> {
  const out = {} as Record<BodyPartName, number>;
  for (const part of ALL_BODY_PARTS) {
    out[part] = Number(armorMaterialToScalar(map[part]).toFixed(3));
  }
  return out;
}

export function armorPresetToScalarMap(
  id: ArmorPresetId,
): Record<BodyPartName, number> {
  return armorMaterialMapToScalarMap(ARMOR_PRESETS[id] ?? ARMOR_PRESETS.unarmored);
}

/**
 * Smooth scalar-to-material reconstruction when only a legacy scalar armorRating is supplied.
 */
export function armorScalarToMaterial(scalar: number): ArmorMaterialProfile {
  const r = clamp(scalar, 0, 1);
  return {
    cutResist: clamp(r * 1.05, 0, 0.98),
    thrustResist: clamp(r * 0.98, 0, 0.95),
    bluntResist: clamp(r * 0.72, 0, 0.68),
    paddingFactor: clamp(0.05 + r * 0.26, 0.05, 0.40),
    rigidity: clamp(Math.pow(r, 1.5), 0, 0.95),
  };
}
