// 100% Headless Morphology Model, Biomechanical Presets & Metabolic Co-Evolution Budget.
// Zero React/DOM/Three.js imports.

import {
  computeBasalWatts,
  computeMaxAerobicWatts,
  DEFAULT_VO2_MAX,
  MAX_VO2_MAX,
  MIN_VO2_MAX,
} from './bioenergetics';
import {
  cloneAnatomicalConditions,
  type AnatomicalCondition,
  type GripMode,
} from './physiology';

export type MorphologyPresetId =
  | 'standard_human'
  | 'tall_outfighter'
  | 'stocky_brawler'
  | 'glass_prodigy'
  | 'sluggish_juggernaut'
  | 'ogre';

export interface MorphologyProfile {
  presetId?: MorphologyPresetId | 'custom';
  heightScale: number; // 0.75 – 1.45 (default 1.0, base human 1.78 m)
  armLengthScale: number; // 0.80 – 1.30 (default 1.0)
  legLengthScale: number; // 0.80 – 1.30 (default 1.0)
  torsoBulk: number; // 0.70 – 1.60 (default 1.0, scales torso & limb radii)
  muscleStrengthScale: number; // 0.65 – 1.80 (default 1.0, scales joint torque ceilings)
  jointStiffnessScale: number; // 0.70 – 1.50 (default 1.0, scales PD tracking stiffness)
  boneFragility: number; // 0.50 – 2.00 (default 1.0, higher = more brittle / heavier stagger)
  reactionDelayMs: number; // 70 – 300 (default 150, per-fighter visual observation latency)
  /** Aerobic ceiling in mL/kg/min (25–75; default 48 standard human, 58–62 nimble fencer, 32–36 ogre) */
  vo2Max: number;
  /** Optional anatomical pathologies or passive-spring prosthetics */
  conditions?: AnatomicalCondition[];
  /** Optional grip override ('auto' = strength-adaptive two-handed vs one-handed) */
  gripMode?: GripMode;
}

export interface MorphologyMetrics {
  heightMeters: number;
  armReachMeters: number;
  totalMassKg: number;
  massRatio: number;
  metabolicCostRate: number;
  inertialAgilityFactor: number;
  vo2Max: number;
  basalWatts: number;
  maxAerobicWatts: number;
  atpPcrMaxJ: number;
  anaerobicCapacityJ: number;
  maxBloodVolumeMl: number;
}

export interface MorphologyPresetMeta {
  id: MorphologyPresetId;
  name: string;
  shortName: string;
  description: string;
  profile: MorphologyProfile;
}

export const BASE_HUMAN_HEIGHT_M = 1.78;
export const BASE_HUMAN_MASS_KG = 75;
export const BASE_HUMAN_ARM_REACH_M = 0.72;
export const MORPHOLOGY_GENE_DIM = 6;
export const PBT_MAX_METABOLIC_COST_RATE = 1.65;

export const MORPHOLOGY_BOUNDS = {
  heightScale: { min: 0.75, max: 1.45, step: 0.01, default: 1.0 },
  armLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  legLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  torsoBulk: { min: 0.70, max: 1.60, step: 0.01, default: 1.0 },
  muscleStrengthScale: { min: 0.65, max: 1.80, step: 0.01, default: 1.0 },
  jointStiffnessScale: { min: 0.70, max: 1.50, step: 0.01, default: 1.0 },
  boneFragility: { min: 0.50, max: 2.00, step: 0.01, default: 1.0 },
  reactionDelayMs: { min: 70, max: 300, step: 5, default: 150 },
  vo2Max: { min: MIN_VO2_MAX, max: MAX_VO2_MAX, step: 1, default: DEFAULT_VO2_MAX },
} as const;

export const MORPHOLOGY_PRESETS: Record<MorphologyPresetId, MorphologyPresetMeta> = {
  standard_human: {
    id: 'standard_human',
    name: 'Standard Human',
    shortName: 'Human',
    description: 'Balanced 1.78 m, 75 kg duelist with 150 ms visual reflexes and 48 mL/kg/min VO2 max.',
    profile: {
      presetId: 'standard_human',
      heightScale: 1.0,
      armLengthScale: 1.0,
      legLengthScale: 1.0,
      torsoBulk: 1.0,
      muscleStrengthScale: 1.0,
      jointStiffnessScale: 1.0,
      boneFragility: 1.0,
      reactionDelayMs: 150,
      vo2Max: 48,
    },
  },
  tall_outfighter: {
    id: 'tall_outfighter',
    name: 'Tall Outfighter',
    shortName: 'Outfighter',
    description: 'Long-limbed lean fencer built to dominate measure with high 58 mL/kg/min aerobic capacity.',
    profile: {
      presetId: 'tall_outfighter',
      heightScale: 1.14,
      armLengthScale: 1.18,
      legLengthScale: 1.06,
      torsoBulk: 0.86,
      muscleStrengthScale: 0.96,
      jointStiffnessScale: 1.05,
      boneFragility: 1.12,
      reactionDelayMs: 135,
      vo2Max: 58,
    },
  },
  stocky_brawler: {
    id: 'stocky_brawler',
    name: 'Stocky Brawler',
    shortName: 'Brawler',
    description: 'Compact low-center powerhouse with dense bone, strong bind torque, and 44 mL/kg/min VO2 max.',
    profile: {
      presetId: 'stocky_brawler',
      heightScale: 0.90,
      armLengthScale: 0.94,
      legLengthScale: 0.88,
      torsoBulk: 1.25,
      muscleStrengthScale: 1.30,
      jointStiffnessScale: 1.08,
      boneFragility: 0.72,
      reactionDelayMs: 155,
      vo2Max: 44,
    },
  },
  glass_prodigy: {
    id: 'glass_prodigy',
    name: 'Glass Prodigy',
    shortName: 'Prodigy',
    description: '85 ms razor-sharp reflexes and 61 mL/kg/min aerobic engine, but brittle under heavy impact.',
    profile: {
      presetId: 'glass_prodigy',
      heightScale: 0.96,
      armLengthScale: 1.0,
      legLengthScale: 1.02,
      torsoBulk: 0.82,
      muscleStrengthScale: 0.95,
      jointStiffnessScale: 1.25,
      boneFragility: 1.75,
      reactionDelayMs: 85,
      vo2Max: 61,
    },
  },
  sluggish_juggernaut: {
    id: 'sluggish_juggernaut',
    name: 'Sluggish Juggernaut',
    shortName: 'Juggernaut',
    description: 'Heavy armored frame with massive strength and stagger resistance, slow 260 ms reflexes and 36 VO2 max.',
    profile: {
      presetId: 'sluggish_juggernaut',
      heightScale: 1.12,
      armLengthScale: 1.04,
      legLengthScale: 0.96,
      torsoBulk: 1.38,
      muscleStrengthScale: 1.45,
      jointStiffnessScale: 0.95,
      boneFragility: 0.60,
      reactionDelayMs: 260,
      vo2Max: 36,
    },
  },
  ogre: {
    id: 'ogre',
    name: 'Ogre',
    shortName: 'Ogre',
    description: 'Towering 2.40 m, ~238 kg titan with crushing reach and inertia, low 34 mL/kg/min VO2 max.',
    profile: {
      presetId: 'ogre',
      heightScale: 1.35,
      armLengthScale: 1.22,
      legLengthScale: 1.0,
      torsoBulk: 1.50,
      muscleStrengthScale: 1.75,
      jointStiffnessScale: 1.0,
      boneFragility: 0.55,
      reactionDelayMs: 220,
      vo2Max: 34,
    },
  },
};

export const MORPHOLOGY_PRESET_LIST: MorphologyPresetMeta[] = [
  MORPHOLOGY_PRESETS.standard_human,
  MORPHOLOGY_PRESETS.tall_outfighter,
  MORPHOLOGY_PRESETS.stocky_brawler,
  MORPHOLOGY_PRESETS.glass_prodigy,
  MORPHOLOGY_PRESETS.sluggish_juggernaut,
  MORPHOLOGY_PRESETS.ogre,
];

export const DEFAULT_MORPHOLOGY: MorphologyProfile = {
  ...MORPHOLOGY_PRESETS.standard_human.profile,
};

function clampVal(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
}

export function getMorphologyPreset(id: MorphologyPresetId): MorphologyProfile {
  const preset = MORPHOLOGY_PRESETS[id] ?? MORPHOLOGY_PRESETS.standard_human;
  return { ...preset.profile };
}

/**
 * Backward-compatible migration helper: resolves `vo2Max` from modern profiles or migrates
 * legacy saved JSON profiles that only specified `staminaCapacity`.
 */
function resolveLegacyVo2Max(
  profile?: (Partial<MorphologyProfile> & { staminaCapacity?: number }) | null,
): number {
  if (typeof profile?.vo2Max === 'number' && Number.isFinite(profile.vo2Max)) {
    return profile.vo2Max;
  }
  if (
    typeof profile?.staminaCapacity === 'number' &&
    Number.isFinite(profile.staminaCapacity)
  ) {
    return clampVal(Math.round(DEFAULT_VO2_MAX * profile.staminaCapacity), MIN_VO2_MAX, MAX_VO2_MAX);
  }
  return DEFAULT_VO2_MAX;
}

export function cloneMorphology(
  profile?: (Partial<MorphologyProfile> & { staminaCapacity?: number }) | null,
): MorphologyProfile {
  const vo2Max = resolveLegacyVo2Max(profile);
  return clampMorphology({
    ...DEFAULT_MORPHOLOGY,
    ...(profile ?? {}),
    vo2Max,
  });
}

export function clampMorphology(profile: MorphologyProfile): MorphologyProfile {
  const legacyProfile = profile as MorphologyProfile & { staminaCapacity?: number };
  const resolvedVo2 = resolveLegacyVo2Max(legacyProfile);
  return {
    presetId: profile.presetId ?? 'custom',
    heightScale: clampVal(
      profile.heightScale,
      MORPHOLOGY_BOUNDS.heightScale.min,
      MORPHOLOGY_BOUNDS.heightScale.max,
    ),
    armLengthScale: clampVal(
      profile.armLengthScale,
      MORPHOLOGY_BOUNDS.armLengthScale.min,
      MORPHOLOGY_BOUNDS.armLengthScale.max,
    ),
    legLengthScale: clampVal(
      profile.legLengthScale,
      MORPHOLOGY_BOUNDS.legLengthScale.min,
      MORPHOLOGY_BOUNDS.legLengthScale.max,
    ),
    torsoBulk: clampVal(
      profile.torsoBulk,
      MORPHOLOGY_BOUNDS.torsoBulk.min,
      MORPHOLOGY_BOUNDS.torsoBulk.max,
    ),
    muscleStrengthScale: clampVal(
      profile.muscleStrengthScale,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.min,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.max,
    ),
    jointStiffnessScale: clampVal(
      profile.jointStiffnessScale,
      MORPHOLOGY_BOUNDS.jointStiffnessScale.min,
      MORPHOLOGY_BOUNDS.jointStiffnessScale.max,
    ),
    boneFragility: clampVal(
      profile.boneFragility,
      MORPHOLOGY_BOUNDS.boneFragility.min,
      MORPHOLOGY_BOUNDS.boneFragility.max,
    ),
    reactionDelayMs: Math.round(
      clampVal(
        profile.reactionDelayMs,
        MORPHOLOGY_BOUNDS.reactionDelayMs.min,
        MORPHOLOGY_BOUNDS.reactionDelayMs.max,
      ),
    ),
    vo2Max: Math.round(
      clampVal(
        resolvedVo2,
        MORPHOLOGY_BOUNDS.vo2Max.min,
        MORPHOLOGY_BOUNDS.vo2Max.max,
      ),
    ),
    ...(profile.conditions && profile.conditions.length > 0
      ? { conditions: cloneAnatomicalConditions(profile.conditions) }
      : {}),
    ...(profile.gripMode ? { gripMode: profile.gripMode } : {}),
  };
}

/**
 * Deterministic signature used by CombatRenderer & CombatWorld to detect physical body changes
 * requiring mesh / collider rebuilds.
 */
export function morphologyGeometrySignature(profile?: MorphologyProfile | null): string {
  const m = cloneMorphology(profile);
  return [
    m.heightScale.toFixed(3),
    m.armLengthScale.toFixed(3),
    m.legLengthScale.toFixed(3),
    m.torsoBulk.toFixed(3),
  ].join('_');
}

export function morphologyFullSignature(profile?: MorphologyProfile | null): string {
  const m = cloneMorphology(profile);
  return [
    m.heightScale.toFixed(3),
    m.armLengthScale.toFixed(3),
    m.legLengthScale.toFixed(3),
    m.torsoBulk.toFixed(3),
    m.muscleStrengthScale.toFixed(3),
    m.jointStiffnessScale.toFixed(3),
    m.boneFragility.toFixed(3),
    Math.round(m.reactionDelayMs),
    Math.round(m.vo2Max),
  ].join('|');
}

/**
 * Biomechanical cube-law mass, Kleiber-like metabolic scaling, real aerobic power, and blood volume.
 *  - Standard Human (1.0, 1.0, 1.0, 1.0) => 1.78 m, 75.0 kg, 87 W basal, 1193 W max aerobic, 5250 mL blood
 *  - Ogre (1.35, 1.22, 1.0, 1.50) => 2.40 m, ~238.8 kg, 277 W basal, ~2690 W max aerobic, ~16,716 mL blood
 *  - Glass Prodigy (0.96, 1.0, 1.02, 0.82) => 1.71 m, ~48.7 kg, 56 W basal, ~985 W max aerobic, ~3,410 mL blood
 */
export function computeMorphologyMetrics(
  profile?: Partial<MorphologyProfile> | null,
): MorphologyMetrics {
  const m = cloneMorphology(profile);
  const limbFactor = 0.52 + 0.22 * m.armLengthScale + 0.26 * m.legLengthScale;
  const totalMassKg =
    BASE_HUMAN_MASS_KG * m.heightScale * m.torsoBulk * m.torsoBulk * limbFactor;
  const massRatio = totalMassKg / BASE_HUMAN_MASS_KG;
  const heightMeters = BASE_HUMAN_HEIGHT_M * m.heightScale;
  const armReachMeters = BASE_HUMAN_ARM_REACH_M * m.heightScale * m.armLengthScale;
  const metabolicCostRate =
    Math.pow(massRatio, 0.75) *
    m.muscleStrengthScale *
    (150 / Math.max(70, m.reactionDelayMs));
  const inertialAgilityFactor =
    Math.pow(massRatio, 0.62) *
    Math.pow(m.heightScale, 0.45) *
    (0.68 + 0.32 * m.armLengthScale);

  const basalWatts = computeBasalWatts(totalMassKg);
  const maxAerobicWatts = computeMaxAerobicWatts(totalMassKg, m.vo2Max);

  return {
    heightMeters,
    armReachMeters,
    totalMassKg,
    massRatio,
    metabolicCostRate,
    inertialAgilityFactor,
    vo2Max: m.vo2Max,
    basalWatts,
    maxAerobicWatts,
    atpPcrMaxJ: totalMassKg * 480,
    anaerobicCapacityJ: totalMassKg * 1400,
    maxBloodVolumeMl: totalMassKg * 70,
  };
}

/**
 * Maps a 6D co-evolution genome `genes ∈ [-1, 1]^6` smoothly into a valid MorphologyProfile.
 * - g[0]: Height / frame scale
 * - g[1]: Arm length specialization
 * - g[2]: Leg proportion
 * - g[3]: Bulk / bone robustness vs. lean agility
 * - g[4]: Muscle strength vs. aerobic VO2 max allocation
 * - g[5]: Neural reflex speed & joint stiffness vs. fragility / metabolic overhead
 */
export function decodeMorphologyFromGenes(
  genes: Float32Array | number[],
  enforceBudget = true,
): MorphologyProfile {
  const g = new Float32Array(MORPHOLOGY_GENE_DIM);
  for (let i = 0; i < MORPHOLOGY_GENE_DIM; i++) {
    const raw = i < genes.length ? genes[i] : 0;
    g[i] = clampVal(raw, -1, 1);
  }

  if (!enforceBudget) {
    const lerp = (min: number, max: number, u: number) => min + (max - min) * ((u + 1) * 0.5);
    return clampMorphology({
      presetId: 'custom',
      heightScale: lerp(MORPHOLOGY_BOUNDS.heightScale.min, MORPHOLOGY_BOUNDS.heightScale.max, g[0]),
      armLengthScale: lerp(MORPHOLOGY_BOUNDS.armLengthScale.min, MORPHOLOGY_BOUNDS.armLengthScale.max, g[1]),
      legLengthScale: lerp(MORPHOLOGY_BOUNDS.legLengthScale.min, MORPHOLOGY_BOUNDS.legLengthScale.max, g[2]),
      torsoBulk: lerp(MORPHOLOGY_BOUNDS.torsoBulk.min, MORPHOLOGY_BOUNDS.torsoBulk.max, g[3]),
      muscleStrengthScale: lerp(
        MORPHOLOGY_BOUNDS.muscleStrengthScale.min,
        MORPHOLOGY_BOUNDS.muscleStrengthScale.max,
        g[4],
      ),
      jointStiffnessScale: lerp(
        MORPHOLOGY_BOUNDS.jointStiffnessScale.min,
        MORPHOLOGY_BOUNDS.jointStiffnessScale.max,
        (g[4] + g[5]) * 0.5,
      ),
      boneFragility: lerp(
        MORPHOLOGY_BOUNDS.boneFragility.max,
        MORPHOLOGY_BOUNDS.boneFragility.min,
        g[3],
      ),
      reactionDelayMs: lerp(
        MORPHOLOGY_BOUNDS.reactionDelayMs.max,
        MORPHOLOGY_BOUNDS.reactionDelayMs.min,
        g[5],
      ),
      vo2Max: lerp(
        MORPHOLOGY_BOUNDS.vo2Max.min,
        MORPHOLOGY_BOUNDS.vo2Max.max,
        -g[4] * 0.5 + g[2] * 0.5,
      ),
    });
  }

  // Budget-enforced physiological tradeoffs for PBT Morphology Co-Evolution
  const heightScale = clampVal(1.0 + g[0] * 0.28, 0.78, 1.32);
  const armLengthScale = clampVal(
    1.0 + g[1] * 0.22 - Math.max(0, g[3]) * 0.07,
    0.82,
    1.24,
  );
  const legLengthScale = clampVal(1.0 + g[2] * 0.18, 0.84, 1.20);

  // Height & reach trade against torso bulk (slenderness constraint)
  const torsoBulk = clampVal(
    1.0 + g[3] * 0.34 - Math.max(0, g[0]) * 0.15 - Math.max(0, g[1]) * 0.09,
    0.76,
    1.40,
  );

  // Strength trades against reflex speed and aerobic VO2 max
  let muscleStrengthScale = clampVal(
    1.0 + g[4] * 0.38 + Math.max(0, g[3]) * 0.12 - Math.max(0, g[5]) * 0.12,
    0.70,
    1.52,
  );

  // Heavier / taller bodies have slower neural conduction & inertia-coupled reaction latency
  let reactionDelayMs = clampVal(
    150 - g[5] * 60 + Math.max(0, g[3]) * 36 + Math.max(0, g[0]) * 20 + Math.max(0, g[4]) * 18,
    80,
    275,
  );

  let jointStiffnessScale = clampVal(
    1.0 + g[5] * 0.20 + g[4] * 0.10 - Math.max(0, g[0]) * 0.06,
    0.78,
    1.36,
  );

  // Higher bulk and explosive fast-twitch muscle reduce per-kg aerobic VO2 max ceiling
  let vo2Max = clampVal(
    50 -
      Math.max(0, g[4]) * 11 -
      Math.max(0, g[5]) * 6 -
      Math.max(0, torsoBulk - 1.0) * 16 +
      Math.max(0, -g[4]) * 12 +
      Math.max(0, 1.0 - torsoBulk) * 10,
    30,
    68,
  );

  let boneFragility = clampVal(
    1.0 -
      (torsoBulk - 1.0) * 0.90 +
      Math.max(0, g[5]) * 0.34 +
      Math.max(0, g[0]) * 0.18 +
      Math.max(0, g[1]) * 0.10,
    0.58,
    1.85,
  );

  // Hard metabolic ceiling check: scale power/reflex drivers so metabolicCostRate <= PBT_MAX_METABOLIC_COST_RATE
  const draft: MorphologyProfile = {
    presetId: 'custom',
    heightScale,
    armLengthScale,
    legLengthScale,
    torsoBulk,
    muscleStrengthScale,
    jointStiffnessScale,
    boneFragility,
    reactionDelayMs,
    vo2Max,
  };
  const rawMetrics = computeMorphologyMetrics(draft);
  if (rawMetrics.metabolicCostRate > PBT_MAX_METABOLIC_COST_RATE) {
    const excessRatio = PBT_MAX_METABOLIC_COST_RATE / rawMetrics.metabolicCostRate;
    const sqrtScale = Math.sqrt(excessRatio);
    muscleStrengthScale = clampVal(
      muscleStrengthScale * sqrtScale,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.min,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.max,
    );
    reactionDelayMs = clampVal(
      Math.ceil(reactionDelayMs / sqrtScale),
      MORPHOLOGY_BOUNDS.reactionDelayMs.min,
      MORPHOLOGY_BOUNDS.reactionDelayMs.max,
    );
    jointStiffnessScale = clampVal(
      jointStiffnessScale * Math.pow(excessRatio, 0.25),
      MORPHOLOGY_BOUNDS.jointStiffnessScale.min,
      MORPHOLOGY_BOUNDS.jointStiffnessScale.max,
    );
    vo2Max = clampVal(
      vo2Max * Math.pow(excessRatio, 0.3),
      MORPHOLOGY_BOUNDS.vo2Max.min,
      MORPHOLOGY_BOUNDS.vo2Max.max,
    );
    boneFragility = clampVal(
      boneFragility + (1 - excessRatio) * 0.25,
      MORPHOLOGY_BOUNDS.boneFragility.min,
      MORPHOLOGY_BOUNDS.boneFragility.max,
    );
  }

  let result = clampMorphology({
    presetId: 'custom',
    heightScale,
    armLengthScale,
    legLengthScale,
    torsoBulk,
    muscleStrengthScale,
    jointStiffnessScale,
    boneFragility,
    reactionDelayMs,
    vo2Max,
  });

  // Guard against integer rounding of reactionDelayMs nudging metabolicCostRate slightly above ceiling
  const finalMetrics = computeMorphologyMetrics(result);
  if (finalMetrics.metabolicCostRate > PBT_MAX_METABOLIC_COST_RATE) {
    const fixRatio = (PBT_MAX_METABOLIC_COST_RATE * 0.998) / finalMetrics.metabolicCostRate;
    result = clampMorphology({
      ...result,
      muscleStrengthScale: result.muscleStrengthScale * fixRatio,
    });
  }
  return result;
}

/**
 * Approximate projection of an existing MorphologyProfile into 6D gene space `[-1, 1]^6`
 * so PBT Morphology Co-Evolution can seed around a user's chosen starting build.
 */
export function encodeMorphologyToGenes(profile?: Partial<MorphologyProfile> | null): number[] {
  const m = cloneMorphology(profile);
  return [
    clampVal((m.heightScale - 1.0) / 0.28, -1, 1),
    clampVal((m.armLengthScale - 1.0) / 0.22, -1, 1),
    clampVal((m.legLengthScale - 1.0) / 0.18, -1, 1),
    clampVal((m.torsoBulk - 1.0) / 0.34, -1, 1),
    clampVal((m.muscleStrengthScale - 1.0) / 0.38, -1, 1),
    clampVal((150 - m.reactionDelayMs) / 60, -1, 1),
  ];
}

export function mutateMorphologyGenes(
  genes: number[],
  sigma = 0.12,
  gaussianFn: () => number,
): number[] {
  const next: number[] = new Array(MORPHOLOGY_GENE_DIM);
  for (let i = 0; i < MORPHOLOGY_GENE_DIM; i++) {
    const base = i < genes.length ? genes[i] : 0;
    next[i] = clampVal(base + gaussianFn() * sigma, -1, 1);
  }
  return next;
}
