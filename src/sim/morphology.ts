// 100% Headless Morphology Model, Biomechanical Presets & Metabolic Co-Evolution Budget.
// Zero React/DOM/Three.js imports.

import {
  ANAEROBIC_CAPACITY_J_PER_KG,
  ATP_PCR_J_PER_KG,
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
  reactionDelayMs: number; // 160 – 320 human (default 210); 40 – 320 when superhumanOverride === true
  /** Aerobic ceiling in mL/kg/min (25–75; default 48 standard human, 58–61 nimble fencer, 34–36 ogre) */
  vo2Max: number;
  /** Threat composure trait in [0, 1] (default 0.55; rookie ~0.20 starts stressed, veteran ~0.85 stays focused) */
  composure?: number;
  /** Explicit flag allowing superhuman / non-human / magical bounds (e.g. < 150 ms reflexes or giant strength) */
  superhumanOverride?: boolean;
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

export const HUMAN_REACTION_DELAY_BOUNDS = {
  min: 160,
  max: 320,
} as const;

export const MORPHOLOGY_BOUNDS = {
  heightScale: { min: 0.75, max: 1.45, step: 0.01, default: 1.0 },
  armLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  legLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  torsoBulk: { min: 0.70, max: 1.60, step: 0.01, default: 1.0 },
  muscleStrengthScale: { min: 0.65, max: 1.80, step: 0.01, default: 1.0 },
  jointStiffnessScale: { min: 0.70, max: 1.50, step: 0.01, default: 1.0 },
  boneFragility: { min: 0.50, max: 2.00, step: 0.01, default: 1.0 },
  reactionDelayMs: {
    min: HUMAN_REACTION_DELAY_BOUNDS.min,
    max: HUMAN_REACTION_DELAY_BOUNDS.max,
    step: 5,
    default: 210,
  },
  vo2Max: { min: MIN_VO2_MAX, max: MAX_VO2_MAX, step: 1, default: DEFAULT_VO2_MAX },
} as const;

export const SUPERHUMAN_MORPHOLOGY_BOUNDS = {
  heightScale: { min: 0.60, max: 1.80, step: 0.01, default: 1.0 },
  armLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  legLengthScale: { min: 0.80, max: 1.30, step: 0.01, default: 1.0 },
  torsoBulk: { min: 0.70, max: 1.60, step: 0.01, default: 1.0 },
  muscleStrengthScale: { min: 0.50, max: 3.00, step: 0.01, default: 1.0 },
  jointStiffnessScale: { min: 0.70, max: 1.50, step: 0.01, default: 1.0 },
  boneFragility: { min: 0.20, max: 2.50, step: 0.01, default: 1.0 },
  reactionDelayMs: { min: 40, max: 320, step: 5, default: 210 },
  vo2Max: { min: 20, max: 95, step: 1, default: DEFAULT_VO2_MAX },
} as const;

export function getMorphologyBounds(superhumanOverride?: boolean) {
  return superhumanOverride ? SUPERHUMAN_MORPHOLOGY_BOUNDS : MORPHOLOGY_BOUNDS;
}

export const MORPHOLOGY_PRESETS: Record<MorphologyPresetId, MorphologyPresetMeta> = {
  standard_human: {
    id: 'standard_human',
    name: 'Standard Human',
    shortName: 'Human',
    description: 'Balanced 1.78 m, ~75 kg (BMI 23.7) duelist with 210 ms visual reflexes and 48 mL/kg/min VO2 max.',
    profile: {
      presetId: 'standard_human',
      heightScale: 1.0,
      armLengthScale: 1.0,
      legLengthScale: 1.0,
      torsoBulk: 1.0,
      muscleStrengthScale: 1.0,
      jointStiffnessScale: 1.0,
      boneFragility: 1.0,
      reactionDelayMs: 210,
      vo2Max: 48,
      superhumanOverride: false,
    },
  },
  tall_outfighter: {
    id: 'tall_outfighter',
    name: 'Tall Outfighter',
    shortName: 'Outfighter',
    description: 'Long-limbed lean fencer (1.99 m, ~82 kg, BMI ~20.5) built to dominate measure with 185 ms visual reflex and 58 VO2 max.',
    profile: {
      presetId: 'tall_outfighter',
      heightScale: 1.12,
      armLengthScale: 1.14,
      legLengthScale: 1.06,
      torsoBulk: 0.91,
      muscleStrengthScale: 0.96,
      jointStiffnessScale: 1.05,
      boneFragility: 1.07,
      reactionDelayMs: 185,
      vo2Max: 58,
      superhumanOverride: false,
    },
  },
  stocky_brawler: {
    id: 'stocky_brawler',
    name: 'Stocky Brawler',
    shortName: 'Brawler',
    description: 'Compact 1.64 m, ~79 kg powerhouse (BMI ~29.6) with dense bone, strong bind torque, 205 ms reflexes and 45 VO2 max.',
    profile: {
      presetId: 'stocky_brawler',
      heightScale: 0.92,
      armLengthScale: 0.94,
      legLengthScale: 0.90,
      torsoBulk: 1.14,
      muscleStrengthScale: 1.18,
      jointStiffnessScale: 1.08,
      boneFragility: 0.78,
      reactionDelayMs: 205,
      vo2Max: 45,
      superhumanOverride: false,
    },
  },
  glass_prodigy: {
    id: 'glass_prodigy',
    name: 'Glass Prodigy',
    shortName: 'Prodigy',
    description: 'Peak human 165 ms visual reflexes and 61 mL/kg/min aerobic engine on a lean 1.71 m, ~56 kg (BMI ~19.3) frame.',
    profile: {
      presetId: 'glass_prodigy',
      heightScale: 0.96,
      armLengthScale: 1.0,
      legLengthScale: 1.02,
      torsoBulk: 0.90,
      muscleStrengthScale: 0.95,
      jointStiffnessScale: 1.20,
      boneFragility: 1.18,
      reactionDelayMs: 165,
      vo2Max: 61,
      superhumanOverride: false,
    },
  },
  sluggish_juggernaut: {
    id: 'sluggish_juggernaut',
    name: 'Sluggish Juggernaut',
    shortName: 'Juggernaut',
    description: 'Heavy 1.99 m, ~144 kg frame (BMI ~36.3) with dense cortical bone, high strength, 285 ms reflexes and 36 VO2 max.',
    profile: {
      presetId: 'sluggish_juggernaut',
      heightScale: 1.12,
      armLengthScale: 1.04,
      legLengthScale: 0.96,
      torsoBulk: 1.24,
      muscleStrengthScale: 1.28,
      jointStiffnessScale: 0.95,
      boneFragility: 0.65,
      reactionDelayMs: 285,
      vo2Max: 36,
      superhumanOverride: false,
    },
  },
  ogre: {
    id: 'ogre',
    name: 'Ogre',
    shortName: 'Ogre',
    description: 'Towering 2.40 m, ~249 kg non-human titan with crushing raw torque, heavy rotational inertia, 270 ms delay and 34 VO2 max.',
    profile: {
      presetId: 'ogre',
      heightScale: 1.35,
      armLengthScale: 1.20,
      legLengthScale: 1.0,
      torsoBulk: 1.32,
      muscleStrengthScale: 1.45,
      jointStiffnessScale: 1.0,
      boneFragility: 0.52,
      reactionDelayMs: 270,
      vo2Max: 34,
      superhumanOverride: true,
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

function computeWolffBoneFragility(torsoBulk: number, heightScale: number): number {
  return clampVal(1.0 - (torsoBulk - 1.0) * 0.95 - (heightScale - 1.0) * 0.15, 0.50, 1.50);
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
    const bounds = getMorphologyBounds(Boolean(profile?.superhumanOverride));
    return clampVal(
      Math.round(DEFAULT_VO2_MAX * profile.staminaCapacity),
      bounds.vo2Max.min,
      bounds.vo2Max.max,
    );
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
  const superhumanOverride = Boolean(profile.superhumanOverride);
  const bounds = getMorphologyBounds(superhumanOverride);
  return {
    presetId: profile.presetId ?? 'custom',
    heightScale: clampVal(
      profile.heightScale,
      bounds.heightScale.min,
      bounds.heightScale.max,
    ),
    armLengthScale: clampVal(
      profile.armLengthScale,
      bounds.armLengthScale.min,
      bounds.armLengthScale.max,
    ),
    legLengthScale: clampVal(
      profile.legLengthScale,
      bounds.legLengthScale.min,
      bounds.legLengthScale.max,
    ),
    torsoBulk: clampVal(
      profile.torsoBulk,
      bounds.torsoBulk.min,
      bounds.torsoBulk.max,
    ),
    muscleStrengthScale: clampVal(
      profile.muscleStrengthScale,
      bounds.muscleStrengthScale.min,
      bounds.muscleStrengthScale.max,
    ),
    jointStiffnessScale: clampVal(
      profile.jointStiffnessScale,
      bounds.jointStiffnessScale.min,
      bounds.jointStiffnessScale.max,
    ),
    boneFragility: clampVal(
      profile.boneFragility,
      bounds.boneFragility.min,
      bounds.boneFragility.max,
    ),
    reactionDelayMs: Math.round(
      clampVal(
        profile.reactionDelayMs,
        bounds.reactionDelayMs.min,
        bounds.reactionDelayMs.max,
      ),
    ),
    vo2Max: Math.round(
      clampVal(
        resolvedVo2,
        bounds.vo2Max.min,
        bounds.vo2Max.max,
      ),
    ),
    superhumanOverride,
    ...(profile.composure !== undefined ? { composure: clampVal(profile.composure, 0, 1) } : {}),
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
    m.superhumanOverride ? '1' : '0',
  ].join('|');
}

/**
 * Galileo's square-cube BMI allometry, lean-mass Kleiber-like metabolic scaling, real aerobic power, and blood volume.
 *  - Standard Human (1.0, 1.0, 1.0, 1.0) => 1.78 m, 75.0 kg (BMI 23.7), 87 W basal, 1193 W max aerobic, 5250 mL blood
 *  - Tall Outfighter (1.12, 1.14, 1.06, 0.91) => 1.99 m, ~81.5 kg (BMI 20.5)
 *  - Glass Prodigy (0.96, 1.0, 1.02, 0.90) => 1.71 m, ~56.3 kg (BMI 19.3)
 *  - Ogre (1.35, 1.20, 1.0, 1.32) => 2.40 m, ~248.6 kg, ~288 W basal, ~2799 W max aerobic, ~17,402 mL blood
 */
export function computeMorphologyMetrics(
  profile?: Partial<MorphologyProfile> | null,
): MorphologyMetrics {
  const m = cloneMorphology(profile);
  const limbFactor = 0.52 + 0.22 * m.armLengthScale + 0.26 * m.legLengthScale;
  const totalMassKg =
    BASE_HUMAN_MASS_KG *
    (m.heightScale * m.heightScale) *
    (m.torsoBulk * m.torsoBulk) *
    limbFactor;
  const massRatio = totalMassKg / BASE_HUMAN_MASS_KG;
  const heightMeters = BASE_HUMAN_HEIGHT_M * m.heightScale;
  const armReachMeters = BASE_HUMAN_ARM_REACH_M * m.heightScale * m.armLengthScale;
  const metabolicCostRate =
    Math.pow(massRatio, 0.85) * (0.72 + 0.28 * m.muscleStrengthScale);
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
    atpPcrMaxJ: totalMassKg * ATP_PCR_J_PER_KG,
    anaerobicCapacityJ: totalMassKg * ANAEROBIC_CAPACITY_J_PER_KG,
    maxBloodVolumeMl: totalMassKg * 70,
  };
}

/**
 * Maps a 6D co-evolution genome `genes ∈ [-1, 1]^6` smoothly into a valid MorphologyProfile.
 * - g[0]: Height / frame scale
 * - g[1]: Arm length specialization
 * - g[2]: Leg proportion
 * - g[3]: Bulk / cortical bone robustness (Wolff's Law) vs. lean agility
 * - g[4]: Muscle strength vs. aerobic VO2 max allocation
 * - g[5]: Neural reflex speed (160–320 ms human) & joint stiffness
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
    const heightScale = lerp(MORPHOLOGY_BOUNDS.heightScale.min, MORPHOLOGY_BOUNDS.heightScale.max, g[0]);
    const torsoBulk = lerp(MORPHOLOGY_BOUNDS.torsoBulk.min, MORPHOLOGY_BOUNDS.torsoBulk.max, g[3]);
    return clampMorphology({
      presetId: 'custom',
      heightScale,
      armLengthScale: lerp(MORPHOLOGY_BOUNDS.armLengthScale.min, MORPHOLOGY_BOUNDS.armLengthScale.max, g[1]),
      legLengthScale: lerp(MORPHOLOGY_BOUNDS.legLengthScale.min, MORPHOLOGY_BOUNDS.legLengthScale.max, g[2]),
      torsoBulk,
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
      boneFragility: computeWolffBoneFragility(torsoBulk, heightScale),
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
      superhumanOverride: false,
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
  let torsoBulk = clampVal(
    1.0 + g[3] * 0.34 - Math.max(0, g[0]) * 0.15 - Math.max(0, g[1]) * 0.09,
    0.76,
    1.40,
  );

  // Ensure lean-mass allometry alone can stay under PBT_MAX_METABOLIC_COST_RATE at minimum strength
  const limbFactor = 0.52 + 0.22 * armLengthScale + 0.26 * legLengthScale;
  const maxMassRatio = Math.pow(
    (PBT_MAX_METABOLIC_COST_RATE * 0.996) /
      (0.72 + 0.28 * MORPHOLOGY_BOUNDS.muscleStrengthScale.min),
    1 / 0.85,
  );
  const rawMassRatio = heightScale * heightScale * torsoBulk * torsoBulk * limbFactor;
  if (rawMassRatio > maxMassRatio) {
    torsoBulk = clampVal(torsoBulk * Math.sqrt(maxMassRatio / rawMassRatio), 0.76, 1.40);
  }

  // Wolff's Law: cortical bone robustness couples strictly to skeletal bulk & frame mass
  const boneFragility = computeWolffBoneFragility(torsoBulk, heightScale);

  // Strength trades against reflex speed and aerobic VO2 max
  let muscleStrengthScale = clampVal(
    1.0 + g[4] * 0.38 + Math.max(0, g[3]) * 0.12 - Math.max(0, g[5]) * 0.12,
    0.70,
    1.52,
  );

  // Grounded human visual latency [160, 320] ms: heavier / taller frames have slightly slower conduction
  const reactionDelayMs = clampVal(
    210 - g[5] * 50 + Math.max(0, g[3]) * 24 + Math.max(0, g[0]) * 18 + Math.max(0, g[4]) * 12,
    HUMAN_REACTION_DELAY_BOUNDS.min,
    HUMAN_REACTION_DELAY_BOUNDS.max,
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

  // Hard lean-mass metabolic ceiling check: scale strength & conditioning without penalizing bone density or reflexes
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
    superhumanOverride: false,
  };
  const rawMetrics = computeMorphologyMetrics(draft);
  if (rawMetrics.metabolicCostRate > PBT_MAX_METABOLIC_COST_RATE) {
    const excessRatio = PBT_MAX_METABOLIC_COST_RATE / rawMetrics.metabolicCostRate;
    const targetStrength =
      ((PBT_MAX_METABOLIC_COST_RATE * 0.998) / Math.pow(rawMetrics.massRatio, 0.85) - 0.72) / 0.28;
    muscleStrengthScale = clampVal(
      targetStrength,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.min,
      MORPHOLOGY_BOUNDS.muscleStrengthScale.max,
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
    superhumanOverride: false,
  });

  const finalMetrics = computeMorphologyMetrics(result);
  if (finalMetrics.metabolicCostRate > PBT_MAX_METABOLIC_COST_RATE) {
    const targetStrength =
      ((PBT_MAX_METABOLIC_COST_RATE * 0.996) / Math.pow(finalMetrics.massRatio, 0.85) - 0.72) / 0.28;
    result = clampMorphology({
      ...result,
      muscleStrengthScale: clampVal(
        targetStrength,
        MORPHOLOGY_BOUNDS.muscleStrengthScale.min,
        MORPHOLOGY_BOUNDS.muscleStrengthScale.max,
      ),
    });
  }
  return result;
}

/**
 * Accurate fixed-point inversion of `decodeMorphologyFromGenes()` into 6D gene space `[-1, 1]^6`
 * so PBT Morphology Co-Evolution preserves seeded builds cleanly on Generation 0.
 */
export function encodeMorphologyToGenes(profile?: Partial<MorphologyProfile> | null): number[] {
  const m = cloneMorphology(profile);
  const g0 = clampVal((m.heightScale - 1.0) / 0.28, -1, 1);
  const g2 = clampVal((m.legLengthScale - 1.0) / 0.18, -1, 1);

  let g1 = clampVal((m.armLengthScale - 1.0) / 0.22, -1, 1);
  let g3 = clampVal((m.torsoBulk - 1.0) / 0.34, -1, 1);
  for (let iter = 0; iter < 8; iter++) {
    g3 = clampVal(
      (m.torsoBulk - 1.0 + Math.max(0, g0) * 0.15 + Math.max(0, g1) * 0.09) / 0.34,
      -1,
      1,
    );
    g1 = clampVal(
      (m.armLengthScale - 1.0 + Math.max(0, g3) * 0.07) / 0.22,
      -1,
      1,
    );
  }

  let g4 = clampVal((m.muscleStrengthScale - 1.0) / 0.38, -1, 1);
  let g5 = clampVal((210 - m.reactionDelayMs) / 50, -1, 1);
  for (let iter = 0; iter < 8; iter++) {
    g4 = clampVal(
      (m.muscleStrengthScale - 1.0 - Math.max(0, g3) * 0.12 + Math.max(0, g5) * 0.12) / 0.38,
      -1,
      1,
    );
    g5 = clampVal(
      (210 - m.reactionDelayMs + Math.max(0, g3) * 24 + Math.max(0, g0) * 18 + Math.max(0, g4) * 12) / 50,
      -1,
      1,
    );
  }

  return [g0, g1, g2, g3, g4, g5];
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
