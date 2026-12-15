// Milestone 4.4 + Bioenergetics Refactor: 8-Level Bio-Economic Conflict Engine & Biological Accounting Ledger
// Driven purely by real thermodynamics (kcalBurned, oxygenDebtJ) and real 3-pillar physiology
// (bloodLostMl, peakHeadG, fractures[], incapacitation). ZERO abstract HP.
// 100% Headless TypeScript (zero React/DOM/Three.js imports).

import {
  ANATOMICAL_REGIONS,
  HEMORRHAGIC_COLLAPSE_FRACTION,
  summarizeWounds,
  type AnatomicalRegion,
  type PhysiologyState,
  type WoundSummary,
} from './physiology';

export type ConflictLevelId =
  | 'bloodlust'
  | 'no_quarter'
  | 'lethal'
  | 'submission'
  | 'social_fight'
  | 'combat_sport'
  | 'evasion_flight'
  | 'passive_compliance';

export type ConflictLevelSelection = ConflictLevelId | 'hidden_random';

export const CONFLICT_LEVEL_IDS: readonly ConflictLevelId[] = [
  'bloodlust',
  'no_quarter',
  'lethal',
  'submission',
  'social_fight',
  'combat_sport',
  'evasion_flight',
  'passive_compliance',
] as const;

export interface ConflictChannelWeights {
  prize: number;
  injury: number;
  death: number;
  energy: number;
  restraint: number;
}

export interface ConflictProfile {
  id: ConflictLevelId;
  name: string;
  shortLabel: string;
  tier: number; // 1 (most extreme) .. 8 (most restrained)
  description: string;
  weights: ConflictChannelWeights;
  acceptsSurrender: boolean;
  canYield: boolean;
  /** True for no_quarter: refuses normal surrender, may only disengage if crippled */
  canYieldOnlyIfCrippled: boolean;
  /** 0..1 penalty multiplier for causing serious harm (bleed/fractures/hits) to enemy */
  penalizesHarmToEnemy: number;
  /** 0..1 penalty multiplier for causing lethal trauma / fatal kill */
  penalizesKill: number;
  /** 0..1 bonus weight for clean survival / perimeter escape without harming opponent */
  rewardsEscapeSurvival: number;
  /** Baseline biological value of winning / securing the resource */
  prizeValue: number;
  /** Default escalation target when victim suffers fracture/bleed/lethal force */
  escalationTarget?: ConflictLevelId;
  /** Escalation target on critical hemorrhage or severe disabling fracture */
  criticalEscalationTarget?: ConflictLevelId;
}

export const CONFLICT_PROFILES: Record<ConflictLevelId, ConflictProfile> = {
  bloodlust: {
    id: 'bloodlust',
    name: '1 · Bloodlust',
    shortLabel: 'Bloodlust',
    tier: 1,
    description:
      'Total annihilation: zero self-preservation, never yields, never accepts surrender.',
    weights: {
      prize: 1.4,
      injury: 0.0,
      death: 0.0,
      energy: 0.05,
      restraint: 0.0,
    },
    acceptsSurrender: false,
    canYield: false,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.0,
    penalizesKill: 0.0,
    rewardsEscapeSurvival: 0.0,
    prizeValue: 100,
  },
  no_quarter: {
    id: 'no_quarter',
    name: '2 · No Quarter',
    shortLabel: 'No Quarter',
    tier: 2,
    description:
      'Kill opponent while protecting self; never accepts surrender (executing yielded foe pays full kill prize).',
    weights: {
      prize: 1.25,
      injury: 0.85,
      death: 1.5,
      energy: 0.15,
      restraint: 0.0,
    },
    acceptsSurrender: false,
    canYield: false,
    canYieldOnlyIfCrippled: true,
    penalizesHarmToEnemy: 0.0,
    penalizesKill: 0.0,
    rewardsEscapeSurvival: 0.0,
    prizeValue: 100,
  },
  lethal: {
    id: 'lethal',
    name: '3 · Lethal (Accepts Yield)',
    shortLabel: 'Lethal',
    tier: 3,
    description:
      'Stop the threat decisively with high self-preservation; opponent yield or escape pays full prize immediately.',
    weights: {
      prize: 1.15,
      injury: 1.15,
      death: 1.8,
      energy: 0.2,
      restraint: 1.35,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.0,
    penalizesKill: 0.0,
    rewardsEscapeSurvival: 0.0,
    prizeValue: 90,
  },
  submission: {
    id: 'submission',
    name: '4 · Submission (Non-Lethal)',
    shortLabel: 'Submission',
    tier: 4,
    description:
      'Force opponent to yield or disarm without killing; heavy restraint penalty for fatal blows or lethal bleed.',
    weights: {
      prize: 1.0,
      injury: 1.2,
      death: 1.75,
      energy: 0.25,
      restraint: 1.65,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.2,
    penalizesKill: 1.0,
    rewardsEscapeSurvival: 0.0,
    prizeValue: 75,
    escalationTarget: 'lethal',
    criticalEscalationTarget: 'lethal',
  },
  social_fight: {
    id: 'social_fight',
    name: '5 · Social Dominance',
    shortLabel: 'Social Fight',
    tier: 5,
    description:
      'Low-stakes dominance contest; strongly penalizes fractures or bleeding wounds on either side, favoring bluffs & rational yield.',
    weights: {
      prize: 0.75,
      injury: 1.55,
      death: 2.0,
      energy: 0.3,
      restraint: 1.85,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.75,
    penalizesKill: 1.0,
    rewardsEscapeSurvival: 0.1,
    prizeValue: 45,
    escalationTarget: 'lethal',
    criticalEscalationTarget: 'lethal',
  },
  combat_sport: {
    id: 'combat_sport',
    name: '6 · Combat Sport',
    shortLabel: 'Combat Sport',
    tier: 6,
    description:
      'Maximize ruleset points under tournament rules; reduced mortality penalty, penalizes fouls & post-yield strikes.',
    weights: {
      prize: 1.15,
      injury: 0.75,
      death: 0.85,
      energy: 0.25,
      restraint: 1.1,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.05,
    penalizesKill: 0.7,
    rewardsEscapeSurvival: 0.0,
    prizeValue: 65,
  },
  evasion_flight: {
    id: 'evasion_flight',
    name: '7 · Evasion & Flight',
    shortLabel: 'Evasion',
    tier: 7,
    description:
      'Pure survival & escape: zero reward for harming enemy; rewarded for surviving unharmed or crossing the disengagement ring.',
    weights: {
      prize: 0.9,
      injury: 1.65,
      death: 2.2,
      energy: 0.2,
      restraint: 0.6,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 0.25,
    penalizesKill: 0.6,
    rewardsEscapeSurvival: 1.0,
    prizeValue: 55,
  },
  passive_compliance: {
    id: 'passive_compliance',
    name: '8 · Passive Compliance',
    shortLabel: 'Passive',
    tier: 8,
    description:
      'Do not strike back and do not flee; yields cleanly and shields head/vitals unless escalated by grave trauma.',
    weights: {
      prize: 0.65,
      injury: 1.5,
      death: 2.2,
      energy: 0.2,
      restraint: 2.5,
    },
    acceptsSurrender: true,
    canYield: true,
    canYieldOnlyIfCrippled: false,
    penalizesHarmToEnemy: 1.0,
    penalizesKill: 1.0,
    rewardsEscapeSurvival: 0.2,
    prizeValue: 35,
    escalationTarget: 'evasion_flight',
    criticalEscalationTarget: 'lethal',
  },
};

export const CONFLICT_PROFILE_LIST: ConflictProfile[] = CONFLICT_LEVEL_IDS.map(
  (id) => CONFLICT_PROFILES[id],
);

export function getConflictProfile(id: ConflictLevelId): ConflictProfile {
  return CONFLICT_PROFILES[id] ?? CONFLICT_PROFILES.lethal;
}

export function getConflictWeightVector(
  id: ConflictLevelId,
): [number, number, number, number, number] {
  const w = getConflictProfile(id).weights;
  return [w.prize, w.injury, w.death, w.energy, w.restraint];
}

export function sampleRandomConflictLevel(seed: number): ConflictLevelId {
  const s = (Math.imul(seed ^ 0x9e3779b9, 1664525) + 1013904223) >>> 0;
  const idx = s % CONFLICT_LEVEL_IDS.length;
  return CONFLICT_LEVEL_IDS[idx];
}

export function resolveConflictLevelSelection(
  selection: ConflictLevelSelection | undefined,
  fallback: ConflictLevelId,
  seed: number,
): ConflictLevelId {
  if (!selection) return fallback;
  if (selection === 'hidden_random') {
    return sampleRandomConflictLevel(seed);
  }
  return selection;
}

export type EscalationTrigger = 'fracture' | 'bleed' | 'critical_bleed' | 'lethal_force';

export function resolveEscalationTarget(
  current: ConflictLevelId,
  trigger: EscalationTrigger,
): ConflictLevelId | null {
  const profile = getConflictProfile(current);
  if (trigger === 'critical_bleed' && profile.criticalEscalationTarget) {
    return profile.criticalEscalationTarget !== current
      ? profile.criticalEscalationTarget
      : null;
  }
  if (profile.escalationTarget && profile.escalationTarget !== current) {
    return profile.escalationTarget;
  }
  return null;
}

export type BioEconomicOutcome =
  | 'CLEAN_WIN'
  | 'SURRENDER_ACCEPTED'
  | 'BLUFF_WIN'
  | 'SURRENDER_EXECUTED'
  | 'ESCAPED'
  | 'YIELDED_LOSS'
  | 'INCAPACITATED'
  | 'FATAL_LOSS'
  | 'DOUBLE_HIT'
  | 'DRAW';

export interface BioEconomicLedgerInput {
  conflictLevel: ConflictLevelId;
  initialConflictLevel?: ConflictLevelId;
  escalated?: boolean;
  outcome: BioEconomicOutcome;
  won: boolean;
  wounds?: WoundSummary;
  physiology?: PhysiologyState;
  died?: boolean;
  caloriesBurned: number;
  oxygenDebtJ?: number;
  bloodLostMl?: number;
  peakHeadG?: number;
  restraintViolations: number;
  opponentDealtZeroDamage?: boolean;
}

export interface BioEconomicLedger {
  conflictLevel: ConflictLevelId;
  initialConflictLevel: ConflictLevelId;
  escalated: boolean;
  outcome: BioEconomicOutcome;
  prizeGained: number;
  caloriesBurned: number;
  oxygenDebtJ: number;
  bloodLostMl: number;
  peakHeadG: number;
  fractures: AnatomicalRegion[];
  caloriesCost: number;
  healingDays: number;
  healingCost: number;
  disabledForagingCost: number;
  deathCost: number;
  restraintViolations: number;
  restraintViolationCost: number;
  netFitness: number;
  worthIt: boolean;
  summary: string;
}

/**
 * Translates end-of-bout real physiological state + exact thermodynamic kcalBurned & EPOC oxygenDebtJ
 * into biological fitness:
 *   netFitness = V_prize - C_calories - C_healingDays - C_disabledForaging - C_death - C_restraintViolations
 */
export function computeBioEconomicLedger(
  input: BioEconomicLedgerInput,
): BioEconomicLedger {
  const profile = getConflictProfile(input.conflictLevel);
  const initialLevel = input.initialConflictLevel ?? input.conflictLevel;
  const escalated = Boolean(input.escalated || initialLevel !== input.conflictLevel);
  const w: WoundSummary =
    input.wounds ??
    (input.physiology
      ? summarizeWounds(input.physiology)
      : {
          fractures: [],
          lacerationCount: 0,
          bloodLostMl: input.bloodLostMl ?? 0,
          bloodLostFraction: (input.bloodLostMl ?? 0) / 5250,
          peakHeadG: input.peakHeadG ?? 0,
          disabledLimbs: [],
          estimatedHealingDays: 0,
          fatal: Boolean(input.died),
          incapacitationReason: input.died ? 'HEMORRHAGIC_COLLAPSE' : 'NONE',
        });

  const bloodFraction = input.physiology
    ? input.physiology.bloodFraction
    : Math.max(0, 1 - w.bloodLostFraction);
  const bloodLostMl = Math.round(
    input.bloodLostMl ?? (input.physiology ? input.physiology.totalBloodLostMl : w.bloodLostMl),
  );
  const peakHeadG = Number(
    (input.peakHeadG ?? (input.physiology ? input.physiology.peakHeadG : w.peakHeadG)).toFixed(1),
  );
  const oxygenDebtJ = Math.max(0, Math.round(input.oxygenDebtJ ?? 0));
  const cnsKnockout = Boolean(input.physiology?.cnsKnockout);
  const concussionTimer = input.physiology?.concussionTimer ?? 0;

  const isFatal =
    Boolean(input.died) ||
    input.outcome === 'FATAL_LOSS' ||
    w.fatal ||
    Boolean(input.physiology?.hemorrhagicCollapse) ||
    bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION;

  // Estimate biological recovery time (healingDays) strictly from real localized trauma
  let healingDays = 0;
  let disabledDays = 0;

  // Limb & core fractures: 28–32 days each
  for (const reg of w.fractures) {
    const days = reg === 'torso' || reg === 'head' ? 32 : 28;
    healingDays += days;
    disabledDays += reg === 'armR' || reg === 'legL' || reg === 'legR' ? 24 : 18;
  }

  // Lacerations / soft-tissue trauma
  const bleedingCount = w.lacerationCount;
  if (bleedingCount > 0) {
    healingDays += bleedingCount * 4;
    disabledDays += bleedingCount * 2;
  }

  // Non-fracture soft-tissue contusions from localized limb integrity loss
  if (input.physiology && w.fractures.length === 0 && bleedingCount === 0) {
    let totalIntegrityLoss = 0;
    for (const r of ANATOMICAL_REGIONS) {
      const regState = input.physiology.regions[r];
      if (!regState.prosthetic) {
        totalIntegrityLoss += Math.max(0, 1 - regState.integrity);
      }
    }
    if (totalIntegrityLoss > 0.15) {
      const bruiseDays = Math.round(totalIntegrityLoss * 6);
      healingDays += bruiseDays;
      disabledDays += Math.round(bruiseDays * 0.35);
    }
  }

  // Neurological concussion / CNS knockout recovery
  if (cnsKnockout) {
    healingDays += 14;
    disabledDays += 10;
  } else if (concussionTimer > 0.05 || peakHeadG >= 45) {
    healingDays += 5;
    disabledDays += 3;
  }

  // Hemodynamic blood loss recovery: severe depletion (< 62%) carries heavy recovery burden
  if (bloodFraction < 0.62) {
    const deficit = Math.max(0, 0.62 - bloodFraction);
    const bloodDays = Math.round(45 + deficit * 55);
    healingDays += bloodDays;
    disabledDays += Math.round(bloodDays * 0.75);
  } else if (bloodFraction < 0.85) {
    const modDays = Math.round((0.85 - bloodFraction) * 32);
    healingDays += modDays;
    disabledDays += Math.round(modDays * 0.4);
  }

  // Prize valuation (V_prize)
  let prizeGained = 0;
  if (input.won) {
    if (
      input.outcome === 'CLEAN_WIN' ||
      input.outcome === 'SURRENDER_ACCEPTED' ||
      input.outcome === 'BLUFF_WIN' ||
      input.outcome === 'SURRENDER_EXECUTED'
    ) {
      prizeGained = profile.prizeValue;
    } else if (input.outcome === 'ESCAPED') {
      prizeGained =
        profile.id === 'evasion_flight'
          ? profile.prizeValue
          : Math.round(profile.prizeValue * 0.45);
    } else {
      prizeGained = profile.prizeValue;
    }
  } else if (input.outcome === 'ESCAPED' && profile.id === 'evasion_flight') {
    prizeGained = profile.prizeValue;
  } else if (input.outcome === 'DRAW' && profile.id === 'evasion_flight' && !isFatal) {
    prizeGained = Math.round(profile.prizeValue * 0.65);
  } else if (
    input.outcome === 'SURRENDER_ACCEPTED' &&
    profile.id === 'passive_compliance' &&
    !isFatal
  ) {
    prizeGained = Math.round(profile.prizeValue * 0.5);
  }

  const caloriesBurned = Math.max(0, Number(input.caloriesBurned.toFixed(2)));
  // Include EPOC oxygen debt recovery energy overhead in metabolic cost
  const epocKcal = oxygenDebtJ / 4184;
  const caloriesCost = Number(((caloriesBurned + epocKcal * 0.5) * 0.08).toFixed(2));
  const healingCost = Number((healingDays * 1.45).toFixed(2));
  const disabledForagingCost = Number((disabledDays * 0.95).toFixed(2));
  const deathCost = isFatal ? 240 : 0;
  const restraintViolations = Math.max(0, Math.round(input.restraintViolations));
  const restraintViolationCost = Number(
    (restraintViolations * 18 * Math.max(0.5, profile.weights.restraint)).toFixed(2),
  );

  const netFitness = Number(
    (
      prizeGained -
      caloriesCost -
      healingCost -
      disabledForagingCost -
      deathCost -
      restraintViolationCost
    ).toFixed(2),
  );
  const worthIt = !isFatal && netFitness > 0;

  let summary: string;
  if (isFatal) {
    summary = `Fatal trauma (-${deathCost} death cost, ${bloodLostMl} mL lost, ${healingDays}d trauma) — catastrophic biological loss.`;
  } else if (input.outcome === 'BLUFF_WIN' && input.won) {
    summary = `Bluff win (+${prizeGained} prize, 0 injuries, ${caloriesBurned.toFixed(1)} kcal) — peak bio-economic ROI.`;
  } else if (input.outcome === 'SURRENDER_ACCEPTED' && input.won) {
    summary = `Surrender accepted (+${prizeGained} prize, ${healingDays}d recovery) — ${worthIt ? 'worth it.' : 'costly victory.'}`;
  } else if (input.outcome === 'SURRENDER_EXECUTED' && input.won) {
    summary = `Yielded foe executed (+${prizeGained} prize, ${restraintViolations} restraint flags).`;
  } else if (input.outcome === 'ESCAPED') {
    summary = `Disengaged past perimeter (${healingDays}d recovery, ${caloriesBurned.toFixed(1)} kcal) — ${worthIt ? 'clean survival.' : 'bruised escape.'}`;
  } else if (input.won && !worthIt) {
    summary = `Pyrrhic victory: +${prizeGained} prize outweighed by ${healingDays}d recovery (${netFitness.toFixed(1)} net ROI).`;
  } else if (input.won) {
    summary = `Clean victory (+${prizeGained} prize, ${healingDays}d recovery, +${netFitness.toFixed(1)} net ROI).`;
  } else if (input.outcome === 'YIELDED_LOSS') {
    summary = `Rational surrender: preserved body (${healingDays}d recovery, ${netFitness.toFixed(1)} net ROI).`;
  } else {
    summary = `${input.outcome.replace(/_/g, ' ')}: ${healingDays}d recovery, ${netFitness.toFixed(1)} net ROI.`;
  }

  return {
    conflictLevel: input.conflictLevel,
    initialConflictLevel: initialLevel,
    escalated,
    outcome: input.outcome,
    prizeGained,
    caloriesBurned,
    oxygenDebtJ,
    bloodLostMl,
    peakHeadG,
    fractures: [...w.fractures],
    caloriesCost,
    healingDays,
    healingCost,
    disabledForagingCost,
    deathCost,
    restraintViolations,
    restraintViolationCost,
    netFitness,
    worthIt,
    summary,
  };
}
