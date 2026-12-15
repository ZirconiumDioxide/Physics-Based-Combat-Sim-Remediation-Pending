// 100% Headless Real 3-Compartment Bioenergetics Engine
// Replaces abstract arcade stamina with concrete human thermodynamics:
// Mechanical Watts, Metabolic Watts (eta = 0.25), METs, VO2 max (blood-coupled),
// ATP-PCr Phosphocreatine burst reserve, EPOC Oxygen Debt (acidosis), and kcal burned.
// Zero React/DOM/Three.js imports.

import { clamp } from './math';

export const MECHANICAL_EFFICIENCY = 0.25;
export const ECCENTRIC_EFFICIENCY = 1.25;
export const MAX_PEAK_METS = 30.0;
export const ATP_PCR_J_PER_KG = 480;
export const ANAEROBIC_CAPACITY_J_PER_KG = 1400;
/** Local working skeletal muscle fraction (~25% prime movers recruited in combat) concentrates PCr turnover ~4.0x. */
const ACTIVE_MUSCLE_PCR_FACTOR = 4.0;
/** Post-exercise EPOC / anaerobic debt multiplier (~2.1x O2 deficit due to lactate clearance & thermogenesis). */
const EPOC_DEBT_MULTIPLIER = 2.1;
export const JOULES_PER_KCAL = 4184;
export const DEFAULT_VO2_MAX = 48; // mL / kg / min (standard athletic human)
export const MIN_VO2_MAX = 25;
export const MAX_VO2_MAX = 75;

export interface BioenergeticsState {
  massKg: number;
  /** Base aerobic ceiling (mL / kg / min) */
  vo2Max: number;
  /** Blood-coupled effective aerobic ceiling: vo2Max * bloodFraction */
  effectiveVo2Max: number;
  /** Basal resting metabolic rate (W): massKg * 1.16 (~1 MET) */
  basalWatts: number;
  /** Unimpaired maximum aerobic metabolic power (W): massKg * (vo2Max / 3.5) * 1.16 */
  maxAerobicWatts: number;
  /** Current blood-coupled aerobic metabolic ceiling (W): maxAerobicWatts * bloodFraction */
  effectiveAerobicWatts: number;
  /** Phosphocreatine alactic burst reserve (J), max = massKg * 480 */
  atpPcrJ: number;
  atpPcrMaxJ: number;
  /** Cumulative glycolytic / EPOC oxygen debt (J) */
  oxygenDebtJ: number;
  /** Anaerobic capacity threshold before severe acidosis (J): massKg * 1400 */
  anaerobicCapacityJ: number;
  /** Smoothed mechanical joint + locomotion power output (W) */
  mechanicalWatts: number;
  /** Smoothed total metabolic power expenditure (W): P_conc/0.25 + P_ecc/1.25 + P_iso + P_basal */
  metabolicWatts: number;
  /** Instantaneous smoothed Metabolic Equivalent of Task (P_met / basalWatts) */
  instantMET: number;
  /** Unsmoothed substep MET */
  rawInstantMET: number;
  /** Peak MET achieved this bout */
  peakMET: number;
  /** Cumulative kilocalories expended this bout */
  kcalBurned: number;
  /** Normalized ATP-PCr reserve in [0, 1] */
  atpPcrFraction: number;
  /** Normalized anaerobic acidosis in [0, 1]: clamp(oxygenDebtJ / anaerobicCapacityJ, 0, 1) */
  acidosis: number;
  /** True when current metabolic demand exceeds blood-coupled VO2 max ceiling */
  exceedingVo2Max: boolean;
}

export interface BioenergeticsObservation {
  atpPcrFraction: number;
  acidosisFraction: number;
  instantMetNorm: number; // clamp(instantMET / 18, 0, 1.5)
  effectiveVo2Fraction: number; // clamp(effectiveVo2Max / 75, 0, 1)
  kcalBurned: number;
}

export interface BioenergeticsSnapshot {
  massKg: number;
  vo2Max: number;
  effectiveVo2Max: number;
  basalWatts: number;
  maxAerobicWatts: number;
  effectiveAerobicWatts: number;
  atpPcrJ: number;
  atpPcrMaxJ: number;
  atpPcrFraction: number;
  oxygenDebtJ: number;
  anaerobicCapacityJ: number;
  acidosis: number;
  mechanicalWatts: number;
  metabolicWatts: number;
  instantMET: number;
  peakMET: number;
  kcalBurned: number;
  exceedingVo2Max: boolean;
}

export interface BioenergeticsFatigueModifiers {
  /** Scales Hill force-velocity peak contraction speed vMax (1.0 -> 0.54) */
  hillVelocityScale: number;
  /** Scales explosive burst torque ceiling (1.0 -> 0.48; never freezes!) */
  burstTorqueScale: number;
  /** Additional neural reaction latency from glycolytic acidosis (+0..+60 ms) */
  acidosisDelayMs: number;
  /** Subtle motor hand tremor amplitude in radians from high acidosis (0..0.032 rad) */
  acidosisTremorRad: number;
  /** Modulates sustained PD tracking stiffness gradually under acidosis (1.0 -> 0.64) */
  sustainedStiffnessScale: number;
}

export function computeBasalWatts(massKg: number): number {
  return Math.max(20, massKg) * 1.16;
}

export function computeMaxAerobicWatts(massKg: number, vo2Max: number): number {
  const safeVo2 = clamp(vo2Max, MIN_VO2_MAX, MAX_VO2_MAX);
  return Math.max(20, massKg) * (safeVo2 / 3.5) * 1.16;
}

export function createBioenergeticsState(
  massKg: number,
  vo2Max = DEFAULT_VO2_MAX,
  initialBloodFraction = 1.0,
): BioenergeticsState {
  const safeMass = Math.max(25, Number.isFinite(massKg) ? massKg : 75);
  const safeVo2 = clamp(Number.isFinite(vo2Max) ? vo2Max : DEFAULT_VO2_MAX, MIN_VO2_MAX, MAX_VO2_MAX);
  const bloodFrac = clamp(initialBloodFraction, 0, 1);

  const basalWatts = computeBasalWatts(safeMass);
  const maxAerobicWatts = computeMaxAerobicWatts(safeMass, safeVo2);
  const effectiveVo2Max = safeVo2 * bloodFrac;
  const effectiveAerobicWatts = maxAerobicWatts * bloodFrac;
  const atpPcrMaxJ = safeMass * ATP_PCR_J_PER_KG;
  const anaerobicCapacityJ = safeMass * ANAEROBIC_CAPACITY_J_PER_KG;

  return {
    massKg: safeMass,
    vo2Max: safeVo2,
    effectiveVo2Max,
    basalWatts,
    maxAerobicWatts,
    effectiveAerobicWatts,
    atpPcrJ: atpPcrMaxJ,
    atpPcrMaxJ,
    oxygenDebtJ: 0,
    anaerobicCapacityJ,
    mechanicalWatts: 0,
    metabolicWatts: basalWatts,
    instantMET: 1.0,
    rawInstantMET: 1.0,
    peakMET: 1.0,
    kcalBurned: 0,
    atpPcrFraction: 1.0,
    acidosis: 0,
    exceedingVo2Max: false,
  };
}

/**
 * Advances the 3-compartment bioenergetics model for one physics substep:
 *  1. Computes metabolic power P_met = min(30 * P_basal, P_conc/0.25 + extraMetW + P_basal)
 *     where extraMetW carries eccentric braking (P_ecc / 1.25) + isometric holding cost.
 *  2. Scales effective aerobic delivery directly by bloodFraction (hemodynamic coupling)
 *  3. Draws from effectiveAerobicWatts -> excess draws from local working-muscle ATP-PCr ->
 *     below 25% ATP-PCr, glycolytic pathway shoulders the load and accrues EPOC oxygenDebtJ
 *  4. When P_met < effectiveAerobicWatts, aerobic surplus recharges ATP-PCr first,
 *     then clears oxygenDebtJ (EPOC recovery)
 */
export function stepBioenergetics(
  state: BioenergeticsState,
  mechanicalWatts: number,
  dt: number,
  bloodFraction = 1.0,
  stress = 0,
  extraMetabolicWatts = 0,
): void {
  if (!Number.isFinite(dt) || dt <= 0) return;

  const bloodFrac = clamp(bloodFraction, 0, 1);
  const safeMechW = Math.max(0, Number.isFinite(mechanicalWatts) ? mechanicalWatts : 0);
  const safeExtraMetW = Math.max(
    0,
    Number.isFinite(extraMetabolicWatts) ? extraMetabolicWatts : 0,
  );
  const safeStress = clamp(stress, 0, 1);

  state.effectiveVo2Max = state.vo2Max * bloodFrac;
  state.effectiveAerobicWatts = state.maxAerobicWatts * bloodFrac;

  // Total metabolic rate: concentric work (eta=0.25) + eccentric/isometric metabolic watts + basal,
  // capped at realistic physiological ceiling (~30 METs) so contact spikes never produce unphysical spikes.
  const basalWithStress = state.basalWatts * (1 + 0.12 * safeStress);
  const maxMetWatts = state.basalWatts * MAX_PEAK_METS;
  const rawMetWatts = Math.min(
    maxMetWatts,
    safeMechW / MECHANICAL_EFFICIENCY + safeExtraMetW + basalWithStress,
  );
  const rawMET = rawMetWatts / Math.max(1, state.basalWatts);

  // Smooth telemetry with ~0.10s time constant while keeping exact thermodynamic energy accounting
  const alpha = clamp(1 - Math.exp(-dt * 12), 0.04, 1.0);
  state.mechanicalWatts = state.mechanicalWatts + (safeMechW - state.mechanicalWatts) * alpha;
  state.metabolicWatts = state.metabolicWatts + (rawMetWatts - state.metabolicWatts) * alpha;
  state.rawInstantMET = rawMET;
  state.instantMET = state.metabolicWatts / Math.max(1, state.basalWatts);
  if (state.instantMET > state.peakMET) {
    state.peakMET = state.instantMET;
  }

  // Exact kilocalorie burn integration
  state.kcalBurned += (rawMetWatts * dt) / JOULES_PER_KCAL;

  // 3-Compartment Energy Cascade
  const netDemandW = rawMetWatts - state.effectiveAerobicWatts;
  if (netDemandW > 0) {
    state.exceedingVo2Max = true;
    const excessJ = netDemandW * dt;
    const lowPcrThreshold = state.atpPcrMaxJ * 0.25;

    if (state.atpPcrJ > lowPcrThreshold) {
      const pcrCostJ = excessJ * ACTIVE_MUSCLE_PCR_FACTOR;
      const availHigh = state.atpPcrJ - lowPcrThreshold;
      const takenHigh = Math.min(pcrCostJ, availHigh);
      state.atpPcrJ -= takenHigh;
      const remainderMetJ = Math.max(0, excessJ - takenHigh / ACTIVE_MUSCLE_PCR_FACTOR);
      if (remainderMetJ > 0) {
        // Below 25% ATP-PCr, glycolytic pathway shoulders the bulk and accrues EPOC oxygen debt
        const takenLow = Math.min(state.atpPcrJ, remainderMetJ * 0.25 * ACTIVE_MUSCLE_PCR_FACTOR);
        state.atpPcrJ -= takenLow;
        state.oxygenDebtJ += remainderMetJ * 0.75 * EPOC_DEBT_MULTIPLIER;
      }
    } else {
      // ATP-PCr < 25%: primary anaerobic glycolysis accrues EPOC oxygen debt
      const takenLow = Math.min(state.atpPcrJ, excessJ * 0.22 * ACTIVE_MUSCLE_PCR_FACTOR);
      state.atpPcrJ -= takenLow;
      state.oxygenDebtJ += excessJ * 0.78 * EPOC_DEBT_MULTIPLIER;
    }

    state.atpPcrJ = clamp(state.atpPcrJ, 0, state.atpPcrMaxJ);
    state.oxygenDebtJ = clamp(state.oxygenDebtJ, 0, state.anaerobicCapacityJ * 1.25);
  } else {
    state.exceedingVo2Max = false;
    const surplusJ = -netDemandW * dt;

    // 1. Recharge phosphocreatine (ATP-PCr) first during lulls / neutral measure
    const pcrDeficit = Math.max(0, state.atpPcrMaxJ - state.atpPcrJ);
    const pcrEfficiency = 0.55;
    const pcrGain = Math.min(pcrDeficit, surplusJ * pcrEfficiency * ACTIVE_MUSCLE_PCR_FACTOR);
    state.atpPcrJ += pcrGain;
    const surplusAfterPcr = Math.max(
      0,
      surplusJ - pcrGain / (pcrEfficiency * ACTIVE_MUSCLE_PCR_FACTOR),
    );

    // 2. Clear EPOC Oxygen Debt with remaining aerobic surplus
    if (surplusAfterPcr > 0 && state.oxygenDebtJ > 0) {
      const epocClear = Math.min(state.oxygenDebtJ, surplusAfterPcr * 0.48 * EPOC_DEBT_MULTIPLIER);
      state.oxygenDebtJ = Math.max(0, state.oxygenDebtJ - epocClear);
    }
  }

  state.atpPcrFraction =
    state.atpPcrMaxJ > 1e-6 ? clamp(state.atpPcrJ / state.atpPcrMaxJ, 0, 1) : 0;
  state.acidosis =
    state.anaerobicCapacityJ > 1e-6
      ? clamp(state.oxygenDebtJ / state.anaerobicCapacityJ, 0, 1)
      : 0;
}

/**
 * Physical fatigue consequences (ZERO arbitrary stamina freeze or lockout):
 *  - Low ATP-PCr scales down Hill f_v peak contraction speed & explosive burst torque ceiling
 *  - Rising acidosis adds +20..+60 ms reaction latency, subtle hand tremor, and lowers sustained PD stiffness
 */
export function computeBioenergeticsFatigueModifiers(
  state: BioenergeticsState,
): BioenergeticsFatigueModifiers {
  const pcr = clamp(state.atpPcrFraction, 0, 1);
  const acid = clamp(state.acidosis, 0, 1);

  // ATP-PCr depletion reduces peak explosive velocity & burst torque ceiling smoothly
  const pcrDeficit = pcr < 0.65 ? (0.65 - pcr) / 0.65 : 0;
  const hillVelocityScale = clamp(1.0 - 0.34 * pcrDeficit - 0.12 * acid, 0.54, 1.0);
  const burstTorqueScale = clamp(1.0 - 0.36 * pcrDeficit - 0.16 * acid, 0.48, 1.0);

  // Glycolytic acidosis adds +20..+60 ms visual-motor latency at moderate-to-high debt
  const acidosisDelayMs =
    acid > 0.05 ? clamp(20 * acid + 40 * acid * acid, 0, 60) : 0;

  // Subtle hand tremor above 25% acidosis
  const acidosisTremorRad =
    acid > 0.25 ? clamp(((acid - 0.25) / 0.75) * 0.032, 0, 0.032) : 0;

  // Sustained PD posture stiffness softens gradually under heavy oxygen debt
  const sustainedStiffnessScale = clamp(
    1.0 - 0.24 * acid - 0.1 * Math.max(0, 0.35 - pcr) / 0.35,
    0.64,
    1.0,
  );

  return {
    hillVelocityScale,
    burstTorqueScale,
    acidosisDelayMs,
    acidosisTremorRad,
    sustainedStiffnessScale,
  };
}

export function toBioenergeticsObservation(
  state: BioenergeticsState,
): BioenergeticsObservation {
  return {
    atpPcrFraction: state.atpPcrFraction,
    acidosisFraction: state.acidosis,
    instantMetNorm: clamp(state.instantMET / 18, 0, 1.5),
    effectiveVo2Fraction: clamp(state.effectiveVo2Max / MAX_VO2_MAX, 0, 1),
    kcalBurned: state.kcalBurned,
  };
}

export function toBioenergeticsSnapshot(
  state: BioenergeticsState,
): BioenergeticsSnapshot {
  return {
    massKg: state.massKg,
    vo2Max: state.vo2Max,
    effectiveVo2Max: state.effectiveVo2Max,
    basalWatts: state.basalWatts,
    maxAerobicWatts: state.maxAerobicWatts,
    effectiveAerobicWatts: state.effectiveAerobicWatts,
    atpPcrJ: state.atpPcrJ,
    atpPcrMaxJ: state.atpPcrMaxJ,
    atpPcrFraction: state.atpPcrFraction,
    oxygenDebtJ: state.oxygenDebtJ,
    anaerobicCapacityJ: state.anaerobicCapacityJ,
    acidosis: state.acidosis,
    mechanicalWatts: state.mechanicalWatts,
    metabolicWatts: state.metabolicWatts,
    instantMET: state.instantMET,
    peakMET: state.peakMET,
    kcalBurned: state.kcalBurned,
    exceedingVo2Max: state.exceedingVo2Max,
  };
}
