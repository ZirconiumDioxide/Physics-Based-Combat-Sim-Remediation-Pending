// Prioritized State Initialization (PSI) Scenario Sampler for RL 2.0
// Maintains 5 tactical starting scenarios with EMA failure tracking so DPPO rollouts
// automatically spend more training budget on high-failure situations while keeping
// a minimum floor on standard_neutral (0.35) and all tactical drills (0.05).
// Pure headless TypeScript (zero React/DOM/Three imports).

import type { CombatWorld } from '../../sim/world';

export type PSIScenarioId =
  | 'standard_neutral'
  | 'blade_bind'
  | 'mid_lunge_defense'
  | 'ring_edge_pressure'
  | 'post_disarm_scramble';

export const PSI_SCENARIOS: PSIScenarioId[] = [
  'standard_neutral',
  'blade_bind',
  'mid_lunge_defense',
  'ring_edge_pressure',
  'post_disarm_scramble',
];

export const PSI_SCENARIO_LABELS: Record<PSIScenarioId, string> = {
  standard_neutral: 'Neutral Duel',
  blade_bind: 'Blade Bind',
  mid_lunge_defense: 'Mid-Lunge Def',
  ring_edge_pressure: 'Ring Edge',
  post_disarm_scramble: 'Post-Disarm',
};

export interface PSIBucketStats {
  scenario: PSIScenarioId;
  label: string;
  probability: number;
  failureRate: number;
  episodes: number;
}

export interface PSISamplerJSON {
  failureEma: Record<PSIScenarioId, number>;
  episodes: Record<PSIScenarioId, number>;
  emaAlpha: number;
  temperature: number;
}

const SCENARIO_FLOOR: Record<PSIScenarioId, number> = {
  standard_neutral: 0.35,
  blade_bind: 0.05,
  mid_lunge_defense: 0.05,
  ring_edge_pressure: 0.05,
  post_disarm_scramble: 0.05,
};

export class PSISampler {
  private failureEma: Record<PSIScenarioId, number>;
  private episodes: Record<PSIScenarioId, number>;
  private emaAlpha: number;
  private temperature: number;

  constructor(emaAlpha = 0.15, temperature = 1.6) {
    this.emaAlpha = emaAlpha;
    this.temperature = temperature;
    this.failureEma = {
      standard_neutral: 0.45,
      blade_bind: 0.5,
      mid_lunge_defense: 0.55,
      ring_edge_pressure: 0.55,
      post_disarm_scramble: 0.6,
    };
    this.episodes = {
      standard_neutral: 0,
      blade_bind: 0,
      mid_lunge_defense: 0,
      ring_edge_pressure: 0,
      post_disarm_scramble: 0,
    };
  }

  public reset(): void {
    for (const s of PSI_SCENARIOS) {
      this.failureEma[s] = 0.5;
      this.episodes[s] = 0;
    }
  }

  /**
   * Records a completed episode outcome (`failed = true` for loss, double-hit, knockdown, or ring-out).
   */
  public recordOutcome(scenario: PSIScenarioId, failed: boolean): void {
    const prev = this.failureEma[scenario] ?? 0.5;
    const obs = failed ? 1.0 : 0.0;
    this.failureEma[scenario] = (1 - this.emaAlpha) * prev + this.emaAlpha * obs;
    this.episodes[scenario] = (this.episodes[scenario] ?? 0) + 1;
  }

  /**
   * Computes current sampling probabilities respecting the 0.35 standard_neutral floor
   * and 0.05 floor for every tactical scenario.
   */
  public getProbabilities(): Record<PSIScenarioId, number> {
    let floorSum = 0;
    for (const s of PSI_SCENARIOS) {
      floorSum += SCENARIO_FLOOR[s];
    }
    const residualMass = Math.max(0, 1.0 - floorSum); // 0.45

    let weightSum = 0;
    const weights: Record<PSIScenarioId, number> = {
      standard_neutral: 0,
      blade_bind: 0,
      mid_lunge_defense: 0,
      ring_edge_pressure: 0,
      post_disarm_scramble: 0,
    };

    for (const s of PSI_SCENARIOS) {
      const f = Math.max(0.05, Math.min(1.0, this.failureEma[s]));
      const w = Math.pow(f, this.temperature);
      weights[s] = w;
      weightSum += w;
    }

    const probs: Record<PSIScenarioId, number> = {
      standard_neutral: 0,
      blade_bind: 0,
      mid_lunge_defense: 0,
      ring_edge_pressure: 0,
      post_disarm_scramble: 0,
    };
    const safeSum = weightSum > 1e-8 ? weightSum : 1;
    for (const s of PSI_SCENARIOS) {
      probs[s] = SCENARIO_FLOOR[s] + residualMass * (weights[s] / safeSum);
    }
    return probs;
  }

  public sample(rngNext: () => number, enabled = true): PSIScenarioId {
    if (!enabled) return 'standard_neutral';
    const probs = this.getProbabilities();
    const u = rngNext();
    let acc = 0;
    for (const s of PSI_SCENARIOS) {
      acc += probs[s];
      if (u <= acc) return s;
    }
    return 'standard_neutral';
  }

  public getStats(): PSIBucketStats[] {
    const probs = this.getProbabilities();
    return PSI_SCENARIOS.map((s) => ({
      scenario: s,
      label: PSI_SCENARIO_LABELS[s],
      probability: probs[s],
      failureRate: this.failureEma[s],
      episodes: this.episodes[s],
    }));
  }

  public toJSON(): PSISamplerJSON {
    return {
      failureEma: { ...this.failureEma },
      episodes: { ...this.episodes },
      emaAlpha: this.emaAlpha,
      temperature: this.temperature,
    };
  }

  public static fromJSON(json: PSISamplerJSON): PSISampler {
    const sampler = new PSISampler(json.emaAlpha ?? 0.15, json.temperature ?? 1.6);
    for (const s of PSI_SCENARIOS) {
      if (Number.isFinite(json.failureEma?.[s])) {
        sampler.failureEma[s] = json.failureEma[s];
      }
      if (Number.isFinite(json.episodes?.[s])) {
        sampler.episodes[s] = json.episodes[s];
      }
    }
    return sampler;
  }
}

/**
 * Applies a Prioritized State Initialization scenario cleanly onto a freshly reset CombatWorld.
 * Zero new WASM worlds allocated — uses in-place placement, velocity injection, or disarm.
 */
export function applyPSIScenarioToWorld(
  world: CombatWorld,
  scenario: PSIScenarioId,
  seed: number,
): void {
  if (scenario === 'standard_neutral') return;

  const sign = (seed & 1) === 0 ? 1 : -1;

  switch (scenario) {
    case 'blade_bind': {
      // Close measure right at crossing distance so blades immediately engage in bind
      world.applyScenarioPlacement({
        redX: -0.68,
        redZ: 0.05 * sign,
        blueX: 0.68,
        blueZ: -0.05 * sign,
      });
      break;
    }
    case 'mid_lunge_defense': {
      // Opponent surging inward at close-medium distance with forward momentum
      world.applyScenarioPlacement({
        redX: -0.82,
        redZ: 0,
        blueX: 0.82,
        blueZ: 0.08 * sign,
        blueVelX: -1.65,
      });
      break;
    }
    case 'ring_edge_pressure': {
      // Red pushed near arena perimeter facing inward while Blue presses
      world.applyScenarioPlacement({
        redX: -2.55,
        redZ: 0.35 * sign,
        blueX: -1.15,
        blueZ: 0.18 * sign,
        redVelX: -0.45,
      });
      break;
    }
    case 'post_disarm_scramble': {
      // Close-quarters scramble with Red starting disarmed (trains bare-hand survival & ring-out recovery!)
      world.applyScenarioPlacement({
        redX: -0.85,
        redZ: 0.06 * sign,
        blueX: 0.85,
        blueZ: -0.06 * sign,
        disarmRed: true,
      });
      break;
    }
  }
}
