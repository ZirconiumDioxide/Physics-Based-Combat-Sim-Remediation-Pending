// Dual-Species Asymmetric Co-Evolution Optimizer (Pure Float32Array Antithetic OpenAI-ES + Adam)
// Enables Red Species (e.g. Spear) and Blue Species (e.g. Sword & Buckler) to co-evolve simultaneously!

import { clamp } from '../../sim/math';
import type { CombatWorld } from '../../sim/world';
import { evaluateSingleBout } from '../boutEvaluator';
import { DEFAULT_POLICY_ARCH, NeuralPolicy } from '../network';
import { NeuralPolicyController } from '../policyController';
import { fillPerturbationFromSeed, SeededRng } from '../prng';
import { createDefaultGlicko2, type Glicko2Rating, updateGlicko2 } from '../glicko2';
import { insertStratifiedHoFSnapshot } from './eloLadder';
import type { HallOfFameEntry } from './types';

export interface SpeciesOptimizerState {
  theta: Float32Array;
  prevGenWeights: Float32Array;
  adamM: Float32Array;
  adamV: Float32Array;
  gradScratch: Float32Array;
  noiseScratch: Float32Array;
  elo: number;
  bestElo: number;
  glicko: Glicko2Rating;
  hof: HallOfFameEntry[];
}

export function computeCenteredRanks(rewards: number[]): Float32Array {
  const n = rewards.length;
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => rewards[a] - rewards[b]);
  const ranks = new Float32Array(n);
  const denom = Math.max(1, n - 1);
  for (let r = 0; r < n; r++) {
    ranks[indices[r]] = r / denom - 0.5;
  }
  return ranks;
}

export function createSpeciesState(
  seed: number,
  initialWeights?: Float32Array,
): SpeciesOptimizerState {
  const policy = new NeuralPolicy(DEFAULT_POLICY_ARCH, seed, initialWeights);
  const n = policy.paramCount;
  const theta = new Float32Array(policy.getParams());
  const glicko = createDefaultGlicko2(1000);
  return {
    theta,
    prevGenWeights: new Float32Array(theta),
    adamM: new Float32Array(n),
    adamV: new Float32Array(n),
    gradScratch: new Float32Array(n),
    noiseScratch: new Float32Array(n),
    elo: Math.round(glicko.rating),
    bestElo: Math.round(glicko.rating),
    glicko,
    hof: [
      {
        id: `gen-0`,
        generation: 0,
        elo: 1000,
        weights: new Float32Array(theta),
        createdAt: Date.now(),
      },
    ],
  };
}

/**
 * Pure Float32Array Antithetic OpenAI-ES rank-based update with damped Adam.
 */
export function applyAntitheticEsUpdate(
  state: SpeciesOptimizerState,
  pairNoiseSeeds: number[],
  rewards: number[],
  sigma: number,
  learningRate: number,
  nextGen: number,
): void {
  const numPairs = pairNoiseSeeds.length;
  if (numPairs === 0 || rewards.length < numPairs * 2) return;

  state.prevGenWeights.set(state.theta);
  const ranks = computeCenteredRanks(rewards);
  state.gradScratch.fill(0);
  const gradScale = 1 / (2 * numPairs * sigma);
  const paramCount = state.theta.length;

  for (let p = 0; p < numPairs; p++) {
    fillPerturbationFromSeed(pairNoiseSeeds[p], state.noiseScratch);
    const diff = (ranks[2 * p] - ranks[2 * p + 1]) * gradScale;
    for (let i = 0; i < paramCount; i++) {
      state.gradScratch[i] += diff * state.noiseScratch[i];
    }
  }

  const beta1 = 0.9;
  const beta2 = 0.999;
  const adamEps = 0.05;
  const bc1 = 1 - Math.pow(beta1, Math.max(1, nextGen));
  const bc2 = 1 - Math.pow(beta2, Math.max(1, nextGen));

  for (let i = 0; i < paramCount; i++) {
    const g = state.gradScratch[i] - 1e-4 * state.theta[i];
    state.adamM[i] = beta1 * state.adamM[i] + (1 - beta1) * g;
    state.adamV[i] = beta2 * state.adamV[i] + (1 - beta2) * g * g;
    const mHat = state.adamM[i] / bc1;
    const vHat = state.adamV[i] / bc2;
    state.theta[i] += (learningRate * mHat) / (Math.sqrt(vHat) + adamEps);
  }
}

export function pushHoFSnapshot(
  state: SpeciesOptimizerState,
  generation: number,
  elo: number,
  maxEntries = 20,
): void {
  insertStratifiedHoFSnapshot(
    state.hof,
    {
      id: `gen-${generation}-${Math.round(elo)}`,
      generation,
      elo: Math.round(elo),
      weights: new Float32Array(state.theta),
      createdAt: Date.now(),
    },
    maxEntries,
  );
}

export interface HeadlessCoEvoGenSummary {
  generation: number;
  redMeanFitness: number;
  blueMeanFitness: number;
  redElo: number;
  blueElo: number;
  redWeightDeltaL2: number;
  blueWeightDeltaL2: number;
}

/**
 * Pure headless synchronous Asymmetric Co-Evolution runner (used in Node/Vitest verification).
 * Simultaneously evolves Red Species vs Blue Species on a single reused CombatWorld.
 */
export class HeadlessCoEvolutionRunner {
  public red: SpeciesOptimizerState;
  public blue: SpeciesOptimizerState;
  private rng: SeededRng;
  private generation = 0;

  constructor(seed = 202607) {
    this.red = createSpeciesState(seed + 11);
    this.blue = createSpeciesState(seed + 29);
    this.rng = new SeededRng(seed + 97);
  }

  public runGeneration(
    world: CombatWorld,
    options?: {
      numPairs?: number;
      sigma?: number;
      learningRate?: number;
      maxSimSeconds?: number;
      shapingWeight?: number;
      fullBodyUnlock?: number;
    },
  ): HeadlessCoEvoGenSummary {
    const numPairs = options?.numPairs ?? 3;
    const sigma = options?.sigma ?? 0.06;
    const lr = options?.learningRate ?? 0.02;
    const maxSimSeconds = options?.maxSimSeconds ?? 1.4;
    const shapingWeight = options?.shapingWeight ?? 0.85;
    const fullBodyUnlock = options?.fullBodyUnlock ?? 0.65;
    const nextGen = this.generation + 1;

    const redPolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 1);
    const bluePolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 2);
    const redCtrl = new NeuralPolicyController(redPolicy, {
      name: 'Red Species',
      label: 'Red CoEvo',
      fullBodyUnlock,
    });
    const blueCtrl = new NeuralPolicyController(bluePolicy, {
      name: 'Blue Species',
      label: 'Blue CoEvo',
      fullBodyUnlock,
    });

    const scratchW = new Float32Array(this.red.theta.length);
    const redSeeds: number[] = [];
    const blueSeeds: number[] = [];
    const redRewards: number[] = [];
    const blueRewards: number[] = [];

    // 1. Evaluate Red candidates vs Blue champion / Blue HoF
    for (let p = 0; p < numPairs; p++) {
      const seed = (nextGen * 7919 + p * 9973 + 101) >>> 0;
      redSeeds.push(seed);
      const epSeed = (nextGen * 131 + p * 37 + 400) >>> 0;
      const oppWeights =
        p % 2 === 0 || this.blue.hof.length === 0
          ? this.blue.theta
          : this.blue.hof[Math.floor(this.rng.next() * this.blue.hof.length)].weights;
      bluePolicy.setParams(oppWeights);

      fillPerturbationFromSeed(seed, this.red.noiseScratch);
      for (const sign of [1, -1] as const) {
        for (let i = 0; i < scratchW.length; i++) {
          scratchW[i] = this.red.theta[i] + sign * sigma * this.red.noiseScratch[i];
        }
        redPolicy.setParams(scratchW);
        const tel = evaluateSingleBout(world, redCtrl, blueCtrl, {
          episodeSeed: epSeed,
          maxSimSeconds,
          shapingWeight,
          fullBodyUnlock,
        });
        redRewards.push(tel.totalReward);
      }
    }

    // 2. Evaluate Blue candidates vs Red champion / Red HoF
    for (let p = 0; p < numPairs; p++) {
      const seed = (nextGen * 8191 + p * 10007 + 303) >>> 0;
      blueSeeds.push(seed);
      const epSeed = (nextGen * 173 + p * 41 + 800) >>> 0;
      const oppWeights =
        p % 2 === 0 || this.red.hof.length === 0
          ? this.red.theta
          : this.red.hof[Math.floor(this.rng.next() * this.red.hof.length)].weights;
      redPolicy.setParams(oppWeights);

      fillPerturbationFromSeed(seed, this.blue.noiseScratch);
      for (const sign of [1, -1] as const) {
        for (let i = 0; i < scratchW.length; i++) {
          scratchW[i] = this.blue.theta[i] + sign * sigma * this.blue.noiseScratch[i];
        }
        bluePolicy.setParams(scratchW);
        const tel = evaluateSingleBout(world, redCtrl, blueCtrl, {
          episodeSeed: epSeed,
          maxSimSeconds,
          shapingWeight,
          fullBodyUnlock,
        });
        blueRewards.push(tel.blueReward);
      }
    }

    const redPrev = new Float32Array(this.red.theta);
    const bluePrev = new Float32Array(this.blue.theta);

    applyAntitheticEsUpdate(this.red, redSeeds, redRewards, sigma, lr, nextGen);
    applyAntitheticEsUpdate(this.blue, blueSeeds, blueRewards, sigma, lr, nextGen);

    // Quick head-to-head Glicko-2 update between the two updated champions
    redPolicy.setParams(this.red.theta);
    bluePolicy.setParams(this.blue.theta);
    const h2h = evaluateSingleBout(world, redCtrl, blueCtrl, {
      episodeSeed: 9000 + nextGen * 13,
      maxSimSeconds,
      shapingWeight: 0,
      fullBodyUnlock,
    });
    const actRed =
      h2h.win > 0 ? 1 : h2h.loss > 0 ? 0 : h2h.damageDealt > h2h.damageTaken + 5 ? 0.65 : 0.5;
    const prevRedGlicko = { ...this.red.glicko };
    const prevBlueGlicko = { ...this.blue.glicko };
    this.red.glicko = updateGlicko2(prevRedGlicko, [
      { opponent: prevBlueGlicko, score: actRed },
    ]);
    this.blue.glicko = updateGlicko2(prevBlueGlicko, [
      { opponent: prevRedGlicko, score: 1 - actRed },
    ]);
    this.red.elo = Math.round(this.red.glicko.rating);
    this.blue.elo = Math.round(this.blue.glicko.rating);
    this.red.bestElo = Math.max(this.red.bestElo, this.red.elo);
    this.blue.bestElo = Math.max(this.blue.bestElo, this.blue.elo);

    this.generation = nextGen;
    if (nextGen % 2 === 0) {
      pushHoFSnapshot(this.red, nextGen, this.red.elo);
      pushHoFSnapshot(this.blue, nextGen, this.blue.elo);
    }

    let redDeltaSq = 0;
    let blueDeltaSq = 0;
    for (let i = 0; i < this.red.theta.length; i++) {
      const dr = this.red.theta[i] - redPrev[i];
      const db = this.blue.theta[i] - bluePrev[i];
      redDeltaSq += dr * dr;
      blueDeltaSq += db * db;
    }

    const redMeanFitness =
      redRewards.reduce((a, b) => a + b, 0) / Math.max(1, redRewards.length);
    const blueMeanFitness =
      blueRewards.reduce((a, b) => a + b, 0) / Math.max(1, blueRewards.length);

    return {
      generation: nextGen,
      redMeanFitness,
      blueMeanFitness,
      redElo: Math.round(this.red.elo),
      blueElo: Math.round(this.blue.elo),
      redWeightDeltaL2: Math.sqrt(redDeltaSq),
      blueWeightDeltaL2: Math.sqrt(blueDeltaSq),
    };
  }
}
