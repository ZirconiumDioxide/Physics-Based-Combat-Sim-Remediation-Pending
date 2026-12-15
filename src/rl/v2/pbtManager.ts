// Outer-Loop Population-Based Training (PBT) & Prioritized Fictitious Self-Play (PFSP)
// Manages a league population of P RL 2.0 agents (default P=4, configurable 1..6),
// selects opponents via PFSP weighting (1 - winRate)^2 + 0.15, and runs exploit/explore
// every 8 iterations with hyperparameter perturbation (x0.8 / x1.25) and optional Enc-only warm-up.
// 100% headless TypeScript (zero React/DOM/Three imports).

import { clamp } from '../../sim/math';
import {
  cloneMorphology,
  computeMorphologyMetrics,
  decodeMorphologyFromGenes,
  DEFAULT_MORPHOLOGY,
  encodeMorphologyToGenes,
  type MorphologyProfile,
  mutateMorphologyGenes,
} from '../../sim/morphology';
import { SeededPRNG } from '../prng';
import type { HeldOutBotId } from '../policyController';
import {
  conservativeRating,
  createDefaultGlicko2,
  ensureGlicko2,
  type Glicko2Match,
  type Glicko2Rating,
  updateGlicko2,
} from '../glicko2';
import { HELD_OUT_ELOS } from '../trainer/eloLadder';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2PolicyJSON,
} from './network';
import type { RunningMeanStd } from './normalizer';
import type { RL2OpponentSpec } from './rolloutCollector';

export interface MorphologyHistoryPoint {
  generation: number;
  avgHeight: number;
  avgArmLength: number;
  avgBulk: number;
  avgMass: number;
  avgReactionDelayMs: number;
  champHeight: number;
  champArmLength: number;
  champBulk: number;
  champMass: number;
  champReactionDelayMs: number;
}

export interface PBTHyperparams {
  learningRate: number;
  entropyCoef: number;
  clipEps: number;
  klTarget: number;
}

export interface PBTAgentState {
  id: number;
  label: string;
  params: Float32Array;
  elo: number;
  bestElo: number;
  glicko: Glicko2Rating;
  iterations: number;
  klCoef: number;
  hyperparams: PBTHyperparams;
  /** Remaining iterations to freeze motor decoder after an exploit/transfer step */
  freezeWarmupRemaining: number;
  /** Win-rate EMA vs opponent IDs for PFSP matchmaking */
  winRateVs: Record<string, number>;
  /** 6D co-evolution morphology genome in [-1, 1]^6 */
  morphGenes: number[];
  /** Decoded physical morphology profile */
  morphology: MorphologyProfile;
}

export interface RL2HoFEntry {
  id: string;
  generation: number;
  elo: number;
  glicko?: Glicko2Rating;
  policyJson: RL2PolicyJSON;
  createdAt: number;
}

export interface PBTExploitEvent {
  iteration: number;
  replacedAgentId: number;
  sourceAgentId: number;
  sourceElo: number;
  replacedElo: number;
  sourceConservativeRating?: number;
  replacedConservativeRating?: number;
  newLr: number;
  newEntropy: number;
  newMorphology?: MorphologyProfile;
}

export interface PBTSerializedAgent {
  id: number;
  label: string;
  weights: number[];
  elo: number;
  bestElo: number;
  glicko?: Glicko2Rating;
  iterations: number;
  klCoef: number;
  hyperparams: PBTHyperparams;
  freezeWarmupRemaining: number;
  winRateVs: Record<string, number>;
  morphGenes?: number[];
  morphology?: MorphologyProfile;
}

export interface PBTManagerJSON {
  populationSize: number;
  exploitInterval: number;
  activeCursor: number;
  stage1Forked?: boolean;
  agents: PBTSerializedAgent[];
  hof: RL2HoFEntry[];
}

export class PBTManager {
  public populationSize: number;
  public exploitInterval: number;
  public agents: PBTAgentState[] = [];
  public hof: RL2HoFEntry[] = [];
  public activeCursor = 0;
  public stage1Forked = false;
  public lastExploitEvent: PBTExploitEvent | null = null;
  /** Separate immutable snapshot of the highest-Elo Champion weights seen in this run */
  public peakChampionParams: Float32Array | null = null;
  public peakChampionElo = 1000;
  public peakChampionIteration = 0;
  public peakChampionMorphology: MorphologyProfile | null = null;
  private rng: SeededPRNG;

  constructor(populationSize = 4, seed = 2025, exploitInterval = 8) {
    this.populationSize = clamp(Math.round(populationSize), 1, 6);
    this.exploitInterval = Math.max(2, exploitInterval);
    this.rng = new SeededPRNG(seed);
    this.initPopulation(seed);
  }

  public initPopulation(seed = 2025): void {
    this.rng = new SeededPRNG(seed);
    this.agents = [];
    this.hof = [];
    this.activeCursor = 0;
    this.stage1Forked = false;
    this.lastExploitEvent = null;
    this.peakChampionParams = null;
    this.peakChampionElo = 1000;
    this.peakChampionIteration = 0;
    this.peakChampionMorphology = null;

    // Slight diversity in initial PBT hyperparameters across population members
    const lrMultipliers = [1.0, 0.75, 1.3, 0.9, 1.15, 0.65];
    const entMultipliers = [1.0, 1.25, 0.75, 1.1, 0.85, 1.4];

    for (let i = 0; i < this.populationSize; i++) {
      const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, seed + i * 977 + 13);
      const glicko = createDefaultGlicko2(1000);
      this.agents.push({
        id: i,
        label: `PBT-${i + 1}`,
        params: net.cloneParams(),
        elo: Math.round(glicko.rating),
        bestElo: Math.round(glicko.rating),
        glicko,
        iterations: 0,
        klCoef: 0.2,
        hyperparams: {
          learningRate: clamp(3e-4 * lrMultipliers[i % lrMultipliers.length], 5e-5, 1.5e-3),
          entropyCoef: clamp(0.008 * entMultipliers[i % entMultipliers.length], 0.001, 0.03),
          clipEps: 0.2,
          klTarget: 0.015,
        },
        freezeWarmupRemaining: 0,
        winRateVs: {},
        morphGenes: [0, 0, 0, 0, 0, 0],
        morphology: cloneMorphology(DEFAULT_MORPHOLOGY),
      });
    }
  }

  public seedMorphologies(
    baseProfile?: MorphologyProfile,
    diversify = true,
  ): void {
    const base = cloneMorphology(baseProfile ?? DEFAULT_MORPHOLOGY);
    const baseGenes = encodeMorphologyToGenes(base);
    for (let i = 0; i < this.agents.length; i++) {
      if (i === 0 || !diversify) {
        this.agents[i].morphGenes = [...baseGenes];
        this.agents[i].morphology = diversify
          ? decodeMorphologyFromGenes(baseGenes, true)
          : cloneMorphology(base);
      } else {
        const mutated = mutateMorphologyGenes(
          baseGenes,
          0.28,
          () => this.rng.nextGaussian(),
        );
        this.agents[i].morphGenes = mutated;
        this.agents[i].morphology = decodeMorphologyFromGenes(mutated, true);
      }
    }
  }

  public computeMorphologyHistoryPoint(generation: number): MorphologyHistoryPoint {
    const n = Math.max(1, this.agents.length);
    let hSum = 0;
    let armSum = 0;
    let bulkSum = 0;
    let massSum = 0;
    let delaySum = 0;

    for (const a of this.agents) {
      const m = computeMorphologyMetrics(a.morphology);
      hSum += a.morphology.heightScale;
      armSum += a.morphology.armLengthScale;
      bulkSum += a.morphology.torsoBulk;
      massSum += m.totalMassKg;
      delaySum += a.morphology.reactionDelayMs;
    }

    const best = this.getBestAgent();
    const bestM = computeMorphologyMetrics(best.morphology);

    return {
      generation,
      avgHeight: Number((hSum / n).toFixed(3)),
      avgArmLength: Number((armSum / n).toFixed(3)),
      avgBulk: Number((bulkSum / n).toFixed(3)),
      avgMass: Number((massSum / n).toFixed(1)),
      avgReactionDelayMs: Math.round(delaySum / n),
      champHeight: Number(best.morphology.heightScale.toFixed(3)),
      champArmLength: Number(best.morphology.armLengthScale.toFixed(3)),
      champBulk: Number(best.morphology.torsoBulk.toFixed(3)),
      champMass: Number(bestM.totalMassKg.toFixed(1)),
      champReactionDelayMs: Math.round(best.morphology.reactionDelayMs),
    };
  }

  public resizePopulation(nextSize: number, seed = 3033): void {
    const clamped = clamp(Math.round(nextSize), 1, 6);
    if (clamped === this.populationSize && this.agents.length === clamped) return;

    const best = this.getBestAgent();
    this.populationSize = clamped;

    if (this.agents.length > clamped) {
      // Keep top-performing agents ranked by conservative Glicko-2 rating
      this.agents.sort(
        (a, b) => this.getAgentRankScore(b) - this.getAgentRankScore(a),
      );
      this.agents = this.agents.slice(0, clamped);
      this.agents.forEach((a, idx) => {
        a.id = idx;
        a.label = `PBT-${idx + 1}`;
      });
    } else {
      while (this.agents.length < clamped) {
        const idx = this.agents.length;
        const baseParams = best
          ? new Float32Array(best.params)
          : new RL2ActorCritic(DEFAULT_RL2_ARCH, seed + idx * 131).cloneParams();
        const genes = best
          ? mutateMorphologyGenes(best.morphGenes, 0.14, () => this.rng.nextGaussian())
          : [0, 0, 0, 0, 0, 0];
        const nextGlicko = best
          ? createDefaultGlicko2(
              best.glicko.rating - 10,
              Math.min(350, Math.max(best.glicko.rd, 120)),
              best.glicko.volatility,
              0,
            )
          : createDefaultGlicko2(1000);
        this.agents.push({
          id: idx,
          label: `PBT-${idx + 1}`,
          params: baseParams,
          elo: Math.round(nextGlicko.rating),
          bestElo: Math.round(nextGlicko.rating),
          glicko: nextGlicko,
          iterations: 0,
          klCoef: best ? best.klCoef : 0.2,
          hyperparams: best
            ? this.perturbHyperparams(best.hyperparams)
            : { learningRate: 3e-4, entropyCoef: 0.008, clipEps: 0.2, klTarget: 0.015 },
          freezeWarmupRemaining: 0,
          winRateVs: {},
          morphGenes: genes,
          morphology: best
            ? decodeMorphologyFromGenes(genes, true)
            : cloneMorphology(DEFAULT_MORPHOLOGY),
        });
      }
    }
    this.activeCursor = this.activeCursor % this.agents.length;
  }

  public nextAgentToTrain(singleAgentStage1 = false): PBTAgentState {
    if (singleAgentStage1 && !this.stage1Forked && this.agents.length > 0) {
      return this.agents[0];
    }
    const agent = this.agents[this.activeCursor % this.agents.length];
    this.activeCursor = (this.activeCursor + 1) % this.agents.length;
    return agent;
  }

  /**
   * Auto-Forks a competent Stage-1 single agent (typically Agent 0) across all `P` PBT slots
   * with small hyperparameter (and optional morphology) perturbations for Stage 2+ league self-play.
   */
  public forkAgentToPopulation(
    sourceIndex = 0,
    perturbMorphology = false,
    iteration = 0,
  ): { sourceAgentId: number; forkedIds: number[] } {
    const src = this.agents[clamp(sourceIndex, 0, Math.max(0, this.agents.length - 1))];
    const forkedIds: number[] = [];
    if (!src) {
      this.stage1Forked = true;
      return { sourceAgentId: 0, forkedIds };
    }

    for (let i = 0; i < this.agents.length; i++) {
      const dst = this.agents[i];
      if (dst.id === src.id) continue;
      dst.params = new Float32Array(src.params);
      dst.glicko = { ...src.glicko };
      dst.elo = src.elo;
      dst.bestElo = Math.max(dst.bestElo, src.bestElo);
      dst.klCoef = src.klCoef;
      dst.hyperparams = this.perturbHyperparams(src.hyperparams);
      dst.winRateVs = { ...src.winRateVs };
      dst.freezeWarmupRemaining = 0;
      if (perturbMorphology) {
        const mutatedGenes = mutateMorphologyGenes(
          src.morphGenes,
          0.14,
          () => this.rng.nextGaussian(),
        );
        dst.morphGenes = mutatedGenes;
        dst.morphology = decodeMorphologyFromGenes(mutatedGenes, true);
      } else {
        dst.morphGenes = [...src.morphGenes];
        dst.morphology = cloneMorphology(src.morphology);
      }
      forkedIds.push(dst.id);
    }

    this.stage1Forked = true;
    this.activeCursor = this.agents.length > 1 ? 1 : 0;
    if (forkedIds.length > 0) {
      const sampleDst = this.agents[forkedIds[0]];
      this.lastExploitEvent = {
        iteration,
        replacedAgentId: sampleDst.id,
        sourceAgentId: src.id,
        sourceElo: Math.round(src.elo),
        replacedElo: Math.round(src.elo),
        newLr: sampleDst.hyperparams.learningRate,
        newEntropy: sampleDst.hyperparams.entropyCoef,
        newMorphology: perturbMorphology ? cloneMorphology(sampleDst.morphology) : undefined,
      };
    }
    return { sourceAgentId: src.id, forkedIds };
  }

  /**
   * Computes conservative Glicko-2 rating (`rating - 2 * RD`) for PBT exploit/explore selection.
   * Respects direct legacy `agent.elo` overrides when `agent.glicko` has not been updated yet.
   */
  public getAgentRankScore(agent: PBTAgentState): number {
    const rating =
      agent.glicko.rating === 1000 && agent.elo !== 1000
        ? agent.elo
        : agent.glicko.rating;
    return conservativeRating({ ...agent.glicko, rating });
  }

  public updateAgentGlicko(
    agent: PBTAgentState,
    matches: ReadonlyArray<Glicko2Match>,
  ): Glicko2Rating {
    const next = updateGlicko2(agent.glicko, matches);
    agent.glicko = next;
    agent.elo = Math.round(next.rating);
    if (agent.elo > agent.bestElo) {
      agent.bestElo = agent.elo;
    }
    return next;
  }

  public getBestAgent(): PBTAgentState {
    let best = this.agents[0];
    let bestScore = this.getAgentRankScore(best);
    for (let i = 1; i < this.agents.length; i++) {
      const score = this.getAgentRankScore(this.agents[i]);
      if (score > bestScore) {
        best = this.agents[i];
        bestScore = score;
      }
    }
    return best;
  }

  public getWorstAgent(): PBTAgentState {
    let worst = this.agents[0];
    let worstScore = this.getAgentRankScore(worst);
    for (let i = 1; i < this.agents.length; i++) {
      const score = this.getAgentRankScore(this.agents[i]);
      if (score < worstScore) {
        worst = this.agents[i];
        worstScore = score;
      }
    }
    return worst;
  }

  public recordMatchOutcome(
    agent: PBTAgentState,
    opponentKey: string,
    score: number,
  ): void {
    const prev = agent.winRateVs[opponentKey] ?? 0.5;
    agent.winRateVs[opponentKey] = 0.8 * prev + 0.2 * clamp(score, 0, 1);
  }

  /**
   * Selects a diverse opponent pool for `agent` using Prioritized Fictitious Self-Play (PFSP):
   * weight(opp) = (1 - winRate(agent, opp))^2 + 0.15.
   * Mixes fixed held-out anchor bots, Hall-of-Fame checkpoints, and sibling PBT peers.
   */
  public selectPFSPOpponents(
    agent: PBTAgentState,
    proprioRms: RunningMeanStd,
    contextRms: RunningMeanStd,
    count: number,
    generation: number,
    singleAgentStage1 = false,
  ): RL2OpponentSpec[] {
    interface Candidate {
      key: string;
      spec: RL2OpponentSpec;
    }

    const pool: Candidate[] = [];
    const bots: HeldOutBotId[] = ['passive', 'aggressive', 'defensive'];
    for (let b = 0; b < bots.length; b++) {
      const botId = bots[b];
      const key = `bot:${botId}`;
      pool.push({
        key,
        spec: {
          kind: 'held_out',
          botId,
          seed: 7100 + generation * 19 + b * 31,
          label:
            botId === 'passive'
              ? 'Passive Bot'
              : botId === 'aggressive'
                ? 'Aggressive Bot'
                : 'Defensive Bot',
          elo: HELD_OUT_ELOS[botId],
          pfspKey: key,
        },
      });
    }

    // Add PBT sibling peers only when P > 1, generation >= 1, and NOT in Stage-1 single-agent focus
    // (before Stage-1 auto-fork, sibling slots hold untrained random weights that would distort training & ratings).
    if (
      this.agents.length > 1 &&
      generation >= 1 &&
      !(singleAgentStage1 && !this.stage1Forked)
    ) {
      for (const peer of this.agents) {
        if (peer.id === agent.id) continue;
        const peerNet = new RL2ActorCritic(DEFAULT_RL2_ARCH, 1, peer.params);
        const key = `pbt:${peer.id}`;
        pool.push({
          key,
          spec: {
            kind: 'rl2',
            policyJson: peerNet.toJSON(proprioRms, contextRms, {
              label: peer.label,
              generation,
              elo: Math.round(peer.elo),
              morphology: cloneMorphology(peer.morphology),
              morphGenes: [...peer.morphGenes],
            }),
            label: peer.label,
            elo: Math.round(peer.elo),
            pfspKey: key,
            morphology: cloneMorphology(peer.morphology),
          },
        });
      }
    }

    // Add top & recent Hall-of-Fame entries
    if (this.hof.length > 0) {
      const topHof = this.hof.slice(-6);
      for (const h of topHof) {
        const key = `hof:${h.id}`;
        pool.push({
          key,
          spec: {
            kind: 'rl2',
            policyJson: h.policyJson,
            label: `HoF G${h.generation}`,
            elo: h.elo,
            pfspKey: key,
            morphology: h.policyJson.metadata?.morphology
              ? cloneMorphology(h.policyJson.metadata.morphology)
              : undefined,
          },
        });
      }
    }

    // Compute PFSP weights = (1 - winRate)^2 + 0.15
    const weights: number[] = pool.map((c) => {
      const wr = agent.winRateVs[c.key] ?? 0.5;
      const pfsp = (1 - wr) * (1 - wr) + 0.15;
      // Slightly boost scripted anchors during early warm-start (< gen 2)
      if (generation < 2 && c.key.startsWith('bot:')) {
        return pfsp * 1.4;
      }
      return pfsp;
    });

    const totalW = weights.reduce((acc, w) => acc + w, 0);
    const chosen: RL2OpponentSpec[] = [];

    for (let k = 0; k < count; k++) {
      let r = this.rng.next() * totalW;
      let picked = pool[0].spec;
      for (let i = 0; i < pool.length; i++) {
        r -= weights[i];
        if (r <= 0) {
          picked = pool[i].spec;
          break;
        }
      }
      chosen.push(picked);
    }

    return chosen;
  }

  public addHoFSnapshot(entry: RL2HoFEntry, maxEntries = 18): void {
    this.hof.push(entry);
    if (this.hof.length <= maxEntries) return;
    // Keep top 6 by Elo and most recent entries
    const protectedIds = new Set<string>();
    const byElo = [...this.hof].sort((a, b) => b.elo - a.elo);
    for (let i = 0; i < Math.min(6, byElo.length); i++) {
      protectedIds.add(byElo[i].id);
    }
    const idx = this.hof.findIndex((h) => !protectedIds.has(h.id));
    if (idx >= 0) this.hof.splice(idx, 1);
    else this.hof.shift();
  }

  private perturbHyperparams(src: PBTHyperparams): PBTHyperparams {
    const jitter = () => (this.rng.next() < 0.5 ? 0.8 : 1.25);
    return {
      learningRate: clamp(src.learningRate * jitter(), 5e-5, 1.5e-3),
      entropyCoef: clamp(src.entropyCoef * jitter(), 0.001, 0.03),
      clipEps: clamp(src.clipEps * (this.rng.next() < 0.5 ? 0.9 : 1.1), 0.1, 0.3),
      klTarget: clamp(src.klTarget * jitter(), 0.006, 0.035),
    };
  }

  /**
   * Periodic PBT exploit/explore step (every `exploitInterval = 8` global iterations).
   * Replaces the lowest-Elo member with a clone of the top-Elo member + perturbed hyperparameters,
   * optional 6D budget-enforced morphology mutation (`coEvolveMorphology`), and optional 2-iteration
   * `Enc-only` warm-up.
   */
  public maybeExploitAndExplore(
    globalIteration: number,
    enableEncOnlyWarmup = true,
    coEvolveMorphology = false,
  ): PBTExploitEvent | null {
    if (this.agents.length < 2) return null;
    if (globalIteration <= 0 || globalIteration % this.exploitInterval !== 0) {
      return null;
    }

    const best = this.getBestAgent();
    const worst = this.getWorstAgent();
    if (best.id === worst.id) return null;

    const replacedElo = worst.elo;
    const sourceConservative = Math.round(this.getAgentRankScore(best));
    const replacedConservative = Math.round(this.getAgentRankScore(worst));
    const srcRating =
      best.glicko.rating === 1000 && best.elo !== 1000
        ? best.elo
        : best.glicko.rating;

    worst.params.set(best.params);
    worst.glicko = createDefaultGlicko2(
      srcRating - 5,
      Math.min(350, Math.max(best.glicko.rd + 15, 90)),
      best.glicko.volatility,
      best.glicko.matchesPlayed,
    );
    worst.elo = Math.round(worst.glicko.rating);
    worst.klCoef = best.klCoef;
    worst.hyperparams = this.perturbHyperparams(best.hyperparams);
    worst.freezeWarmupRemaining = enableEncOnlyWarmup ? 2 : 0;

    let newMorphology: MorphologyProfile | undefined;
    if (coEvolveMorphology) {
      const mutatedGenes = mutateMorphologyGenes(
        best.morphGenes,
        0.12,
        () => this.rng.nextGaussian(),
      );
      worst.morphGenes = mutatedGenes;
      worst.morphology = decodeMorphologyFromGenes(mutatedGenes, true);
      newMorphology = cloneMorphology(worst.morphology);
    }

    const ev: PBTExploitEvent = {
      iteration: globalIteration,
      replacedAgentId: worst.id,
      sourceAgentId: best.id,
      sourceElo: Math.round(srcRating),
      replacedElo: Math.round(replacedElo),
      sourceConservativeRating: sourceConservative,
      replacedConservativeRating: replacedConservative,
      newLr: worst.hyperparams.learningRate,
      newEntropy: worst.hyperparams.entropyCoef,
      newMorphology,
    };
    this.lastExploitEvent = ev;
    return ev;
  }

  /**
   * Preserves an immutable copy of the peak-Elo Champion weights whenever a new Elo high is reached.
   */
  public recordPeakChampion(agent: PBTAgentState, iteration: number): boolean {
    if (!this.peakChampionParams || agent.elo > this.peakChampionElo) {
      this.peakChampionParams = new Float32Array(agent.params);
      this.peakChampionElo = agent.elo;
      this.peakChampionIteration = iteration;
      this.peakChampionMorphology = cloneMorphology(agent.morphology);
      return true;
    }
    return false;
  }

  /**
   * Restores an agent's weights from the preserved peak-Elo Champion snapshot,
   * optionally nudges LR/KL (when AutoCurriculum isn't already scaling them),
   * widens Glicko-2 RD slightly so the restored weights re-evaluate cleanly,
   * and schedules a brief frozen-motor value-critic warm-up.
   */
  public restoreAgentFromPeakChampion(
    agent: PBTAgentState,
    criticWarmupIters = 2,
    mutateHyperparams = true,
  ): boolean {
    if (!this.peakChampionParams || this.peakChampionParams.length !== agent.params.length) {
      return false;
    }
    agent.params.set(this.peakChampionParams);
    if (mutateHyperparams) {
      agent.hyperparams.learningRate = clamp(
        agent.hyperparams.learningRate * 0.8,
        1e-4,
        1.5e-3,
      );
      agent.hyperparams.klTarget = clamp(
        agent.hyperparams.klTarget * 0.8,
        0.008,
        0.035,
      );
    }
    // Widen RD modestly since weights jumped back to an earlier checkpoint
    agent.glicko = {
      ...agent.glicko,
      rd: Math.min(140, Math.max(agent.glicko.rd, 95)),
    };
    agent.freezeWarmupRemaining = Math.max(
      agent.freezeWarmupRemaining,
      Math.max(1, criticWarmupIters),
    );
    return true;
  }

  /**
   * Returns peak-Elo Champion weights if they meaningfully exceed the current active best agent,
   * ensuring exported checkpoints never degrade from late-training drift.
   */
  public getChampionParamsForExport(): {
    params: Float32Array;
    elo: number;
    morphology: MorphologyProfile;
    label: string;
  } {
    const best = this.getBestAgent();
    if (this.peakChampionParams && this.peakChampionElo > best.elo + 15) {
      return {
        params: this.peakChampionParams,
        elo: this.peakChampionElo,
        morphology: cloneMorphology(this.peakChampionMorphology ?? best.morphology),
        label: `Peak G${this.peakChampionIteration}`,
      };
    }
    return {
      params: best.params,
      elo: best.elo,
      morphology: cloneMorphology(best.morphology),
      label: best.label,
    };
  }

  public toJSON(): PBTManagerJSON {
    return {
      populationSize: this.populationSize,
      exploitInterval: this.exploitInterval,
      activeCursor: this.activeCursor,
      stage1Forked: this.stage1Forked,
      agents: this.agents.map((a) => ({
        id: a.id,
        label: a.label,
        weights: Array.from(a.params),
        elo: Math.round(a.elo),
        bestElo: Math.round(a.bestElo),
        glicko: { ...a.glicko },
        iterations: a.iterations,
        klCoef: a.klCoef,
        hyperparams: { ...a.hyperparams },
        freezeWarmupRemaining: a.freezeWarmupRemaining,
        winRateVs: { ...a.winRateVs },
        morphGenes: [...a.morphGenes],
        morphology: cloneMorphology(a.morphology),
      })),
      hof: this.hof.slice(-16),
    };
  }

  public static fromJSON(json: PBTManagerJSON, seed = 2025): PBTManager {
    const mgr = new PBTManager(
      json.populationSize,
      seed,
      json.exploitInterval ?? 8,
    );
    mgr.activeCursor = json.activeCursor ?? 0;
    mgr.stage1Forked = Boolean(json.stage1Forked);
    if (Array.isArray(json.agents) && json.agents.length > 0) {
      mgr.agents = json.agents.map((sa, idx) => {
        const morph = sa.morphology
          ? cloneMorphology(sa.morphology)
          : cloneMorphology(DEFAULT_MORPHOLOGY);
        const genes =
          Array.isArray(sa.morphGenes) && sa.morphGenes.length === 6
            ? [...sa.morphGenes]
            : encodeMorphologyToGenes(morph);
        const glicko = ensureGlicko2(sa.glicko, sa.elo, sa.iterations ?? 0);
        return {
          id: sa.id ?? idx,
          label: sa.label ?? `PBT-${idx + 1}`,
          params: new Float32Array(sa.weights),
          elo: Math.round(glicko.rating),
          bestElo: sa.bestElo ?? Math.round(glicko.rating),
          glicko,
          iterations: sa.iterations ?? 0,
          klCoef: sa.klCoef ?? 0.2,
          hyperparams: { ...sa.hyperparams },
          freezeWarmupRemaining: sa.freezeWarmupRemaining ?? 0,
          winRateVs: { ...(sa.winRateVs ?? {}) },
          morphGenes: genes,
          morphology: morph,
        };
      });
      mgr.populationSize = mgr.agents.length;
    }
    if (Array.isArray(json.hof)) {
      mgr.hof = json.hof.slice(-16);
    }
    return mgr;
  }
}
