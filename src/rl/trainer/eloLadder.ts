// Adaptive Climbing League Elo Ladder & Stratified Hall-of-Fame Management
// Combines fixed scripted anchors (to prevent rating drift) with rated Hall-of-Fame
// neural milestones and Co-Evolution rivals so Elo climbs authentically past 1300 -> 2500+.

import { clamp } from '../../sim/math';
import type { HeldOutBotId } from '../policyController';
import type { HallOfFameEntry, OpponentDescriptor } from './types';

export const HELD_OUT_ELOS: Record<HeldOutBotId, number> = {
  passive: 900,
  aggressive: 1080,
  defensive: 1160,
};

export const ELO_MIN = 750;
export const ELO_MAX = 3200;

export interface EloMatchPlan {
  opponent: OpponentDescriptor;
  opponentElo: number;
  weight: number;
  kind: 'anchor' | 'hof' | 'co_evo_rival';
}

export interface EloMatchOutcome {
  opponentElo: number;
  actualScore: number; // 0..1
  weight: number;
}

export interface BoutScoreInput {
  win: number;
  loss: number;
  doubleHit: number;
  damageDealt: number;
  damageTaken: number;
}

/**
 * Converts a single bout's telemetry into a smooth Elo actual score in [0, 1].
 * Decisive wins = 1.0, decisive losses = 0.0, double hits = 0.35,
 * and timeout decisions scale smoothly with damage differential.
 */
export function computeBoutActualScore(r: BoutScoreInput): number {
  if (r.win > 0.5) return 1.0;
  if (r.loss > 0.5) return 0.0;
  if (r.doubleHit > 0.5) return 0.35;
  const dmgDiff = r.damageDealt - r.damageTaken;
  if (Math.abs(dmgDiff) < 2) return 0.5;
  return clamp(0.5 + dmgDiff / 90, 0.2, 0.85);
}

/**
 * Computes the updated Elo rating from a batch of weighted ladder matches.
 * Uses standard logistic expected score E = 1 / (1 + 10^((R_opp - R_self)/400)).
 */
export function computeUpdatedElo(
  currentElo: number,
  outcomes: EloMatchOutcome[],
  minElo = ELO_MIN,
  maxElo = ELO_MAX,
): number {
  if (outcomes.length === 0) return currentElo;

  let weightedDelta = 0;
  let weightSum = 0;

  for (const m of outcomes) {
    const expected = 1 / (1 + Math.pow(10, (m.opponentElo - currentElo) / 400));
    weightedDelta += m.weight * (m.actualScore - expected);
    weightSum += m.weight;
  }

  if (weightSum <= 0) return currentElo;

  // Base K-factor scales cleanly with average match weight
  const kBase = 28;
  const delta = kBase * (weightedDelta / weightSum);
  return clamp(currentElo + delta, minElo, maxElo);
}

/**
 * Builds an adaptive 3-match Elo ladder card for the current generation:
 * - Warm-start / early Elo (< 1100 or fewer than 2 HoF entries): benchmarks against all 3 scripted anchors.
 * - Climbing League (>= 1100 & HoF available):
 *    1) 1 Anchor Check (Defensive 1160 or Aggressive 1080) with lower weight (0.55) to prevent drift without capping Elo.
 *    2) Top-rated Hall-of-Fame ladder milestone (weight 1.35) — beating past champions drives Elo upward!
 *    3) Peer / Rival match (weight 1.25): in Co-Evo mode, faces the opposing species' live champion;
 *       in single-species mode, faces a nearby-Elo HoF snapshot (or second-best HoF milestone).
 */
export function selectEloLadderMatches(params: {
  speciesElo: number;
  generation: number;
  side: 'red' | 'blue';
  ownHof: HallOfFameEntry[];
  oppLiveWeights?: Float32Array;
  oppLiveElo?: number;
  oppHof?: HallOfFameEntry[];
  coEvolutionEnabled: boolean;
  rngNext: () => number;
}): EloMatchPlan[] {
  const {
    speciesElo,
    generation,
    side,
    ownHof,
    oppLiveWeights,
    oppLiveElo,
    oppHof,
    coEvolutionEnabled,
    rngNext,
  } = params;

  const anchorSeedBase = (side === 'red' ? 9100 : 9400) + generation * 11;
  const neuralPool =
    coEvolutionEnabled && oppHof && oppHof.length > 0 ? oppHof : ownHof;

  // Early warm-start phase: establish solid calibration against the 3 fixed scripted bots
  if (!coEvolutionEnabled && (speciesElo < 1100 || neuralPool.length < 2)) {
    const bots: HeldOutBotId[] = ['passive', 'aggressive', 'defensive'];
    return bots.map((botId, b) => ({
      opponent: { kind: 'held_out', botId, seed: anchorSeedBase + b },
      opponentElo: HELD_OUT_ELOS[botId],
      weight: 0.9,
      kind: 'anchor',
    }));
  }

  const matches: EloMatchPlan[] = [];

  // Match 1: Rotating high-tier scripted anchor check (keeps ladder grounded, reduced weight above 1250)
  const anchorBot: HeldOutBotId =
    speciesElo < 1020
      ? 'passive'
      : generation % 2 === 0
        ? 'defensive'
        : 'aggressive';
  const anchorWeight = speciesElo >= 1280 ? 0.35 : 0.6;
  matches.push({
    opponent: { kind: 'held_out', botId: anchorBot, seed: anchorSeedBase },
    opponentElo: HELD_OUT_ELOS[anchorBot],
    weight: anchorWeight,
    kind: 'anchor',
  });

  // Sort neural HoF pool descending by rated Elo
  const sortedHof = [...neuralPool].sort(
    (a, b) => b.elo - a.elo || b.generation - a.generation,
  );
  const oppLabelPrefix =
    coEvolutionEnabled ? (side === 'red' ? 'Blue' : 'Red') : 'HoF';

  // Match 2: Peak Rated HoF Ladder Gatekeeper
  const topMilestone = sortedHof[0];
  if (topMilestone) {
    matches.push({
      opponent: {
        kind: 'neural',
        weights: new Float32Array(topMilestone.weights),
        label: `${oppLabelPrefix} Peak G${topMilestone.generation} (${topMilestone.elo})`,
      },
      opponentElo: topMilestone.elo,
      weight: 1.35,
      kind: 'hof',
    });
  }

  // Match 3: Co-Evolution Live Rival OR Closest-Elo HoF Peer
  if (coEvolutionEnabled && oppLiveWeights && oppLiveElo !== undefined) {
    matches.push({
      opponent: {
        kind: 'neural',
        weights: new Float32Array(oppLiveWeights),
        label: `${oppLabelPrefix} Live G${Math.max(0, generation - 1)} (${Math.round(oppLiveElo)})`,
      },
      opponentElo: Math.round(oppLiveElo),
      weight: 1.35,
      kind: 'co_evo_rival',
    });
  } else if (sortedHof.length >= 2) {
    // Pick a strong peer near current Elo (preferring entries different from topMilestone)
    const candidates = sortedHof.slice(1);
    candidates.sort(
      (a, b) =>
        Math.abs(a.elo - speciesElo) - Math.abs(b.elo - speciesElo) ||
        b.generation - a.generation,
    );
    const pickIdx =
      candidates.length > 1 && rngNext() < 0.35
        ? Math.min(candidates.length - 1, 1 + Math.floor(rngNext() * Math.min(3, candidates.length - 1)))
        : 0;
    const peer = candidates[pickIdx];
    matches.push({
      opponent: {
        kind: 'neural',
        weights: new Float32Array(peer.weights),
        label: `${oppLabelPrefix} G${peer.generation} (${peer.elo})`,
      },
      opponentElo: peer.elo,
      weight: 1.25,
      kind: 'hof',
    });
  } else {
    // Fallback if only 1 HoF entry exists: second scripted anchor
    const fallbackBot: HeldOutBotId =
      anchorBot === 'defensive' ? 'aggressive' : 'defensive';
    matches.push({
      opponent: { kind: 'held_out', botId: fallbackBot, seed: anchorSeedBase + 2 },
      opponentElo: HELD_OUT_ELOS[fallbackBot],
      weight: 0.85,
      kind: 'anchor',
    });
  }

  return matches;
}

/**
 * Stratified Hall-of-Fame insertion:
 * Retains both top-Elo ladder milestones (so strong historical rungs are never forgotten)
 * and recent checkpoints for self-play diversity.
 */
export function insertStratifiedHoFSnapshot(
  hof: HallOfFameEntry[],
  entry: HallOfFameEntry,
  maxEntries = 20,
): void {
  hof.push(entry);
  if (hof.length <= maxEntries) return;

  // Protect: top 6 highest-Elo ladder milestones + 6 most recent snapshots
  const protectedIds = new Set<string>();
  const byElo = [...hof].sort((a, b) => b.elo - a.elo || b.generation - a.generation);
  for (let i = 0; i < Math.min(6, byElo.length); i++) {
    protectedIds.add(byElo[i].id);
  }
  const byGen = [...hof].sort((a, b) => b.generation - a.generation);
  for (let i = 0; i < Math.min(6, byGen.length); i++) {
    protectedIds.add(byGen[i].id);
  }

  // Evict the oldest unprotected entry (preferring lowest-Elo among unprotected)
  let evictIdx = -1;
  let lowestScore = Infinity;
  for (let i = 0; i < hof.length; i++) {
    if (protectedIds.has(hof[i].id)) continue;
    const score = hof[i].elo + hof[i].generation * 0.25;
    if (score < lowestScore) {
      lowestScore = score;
      evictIdx = i;
    }
  }

  if (evictIdx >= 0) {
    hof.splice(evictIdx, 1);
  } else {
    hof.shift();
  }
}
