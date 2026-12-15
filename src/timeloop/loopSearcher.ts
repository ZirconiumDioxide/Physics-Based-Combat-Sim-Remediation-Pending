// Milestone 4.6: Parallel "Burn N Loops" Search, AdA Multi-Loop In-Context Runner,
// Failed Loop Ghost Archive Curator & Diegetic Enemy Tell Discovery
// 100% headless TypeScript (zero React/DOM/Three.js imports)

import { DEFAULT_RL2_ARCH, RL2ActorCritic, type RL2PolicyJSON } from '../rl/v2/network';
import { RL2PolicyController } from '../rl/v2/policyController';
import { clamp } from '../sim/math';
import type { AgentController } from '../sim/types';
import type { CombatWorld } from '../sim/world';
import { getEncounterConfig, resolveEncounterSim } from './encounters';
import { createEncounterWorld, isWorldCompatibleWithPlan, runSingleLoop } from './loopRunner';
import {
  type AdAInContextResult,
  cloneTimelinePlan,
  computeMentalStrain,
  createInitialEnemyTells,
  type CueType,
  type EncounterCharacterOverrides,
  type EncounterConfig,
  type EnemyTellState,
  LATENT_BIAS_KNOT_COUNT,
  LATENT_BIAS_KNOT_DIMS,
  LATENT_BIAS_TOTAL_LEN,
  type LoopCandidateSummary,
  type LoopResult,
  type LoopSearchResult,
  type TimelineCue,
  type TimelinePlan,
} from './types';

/** Deterministic mulberry32 PRNG returning floats in [0, 1) */
export function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const EXPLORATORY_CUE_POOL: readonly CueType[] = [
  'SIDESTEP_LEFT',
  'SIDESTEP_RIGHT',
  'DUCK_EVADE',
  'FEINT_BAIT',
  'COMMIT_STRIKE',
  'DEFENSIVE_GUARD',
  'SHOVE_PROP',
  'BLUFF_INTIMIDATE',
];

function smoothLatentKnots(knots: Float32Array): Float32Array {
  const out = new Float32Array(knots.length);
  for (let k = 0; k < LATENT_BIAS_KNOT_COUNT; k++) {
    const prevK = Math.max(0, k - 1);
    const nextK = Math.min(LATENT_BIAS_KNOT_COUNT - 1, k + 1);
    for (let d = 0; d < LATENT_BIAS_KNOT_DIMS; d++) {
      const vPrev = knots[prevK * LATENT_BIAS_KNOT_DIMS + d];
      const vCur = knots[k * LATENT_BIAS_KNOT_DIMS + d];
      const vNext = knots[nextK * LATENT_BIAS_KNOT_DIMS + d];
      out[k * LATENT_BIAS_KNOT_DIMS + d] = clamp(
        0.25 * vPrev + 0.5 * vCur + 0.25 * vNext,
        -0.85,
        0.85,
      );
    }
  }
  return out;
}

/**
 * Generates candidate TimelinePlan #`candidateIndex` from `basePlan`.
 * - Candidate 0 is ALWAYS an exact clone of `basePlan` (baseline preservation).
 * - Candidates >= 1 strictly lock `(seed, encounterId, maxDuration, physicsProfile,
 *   lockTime, lockedPrefixActions)` and perturb ONLY post-`lockTime` cues and
 *   low-frequency smooth `latentBiasKnots`.
 */
export function perturbTimelinePlan(
  basePlan: TimelinePlan,
  rng: () => number,
  candidateIndex: number,
): TimelinePlan {
  const next = cloneTimelinePlan(basePlan);
  if (candidateIndex === 0) return next;

  const lockT = Math.max(0, basePlan.lockTime);
  const maxT = Math.max(lockT + 0.3, basePlan.maxDuration);

  // 1. Perturb existing post-lock cues (timings ±0.25s, intensities ±0.25)
  const postLockCues: TimelineCue[] = [];
  const preLockCues: TimelineCue[] = [];
  for (const cue of next.cues) {
    if (cue.startTime < lockT - 1e-6) {
      preLockCues.push(cue);
      continue;
    }
    const timeJitter = (rng() * 2 - 1) * 0.25;
    const durJitter = (rng() * 2 - 1) * 0.14;
    const intJitter = (rng() * 2 - 1) * 0.25;

    const newDuration = clamp(cue.duration + durJitter, 0.25, 1.8);
    const maxStart = Math.max(lockT, maxT - Math.min(0.25, newDuration));
    const newStart = clamp(cue.startTime + timeJitter, lockT, maxStart);
    const newIntensity = clamp(cue.intensity + intJitter, 0.25, 1.0);

    postLockCues.push({
      ...cue,
      startTime: newStart,
      duration: newDuration,
      intensity: newIntensity,
    });
  }

  // 2. Optionally inject 1 smooth tactical exploratory cue strictly after lockTime
  if (postLockCues.length < 3 && (postLockCues.length === 0 || rng() < 0.65)) {
    const cueType =
      EXPLORATORY_CUE_POOL[Math.floor(rng() * EXPLORATORY_CUE_POOL.length)];
    const span = Math.max(0.2, maxT - lockT - 0.55);
    const startTime = lockT + rng() * span;
    const duration = 0.45 + rng() * 0.65;
    const intensity = 0.55 + rng() * 0.45;
    postLockCues.push({
      id: `auto-cue-${candidateIndex}-${Math.floor(rng() * 1e6)}`,
      startTime,
      duration,
      type: cueType,
      intensity,
    });
  }

  next.cues = [...preLockCues, ...postLockCues].sort(
    (a, b) => a.startTime - b.startTime,
  );

  // 3. Perturb 8 low-frequency smooth latent bias knots over [lockTime, maxDuration]
  const rawKnots = basePlan.latentBiasKnots
    ? new Float32Array(basePlan.latentBiasKnots)
    : new Float32Array(LATENT_BIAS_TOTAL_LEN);
  const sigma = basePlan.latentBiasKnots ? 0.32 : 0.48;
  for (let i = 0; i < LATENT_BIAS_TOTAL_LEN; i++) {
    rawKnots[i] = clamp(rawKnots[i] + (rng() * 2 - 1) * sigma, -0.9, 0.9);
  }
  next.latentBiasKnots = smoothLatentKnots(rawKnots);

  return next;
}

function appendUniqueNote(notes: string[], note: string, maxNotes = 8): void {
  if (!note || notes.includes(note) || notes.length >= maxNotes) return;
  notes.push(note);
}

/**
 * Updates diegetic EnemyTellState progression from one completed LoopResult:
 * - >= 1 death/clash unlocks `revealedMorphologyTraits` & `revealedConflictLevel`
 *   plus concrete observed behavioral notes.
 * - >= 3 deaths/clashes unlocks `revealedNeuralMind`.
 */
export function updateEnemyTells(
  prevTells: Record<string, EnemyTellState> | undefined,
  encounter: EncounterConfig,
  result: LoopResult,
): Record<string, EnemyTellState> {
  const base = createInitialEnemyTells(encounter);
  const next: Record<string, EnemyTellState> = {};

  for (const [id, initTell] of Object.entries(base)) {
    const existing = prevTells?.[id];
    next[id] = existing
      ? {
          ...existing,
          observedNotes: [...existing.observedNotes],
        }
      : initTell;
  }

  const protagId = encounter.protagonistId;
  const enemyBlueprints = new Map(
    encounter.fighters
      .filter((f) => f.role === 'enemy')
      .map((f) => [f.id, f]),
  );

  // Track which enemies directly damaged or killed the protagonist, plus event tells
  const enemiesWhoDamagedProtag = new Set<string>();
  const disarmedEnemies = new Set<string>();

  for (const ev of result.events) {
    if (ev.defender === protagId && enemyBlueprints.has(ev.attacker) && ev.damage > 0) {
      enemiesWhoDamagedProtag.add(ev.attacker);
    }
    if (ev.type === 'DISARM' && enemyBlueprints.has(ev.defender)) {
      disarmedEnemies.add(ev.defender);
    }
  }

  for (const [enemyId, bp] of enemyBlueprints.entries()) {
    const tell = next[enemyId];
    if (!tell) continue;

    // Every loop in this encounter counts as an observed encounter/clash with active enemies
    tell.encountersWithEnemy += 1;

    // Credit deathsToEnemy if protagonist died/yielded and this enemy contributed
    if (!result.survived) {
      const namedInCause = Boolean(
        result.deathCause &&
          result.deathCause.toLowerCase().includes(bp.name.toLowerCase()),
      );
      if (
        namedInCause ||
        enemiesWhoDamagedProtag.has(enemyId) ||
        enemyBlueprints.size === 1
      ) {
        tell.deathsToEnemy += 1;
      }
    }

    // Extract concrete event-grounded observed notes
    for (const ev of result.events) {
      if (ev.attacker === enemyId) {
        if (ev.type === 'SURRENDER_EXECUTED') {
          appendUniqueNote(tell.observedNotes, 'Executed yielded target');
        } else if (ev.type === 'FRIENDLY_FIRE') {
          appendUniqueNote(tell.observedNotes, 'Swings wildly into allies (friendly fire)');
        } else if (ev.type === 'FRACTURE') {
          appendUniqueNote(tell.observedNotes, 'Bone-breaking impact force');
        } else if (ev.type === 'BLEED_START' || ev.type === 'CRITICAL_BLEED') {
          appendUniqueNote(tell.observedNotes, 'Inflicts severe bleeding wounds');
        } else if (ev.type === 'DISARM') {
          appendUniqueNote(tell.observedNotes, 'High-leverage disarm bind');
        }
      }
      if (ev.defender === enemyId) {
        if (ev.type === 'TRIPPED') {
          appendUniqueNote(tell.observedNotes, 'Tripped on cobblestone');
        } else if (ev.type === 'YIELD' || ev.type === 'SURRENDER_ACCEPTED') {
          appendUniqueNote(
            tell.observedNotes,
            disarmedEnemies.has(enemyId)
              ? 'Yielded after disarm'
              : 'Yielded under pressure',
          );
        } else if (ev.type === 'ESCALATION') {
          appendUniqueNote(tell.observedNotes, 'Escalated aggression when hurt');
        }
      }
    }

    // Progressive unlock thresholds
    const totalClashes = Math.max(tell.encountersWithEnemy, tell.deathsToEnemy);
    if (totalClashes >= 1) {
      tell.revealedMorphologyTraits = true;
      tell.revealedConflictLevel = true;

      // Add crisp trait/mindset note so tells always teach something actionable on Loop 1+
      if (bp.conflictLevel === 'no_quarter') {
        appendUniqueNote(tell.observedNotes, 'Refuses surrender (No Quarter)');
      } else if (bp.conflictLevel === 'bloodlust') {
        appendUniqueNote(tell.observedNotes, 'Reckless bloodlust — never yields');
      } else if (bp.conflictLevel === 'social_fight') {
        appendUniqueNote(tell.observedNotes, 'Hesitant fighter — can be forced to yield');
      } else if (bp.conflictLevel === 'submission') {
        appendUniqueNote(tell.observedNotes, 'Prefers submission over killing');
      }

      if (bp.morphologyPreset === 'ogre') {
        appendUniqueNote(tell.observedNotes, '230 kg armored frame · slow 220 ms windup');
      } else if (bp.morphologyPreset === 'tall_outfighter') {
        appendUniqueNote(tell.observedNotes, 'Long-limbed reach advantage');
      } else if (bp.morphologyPreset === 'stocky_brawler') {
        appendUniqueNote(tell.observedNotes, 'Dense low-center frame · heavy bind');
      }
    }

    if (totalClashes >= 3) {
      tell.revealedNeuralMind = true;
    }
  }

  return next;
}

/**
 * Curates up to `maxGhosts` (default 6) diverse failed loops spread across distinct
 * death/timeout timestamps so Prompt 7's Ghost Montage visualizes varied failed paths.
 */
export function updateGhostArchive(
  prevArchive: LoopResult[],
  newResults: LoopResult[],
  maxGhosts = 6,
): LoopResult[] {
  const failedPool: LoopResult[] = [];
  for (const r of [...prevArchive, ...newResults]) {
    if (!r.victory && r.ghostFrames.length > 0) {
      failedPool.push(r);
    }
  }
  if (failedPool.length === 0) return [];

  // Prioritize actual deaths (!survived), then spread evenly across deathTime/duration
  failedPool.sort((a, b) => {
    const aDead = a.survived ? 1 : 0;
    const bDead = b.survived ? 1 : 0;
    if (aDead !== bDead) return aDead - bDead;
    const aT = a.deathTime ?? a.duration;
    const bT = b.deathTime ?? b.duration;
    return aT - bT;
  });

  // Deduplicate near-identical timestamp & score entries
  const deduped: LoopResult[] = [];
  for (const cand of failedPool) {
    const t = cand.deathTime ?? cand.duration;
    const duplicate = deduped.some(
      (existing) =>
        Math.abs((existing.deathTime ?? existing.duration) - t) < 0.12 &&
        Math.abs(existing.loopScore - cand.loopScore) < 1.5,
    );
    if (!duplicate) {
      deduped.push(cand);
    }
  }

  if (deduped.length <= maxGhosts) {
    return deduped;
  }

  // Pick evenly spaced indices across the sorted timestamp range for maximum visual diversity
  const selected: LoopResult[] = [];
  for (let i = 0; i < maxGhosts; i++) {
    const idx = Math.round((i * (deduped.length - 1)) / Math.max(1, maxGhosts - 1));
    selected.push(deduped[idx]);
  }
  return selected;
}

export function summarizeLoopCandidate(
  candidateIndex: number,
  result: LoopResult,
): LoopCandidateSummary {
  return {
    candidateIndex,
    loopScore: result.loopScore,
    survived: result.survived,
    victory: result.victory,
    duration: result.duration,
    enemiesNeutralized: result.enemiesNeutralized,
    enemiesYielded: result.enemiesYielded,
    friendlyFireHits: result.friendlyFireHits,
    enemyTrips: result.enemyTrips,
    damageTaken: result.damageTaken,
    deathTime: result.deathTime,
    deathCause: result.deathCause,
  };
}

export interface SearchLoopsOptions {
  encounter: EncounterConfig | string;
  activePlan: TimelinePlan;
  /** Number of candidate loops to burn (default 24) */
  numCandidates?: number;
  /** Starting loop counter for numbering returned LoopResults */
  startLoopNumber?: number;
  /** Seed for candidate perturbation PRNG */
  searchSeed?: number;
  /** Existing ghost archive & enemy tells to update incrementally */
  prevGhostArchive?: LoopResult[];
  prevEnemyTells?: Record<string, EnemyTellState>;
  /** Diegetic mental strain configuration */
  enableMentalStrain?: boolean;
  priorDeaths?: number;
  /** Optional CharacterProfile overrides */
  characterOverrides?: EncounterCharacterOverrides;
  /** Optional reusable CombatWorld (for sync search) */
  world?: CombatWorld;
  /** Optional persistent protagonist base controller */
  protagonistBaseController?: AgentController;
  /** Number of Web Workers for searchLoopsParallel (default 4) */
  workerCount?: number;
}

/**
 * Synchronous / Node-safe "Burn N Loops" search reusing a single leak-free CombatWorld.
 * Candidate 0 is always `activePlan` verbatim so `bestLoop.loopScore >= loop1.loopScore`
 * is strictly guaranteed.
 */
export async function searchLoopsSync(
  options: SearchLoopsOptions,
): Promise<LoopSearchResult> {
  const startWall = performance.now();
  const encounter =
    typeof options.encounter === 'string'
      ? getEncounterConfig(options.encounter)
      : options.encounter;
  const numCandidates = Math.max(1, Math.round(options.numCandidates ?? 24));
  const startLoopNum = options.startLoopNumber ?? 1;
  const rng = createMulberry32(
    options.searchSeed ?? ((options.activePlan.seed * 2654435761 + startLoopNum * 97) >>> 0),
  );

  const candidatePlans: TimelinePlan[] = [];
  for (let i = 0; i < numCandidates; i++) {
    candidatePlans.push(perturbTimelinePlan(options.activePlan, rng, i));
  }

  const resolved = resolveEncounterSim(encounter, options.characterOverrides);
  let world = options.world;
  let ownsWorld = false;
  if (!world || !isWorldCompatibleWithPlan(world, options.activePlan)) {
    world = await createEncounterWorld(resolved, options.activePlan);
    ownsWorld = true;
  }

  try {
    const results: LoopResult[] = [];
    const summaries: LoopCandidateSummary[] = [];
    let enemyTells = options.prevEnemyTells
      ? { ...options.prevEnemyTells }
      : createInitialEnemyTells(encounter);
    let deathsSoFar = options.priorDeaths ?? 0;

    let bestIdx = 0;
    for (let i = 0; i < numCandidates; i++) {
      const strain = computeMentalStrain(
        deathsSoFar,
        Boolean(options.enableMentalStrain),
      );
      const res = await runSingleLoop({
        encounter,
        plan: candidatePlans[i],
        loopNumber: startLoopNum + i,
        world,
        characterOverrides: options.characterOverrides,
        protagonistBaseController: options.protagonistBaseController,
        mentalStrain: strain,
        enableMentalStrain: Boolean(options.enableMentalStrain),
      });

      results.push(res);
      summaries.push(summarizeLoopCandidate(i, res));
      enemyTells = updateEnemyTells(enemyTells, encounter, res);
      if (!res.survived) {
        deathsSoFar += 1;
      }
      if (res.loopScore > results[bestIdx].loopScore) {
        bestIdx = i;
      }
    }

    const updatedGhostArchive = updateGhostArchive(
      options.prevGhostArchive ?? [],
      results,
      6,
    );

    return {
      bestLoop: results[bestIdx],
      bestPlan: candidatePlans[bestIdx],
      allSummaries: summaries,
      updatedGhostArchive,
      updatedEnemyTells: enemyTells,
      loopsBurned: numCandidates,
      elapsedMs: Math.max(0, performance.now() - startWall),
    };
  } finally {
    if (ownsWorld && world) {
      world.dispose();
    }
  }
}

export interface LoopWorkerBatchRequest {
  type: 'evaluate_batch';
  requestId: number;
  encounter: EncounterConfig;
  characterOverrides?: EncounterCharacterOverrides;
  plans: Array<{
    candidateIndex: number;
    loopNumber: number;
    plan: TimelinePlan;
    mentalStrain: number;
    enableMentalStrain: boolean;
  }>;
}

export interface LoopWorkerBatchResponse {
  type: 'batch_result';
  requestId: number;
  results: Array<{ candidateIndex: number; result: LoopResult }>;
}

export interface LoopWorkerErrorResponse {
  type: 'error';
  requestId: number;
  message: string;
}

export type LoopWorkerRequest =
  | LoopWorkerBatchRequest
  | { type: 'shutdown'; requestId: number };

export type LoopWorkerResponse =
  | LoopWorkerBatchResponse
  | { type: 'shutdown_ack'; requestId: number }
  | LoopWorkerErrorResponse;

/**
 * Parallel Web Worker "Burn N Loops" search for browser execution.
 * Falls back transparently to `searchLoopsSync` when running in Node/Vitest or
 * when `workerCount <= 1`.
 */
export async function searchLoopsParallel(
  options: SearchLoopsOptions,
): Promise<LoopSearchResult> {
  const workerCount = Math.max(1, Math.min(8, Math.round(options.workerCount ?? 4)));
  const numCandidates = Math.max(1, Math.round(options.numCandidates ?? 24));

  // Headless / Node / single-worker fallback (also used when a non-serializable live controller is passed)
  if (
    typeof Worker === 'undefined' ||
    workerCount <= 1 ||
    numCandidates <= 2 ||
    options.protagonistBaseController !== undefined
  ) {
    return searchLoopsSync(options);
  }

  const startWall = performance.now();
  const encounter =
    typeof options.encounter === 'string'
      ? getEncounterConfig(options.encounter)
      : options.encounter;
  const startLoopNum = options.startLoopNumber ?? 1;
  const rng = createMulberry32(
    options.searchSeed ?? ((options.activePlan.seed * 2654435761 + startLoopNum * 97) >>> 0),
  );

  const candidatePlans: TimelinePlan[] = [];
  for (let i = 0; i < numCandidates; i++) {
    candidatePlans.push(perturbTimelinePlan(options.activePlan, rng, i));
  }

  const actualWorkers = Math.min(workerCount, numCandidates);
  const buckets: LoopWorkerBatchRequest['plans'][] = Array.from(
    { length: actualWorkers },
    () => [],
  );
  const baseStrain = computeMentalStrain(
    options.priorDeaths ?? 0,
    Boolean(options.enableMentalStrain),
  );
  for (let i = 0; i < numCandidates; i++) {
    buckets[i % actualWorkers].push({
      candidateIndex: i,
      loopNumber: startLoopNum + i,
      plan: candidatePlans[i],
      mentalStrain: baseStrain,
      enableMentalStrain: Boolean(options.enableMentalStrain),
    });
  }

  const workers: Worker[] = [];
  try {
    const batchPromises = buckets.map((bucket, idx) => {
      const w = new Worker(new URL('./loopWorker.ts', import.meta.url), {
        type: 'module',
      });
      workers.push(w);
      return new Promise<Array<{ candidateIndex: number; result: LoopResult }>>(
        (resolve, reject) => {
          const reqId = idx + 1;
          w.onmessage = (ev: MessageEvent<LoopWorkerResponse>) => {
            const msg = ev.data;
            if (msg.requestId !== reqId) return;
            if (msg.type === 'error') {
              reject(new Error(msg.message));
            } else if (msg.type === 'batch_result') {
              resolve(msg.results);
            }
          };
          w.onerror = (err) => {
            reject(new Error(err.message || 'Time-Loop worker error'));
          };
          const req: LoopWorkerBatchRequest = {
            type: 'evaluate_batch',
            requestId: reqId,
            encounter,
            characterOverrides: options.characterOverrides,
            plans: bucket,
          };
          w.postMessage(req);
        },
      );
    });

    const settled = await Promise.all(batchPromises);
    const orderedResults: LoopResult[] = new Array(numCandidates);
    for (const batch of settled) {
      for (const item of batch) {
        orderedResults[item.candidateIndex] = item.result;
      }
    }

    const summaries: LoopCandidateSummary[] = [];
    let enemyTells = options.prevEnemyTells
      ? { ...options.prevEnemyTells }
      : createInitialEnemyTells(encounter);
    let bestIdx = 0;

    for (let i = 0; i < numCandidates; i++) {
      const r = orderedResults[i];
      summaries.push(summarizeLoopCandidate(i, r));
      enemyTells = updateEnemyTells(enemyTells, encounter, r);
      if (r.loopScore > orderedResults[bestIdx].loopScore) {
        bestIdx = i;
      }
    }

    const updatedGhostArchive = updateGhostArchive(
      options.prevGhostArchive ?? [],
      orderedResults,
      6,
    );

    return {
      bestLoop: orderedResults[bestIdx],
      bestPlan: candidatePlans[bestIdx],
      allSummaries: summaries,
      updatedGhostArchive,
      updatedEnemyTells: enemyTells,
      loopsBurned: numCandidates,
      elapsedMs: Math.max(0, performance.now() - startWall),
    };
  } catch {
    // Graceful fallback if Web Workers cannot spawn in current runtime
    return searchLoopsSync(options);
  } finally {
    for (const w of workers) {
      try {
        w.postMessage({ type: 'shutdown', requestId: 99999 });
      } catch {
        // ignore
      }
      w.terminate();
    }
  }
}

export interface AdAInContextOptions {
  encounter: EncounterConfig | string;
  plan: TimelinePlan;
  /** Number of consecutive in-context adaptation loops (default 4) */
  numLoops?: number;
  /** Pre-built RL2PolicyController to run across all k loops */
  protagonistController?: RL2PolicyController;
  /** Optional RL2PolicyJSON to instantiate when protagonistController is omitted */
  protagonistPolicyJSON?: RL2PolicyJSON;
  /** Apply player cues on Loop 1 as a First-Person Prompt (AdA Sec. 3.8), then adapt autonomously on Loops 2..k */
  applyCuesOnLoop1Only?: boolean;
  /** Keep pre-existing EpisodicMemory instead of calling resetMemory('episode') before Loop 1 */
  keepExistingMemory?: boolean;
  startLoopNumber?: number;
  prevGhostArchive?: LoopResult[];
  prevEnemyTells?: Record<string, EnemyTellState>;
  enableMentalStrain?: boolean;
  priorDeaths?: number;
  characterOverrides?: EncounterCharacterOverrides;
  world?: CombatWorld;
}

/**
 * Zero-Wait AdA In-Context Multi-Loop Runner (DeepMind AdA Sec. 2.4 & 3.8):
 * Runs `k` consecutive loops on the locked `(encounter, seed)` with an RL2PolicyController,
 * preserving `EpisodicMemory` across deaths via `resetMemory('trial')`. Optionally applies
 * Player `TimelineCues` on Loop 1 as a First-Person Prompt and lets the policy adapt
 * autonomously across Loops 2..k.
 */
export async function runAdAInContextSequence(
  options: AdAInContextOptions,
): Promise<AdAInContextResult> {
  const encounter =
    typeof options.encounter === 'string'
      ? getEncounterConfig(options.encounter)
      : options.encounter;
  const k = Math.max(1, Math.round(options.numLoops ?? 4));
  const startLoopNum = options.startLoopNumber ?? 1;
  const applyCuesOnLoop1Only = options.applyCuesOnLoop1Only ?? true;

  const protagonist =
    options.protagonistController ??
    (options.protagonistPolicyJSON
      ? RL2PolicyController.fromJSON(options.protagonistPolicyJSON, {
          name: 'AdA Protagonist',
          label: 'AdA RL2',
          stochastic: false,
          seed: options.plan.seed,
        })
      : new RL2PolicyController(
          new RL2ActorCritic(DEFAULT_RL2_ARCH, options.plan.seed),
          undefined,
          undefined,
          {
            name: 'AdA Protagonist',
            label: 'AdA RL2',
            stochastic: false,
            seed: options.plan.seed,
          },
        ));

  if (!options.keepExistingMemory) {
    protagonist.resetMemory('episode');
  }

  const resolved = resolveEncounterSim(encounter, options.characterOverrides);
  let world = options.world;
  let ownsWorld = false;
  if (!world || !isWorldCompatibleWithPlan(world, options.plan)) {
    world = await createEncounterWorld(resolved, options.plan);
    ownsWorld = true;
  }

  try {
    const loops: LoopResult[] = [];
    const episodicSlotsPerLoop: number[] = [];
    let enemyTells = options.prevEnemyTells
      ? { ...options.prevEnemyTells }
      : createInitialEnemyTells(encounter);
    let deathsSoFar = options.priorDeaths ?? 0;
    let prevScoreNorm = 0;

    for (let i = 0; i < k; i++) {
      protagonist.setMetaLoopContext(prevScoreNorm, i, k);
      const strain = computeMentalStrain(
        deathsSoFar,
        Boolean(options.enableMentalStrain),
      );
      const cuesEnabled = applyCuesOnLoop1Only ? i === 0 : true;
      // On Loop 0, memory was either freshly wiped above or preserved via keepExistingMemory;
      // for Loops 1..k-1, preserveEpisodicMemoryOnReset=true triggers resetMemory('trial') cleanly!
      const preserveMemory = i > 0 || Boolean(options.keepExistingMemory);

      const res = await runSingleLoop({
        encounter,
        plan: options.plan,
        loopNumber: startLoopNum + i,
        world,
        characterOverrides: options.characterOverrides,
        protagonistBaseController: protagonist,
        mentalStrain: strain,
        enableMentalStrain: Boolean(options.enableMentalStrain),
        cuesEnabled,
        preserveEpisodicMemoryOnReset: preserveMemory,
      });

      loops.push(res);
      episodicSlotsPerLoop.push(protagonist.network.episodicMemory.count);
      enemyTells = updateEnemyTells(enemyTells, encounter, res);
      if (!res.survived) deathsSoFar += 1;
      prevScoreNorm = clamp(res.loopScore / 150, -1, 1);
    }

    let bestLoop = loops[0];
    for (let i = 1; i < loops.length; i++) {
      if (loops[i].loopScore > bestLoop.loopScore) {
        bestLoop = loops[i];
      }
    }

    const updatedGhostArchive = updateGhostArchive(
      options.prevGhostArchive ?? [],
      loops,
      6,
    );

    return {
      loops,
      bestLoop,
      episodicSlotsPerLoop,
      updatedGhostArchive,
      updatedEnemyTells: enemyTells,
    };
  } finally {
    if (ownsWorld && world) {
      world.dispose();
    }
  }
}
