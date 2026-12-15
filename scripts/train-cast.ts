#!/usr/bin/env bun
// Native Bun CLI Cast Baker for Aegis Physics Combat Sandbox (Prompt 5.5)
// Trains full RL 2.0 character brains outside the browser across N Bun Workers
// using Scripted Kickstart (BC + DAgger), Single-Agent Stage 1 -> Auto-Fork PBT,
// Fast Training Physics (240 Hz / 6 solver iters), Auto-Curriculum + PLR,
// and optional Domain Randomization, then emits a ready-to-import CharacterProfile JSON.
//
// Usage example:
//   bun run train:cast --name "Garrick" --loadout longsword --morphology tall_outfighter \
//     --conflict lethal --iters 250 --kickstart 35 --workers 4 --out public/brains/garrick.json

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ConflictLevelSelection } from '../src/sim/bioEconomics';
import {
  cloneMorphology,
  MORPHOLOGY_PRESETS,
  type MorphologyPresetId,
} from '../src/sim/morphology';
import type { ArenaId, RulesetId, WeaponPresetId } from '../src/sim/types';
import type { CharacterProfile, SkillTier } from '../src/storage/db';
import type { PrebuiltBrainManifest } from '../src/storage/prebuiltBrains';
import { SeededPRNG } from '../src/rl/prng';
import type { Glicko2Match, Glicko2Rating } from '../src/rl/glicko2';
import type { TrainerSimEnv } from '../src/rl/trainer/types';
import {
  AutoCurriculumRunner,
  sampleDomainRandomizedOverrides,
} from '../src/rl/v2/autoCurriculum';
import { CONTEXT_DIM, PROPRIO_DIM } from '../src/rl/v2/factoredObs';
import { DEFAULT_RL2_ARCH, RL2ActorCritic } from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { PBTManager } from '../src/rl/v2/pbtManager';
import {
  computeDaggerBeta,
  concatTrajectories,
  PPOUpdater,
  type RolloutTrajectory,
} from '../src/rl/v2/ppo';
import { PSISampler } from '../src/rl/v2/psiSampler';
import { getDefaultRewardWeightsForRuleset } from '../src/rl/v2/rewardChannels';
import type {
  RolloutCollectRequest,
  RolloutCollectResponse,
  WorkerErrorMsg,
} from '../src/rl/v2/workerTypes';

interface CLIOptions {
  name: string;
  title?: string;
  loadout: WeaponPresetId;
  morphology: MorphologyPresetId;
  conflict: ConflictLevelSelection;
  arena: ArenaId;
  ruleset: RulesetId;
  iters: number;
  kickstart: number;
  kickstartWeight: number;
  daggerIters: number;
  workers: number;
  batchSteps: number;
  population: number;
  domainRand: boolean;
  allowEscalation: boolean;
  seed: number;
  out: string;
}

const VALID_LOADOUTS: readonly WeaponPresetId[] = [
  'unarmed',
  'arming_sword',
  'sword_buckler',
  'longsword',
  'spear',
  'mace',
];

const VALID_CONFLICTS: readonly ConflictLevelSelection[] = [
  'bloodlust',
  'no_quarter',
  'lethal',
  'submission',
  'social_fight',
  'combat_sport',
  'evasion_flight',
  'passive_compliance',
  'hidden_random',
];

const VALID_ARENAS: readonly ArenaId[] = [
  'flat_duel',
  'pillars_obstacles',
  'elevated_ring',
  'interactive_props',
  'courtyard_ambush',
];

const VALID_RULESETS: readonly RulesetId[] = [
  'bio_economic',
  'hema_blossfechten',
  'hema_harnischfechten',
  'unarmed_boxing',
  'ring_out',
];

function slugify(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'baked-fighter'
  );
}

function parseArgs(argv: string[]): CLIOptions {
  const defaultWorkers = Math.max(2, Math.min(8, os.cpus().length - 2));
  const raw: Record<string, string | boolean> = {};

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const eqIdx = arg.indexOf('=');
    if (eqIdx !== -1) {
      raw[arg.slice(2, eqIdx)] = arg.slice(eqIdx + 1);
    } else {
      const key = arg.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        raw[key] = true;
      } else {
        raw[key] = next;
        i += 1;
      }
    }
  }

  if (raw.help || raw.h) {
    console.log(`Aegis Native Bun CLI Cast Baker
Usage:
  bun run train:cast [options]

Options:
  --name <string>          Character name (default: "Baked Duelist")
  --title <string>         Optional title/subtitle
  --loadout <preset>       ${VALID_LOADOUTS.join(' | ')} (default: longsword)
  --morphology <preset>    ${Object.keys(MORPHOLOGY_PRESETS).join(' | ')} (default: standard_human)
  --conflict <level>       ${VALID_CONFLICTS.join(' | ')} (default: lethal)
  --arena <id>             ${VALID_ARENAS.join(' | ')} (default: flat_duel)
  --ruleset <id>           ${VALID_RULESETS.join(' | ')} (default: bio_economic)
  --iters <number>         Training iterations (default: 250)
  --kickstart <number>     Scripted BC kickstart iters (default: 35)
  --kickstart-weight <n>   Initial BC weight w_bc (default: 1.5)
  --dagger-iters <number>  DAgger expert-mix horizon (default: 10)
  --workers <number>       Parallel Bun workers (default: ${defaultWorkers})
  --batch-steps <number>   Control steps per PPO update (default: 1024 for <=50 iters, else 2048)
  --pop <number>           PBT population size (default: 4)
  --domain-rand            Randomize morphologies & conflict levels for generalist policy
  --no-escalation          Disable bio-economic escalation
  --seed <number>          PRNG seed (default: 5505)
  --out <path>             Output JSON path (default: public/brains/<slug>.json)`);
    process.exit(0);
  }

  const name = typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : 'Baked Duelist';
  const loadout = (
    typeof raw.loadout === 'string' && VALID_LOADOUTS.includes(raw.loadout as WeaponPresetId)
      ? raw.loadout
      : 'longsword'
  ) as WeaponPresetId;
  const morphology = (
    typeof raw.morphology === 'string' && raw.morphology in MORPHOLOGY_PRESETS
      ? raw.morphology
      : 'standard_human'
  ) as MorphologyPresetId;
  const conflict = (
    typeof raw.conflict === 'string' &&
    VALID_CONFLICTS.includes(raw.conflict as ConflictLevelSelection)
      ? raw.conflict
      : 'lethal'
  ) as ConflictLevelSelection;
  const arena = (
    typeof raw.arena === 'string' && VALID_ARENAS.includes(raw.arena as ArenaId)
      ? raw.arena
      : 'flat_duel'
  ) as ArenaId;
  const ruleset = (
    typeof raw.ruleset === 'string' && VALID_RULESETS.includes(raw.ruleset as RulesetId)
      ? raw.ruleset
      : 'bio_economic'
  ) as RulesetId;

  const iters = Math.max(1, Math.round(Number(raw.iters ?? 250) || 250));
  const kickstart = Math.max(0, Math.round(Number(raw.kickstart ?? 35)));
  const kickstartWeight = Math.max(0, Number(raw['kickstart-weight'] ?? 1.5) || 1.5);
  const daggerIters = Math.max(0, Math.round(Number(raw['dagger-iters'] ?? 10)));
  const workers = Math.max(1, Math.min(16, Math.round(Number(raw.workers ?? defaultWorkers) || defaultWorkers)));
  const defaultBatch = iters <= 20 ? 512 : iters <= 60 ? 1024 : 2048;
  const batchSteps = Math.max(256, Math.round(Number(raw['batch-steps'] ?? defaultBatch) || defaultBatch));
  const population = Math.max(1, Math.min(6, Math.round(Number(raw.pop ?? 4) || 4)));
  const seed = (Math.round(Number(raw.seed ?? 5505) || 5505) >>> 0);
  const slug = slugify(name);
  const out =
    typeof raw.out === 'string' && raw.out.trim()
      ? raw.out.trim()
      : path.join('public', 'brains', `${slug}.json`);

  return {
    name,
    title: typeof raw.title === 'string' && raw.title.trim() ? raw.title.trim() : undefined,
    loadout,
    morphology,
    conflict,
    arena,
    ruleset,
    iters,
    kickstart,
    kickstartWeight,
    daggerIters,
    workers,
    batchSteps,
    population,
    domainRand: Boolean(raw['domain-rand']),
    allowEscalation: !Boolean(raw['no-escalation']),
    seed,
    out,
  };
}

function inferSkillTier(iters: number, stage: SkillTier, elo: number): SkillTier {
  if (stage === 'Grandmaster' || iters >= 1000 || elo >= 1260) return 'Grandmaster';
  if (stage === 'Veteran' || iters >= 400 || elo >= 1160) return 'Veteran';
  if (stage === 'Adept' || iters >= 120 || elo >= 1060) return 'Adept';
  return 'Novice';
}

function formatEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '0s';
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m}m${String(s).padStart(2, '0')}s`;
}

class BunRolloutWorkerPool {
  private workers: Worker[] = [];
  private pending = new Map<
    number,
    {
      resolve: (res: RolloutCollectResponse | { type: 'shutdown_ack'; requestId: number }) => void;
      reject: (err: Error) => void;
    }
  >();
  private nextReqId = 1;

  constructor(count: number) {
    const workerUrl = new URL('./train-cast-worker.ts', import.meta.url).href;
    for (let i = 0; i < count; i++) {
      const w = new Worker(workerUrl);
      w.onmessage = (
        ev: MessageEvent<
          RolloutCollectResponse | { type: 'shutdown_ack'; requestId: number } | WorkerErrorMsg
        >,
      ) => {
        const msg = ev.data;
        const entry = this.pending.get(msg.requestId);
        if (!entry) return;
        this.pending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      };
      w.onerror = (ev) => {
        const err = new Error(ev.message || 'Bun rollout worker error');
        for (const [, p] of this.pending) {
          p.reject(err);
        }
        this.pending.clear();
      };
      this.workers.push(w);
    }
  }

  public collect(
    workerIdx: number,
    req: Omit<RolloutCollectRequest, 'type' | 'requestId'>,
  ): Promise<RolloutCollectResponse> {
    const requestId = this.nextReqId++;
    const w = this.workers[workerIdx % this.workers.length];
    return new Promise<RolloutCollectResponse>((resolve, reject) => {
      this.pending.set(requestId, {
        resolve: (r) => resolve(r as RolloutCollectResponse),
        reject,
      });
      w.postMessage({
        type: 'collect_rollout',
        requestId,
        ...req,
      });
    });
  }

  public async shutdown(): Promise<void> {
    await Promise.all(
      this.workers.map((w) => {
        const requestId = this.nextReqId++;
        return new Promise<void>((resolve) => {
          const timer = setTimeout(() => {
            this.pending.delete(requestId);
            resolve();
          }, 1500);
          this.pending.set(requestId, {
            resolve: () => {
              clearTimeout(timer);
              resolve();
            },
            reject: () => {
              clearTimeout(timer);
              resolve();
            },
          });
          w.postMessage({ type: 'shutdown', requestId });
        });
      }),
    );
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
  }
}

function updateBrainsManifest(outPath: string, profile: CharacterProfile): void {
  const absOut = path.resolve(outPath);
  const absBrainsDir = path.resolve('public', 'brains');
  if (!absOut.startsWith(absBrainsDir + path.sep)) {
    return;
  }

  const relFile = path.relative(absBrainsDir, absOut).split(path.sep).join('/');
  const manifestPath = path.join(absBrainsDir, 'manifest.json');
  let manifest: PrebuiltBrainManifest = {
    version: 1,
    updatedAt: Date.now(),
    brains: [],
  };
  if (existsSync(manifestPath)) {
    try {
      const parsed = JSON.parse(readFileSync(manifestPath, 'utf8')) as Partial<PrebuiltBrainManifest>;
      if (Array.isArray(parsed.brains)) {
        manifest.brains = parsed.brains;
      }
    } catch {
      // Rebuild manifest cleanly if corrupted
    }
  }

  const entry = {
    id: profile.id,
    name: profile.name,
    title: profile.title,
    file: relFile,
    loadout: profile.loadout,
    morphologyPreset: profile.morphology.presetId,
    conflictLevel: profile.conflictLevel,
    skillTier: profile.skillTier,
    elo: profile.elo,
    iterationsTrained: profile.iterationsTrained,
  };

  const idx = manifest.brains.findIndex((b) => b.id === profile.id || b.file === relFile);
  if (idx >= 0) {
    manifest.brains[idx] = entry;
  } else {
    manifest.brains.push(entry);
  }
  manifest.updatedAt = Date.now();
  writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));
  const morphProfile = cloneMorphology(MORPHOLOGY_PRESETS[opts.morphology].profile);
  const baseSimEnv: TrainerSimEnv = {
    rulesetId: opts.ruleset,
    arenaId: opts.arena,
    redLoadout: opts.loadout,
    blueLoadout: opts.loadout,
    redMorphology: morphProfile,
    blueMorphology: cloneMorphology(morphProfile),
    redConflictLevel: opts.conflict,
    blueConflictLevel: opts.conflict,
    allowEscalation: opts.allowEscalation,
  };

  console.log(
    `[Aegis Cast Baker] Training "${opts.name}" | loadout=${opts.loadout} morph=${opts.morphology} conflict=${opts.conflict} iters=${opts.iters} kickstart=${opts.kickstart} workers=${opts.workers} batch=${opts.batchSteps} domainRand=${opts.domainRand}`,
  );

  const rng = new SeededPRNG(opts.seed);
  const pbt = new PBTManager(opts.population, opts.seed, 12);
  pbt.seedMorphologies(morphProfile, false);

  const psi = new PSISampler();
  const autoCurriculum = new AutoCurriculumRunner({
    targetIterations: opts.iters,
    scriptedKickstartIters: opts.kickstart,
    fastStage1SingleAgent: true,
    characterName: opts.name,
    baseMorphology: morphProfile,
    baseLoadout: opts.loadout,
    baseConflictLevel: opts.conflict,
    allowEscalation: opts.allowEscalation,
    seed: opts.seed + 77,
    domainRandomize: {
      morphologies: opts.domainRand,
      conflictLevels: opts.domainRand,
      weapons: false,
    },
  });

  const proprioRms = new RunningMeanStd(PROPRIO_DIM);
  const contextRms = new RunningMeanStd(CONTEXT_DIM);
  const updaters = new Map<number, PPOUpdater>();

  const getUpdater = (agentId: number, initialParams: Float32Array, klCoef: number): PPOUpdater => {
    let u = updaters.get(agentId);
    if (!u) {
      const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, opts.seed + agentId * 17, initialParams);
      u = new PPOUpdater(net, klCoef);
      updaters.set(agentId, u);
    }
    return u;
  };

  const pool = new BunRolloutWorkerPool(opts.workers);
  const startWall = performance.now();
  let totalSimSteps = 0;

  try {
    for (let iter = 1; iter <= opts.iters; iter++) {
      const iterStart = performance.now();
      const directives = autoCurriculum.getDirectives();
      const singleAgentStage1 = directives.singleAgentStage1Active;
      const agent = pbt.nextAgentToTrain(singleAgentStage1);
      const rewardWeights = getDefaultRewardWeightsForRuleset(baseSimEnv.rulesetId);

      // Compute iteration simEnv (with optional Domain Randomization)
      const iterSimEnv: TrainerSimEnv = {
        ...baseSimEnv,
        redMorphology: cloneMorphology(agent.morphology),
        blueMorphology: cloneMorphology(baseSimEnv.blueMorphology ?? morphProfile),
      };
      if (opts.domainRand) {
        const dr = sampleDomainRandomizedOverrides(
          iterSimEnv,
          { morphologies: true, conflictLevels: true, weapons: false },
          () => rng.next(),
        );
        if (dr.redMorphology) iterSimEnv.redMorphology = dr.redMorphology;
        if (dr.blueMorphology) iterSimEnv.blueMorphology = dr.blueMorphology;
        if (dr.redConflictLevel) iterSimEnv.redConflictLevel = dr.redConflictLevel;
        if (dr.blueConflictLevel) iterSimEnv.blueConflictLevel = dr.blueConflictLevel;
      }

      const stepsPerWorker = Math.max(64, Math.ceil(opts.batchSteps / opts.workers));
      const iterIdx = iter - 1;
      const useBc = opts.kickstart > 0 && iterIdx < opts.kickstart;
      const daggerBeta = useBc ? computeDaggerBeta(iterIdx, opts.daggerIters) : 0;
      const shapingWeight = Math.max(0.15, 0.7 * (1 - (iter / Math.max(1, opts.iters)) * 0.75));
      const fullBodyUnlock = Math.min(1.0, 0.35 + (iter / Math.max(1, Math.min(60, opts.iters))) * 0.65);

      const workerPromises: Promise<RolloutCollectResponse>[] = [];
      for (let wIdx = 0; wIdx < opts.workers; wIdx++) {
        const oppCount = Math.max(4, Math.ceil(stepsPerWorker / 90));
        const opponents = pbt.selectPFSPOpponents(
          agent,
          proprioRms,
          contextRms,
          oppCount,
          iter,
          singleAgentStage1,
        );
        const scenarios = Array.from({ length: opponents.length }, () =>
          psi.sample(() => rng.next(), true),
        );
        workerPromises.push(
          pool.collect(wIdx, {
            simEnv: iterSimEnv,
            policyParams: new Float32Array(agent.params),
            proprioRms: proprioRms.toJSON(),
            contextRms: contextRms.toJSON(),
            rewardWeights,
            opponents,
            scenarios,
            targetControlSteps: stepsPerWorker,
            maxSimSeconds: directives.maxBoutSeconds,
            shapingWeight,
            fullBodyUnlock,
            generation: iter,
            seed: (opts.seed + iter * 997 + wIdx * 131) >>> 0,
            captureHighlight: false,
            collectGuardSamples: false,
            numLoops: 1,
            physicsProfile: 'train_fast',
            recordScriptedTargets: useBc,
            daggerBeta,
          }),
        );
      }

      const results = await Promise.all(workerPromises);
      const trajectories: RolloutTrajectory[] = [];
      const glickoMatches: Glicko2Match[] = [];
      const daggerActive = daggerBeta > 0;
      let wins = 0;
      let losses = 0;
      let draws = 0;
      let doubleHits = 0;
      let scriptedWins = 0;
      let scriptedCount = 0;
      let iterSimSteps = 0;
      let tdRegretSum = 0;
      let tdCount = 0;

      for (const r of results) {
        trajectories.push(r.trajectory);
        proprioRms.merge(RunningMeanStd.fromJSON(r.proprioRmsDelta));
        contextRms.merge(RunningMeanStd.fromJSON(r.contextRmsDelta));
        wins += r.wins;
        losses += r.losses;
        draws += r.draws;
        doubleHits += r.doubleHits;
        iterSimSteps += r.simSteps;
        if (r.episodesCompleted > 0) {
          tdRegretSum += r.meanTDRegret * r.episodesCompleted;
          tdCount += r.episodesCompleted;
        }
        for (const psiOut of r.psiOutcomes) {
          psi.recordOutcome(psiOut.scenario, psiOut.failed);
        }
        for (const oppOut of r.opponentOutcomes) {
          if (oppOut.key.startsWith('bot:')) {
            scriptedCount += 1;
            if (oppOut.score >= 0.75) scriptedWins += 1;
          }
          if (!daggerActive) {
            pbt.recordMatchOutcome(agent, oppOut.key, oppOut.score);
            const oppGlicko: Glicko2Rating = {
              rating: oppOut.opponentElo,
              rd: 80,
              volatility: 0.06,
              matchesPlayed: 12,
            };
            const discreteScore: 0 | 0.5 | 1 =
              oppOut.score >= 0.75 ? 1 : oppOut.score <= 0.25 ? 0 : 0.5;
            glickoMatches.push({
              opponent: oppGlicko,
              score: discreteScore,
            });
          }
        }
      }

      if (!daggerActive && glickoMatches.length > 0) {
        pbt.updateAgentGlicko(agent, glickoMatches);
      }

      totalSimSteps += iterSimSteps;
      const merged = concatTrajectories(trajectories);
      const updater = getUpdater(agent.id, agent.params, agent.klCoef);
      updater.network.setParams(agent.params);
      const effectiveLr = Math.max(
        4e-5,
        Math.min(1.5e-3, agent.hyperparams.learningRate * directives.lrScale),
      );
      const effectiveKl = Math.max(
        0.005,
        Math.min(0.035, agent.hyperparams.klTarget * directives.klTargetScale),
      );
      const ppoStats = updater.update(merged, rewardWeights, {
        learningRate: effectiveLr,
        entropyCoef: agent.hyperparams.entropyCoef,
        clipEps: agent.hyperparams.clipEps,
        klTarget: effectiveKl,
        epochs: 3,
        chunkLength: 16,
        currentIteration: iterIdx,
        scriptedKickstartIters: opts.kickstart,
        kickstartWeight: opts.kickstartWeight,
      });

      agent.params.set(updater.network.params);
      agent.klCoef = ppoStats.klCoef;
      agent.iterations += 1;

      const totalBouts = Math.max(1, wins + losses + draws + doubleHits);
      const winRate = wins / totalBouts;
      const winRateVsScripted = scriptedCount > 0 ? scriptedWins / scriptedCount : winRate;
      const meanTDRegret = tdCount > 0 ? tdRegretSum / tdCount : 0;
      const currentBest = pbt.getBestAgent();

      const stepRes = autoCurriculum.recordIteration({
        iteration: iter,
        elo: currentBest.glicko.rating,
        glicko: { ...currentBest.glicko },
        winRateVsScripted,
        overallWinRate: winRate,
        meanTDRegret,
        evaluatedTask: autoCurriculum.sampleNextTask().task,
        daggerActive,
      });

      if (!daggerActive && currentBest.glicko.rd <= 115) {
        pbt.recordPeakChampion(currentBest, iter);
      }

      if (stepRes.autoForkTriggered && opts.population > 1) {
        pbt.forkAgentToPopulation(agent.id, false, iter);
      }

      if (!singleAgentStage1 && !daggerActive && iter % 12 === 0 && opts.population > 1) {
        pbt.maybeExploitAndExplore(iter, false, false);
      }

      const iterSec = Math.max(1e-3, (performance.now() - iterStart) / 1000);
      const stepsPerSec = Math.round(iterSimSteps / iterSec);
      const elapsedSec = (performance.now() - startWall) / 1000;
      const avgIterSec = elapsedSec / iter;
      const eta = formatEta((opts.iters - iter) * avgIterSec);
      const best = pbt.getBestAgent();

      console.log(
        `[Iter ${String(iter).padStart(String(opts.iters).length, ' ')}/${opts.iters}] ` +
          `Stage=${autoCurriculum.stage.padEnd(11, ' ')} | ` +
          `Steps/s=${String(stepsPerSec).padStart(6, ' ')} | ` +
          `BC=${ppoStats.bcLoss.toFixed(4)} (w=${ppoStats.effectiveBcWeight.toFixed(2)}) | ` +
          `Win=${(winRate * 100).toFixed(0).padStart(3, ' ')}% | ` +
          `Elo=${Math.round(best.elo)} | ` +
          `ETA=${eta}`,
      );
    }

    const champion = pbt.getBestAgent();
    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, opts.seed);
    net.setParams(champion.params);
    const skillTier = inferSkillTier(opts.iters, autoCurriculum.stage, champion.elo);
    const slug = slugify(opts.name);
    const title =
      opts.title ??
      `${MORPHOLOGY_PRESETS[opts.morphology].name} · ${opts.loadout.replace(/_/g, ' ')}`;

    const policyJSON = net.toJSON(proprioRms, contextRms, {
      label: `${opts.name} (${skillTier})`,
      generation: opts.iters,
      elo: Math.round(champion.elo),
      loadout: opts.loadout,
      rulesetId: opts.ruleset,
      morphology: cloneMorphology(morphProfile),
    });

    const profile: CharacterProfile = {
      id: `baked-${slug}`,
      name: opts.name,
      title,
      morphology: cloneMorphology(morphProfile),
      loadout: opts.loadout,
      conflictLevel: opts.conflict,
      allowEscalation: opts.allowEscalation,
      skillTier,
      iterationsTrained: opts.iters,
      elo: Math.round(champion.glicko.rating),
      glicko: { ...champion.glicko },
      policyJSON,
      createdAt: Date.now(),
    };

    const outDir = path.dirname(path.resolve(opts.out));
    mkdirSync(outDir, { recursive: true });
    writeFileSync(opts.out, JSON.stringify(profile, null, 2) + '\n', 'utf8');
    updateBrainsManifest(opts.out, profile);

    const totalWallSec = ((performance.now() - startWall) / 1000).toFixed(1);
    console.log(
      `[Aegis Cast Baker] Done in ${totalWallSec}s (${totalSimSteps.toLocaleString()} sim steps) -> saved ${opts.out} (${skillTier}, Elo ${profile.elo})`,
    );
  } finally {
    await pool.shutdown();
  }
}

main().catch((err) => {
  console.error('[Aegis Cast Baker] Fatal error:', err);
  process.exit(1);
});
