// Multi-threaded Antithetic OpenAI-ES Optimizer + Asymmetric Co-Evolution + Terrain Curriculum
// + Progressive DoF Unlock + IndexedDB Persistence + Highlight Capture + Round-Robin Tournaments
// Pure TypeScript Float32Array implementation — zero ML library dependencies.

import { clamp } from '../../sim/math';
import type { ArenaId } from '../../sim/types';
import {
  aegisDB,
  type StoredFighterRecord,
  type StoredSessionRecord,
  type StoredSpeciesState,
} from '../../storage/db';
import type { HighlightReplayPacket } from '../highlights';
import {
  ensureGlicko2,
  fromLegacyElo,
  updateGlicko2,
  type Glicko2Match,
} from '../glicko2';
import { DEFAULT_POLICY_ARCH, NeuralPolicy, type SerializedNeuralPolicy } from '../network';
import {
  createHeldOutBot,
  type HeldOutBotId,
  NeuralPolicyController,
} from '../policyController';
import { SeededRng } from '../prng';
import type { PerturbationStressResult, ProbeSuiteResult } from '../probeTask';
import {
  applyAntitheticEsUpdate,
  createSpeciesState,
  pushHoFSnapshot,
  type SpeciesOptimizerState,
} from './coEvolution';
import {
  computeBoutActualScore,
  type EloMatchPlan,
  selectEloLadderMatches,
} from './eloLadder';
import {
  assembleTournamentPayoffMatrix,
  buildTournamentTasks,
  type TournamentEntrant,
  type TournamentMatchResult,
  type TournamentPayoffMatrix,
} from './tournament';
import type {
  GenerationMetrics,
  HallOfFameEntry,
  OpponentDescriptor,
  TrainerConfig,
  TrainerSimEnv,
  TrainerSnapshot,
  WatchLiveMode,
  WorkerEvalBatchRequest,
  WorkerEvalTask,
  WorkerProbeRequest,
  WorkerRequest,
  WorkerResponse,
  WorkerRobustnessRequest,
  WorkerTaskResult,
  WorkerTournamentBatchRequest,
} from './types';

const HEATMAP_SIZE = 16;
const HEATMAP_X_MIN = -0.65;
const HEATMAP_X_MAX = 0.65;
const HEATMAP_Y_MIN = -0.35;
const HEATMAP_Y_MAX = 0.95;

export function getDefaultWorkerCount(): number {
  if (typeof navigator === 'undefined') return 2;
  const cores = navigator.hardwareConcurrency || 4;
  return clamp(Math.floor(cores - 1), 2, 6);
}

export function createDefaultTrainerConfig(simEnv: TrainerSimEnv): TrainerConfig {
  return {
    workerCount: getDefaultWorkerCount(),
    populationSize: 16,
    sigma: 0.055,
    learningRate: 0.015,
    curriculumMode: 'auto',
    shapingWeight: 1.0,
    autoDecayShaping: true,
    episodeSeconds: 2.6,
    episodesPerCandidate: 1,
    coEvolutionEnabled: false,
    terrainCurriculumEnabled: false,
    autoFullBodyUnlock: true,
    manualFullBodyUnlock: 0.65,
    simEnv: { ...simEnv },
  };
}

function serializeSpecies(s: SpeciesOptimizerState): StoredSpeciesState {
  return {
    theta: Array.from(s.theta),
    prevGenWeights: Array.from(s.prevGenWeights),
    adamM: Array.from(s.adamM),
    adamV: Array.from(s.adamV),
    elo: Math.round(s.glicko.rating),
    bestElo: Math.round(s.bestElo),
    glicko: { ...s.glicko },
    hof: s.hof.map((h) => ({
      id: h.id,
      generation: h.generation,
      elo: h.elo,
      weights: Array.from(h.weights),
      createdAt: h.createdAt,
    })),
  };
}

function hydrateSpecies(
  stored: StoredSpeciesState | undefined,
  expectedParams: number,
  fallbackSeed: number,
): SpeciesOptimizerState {
  if (!stored || stored.theta.length !== expectedParams) {
    return createSpeciesState(fallbackSeed);
  }
  const s = createSpeciesState(fallbackSeed, new Float32Array(stored.theta));
  if (stored.prevGenWeights.length === expectedParams) {
    s.prevGenWeights.set(stored.prevGenWeights);
  }
  if (stored.adamM.length === expectedParams) s.adamM.set(stored.adamM);
  if (stored.adamV.length === expectedParams) s.adamV.set(stored.adamV);
  s.glicko = ensureGlicko2(stored.glicko, stored.elo);
  s.elo = Math.round(s.glicko.rating);
  s.bestElo = Math.max(stored.bestElo, s.elo);
  s.hof = stored.hof
    .filter((h) => h.weights.length === expectedParams)
    .map((h) => ({
      id: h.id,
      generation: h.generation,
      elo: h.elo,
      weights: new Float32Array(h.weights),
      createdAt: h.createdAt,
    }));
  if (s.hof.length === 0) {
    pushHoFSnapshot(s, 0, s.elo);
  }
  return s;
}

interface PendingWorkerJob {
  resolve: (res: WorkerResponse) => void;
  reject: (err: Error) => void;
}

export class ESTrainer {
  private sessionId: string;
  private config: TrainerConfig;
  private policy: NeuralPolicy;
  private redSpecies: SpeciesOptimizerState;
  private blueSpecies: SpeciesOptimizerState;

  private rng = new SeededRng(202604);
  private generation = 0;
  private totalSimSteps = 0;
  private totalBouts = 0;
  private stepsPerSec = 0;
  private boutsPerSec = 0;
  private lastAutoSaveGen = 0;
  private highlightsCount = 0;

  private history: GenerationMetrics[] = [];
  private heatmapCells = new Float32Array(HEATMAP_SIZE * HEATMAP_SIZE);
  private heatmapSamples = 0;
  private lastProbeResult: ProbeSuiteResult | null = null;
  private lastStressResult: PerturbationStressResult | null = null;
  private statusNote = 'Ready to train';
  private lastError: string | null = null;

  private isRunning = false;
  private isProbing = false;
  private isStressTesting = false;
  private isRunningTournament = false;
  private disposed = false;
  private loopActive = false;

  private workers: Worker[] = [];
  private nextRequestId = 1;
  private pendingJobs = new Map<number, PendingWorkerJob>();

  private listeners = new Set<(snapshot: TrainerSnapshot) => void>();
  private championListeners = new Set<(weights: Float32Array, generation: number) => void>();
  private highlightListeners = new Set<(packet: HighlightReplayPacket) => void>();

  constructor(initialConfig: TrainerConfig) {
    this.sessionId = `session-${Date.now()}`;
    this.config = {
      ...initialConfig,
      simEnv: { ...initialConfig.simEnv },
    };
    this.policy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 31415);
    this.redSpecies = createSpeciesState(31415, this.policy.getParams());
    this.blueSpecies = createSpeciesState(27182);
  }

  public subscribe(listener: (snapshot: TrainerSnapshot) => void): () => void {
    this.listeners.add(listener);
    listener(this.getSnapshot());
    return () => {
      this.listeners.delete(listener);
    };
  }

  public onChampionUpdated(
    listener: (weights: Float32Array, generation: number) => void,
  ): () => void {
    this.championListeners.add(listener);
    return () => {
      this.championListeners.delete(listener);
    };
  }

  public onHighlightCaptured(
    listener: (packet: HighlightReplayPacket) => void,
  ): () => void {
    this.highlightListeners.add(listener);
    return () => {
      this.highlightListeners.delete(listener);
    };
  }

  private emitSnapshot(): void {
    const snap = this.getSnapshot();
    for (const listener of this.listeners) {
      listener(snap);
    }
  }

  private emitChampionUpdate(): void {
    const copy = new Float32Array(this.redSpecies.theta);
    for (const listener of this.championListeners) {
      listener(copy, this.generation);
    }
  }

  private emitHighlight(packet: HighlightReplayPacket): void {
    for (const listener of this.highlightListeners) {
      listener(packet);
    }
  }

  public getChampionWeights(): Float32Array {
    return new Float32Array(this.redSpecies.theta);
  }

  public getBlueChampionWeights(): Float32Array {
    return new Float32Array(this.blueSpecies.theta);
  }

  public getPreviousGenWeights(): Float32Array {
    return new Float32Array(this.redSpecies.prevGenWeights);
  }

  public getRandomHoFEntry(side: 'red' | 'blue' = 'red'): HallOfFameEntry | null {
    const pool = side === 'red' ? this.redSpecies.hof : this.blueSpecies.hof;
    if (pool.length === 0) return null;
    const idx = Math.floor(Math.random() * pool.length);
    return pool[idx];
  }

  public getActiveStage(): 'warm_start' | 'league_self_play' {
    if (this.config.curriculumMode === 'warm_start') return 'warm_start';
    if (this.config.curriculumMode === 'league_self_play') return 'league_self_play';
    return this.redSpecies.elo >= 1045 || this.generation >= 4
      ? 'league_self_play'
      : 'warm_start';
  }

  /**
   * Heess et al. (2017) Progressive DoF Unlocking (0.0 -> 1.0):
   * Auto-ramps crouch/lunge & torso athleticism smoothly as Elo or Generation advances.
   */
  public getEffectiveFullBodyUnlock(): number {
    if (!this.config.autoFullBodyUnlock) {
      return clamp(this.config.manualFullBodyUnlock, 0, 1);
    }
    const eloProgress = clamp((this.redSpecies.elo - 980) / 260, 0, 1);
    const genProgress = clamp(this.generation / 20, 0, 1);
    return clamp(0.18 + 0.82 * Math.max(eloProgress, genProgress), 0.18, 1.0);
  }

  /**
   * Terrain Curriculum Mode:
   * Automatically progresses arena difficulty as Champion Elo / Generation climbs:
   * Flat -> Pillars/Low Obstacles -> Interactive Props -> Elevated Ring.
   */
  public getActiveTerrainStage(): ArenaId {
    if (!this.config.terrainCurriculumEnabled) {
      return this.config.simEnv.arenaId;
    }
    const elo = this.redSpecies.elo;
    const gen = this.generation;
    if (elo >= 1220 || gen >= 18) return 'elevated_ring';
    if (elo >= 1140 || gen >= 12) return 'interactive_props';
    if (elo >= 1060 || gen >= 6) return 'pillars_obstacles';
    return 'flat_duel';
  }

  public getEffectiveShapingWeight(): number {
    const base = clamp(this.config.shapingWeight, 0, 1);
    if (!this.config.autoDecayShaping) return base;
    const decay = clamp(1 - (this.redSpecies.elo - 1000) / 300, 0, 1);
    const floor = this.generation < 3 ? 0.45 * base : 0;
    return Math.max(floor, base * decay);
  }

  public getSnapshot(): TrainerSnapshot {
    return {
      sessionId: this.sessionId,
      isRunning: this.isRunning,
      isProbing: this.isProbing,
      isStressTesting: this.isStressTesting,
      isRunningTournament: this.isRunningTournament,
      generation: this.generation,
      championElo: Math.round(this.redSpecies.glicko.rating),
      bestElo: Math.round(this.redSpecies.bestElo),
      championGlicko: { ...this.redSpecies.glicko },
      blueChampionElo: Math.round(this.blueSpecies.glicko.rating),
      blueBestElo: Math.round(this.blueSpecies.bestElo),
      blueChampionGlicko: { ...this.blueSpecies.glicko },
      paramCount: this.policy.paramCount,
      activeStage: this.getActiveStage(),
      activeTerrainStage: this.getActiveTerrainStage(),
      effectiveShapingWeight: this.getEffectiveShapingWeight(),
      effectiveFullBodyUnlock: Number(this.getEffectiveFullBodyUnlock().toFixed(2)),
      stepsPerSec: Math.round(this.stepsPerSec),
      boutsPerSec: Number(this.boutsPerSec.toFixed(1)),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
      hofCount: this.redSpecies.hof.length,
      blueHofCount: this.blueSpecies.hof.length,
      highlightsCount: this.highlightsCount,
      lastAutoSaveGen: this.lastAutoSaveGen,
      config: {
        ...this.config,
        simEnv: { ...this.config.simEnv },
      },
      history: [...this.history],
      heatmap: {
        size: HEATMAP_SIZE,
        cells: Array.from(this.heatmapCells),
        sampleCount: this.heatmapSamples,
      },
      lastProbeResult: this.lastProbeResult,
      lastStressResult: this.lastStressResult,
      statusNote: this.statusNote,
      lastError: this.lastError,
    };
  }

  public updateConfig(partial: Partial<TrainerConfig>): void {
    const nextWorkerCount =
      partial.workerCount !== undefined
        ? clamp(Math.round(partial.workerCount), 1, 8)
        : this.config.workerCount;
    const nextPop =
      partial.populationSize !== undefined
        ? Math.max(8, Math.min(48, Math.round(partial.populationSize / 2) * 2))
        : this.config.populationSize;

    this.config = {
      ...this.config,
      ...partial,
      workerCount: nextWorkerCount,
      populationSize: nextPop,
      simEnv: partial.simEnv ? { ...partial.simEnv } : this.config.simEnv,
    };

    if (this.workers.length > 0 && this.workers.length !== this.config.workerCount) {
      this.syncWorkerPoolSize();
    }
    this.emitSnapshot();
  }

  public updateSimEnv(simEnv: TrainerSimEnv): void {
    this.config.simEnv = { ...simEnv };
    this.emitSnapshot();
  }

  private createWorkerInstance(): Worker {
    if (typeof Worker === 'undefined') {
      throw new Error('Web Workers are not available in this runtime environment.');
    }
    const worker = new Worker(new URL('./evalWorker.ts', import.meta.url), {
      type: 'module',
    });
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const pending = this.pendingJobs.get(msg.requestId);
      if (!pending) return;
      this.pendingJobs.delete(msg.requestId);
      if (msg.type === 'error') {
        pending.reject(new Error(msg.message));
      } else {
        pending.resolve(msg);
      }
    };
    worker.onerror = (err) => {
      const msg = err.message || 'Worker runtime error';
      this.lastError = msg;
      this.statusNote = `Worker error: ${msg}`;
      this.emitSnapshot();
    };
    return worker;
  }

  private ensureWorkerPool(): void {
    if (this.disposed) return;
    while (this.workers.length < this.config.workerCount) {
      this.workers.push(this.createWorkerInstance());
    }
  }

  private syncWorkerPoolSize(): void {
    while (this.workers.length < this.config.workerCount) {
      this.workers.push(this.createWorkerInstance());
    }
    while (this.workers.length > this.config.workerCount) {
      const removed = this.workers.pop();
      removed?.terminate();
    }
  }

  private dispatchToWorker(worker: Worker, req: WorkerRequest): Promise<WorkerResponse> {
    return new Promise<WorkerResponse>((resolve, reject) => {
      this.pendingJobs.set(req.requestId, { resolve, reject });
      worker.postMessage(req);
    });
  }

  public start(): void {
    if (this.disposed || this.isRunning) return;
    this.isRunning = true;
    this.lastError = null;
    this.statusNote = this.config.coEvolutionEnabled
      ? `Co-evolving Red & Blue across ${this.config.workerCount} workers...`
      : `Training across ${this.config.workerCount} workers...`;
    this.ensureWorkerPool();
    this.emitSnapshot();
    if (!this.loopActive) {
      void this.runTrainingLoop();
    }
  }

  public pause(): void {
    if (!this.isRunning) return;
    this.isRunning = false;
    this.statusNote = `Paused at Gen ${this.generation}`;
    this.emitSnapshot();
    if (this.generation > 0) {
      void this.saveSessionNow();
    }
  }

  public resetBrain(): void {
    const newSeed = Math.floor(Date.now() % 1000000) + 17;
    this.sessionId = `session-${Date.now()}`;
    this.policy = new NeuralPolicy(DEFAULT_POLICY_ARCH, newSeed);
    this.redSpecies = createSpeciesState(newSeed, this.policy.getParams());
    this.blueSpecies = createSpeciesState(newSeed + 4099);
    this.generation = 0;
    this.totalSimSteps = 0;
    this.totalBouts = 0;
    this.stepsPerSec = 0;
    this.boutsPerSec = 0;
    this.lastAutoSaveGen = 0;
    this.history = [];
    this.heatmapCells.fill(0);
    this.heatmapSamples = 0;
    this.lastProbeResult = null;
    this.lastStressResult = null;
    this.lastError = null;
    this.statusNote = 'Brain reset to fresh random policy';
    this.emitChampionUpdate();
    this.emitSnapshot();
  }

  // --- Persistent IndexedDB Session & Fighter Library ---

  public async saveSessionNow(): Promise<StoredSessionRecord> {
    const record: StoredSessionRecord = {
      id: this.sessionId,
      engine: 'es',
      label: `${this.config.simEnv.redLoadout} vs ${this.config.simEnv.blueLoadout} · Gen ${this.generation}`,
      generation: this.generation,
      updatedAt: Date.now(),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
      config: { ...this.config, simEnv: { ...this.config.simEnv } },
      redSpecies: serializeSpecies(this.redSpecies),
      blueSpecies: serializeSpecies(this.blueSpecies),
      history: [...this.history],
      heatmapCells: Array.from(this.heatmapCells),
      heatmapSamples: this.heatmapSamples,
    };
    await aegisDB.saveSession(record);
    this.lastAutoSaveGen = this.generation;
    this.emitSnapshot();
    return record;
  }

  public restoreSession(session: StoredSessionRecord): void {
    const n = this.policy.paramCount;
    this.sessionId = session.id;
    this.config = {
      ...createDefaultTrainerConfig(session.config.simEnv),
      ...session.config,
      simEnv: { ...session.config.simEnv },
    };
    this.redSpecies = hydrateSpecies(session.redSpecies, n, 31415);
    this.blueSpecies = hydrateSpecies(session.blueSpecies, n, 27182);
    this.policy.setParams(this.redSpecies.theta);
    this.generation = session.generation;
    this.totalSimSteps = session.totalSimSteps;
    this.totalBouts = session.totalBouts;
    this.lastAutoSaveGen = session.generation;
    this.history = [...(session.history ?? [])];
    if (session.heatmapCells && session.heatmapCells.length === this.heatmapCells.length) {
      this.heatmapCells.set(session.heatmapCells);
      this.heatmapSamples = session.heatmapSamples ?? 0;
    }
    this.statusNote = `Resumed Gen ${this.generation} (Elo ${Math.round(this.redSpecies.elo)})`;
    this.emitChampionUpdate();
    this.emitSnapshot();
  }

  public async saveChampionToLibrary(
    name: string,
    side: 'red' | 'blue' = 'red',
  ): Promise<StoredFighterRecord> {
    const species = side === 'red' ? this.redSpecies : this.blueSpecies;
    const loadout =
      side === 'red' ? this.config.simEnv.redLoadout : this.config.simEnv.blueLoadout;
    const cleanName =
      name.trim() || `${side === 'red' ? 'Red' : 'Blue'} ${loadout} G${this.generation}`;
    const record: StoredFighterRecord = {
      id: `fighter-${Date.now()}-${Math.floor(Math.random() * 9999)}`,
      engine: 'es',
      name: cleanName,
      side,
      loadout,
      rulesetId: this.config.simEnv.rulesetId,
      arenaId: this.getActiveTerrainStage(),
      generation: this.generation,
      elo: Math.round(species.glicko.rating),
      glicko: { ...species.glicko },
      fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      paramCount: species.theta.length,
      weights: Array.from(species.theta),
      createdAt: Date.now(),
    };
    await aegisDB.saveFighter(record);
    this.statusNote = `Saved "${cleanName}" to Fighter Library`;
    this.emitSnapshot();
    return record;
  }

  public loadFighterRecord(record: StoredFighterRecord, targetSide: 'red' | 'blue' = 'red'): void {
    if (record.weights.length !== this.policy.paramCount) {
      throw new Error(
        `Incompatible fighter weights: expected ${this.policy.paramCount}, got ${record.weights.length}`,
      );
    }
    const target = targetSide === 'red' ? this.redSpecies : this.blueSpecies;
    target.theta.set(record.weights);
    target.prevGenWeights.set(record.weights);
    target.adamM.fill(0);
    target.adamV.fill(0);
    target.glicko = ensureGlicko2(record.glicko, record.elo);
    target.elo = Math.round(target.glicko.rating);
    target.bestElo = Math.max(target.bestElo, target.elo);
    pushHoFSnapshot(target, record.generation, target.elo);
    if (targetSide === 'red') {
      this.policy.setParams(target.theta);
      this.generation = Math.max(this.generation, record.generation);
    }
    this.statusNote = `Loaded "${record.name}" into ${targetSide.toUpperCase()} slot`;
    this.emitChampionUpdate();
    this.emitSnapshot();
  }

  public exportChampionJSON(): string {
    this.policy.setParams(this.redSpecies.theta);
    const payload = this.policy.toJSON({
      name: `Aegis Champion Gen ${this.generation}`,
      generation: this.generation,
      elo: Math.round(this.redSpecies.elo),
      rulesetId: this.config.simEnv.rulesetId,
      loadout: this.config.simEnv.redLoadout,
      arenaId: this.getActiveTerrainStage(),
      savedAt: new Date().toISOString(),
    });
    return JSON.stringify(payload, null, 2);
  }

  public importChampionJSON(jsonText: string): { generation: number; elo: number } {
    const parsed = JSON.parse(jsonText) as SerializedNeuralPolicy;
    const loaded = NeuralPolicy.fromJSON(parsed);
    if (loaded.paramCount !== this.policy.paramCount) {
      throw new Error(
        `Incompatible architecture: expected ${this.policy.paramCount} params, got ${loaded.paramCount}`,
      );
    }
    this.redSpecies.theta.set(loaded.getParams());
    this.redSpecies.prevGenWeights.set(this.redSpecies.theta);
    this.policy.setParams(this.redSpecies.theta);
    this.redSpecies.adamM.fill(0);
    this.redSpecies.adamV.fill(0);
    this.generation = parsed.metadata?.generation ?? this.generation;
    this.redSpecies.glicko = fromLegacyElo(parsed.metadata?.elo ?? 1000);
    this.redSpecies.elo = Math.round(this.redSpecies.glicko.rating);
    this.redSpecies.bestElo = Math.max(this.redSpecies.bestElo, this.redSpecies.elo);
    pushHoFSnapshot(this.redSpecies, this.generation, this.redSpecies.elo);
    this.statusNote = `Loaded fighter (Gen ${this.generation}, Rating ${Math.round(this.redSpecies.elo)})`;
    this.emitChampionUpdate();
    this.emitSnapshot();
    return { generation: this.generation, elo: Math.round(this.redSpecies.elo) };
  }

  // --- Probes & Round-Robin Tournament ---

  public async runProbeTest(): Promise<ProbeSuiteResult> {
    if (this.isProbing && this.lastProbeResult) return this.lastProbeResult;
    this.isProbing = true;
    this.statusNote = 'Running 15-attack Defensive Probe Suite...';
    this.emitSnapshot();
    try {
      this.ensureWorkerPool();
      const worker = this.workers[0];
      const req: WorkerProbeRequest = {
        type: 'probe',
        requestId: this.nextRequestId++,
        simEnv: { ...this.config.simEnv, arenaId: this.getActiveTerrainStage() },
        weights: new Float32Array(this.redSpecies.theta),
        fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      };
      const res = await this.dispatchToWorker(worker, req);
      if (res.type === 'probe_result') {
        this.lastProbeResult = res.result;
        this.statusNote = `Probe complete: ${res.result.parriedOrEvadedPct.toFixed(0)}% defended, ${res.result.cleanRipostePct.toFixed(0)}% riposte`;
        return res.result;
      }
      throw new Error('Unexpected worker response for probe request.');
    } finally {
      this.isProbing = false;
      this.emitSnapshot();
    }
  }

  public async runPerturbationStressTest(): Promise<PerturbationStressResult> {
    if (this.isStressTesting && this.lastStressResult) return this.lastStressResult;
    this.isStressTesting = true;
    this.statusNote = 'Running 6-trial Perturbation Stress Test (friction, shoves, +20% mass)...';
    this.emitSnapshot();
    try {
      this.ensureWorkerPool();
      const worker = this.workers[0];
      const req: WorkerRobustnessRequest = {
        type: 'robustness',
        requestId: this.nextRequestId++,
        simEnv: { ...this.config.simEnv, arenaId: this.getActiveTerrainStage() },
        weights: new Float32Array(this.redSpecies.theta),
        fullBodyUnlock: this.getEffectiveFullBodyUnlock(),
      };
      const res = await this.dispatchToWorker(worker, req);
      if (res.type === 'robustness_result') {
        this.lastStressResult = res.result;
        this.statusNote = `Stress Test: ${res.result.robustnessScorePct}% robustness (${res.result.uprightSurvivalPct}% upright)`;
        return res.result;
      }
      throw new Error('Unexpected worker response for stress test.');
    } finally {
      this.isStressTesting = false;
      this.emitSnapshot();
    }
  }

  public async runRoundRobinTournament(
    entrants: TournamentEntrant[],
    boutsPerPair = 2,
  ): Promise<TournamentPayoffMatrix> {
    if (entrants.length < 2) {
      throw new Error('Select at least 2 fighters to run a Round-Robin tournament.');
    }
    this.isRunningTournament = true;
    this.statusNote = `Running Round-Robin Tournament (${entrants.length} fighters)...`;
    this.emitSnapshot();
    try {
      this.ensureWorkerPool();
      const tasks = buildTournamentTasks(
        entrants,
        boutsPerPair,
        this.config.simEnv,
        52000 + this.generation * 31,
      );
      const activeWorkers = this.workers.slice(0, this.config.workerCount);
      const buckets = activeWorkers.map(() => [] as typeof tasks);
      for (let i = 0; i < tasks.length; i++) {
        buckets[i % activeWorkers.length].push(tasks[i]);
      }

      const promises: Promise<WorkerResponse>[] = [];
      for (let w = 0; w < activeWorkers.length; w++) {
        if (buckets[w].length === 0) continue;
        const req: WorkerTournamentBatchRequest = {
          type: 'tournament_batch',
          requestId: this.nextRequestId++,
          maxSimSeconds: Math.max(2.6, this.config.episodeSeconds),
          tasks: buckets[w],
        };
        promises.push(this.dispatchToWorker(activeWorkers[w], req));
      }

      const responses = await Promise.all(promises);
      const matchResults: TournamentMatchResult[] = [];
      for (const res of responses) {
        if (res.type === 'tournament_batch_result') {
          matchResults.push(...res.results);
        }
      }
      matchResults.sort((a, b) => a.taskId - b.taskId);
      const matrix = assembleTournamentPayoffMatrix(entrants, matchResults, boutsPerPair);
      this.statusNote = `Tournament complete: ${matrix.standings[0]?.name ?? 'Leader'} #1 (${matrix.standings[0]?.tournamentElo ?? 1000} Elo)`;
      return matrix;
    } finally {
      this.isRunningTournament = false;
      this.emitSnapshot();
    }
  }

  // --- Watch Live Controllers ---

  public buildWatchLiveControllers(mode: WatchLiveMode): {
    red: NeuralPolicyController;
    blue: NeuralPolicyController | ReturnType<typeof createHeldOutBot>;
  } | null {
    if (mode === 'scripted_demo') return null;

    const unlock = this.getEffectiveFullBodyUnlock();
    const redPolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 1, this.redSpecies.theta);
    const redCtrl = new NeuralPolicyController(redPolicy, {
      name: `Red Champion Gen ${this.generation}`,
      label: `Red G${this.generation}`,
      fullBodyUnlock: unlock,
    });

    if (mode === 'co_evo_live') {
      const bluePolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 2, this.blueSpecies.theta);
      return {
        red: redCtrl,
        blue: new NeuralPolicyController(bluePolicy, {
          name: `Blue Species Gen ${this.generation}`,
          label: `Blue G${this.generation}`,
          fullBodyUnlock: unlock,
        }),
      };
    }

    if (mode === 'champ_vs_scripted') {
      return {
        red: redCtrl,
        blue: createHeldOutBot('aggressive', 8080),
      };
    }

    if (mode === 'champ_vs_prev') {
      const prevPolicy = new NeuralPolicy(
        DEFAULT_POLICY_ARCH,
        2,
        this.redSpecies.prevGenWeights,
      );
      return {
        red: redCtrl,
        blue: new NeuralPolicyController(prevPolicy, {
          name: `Previous Gen ${Math.max(0, this.generation - 1)}`,
          label: `Prev G${Math.max(0, this.generation - 1)}`,
          fullBodyUnlock: unlock,
        }),
      };
    }

    if (mode === 'champ_vs_hof') {
      const hof = this.getRandomHoFEntry('red');
      const hofWeights = hof ? hof.weights : this.redSpecies.prevGenWeights;
      const hofGen = hof ? hof.generation : 0;
      const hofPolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 3, hofWeights);
      return {
        red: redCtrl,
        blue: new NeuralPolicyController(hofPolicy, {
          name: `Hall of Fame Gen ${hofGen}`,
          label: `HoF G${hofGen}`,
          fullBodyUnlock: unlock,
        }),
      };
    }

    // champ_mirror
    const mirrorPolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 4, this.redSpecies.theta);
    return {
      red: redCtrl,
      blue: new NeuralPolicyController(mirrorPolicy, {
        name: `Champion Mirror Gen ${this.generation}`,
        label: `Mirror G${this.generation}`,
        fullBodyUnlock: unlock,
      }),
    };
  }

  private sampleTrainingOpponent(
    stage: 'warm_start' | 'league_self_play',
    pairIndex: number,
    forSide: 'red' | 'blue',
  ): OpponentDescriptor {
    const oppSpecies = forSide === 'red' ? this.blueSpecies : this.redSpecies;
    const oppPrefix = forSide === 'red' ? 'Blue' : 'Red';

    if (this.config.coEvolutionEnabled) {
      // Asymmetric Co-Evolution: 60% opposing species current champ, 30% opposing species HoF, 10% scripted anchor
      const u = this.rng.next();
      if (u < 0.6) {
        return {
          kind: 'neural',
          weights: new Float32Array(oppSpecies.theta),
          label: `${oppPrefix} G${this.generation}`,
        };
      }
      if (u < 0.9 && oppSpecies.hof.length > 0) {
        const idx = Math.floor(this.rng.next() * oppSpecies.hof.length);
        const entry = oppSpecies.hof[idx];
        return {
          kind: 'neural',
          weights: new Float32Array(entry.weights),
          label: `${oppPrefix} HoF G${entry.generation}`,
        };
      }
      const bots: HeldOutBotId[] = ['passive', 'aggressive', 'defensive'];
      const botId = bots[Math.floor(this.rng.next() * bots.length)];
      return { kind: 'held_out', botId, seed: 8600 + pairIndex };
    }

    if (stage === 'warm_start') {
      const u = this.rng.next();
      if (u < 0.7) {
        return { kind: 'held_out', botId: 'passive', seed: 7000 + pairIndex };
      }
      if (u < 0.88) {
        return { kind: 'held_out', botId: 'aggressive', seed: 8000 + pairIndex };
      }
      return { kind: 'held_out', botId: 'defensive', seed: 9000 + pairIndex };
    }

    const u = this.rng.next();
    if (u < 0.5) {
      return {
        kind: 'neural',
        weights: new Float32Array(this.redSpecies.theta),
        label: `Champ G${this.generation}`,
      };
    }
    if (u < 0.85 && this.redSpecies.hof.length > 0) {
      const idx = Math.floor(this.rng.next() * this.redSpecies.hof.length);
      const entry = this.redSpecies.hof[idx];
      return {
        kind: 'neural',
        weights: new Float32Array(entry.weights),
        label: `HoF G${entry.generation}`,
      };
    }
    const bots: HeldOutBotId[] = ['passive', 'aggressive', 'defensive'];
    const botId = bots[Math.floor(this.rng.next() * bots.length)];
    return { kind: 'held_out', botId, seed: 8500 + pairIndex };
  }

  private accumulateHeatmap(samples: Array<[number, number]>): void {
    if (samples.length === 0) return;
    for (let i = 0; i < this.heatmapCells.length; i++) {
      this.heatmapCells[i] *= 0.92;
    }
    for (const [lx, ly] of samples) {
      const nx = (lx - HEATMAP_X_MIN) / (HEATMAP_X_MAX - HEATMAP_X_MIN);
      const ny = (ly - HEATMAP_Y_MIN) / (HEATMAP_Y_MAX - HEATMAP_Y_MIN);
      if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) continue;
      const gx = Math.min(HEATMAP_SIZE - 1, Math.max(0, Math.floor(nx * HEATMAP_SIZE)));
      const gy = Math.min(HEATMAP_SIZE - 1, Math.max(0, Math.floor(ny * HEATMAP_SIZE)));
      this.heatmapCells[gy * HEATMAP_SIZE + gx] += 1;
      this.heatmapSamples++;
    }
  }

  private async runTrainingLoop(): Promise<void> {
    this.loopActive = true;
    try {
      while (this.isRunning && !this.disposed) {
        await this.runSingleGeneration();
        await new Promise((r) => setTimeout(r, 8));
      }
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : String(err);
      this.isRunning = false;
      this.statusNote = `Training halted: ${this.lastError}`;
      this.emitSnapshot();
    } finally {
      this.loopActive = false;
    }
  }

  private async runSingleGeneration(): Promise<void> {
    this.ensureWorkerPool();
    const t0 = performance.now();

    const nextGen = this.generation + 1;
    const stage = this.getActiveStage();
    const shapingWeight = this.getEffectiveShapingWeight();
    const fullBodyUnlock = this.getEffectiveFullBodyUnlock();
    const activeArenaId = this.getActiveTerrainStage();
    const simEnv: TrainerSimEnv = {
      ...this.config.simEnv,
      arenaId: activeArenaId,
    };

    const coEvo = this.config.coEvolutionEnabled;
    const numPairs = Math.max(4, Math.floor(this.config.populationSize / 2));
    const redPairs = coEvo ? Math.max(4, Math.floor(numPairs * 0.6)) : numPairs;
    const bluePairs = coEvo ? Math.max(4, numPairs - redPairs + 2) : 0;

    const sigma = this.config.sigma;
    const redBaseSnapshot = new Float32Array(this.redSpecies.theta);
    const blueBaseSnapshot = new Float32Array(this.blueSpecies.theta);

    const redPairSeeds: number[] = [];
    const bluePairSeeds: number[] = [];
    const tasks: WorkerEvalTask[] = [];
    let taskId = 0;

    // 1. Red Species antithetic candidates
    for (let p = 0; p < redPairs; p++) {
      const noiseSeed = (nextGen * 7919 + p * 104729 + Math.floor(this.rng.next() * 9973)) >>> 0;
      redPairSeeds.push(noiseSeed);
      const opponent = this.sampleTrainingOpponent(stage, p, 'red');
      const episodeSeeds: number[] = [];
      for (let e = 0; e < this.config.episodesPerCandidate; e++) {
        episodeSeeds.push((nextGen * 131 + p * 37 + e * 11 + 500) >>> 0);
      }

      tasks.push({
        taskId: taskId++,
        side: 'red',
        noiseSeed,
        sign: 1,
        opponent,
        episodeSeeds,
        collectGuardSamples: p < 4,
        captureHighlight: p < 2,
      });
      tasks.push({
        taskId: taskId++,
        side: 'red',
        noiseSeed,
        sign: -1,
        opponent,
        episodeSeeds,
        collectGuardSamples: p < 4,
        captureHighlight: p < 2,
      });
    }
    const redCandCount = redPairs * 2;

    // 2. Blue Species antithetic candidates (only when Asymmetric Co-Evolution is ON)
    const blueCandOffset = tasks.length;
    for (let p = 0; p < bluePairs; p++) {
      const noiseSeed = (nextGen * 8191 + p * 101113 + Math.floor(this.rng.next() * 9973)) >>> 0;
      bluePairSeeds.push(noiseSeed);
      const opponent = this.sampleTrainingOpponent(stage, p, 'blue');
      const episodeSeeds: number[] = [];
      for (let e = 0; e < this.config.episodesPerCandidate; e++) {
        episodeSeeds.push((nextGen * 173 + p * 43 + e * 13 + 900) >>> 0);
      }

      tasks.push({
        taskId: taskId++,
        side: 'blue',
        noiseSeed,
        sign: 1,
        opponent,
        episodeSeeds,
        collectGuardSamples: false,
        captureHighlight: p === 0,
      });
      tasks.push({
        taskId: taskId++,
        side: 'blue',
        noiseSeed,
        sign: -1,
        opponent,
        episodeSeeds,
        collectGuardSamples: false,
        captureHighlight: p === 0,
      });
    }
    const blueCandCount = bluePairs * 2;

    // 3. Adaptive Climbing Elo Ladder benchmark bouts (longer 4.2s cap so bouts resolve cleanly)
    const benchmarkMaxSeconds = Math.max(4.2, this.config.episodeSeconds);
    const redEloMatches = selectEloLadderMatches({
      speciesElo: this.redSpecies.elo,
      generation: nextGen,
      side: 'red',
      ownHof: this.redSpecies.hof,
      oppLiveWeights: coEvo ? blueBaseSnapshot : undefined,
      oppLiveElo: coEvo ? this.blueSpecies.elo : undefined,
      oppHof: coEvo ? this.blueSpecies.hof : undefined,
      coEvolutionEnabled: coEvo,
      rngNext: () => this.rng.next(),
    });

    const redEloOffset = tasks.length;
    for (let b = 0; b < redEloMatches.length; b++) {
      tasks.push({
        taskId: taskId++,
        side: 'red',
        noiseSeed: 0,
        sign: 0,
        explicitWeights: redBaseSnapshot,
        opponent: redEloMatches[b].opponent,
        episodeSeeds: [4000 + nextGen * 19 + b],
        maxSimSeconds: benchmarkMaxSeconds,
        collectGuardSamples: true,
        captureHighlight: true,
      });
    }

    const blueEloOffset = tasks.length;
    let blueEloMatches: EloMatchPlan[] = [];
    if (coEvo) {
      blueEloMatches = selectEloLadderMatches({
        speciesElo: this.blueSpecies.elo,
        generation: nextGen,
        side: 'blue',
        ownHof: this.blueSpecies.hof,
        oppLiveWeights: redBaseSnapshot,
        oppLiveElo: this.redSpecies.elo,
        oppHof: this.redSpecies.hof,
        coEvolutionEnabled: true,
        rngNext: () => this.rng.next(),
      });
      for (let b = 0; b < blueEloMatches.length; b++) {
        tasks.push({
          taskId: taskId++,
          side: 'blue',
          noiseSeed: 0,
          sign: 0,
          explicitWeights: blueBaseSnapshot,
          opponent: blueEloMatches[b].opponent,
          episodeSeeds: [4400 + nextGen * 23 + b],
          maxSimSeconds: benchmarkMaxSeconds,
          collectGuardSamples: false,
          captureHighlight: b === 1,
        });
      }
    }

    // Partition tasks across worker pool
    const activeWorkers = this.workers.slice(0, this.config.workerCount);
    const buckets: WorkerEvalTask[][] = activeWorkers.map(() => []);
    for (let i = 0; i < tasks.length; i++) {
      buckets[i % activeWorkers.length].push(tasks[i]);
    }

    const promises: Promise<WorkerResponse>[] = [];
    for (let w = 0; w < activeWorkers.length; w++) {
      if (buckets[w].length === 0) continue;
      const req: WorkerEvalBatchRequest = {
        type: 'eval_batch',
        requestId: this.nextRequestId++,
        simEnv,
        baseWeights: redBaseSnapshot,
        blueBaseWeights: coEvo ? blueBaseSnapshot : undefined,
        sigma,
        maxSimSeconds: this.config.episodeSeconds,
        shapingWeight,
        fullBodyUnlock,
        generation: nextGen,
        tasks: buckets[w],
      };
      promises.push(this.dispatchToWorker(activeWorkers[w], req));
    }

    const responses = await Promise.all(promises);
    if (this.disposed) return;

    const allResults = new Array<WorkerTaskResult>(tasks.length);
    let genSimSteps = 0;
    let genBouts = 0;
    let bestGenHighlight: HighlightReplayPacket | null = null;

    for (const res of responses) {
      if (res.type === 'eval_batch_result') {
        for (const r of res.results) {
          allResults[r.taskId] = r;
          genSimSteps += r.simSteps;
          genBouts += r.boutsRun;
          if (
            r.bestHighlight &&
            (!bestGenHighlight ||
              r.bestHighlight.excitementScore > bestGenHighlight.excitementScore)
          ) {
            bestGenHighlight = r.bestHighlight;
          }
        }
      }
    }

    const redCandResults = allResults.slice(0, redCandCount);
    const blueCandResults = coEvo
      ? allResults.slice(blueCandOffset, blueCandOffset + blueCandCount)
      : [];
    const redEloResults = allResults.slice(redEloOffset, redEloOffset + redEloMatches.length);
    const blueEloResults = coEvo
      ? allResults.slice(blueEloOffset, blueEloOffset + blueEloMatches.length)
      : [];

    const redRewards = redCandResults.map((r) => r.totalReward);
    const meanFitness =
      redRewards.reduce((a, b) => a + b, 0) / Math.max(1, redRewards.length);
    const bestFitness = Math.max(...redRewards);

    let winSum = 0;
    let lossSum = 0;
    let doubleHitSum = 0;
    let edgeAlignWeightedSum = 0;
    let edgeSamples = 0;
    let parrySum = 0;
    let distSum = 0;

    for (const r of redCandResults) {
      winSum += r.win;
      lossSum += r.loss;
      doubleHitSum += r.doubleHit;
      edgeAlignWeightedSum += r.avgEdgeAlignment * r.edgeSampleCount;
      edgeSamples += r.edgeSampleCount;
      parrySum += r.parryCount;
      distSum += r.avgDistance;
    }

    // Update Guard Heatmap from Red Elo trials + top Red candidate
    let bestCandIdx = 0;
    for (let i = 1; i < redCandResults.length; i++) {
      if (redCandResults[i].totalReward > redCandResults[bestCandIdx].totalReward) {
        bestCandIdx = i;
      }
    }
    const guardPoints: Array<[number, number]> = [];
    for (const r of redEloResults) {
      if (r) guardPoints.push(...r.neutralHandPositions);
    }
    if (redCandResults[bestCandIdx]) {
      guardPoints.push(...redCandResults[bestCandIdx].neutralHandPositions);
    }
    this.accumulateHeatmap(guardPoints);

    // Update Red & Blue Glicko-2 ratings via Adaptive Climbing Ladder
    const updateSpeciesElo = (
      species: SpeciesOptimizerState,
      matches: EloMatchPlan[],
      eloResults: WorkerTaskResult[],
    ) => {
      const glickoMatches: Glicko2Match[] = [];
      for (let b = 0; b < matches.length; b++) {
        const r = eloResults[b];
        if (!r) continue;
        const rawScore = computeBoutActualScore(r);
        const discreteScore: 0 | 0.5 | 1 =
          rawScore >= 0.7 ? 1 : rawScore <= 0.3 ? 0 : 0.5;
        glickoMatches.push({
          opponent: {
            rating: matches[b].opponentElo,
            rd: 80,
            volatility: 0.06,
            matchesPlayed: 12,
          },
          score: discreteScore,
        });
      }
      species.glicko = updateGlicko2(species.glicko, glickoMatches);
      species.elo = Math.round(species.glicko.rating);
      if (species.elo > species.bestElo) {
        species.bestElo = species.elo;
      }
    };

    const redPrevPeakHoF = Math.max(...this.redSpecies.hof.map((h) => h.elo), 1000);
    const bluePrevPeakHoF = Math.max(...this.blueSpecies.hof.map((h) => h.elo), 1000);

    updateSpeciesElo(this.redSpecies, redEloMatches, redEloResults);
    if (coEvo) {
      updateSpeciesElo(this.blueSpecies, blueEloMatches, blueEloResults);
    }

    // Apply OpenAI-ES Antithetic Adam Updates
    applyAntitheticEsUpdate(
      this.redSpecies,
      redPairSeeds,
      redRewards,
      sigma,
      this.config.learningRate,
      nextGen,
    );
    if (coEvo && blueCandResults.length === bluePairs * 2) {
      const blueRewards = blueCandResults.map((r) => r.totalReward);
      applyAntitheticEsUpdate(
        this.blueSpecies,
        bluePairSeeds,
        blueRewards,
        sigma,
        this.config.learningRate,
        nextGen,
      );
    }

    this.generation = nextGen;
    this.policy.setParams(this.redSpecies.theta);

    // Save HoF snapshots every 3 generations OR whenever a new +40 Elo ladder milestone is achieved
    const redHitMilestone = this.redSpecies.elo >= redPrevPeakHoF + 40;
    const blueHitMilestone = coEvo && this.blueSpecies.elo >= bluePrevPeakHoF + 40;
    if (this.generation % 3 === 0 || redHitMilestone) {
      pushHoFSnapshot(this.redSpecies, this.generation, this.redSpecies.elo);
    }
    if (coEvo && (this.generation % 3 === 0 || blueHitMilestone)) {
      pushHoFSnapshot(this.blueSpecies, this.generation, this.blueSpecies.elo);
    }

    // Auto-bookmark top exciting highlight packet into IndexedDB!
    if (bestGenHighlight) {
      this.highlightsCount++;
      void aegisDB.saveHighlight(bestGenHighlight);
      this.emitHighlight(bestGenHighlight);
    }

    const elapsedSec = Math.max(0.01, (performance.now() - t0) / 1000);
    this.totalSimSteps += genSimSteps;
    this.totalBouts += genBouts;
    this.stepsPerSec = genSimSteps / elapsedSec;
    this.boutsPerSec = genBouts / elapsedSec;

    const metrics: GenerationMetrics = {
      generation: this.generation,
      elo: Math.round(this.redSpecies.glicko.rating),
      rd: Math.round(this.redSpecies.glicko.rd),
      blueElo: coEvo ? Math.round(this.blueSpecies.glicko.rating) : undefined,
      meanFitness: Number(meanFitness.toFixed(3)),
      bestFitness: Number(bestFitness.toFixed(3)),
      winRate: (winSum / redCandCount) * 100,
      lossRate: (lossSum / redCandCount) * 100,
      doubleHitRate: (doubleHitSum / redCandCount) * 100,
      avgEdgeAlignment:
        edgeSamples > 0 ? (edgeAlignWeightedSum / edgeSamples) * 100 : 0,
      bladeBindsPerBout: parrySum / redCandCount,
      avgDistance: distSum / redCandCount,
      shapingWeight,
      fullBodyUnlock,
      activeArenaId,
      activeStage: stage,
      stepsPerSec: Math.round(this.stepsPerSec),
      boutsPerSec: Number(this.boutsPerSec.toFixed(1)),
      totalSimSteps: this.totalSimSteps,
      totalBouts: this.totalBouts,
    };

    this.history.push(metrics);
    if (this.history.length > 160) {
      this.history.shift();
    }

    // Auto-save persistent session to IndexedDB every 5 generations
    if (this.generation % 5 === 0) {
      void this.saveSessionNow();
    }

    this.statusNote = coEvo
      ? `Gen ${this.generation} · Co-Evo (R:${Math.round(this.redSpecies.elo)} vs B:${Math.round(this.blueSpecies.elo)}) · ${Math.round(this.stepsPerSec).toLocaleString()} steps/s`
      : `Gen ${this.generation} · ${stage === 'warm_start' ? 'Stage 1 Warm-Start' : 'Stage 2 League'} · ${Math.round(this.stepsPerSec).toLocaleString()} steps/s`;
    this.emitChampionUpdate();
    this.emitSnapshot();
  }

  public dispose(): void {
    this.disposed = true;
    this.isRunning = false;
    for (const [, pending] of this.pendingJobs) {
      pending.reject(new Error('ESTrainer disposed'));
    }
    this.pendingJobs.clear();
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
    this.listeners.clear();
    this.championListeners.clear();
    this.highlightListeners.clear();
  }
}
