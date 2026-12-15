// Prioritised Level Replay (PLR) Auto-Curriculum Archive for RL 2.0
// Inspired by DeepMind AdA (2023) Sec. 2.3 & Appendix D.5 (Fig. 10b, D.1) and Jiang et al. (2021).
// Scores evaluated encounters by last-trial mean per-step 1-step TD-error regret,
// normalized via rolling per-trial-count mean & standard deviation, and combines
// rank-prioritized regret with staleness sampling so the learner targets its capability frontier
// without catastrophic forgetting.
// 100% headless TypeScript (zero React/DOM/Three.js imports).

import type { ConflictLevelSelection } from '../../sim/bioEconomics';
import { cloneMorphology, type MorphologyProfile } from '../../sim/morphology';
import type { ArenaId, MatchFormat, WeaponPresetId } from '../../sim/types';

export interface TaskSpec {
  id: string;
  seed: number;
  arenaId: ArenaId;
  matchFormat: MatchFormat;
  opponentId: string;
  opponentLoadout: WeaponPresetId;
  opponentMorphology: MorphologyProfile;
  opponentConflictLevel: ConflictLevelSelection;
  numLoops: number;
}

export interface PLRArchiveConfig {
  /** Maximum number of tasks retained in the archive (default 64). */
  maxSize: number;
  /** Minimum archive population before replay activates (default 16). */
  minWarmSize: number;
  /** Probability of replaying an archived task vs. generating a new task (default 0.5). */
  replayProb: number;
  /** Staleness blending coefficient s in [0, 1] (default 0.2). */
  stalenessCoef: number;
  /** Rank prioritization temperature beta (default 1.0 -> P_S(i) ~ rank(i)^(-1/beta)). */
  rankTemp: number;
}

export const DEFAULT_PLR_CONFIG: PLRArchiveConfig = {
  maxSize: 64,
  minWarmSize: 16,
  replayProb: 0.5,
  stalenessCoef: 0.2,
  rankTemp: 1.0,
};

export interface PLRArchiveEntry {
  task: TaskSpec;
  rawRegret: number;
  normalizedRegret: number;
  lastSampledStep: number;
  evalCount: number;
}

export interface RunningRegretStats {
  count: number;
  mean: number;
  m2: number;
}

export interface PLRArchiveStats {
  size: number;
  maxSize: number;
  avgRegret: number;
  maxRegret: number;
  avgNormalizedRegret: number;
  replayCount: number;
  newCount: number;
  evictions: number;
  stepClock: number;
}

export interface PLRArchiveJSON {
  config: PLRArchiveConfig;
  stepClock: number;
  replayCount: number;
  newCount: number;
  evictions: number;
  entries: PLRArchiveEntry[];
  perLoopStats: Record<string, RunningRegretStats>;
}

/**
 * Computes last-trial mean per-step 1-step TD-error regret (AdA Appendix D.5):
 *   f_k = (1 / N_k) * sum_{t=1}^{N_k} |r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)|
 */
export function computeTrialTDRegret(
  rewards: ArrayLike<number>,
  values: ArrayLike<number>,
  dones: ArrayLike<number>,
  bootstrapValue = 0,
  gamma = 0.99,
): number {
  const n = Math.min(rewards.length, values.length, dones.length);
  if (n <= 0) return 0;

  let sumAbsTd = 0;
  let validCount = 0;
  for (let t = 0; t < n; t++) {
    const r = rewards[t] ?? 0;
    const v = values[t] ?? 0;
    const done = (dones[t] ?? 0) > 0.5;
    const nextV = done ? 0 : t + 1 < n ? (values[t + 1] ?? 0) : bootstrapValue;
    const td = r + gamma * nextV - v;
    if (Number.isFinite(td)) {
      sumAbsTd += Math.abs(td);
      validCount += 1;
    }
  }
  return validCount > 0 ? sumAbsTd / validCount : 0;
}

function cloneTaskSpec(task: TaskSpec): TaskSpec {
  return {
    ...task,
    opponentMorphology: cloneMorphology(task.opponentMorphology),
  };
}

export class PLRArchive {
  public readonly config: PLRArchiveConfig;
  private entries = new Map<string, PLRArchiveEntry>();
  private perLoopStats = new Map<number, RunningRegretStats>();
  private stepClock = 0;
  private replayCount = 0;
  private newCount = 0;
  private evictions = 0;

  constructor(config?: Partial<PLRArchiveConfig>) {
    this.config = {
      ...DEFAULT_PLR_CONFIG,
      ...config,
    };
  }

  public get size(): number {
    return this.entries.size;
  }

  public getEntries(): PLRArchiveEntry[] {
    return Array.from(this.entries.values()).map((e) => ({
      ...e,
      task: cloneTaskSpec(e.task),
    }));
  }

  public getEntry(taskId: string): PLRArchiveEntry | undefined {
    const e = this.entries.get(taskId);
    return e ? { ...e, task: cloneTaskSpec(e.task) } : undefined;
  }

  /**
   * Updates Welford per-trial-count rolling mean & std and returns normalized regret z-score.
   */
  public normalizeRegret(rawRegret: number, numLoops: number): number {
    const k = Math.max(1, Math.floor(numLoops));
    const clean = Number.isFinite(rawRegret) ? Math.max(0, rawRegret) : 0;
    let st = this.perLoopStats.get(k);
    if (!st) {
      st = { count: 0, mean: 0, m2: 0 };
      this.perLoopStats.set(k, st);
    }
    st.count += 1;
    const delta = clean - st.mean;
    st.mean += delta / st.count;
    const delta2 = clean - st.mean;
    st.m2 += delta * delta2;

    if (st.count < 2) {
      return 0;
    }
    const variance = st.m2 / Math.max(1, st.count - 1);
    const std = Math.sqrt(Math.max(0, variance));
    return (clean - st.mean) / Math.max(std, 1e-4);
  }

  /**
   * Records an evaluated task's last-trial TD-error regret into the archive.
   * When the archive is at `maxSize` and a new task arrives, evicts the lowest-regret entry
   * if the new task beats it (or replaces the lowest-regret entry to keep the frontier fresh).
   */
  public recordEvaluation(task: TaskSpec, rawRegret: number): PLRArchiveEntry {
    const normalized = this.normalizeRegret(rawRegret, task.numLoops);
    const existing = this.entries.get(task.id);
    if (existing) {
      existing.rawRegret = rawRegret;
      existing.normalizedRegret = normalized;
      existing.lastSampledStep = this.stepClock;
      existing.evalCount += 1;
      return { ...existing, task: cloneTaskSpec(existing.task) };
    }

    if (this.entries.size >= this.config.maxSize) {
      // Find lowest-normalized-regret entry to evict
      let worstKey: string | null = null;
      let worstScore = Infinity;
      for (const [key, entry] of this.entries.entries()) {
        if (entry.normalizedRegret < worstScore) {
          worstScore = entry.normalizedRegret;
          worstKey = key;
        }
      }
      if (worstKey !== null && normalized >= worstScore) {
        this.entries.delete(worstKey);
        this.evictions += 1;
      } else {
        // Incoming task is below every archived task; do not pollute the frontier
        return {
          task: cloneTaskSpec(task),
          rawRegret,
          normalizedRegret: normalized,
          lastSampledStep: this.stepClock,
          evalCount: 1,
        };
      }
    }

    const entry: PLRArchiveEntry = {
      task: cloneTaskSpec(task),
      rawRegret,
      normalizedRegret: normalized,
      lastSampledStep: this.stepClock,
      evalCount: 1,
    };
    this.entries.set(task.id, entry);
    return { ...entry, task: cloneTaskSpec(entry.task) };
  }

  /**
   * Computes exact blended sampling distribution over all archived tasks:
   *   P(i) = (1 - s) * P_S(i) + s * P_C(i)
   * where P_S(i) is rank-prioritized regret and P_C(i) is proportional to staleness (stepClock - lastSampledStep).
   */
  public computeSamplingProbabilities(): Array<{ entry: PLRArchiveEntry; prob: number }> {
    const list = Array.from(this.entries.values());
    const n = list.length;
    if (n === 0) return [];

    // Sort descending by normalizedRegret to assign 1-based ranks
    const sortedIndices = list.map((_, idx) => idx);
    sortedIndices.sort(
      (a, b) => list[b].normalizedRegret - list[a].normalizedRegret,
    );

    const invBeta = 1.0 / Math.max(0.05, this.config.rankTemp);
    const rankWeights = new Float64Array(n);
    let rankSum = 0;
    for (let r = 0; r < n; r++) {
      const w = Math.pow(r + 1, -invBeta);
      rankWeights[sortedIndices[r]] = w;
      rankSum += w;
    }

    const staleWeights = new Float64Array(n);
    let staleSum = 0;
    for (let i = 0; i < n; i++) {
      const age = Math.max(0, this.stepClock - list[i].lastSampledStep);
      staleWeights[i] = age;
      staleSum += age;
    }

    const s = Math.max(0, Math.min(1, this.config.stalenessCoef));
    const result: Array<{ entry: PLRArchiveEntry; prob: number }> = [];
    for (let i = 0; i < n; i++) {
      const pS = rankSum > 0 ? rankWeights[i] / rankSum : 1 / n;
      const pC = staleSum > 0 ? staleWeights[i] / staleSum : 1 / n;
      const p = (1 - s) * pS + s * pC;
      result.push({ entry: list[i], prob: p });
    }
    return result;
  }

  /**
   * Samples either a freshly generated task or a prioritized replay task from the archive.
   */
  public sample(
    generateNewTask: () => TaskSpec,
    rng: () => number = Math.random,
  ): { mode: 'new' | 'replay'; task: TaskSpec } {
    this.stepClock += 1;

    const canReplay =
      this.entries.size >= this.config.minWarmSize &&
      this.entries.size > 0 &&
      rng() < this.config.replayProb;

    if (!canReplay) {
      this.newCount += 1;
      return { mode: 'new', task: generateNewTask() };
    }

    const dist = this.computeSamplingProbabilities();
    const u = rng();
    let acc = 0;
    let chosen = dist[dist.length - 1].entry;
    for (let i = 0; i < dist.length; i++) {
      acc += dist[i].prob;
      if (u <= acc) {
        chosen = dist[i].entry;
        break;
      }
    }

    chosen.lastSampledStep = this.stepClock;
    this.replayCount += 1;
    return { mode: 'replay', task: cloneTaskSpec(chosen.task) };
  }

  /**
   * Advances internal step clock without sampling (useful for testing staleness drift).
   */
  public advanceClock(steps = 1): void {
    this.stepClock += Math.max(0, Math.floor(steps));
  }

  public getStats(): PLRArchiveStats {
    let sumRaw = 0;
    let maxRaw = 0;
    let sumNorm = 0;
    for (const e of this.entries.values()) {
      sumRaw += e.rawRegret;
      sumNorm += e.normalizedRegret;
      if (e.rawRegret > maxRaw) maxRaw = e.rawRegret;
    }
    const n = Math.max(1, this.entries.size);
    return {
      size: this.entries.size,
      maxSize: this.config.maxSize,
      avgRegret: this.entries.size > 0 ? sumRaw / n : 0,
      maxRegret: maxRaw,
      avgNormalizedRegret: this.entries.size > 0 ? sumNorm / n : 0,
      replayCount: this.replayCount,
      newCount: this.newCount,
      evictions: this.evictions,
      stepClock: this.stepClock,
    };
  }

  public reset(): void {
    this.entries.clear();
    this.perLoopStats.clear();
    this.stepClock = 0;
    this.replayCount = 0;
    this.newCount = 0;
    this.evictions = 0;
  }

  public toJSON(): PLRArchiveJSON {
    const perLoopObj: Record<string, RunningRegretStats> = {};
    for (const [k, v] of this.perLoopStats.entries()) {
      perLoopObj[String(k)] = { ...v };
    }
    return {
      config: { ...this.config },
      stepClock: this.stepClock,
      replayCount: this.replayCount,
      newCount: this.newCount,
      evictions: this.evictions,
      entries: this.getEntries(),
      perLoopStats: perLoopObj,
    };
  }

  public static fromJSON(json: PLRArchiveJSON): PLRArchive {
    const arch = new PLRArchive(json.config);
    arch.stepClock = json.stepClock ?? 0;
    arch.replayCount = json.replayCount ?? 0;
    arch.newCount = json.newCount ?? 0;
    arch.evictions = json.evictions ?? 0;
    for (const e of json.entries ?? []) {
      arch.entries.set(e.task.id, {
        ...e,
        task: cloneTaskSpec(e.task),
      });
    }
    for (const [k, st] of Object.entries(json.perLoopStats ?? {})) {
      arch.perLoopStats.set(Number(k), { ...st });
    }
    return arch;
  }
}
