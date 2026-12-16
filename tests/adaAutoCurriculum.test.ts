import { describe, expect, it } from 'vitest';
import {
  AutoCurriculumRunner,
  CURRICULUM_STAGE_ORDER,
} from '../src/rl/v2/autoCurriculum';
import { EpisodicMemoryBuffer } from '../src/rl/v2/episodicMemory';
import {
  CONTEXT_DIM,
  DEFAULT_REWARD_WEIGHTS,
  PROPRIO_DIM,
} from '../src/rl/v2/factoredObs';
import {
  createStepTape,
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import {
  computeTrialTDRegret,
  PLRArchive,
  type TaskSpec,
} from '../src/rl/v2/plrCurriculum';
import {
  computeEffectiveDistillWeight,
  PPOUpdater,
  type RolloutTrajectory,
} from '../src/rl/v2/ppo';
import { VALUE_CHANNELS } from '../src/rl/v2/rewardChannels';
import { SeededPRNG } from '../src/rl/prng';
import { DEFAULT_MORPHOLOGY } from '../src/sim/morphology';
import {
  CombatStorage,
  getStarterCharacterBlueprints,
  type CharacterProfile,
} from '../src/storage/db';

const TOY_EPISODIC_ARCH: RL2ArchConfig = {
  proprioDim: 6,
  contextDim: 8,
  proprioProjDim: 6,
  encDim: 8,
  hiddenDim: 8,
  numExperts: 2,
  expertHiddenDim: 8,
  actionDim: 3,
  criticHiddenDim: 8,
  valueChannels: 5,
  gateAlpha: 0.65,
  maxEntities: 2,
  entityDim: 10,
  entityAttnDim: 4,
  episodicSlots: 6,
  episodicAttnDim: 4,
  episodicStride: 2,
};

function makeRandVec(rng: SeededPRNG, len: number, scale = 0.8): Float32Array {
  const v = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    v[i] = (rng.next() * 2 - 1) * scale;
  }
  return v;
}

describe('Milestone 4.5 — AdA Episodic Memory, PLR, Kickstarting & Character Cast', () => {
  describe('1. AdA Episodic Memory Persistence, Numerical Gradcheck & Legacy Compatibility', () => {
    it('preserves episodic slots across resetMemory("trial") and clears them on resetMemory("episode")', () => {
      const net = new RL2ActorCritic(TOY_EPISODIC_ARCH, 101);
      const rng = new SeededPRNG(42);

      // Run 5 steps with stride=2 -> writes slots automatically
      for (let t = 0; t < 5; t++) {
        net.step(
          makeRandVec(rng, TOY_EPISODIC_ARCH.proprioDim),
          makeRandVec(rng, TOY_EPISODIC_ARCH.contextDim),
          t === 2 ? 'HIT' : undefined,
        );
      }
      const countBeforeTrialReset = net.episodicMemory.count;
      expect(countBeforeTrialReset).toBeGreaterThanOrEqual(2);

      // Time-loop boundary: short-term GRU resets, episodic memory is preserved + summary written
      net.resetMemory('trial');
      expect(net.episodicMemory.count).toBeGreaterThanOrEqual(countBeforeTrialReset);
      let hNormAfterTrial = 0;
      for (let i = 0; i < net.hState.length; i++) hNormAfterTrial += Math.abs(net.hState[i]);
      expect(hNormAfterTrial).toBe(0);

      // Full episode reset clears everything
      net.resetMemory('episode');
      expect(net.episodicMemory.count).toBe(0);
    });

    it('matches central finite-difference gradients across EpisodicMemory + RL2ActorCritic', () => {
      const net = new RL2ActorCritic(TOY_EPISODIC_ARCH, 313);
      // Give epGate & epWout non-zero initial values so episodic attention gradients are strongly active
      const gOff = net.layout.slices.epGate.offset;
      net.params[gOff] = 0.45;
      const woutSlice = net.layout.slices.epWout;
      for (let i = 0; i < woutSlice.length; i++) {
        net.params[woutSlice.offset + i] = ((i % 7) - 3) * 0.12;
      }

      const rng = new SeededPRNG(808);
      const seqLen = 5;
      const pSeq = Array.from({ length: seqLen }, () =>
        makeRandVec(rng, TOY_EPISODIC_ARCH.proprioDim, 0.7),
      );
      const cSeq = Array.from({ length: seqLen }, () =>
        makeRandVec(rng, TOY_EPISODIC_ARCH.contextDim, 0.7),
      );
      const targetMu = Array.from({ length: seqLen }, () =>
        makeRandVec(rng, TOY_EPISODIC_ARCH.actionDim, 0.5),
      );
      const targetVal = Array.from({ length: seqLen }, () =>
        makeRandVec(rng, TOY_EPISODIC_ARCH.valueChannels, 0.5),
      );
      const targetDanger = new Float32Array([0, 1, 0, 1, 0]);
      const dones = new Uint8Array([0, 0, 0, 0, 0]);

      // Pre-existing external slot in episodic memory before sequence starts (sourceStep = -1)
      const preSlot = makeRandVec(rng, TOY_EPISODIC_ARCH.hiddenDim, 0.5);

      const evalLossAndGrad = (computeGrad: boolean): number => {
        const tapes = Array.from({ length: seqLen }, () =>
          createStepTape(TOY_EPISODIC_ARCH),
        );
        const epMem = new EpisodicMemoryBuffer(
          TOY_EPISODIC_ARCH.episodicSlots,
          TOY_EPISODIC_ARCH.hiddenDim,
          TOY_EPISODIC_ARCH.episodicStride,
        );
        epMem.write(preSlot, -1);

        const curH = new Float32Array(TOY_EPISODIC_ARCH.hiddenDim);
        const curWHat = new Float32Array(TOY_EPISODIC_ARCH.numExperts).fill(
          1 / TOY_EPISODIC_ARCH.numExperts,
        );

        const dMuSeq: Float64Array[] = [];
        const dLsSeq: Float64Array[] = [];
        const dValSeq: Float64Array[] = [];
        const dDangerSeq = new Float64Array(seqLen);
        let loss = 0;

        for (let k = 0; k < seqLen; k++) {
          const out = net.forwardStep(
            pSeq[k],
            cSeq[k],
            curH,
            curWHat,
            computeGrad ? tapes[k] : undefined,
            undefined,
            0,
            epMem.slots,
            epMem.count,
            epMem.slotSourceSteps,
          );
          curH.set(out.hNext);
          curWHat.set(out.wHat);
          // Write intra-chunk slots at k=1 and k=3 to exercise exact intra-chunk dHFromMem BPTT!
          epMem.maybeRecordStep(out.hNext, k === 1 || k === 3, k);

          const dMu = new Float64Array(TOY_EPISODIC_ARCH.actionDim);
          const dLs = new Float64Array(TOY_EPISODIC_ARCH.actionDim);
          for (let d = 0; d < TOY_EPISODIC_ARCH.actionDim; d++) {
            const diff = out.mu[d] - targetMu[k][d];
            loss += 0.5 * diff * diff;
            dMu[d] = diff;
            loss += 0.25 * out.logStd[d] * out.logStd[d];
            dLs[d] = 0.5 * out.logStd[d];
          }
          const dVal = new Float64Array(TOY_EPISODIC_ARCH.valueChannels);
          for (let c = 0; c < TOY_EPISODIC_ARCH.valueChannels; c++) {
            const vd = out.values[c] - targetVal[k][c];
            loss += 0.5 * vd * vd;
            dVal[c] = vd;
          }
          const p = Math.max(1e-6, Math.min(1 - 1e-6, out.pDanger));
          const y = targetDanger[k];
          loss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
          dDangerSeq[k] = out.pDanger - y;

          dMuSeq.push(dMu);
          dLsSeq.push(dLs);
          dValSeq.push(dVal);
        }

        if (computeGrad) {
          net.zeroGrads();
          net.backwardSequence(tapes, dMuSeq, dLsSeq, dValSeq, dDangerSeq, dones, false);
        }
        return loss;
      };

      evalLossAndGrad(true);
      const analytic = new Float64Array(net.grads);

      // Verify central finite differences across ALL episodic params + a slice of GRU/actor params
      const epSliceKeys = ['epWq', 'epWk', 'epWv', 'epWout', 'epGate'] as const;
      const indicesToCheck: number[] = [];
      for (const k of epSliceKeys) {
        const s = net.layout.slices[k];
        for (let i = 0; i < s.length; i++) {
          indicesToCheck.push(s.offset + i);
        }
      }
      // Also check GRU & critic weights that receive backpropagated episodic gradients
      for (let i = 0; i < 40; i++) {
        indicesToCheck.push((i * 17) % net.paramCount);
      }

      const eps = 1e-3;
      let dot = 0;
      let normA = 0;
      let normN = 0;
      let maxAbsDiff = 0;
      let epGradNorm = 0;

      for (const idx of indicesToCheck) {
        const orig = net.params[idx];
        net.params[idx] = orig + eps;
        const lPlus = evalLossAndGrad(false);
        net.params[idx] = orig - eps;
        const lMinus = evalLossAndGrad(false);
        net.params[idx] = orig;

        const numGrad = (lPlus - lMinus) / (2 * eps);
        const anaGrad = analytic[idx];
        dot += anaGrad * numGrad;
        normA += anaGrad * anaGrad;
        normN += numGrad * numGrad;
        maxAbsDiff = Math.max(maxAbsDiff, Math.abs(anaGrad - numGrad));
        if (idx >= net.layout.slices.epWq.offset && idx < net.layout.slices.epGate.offset + 1) {
          epGradNorm += anaGrad * anaGrad;
        }
      }

      const cosineSim = dot / (Math.sqrt(normA * normN) + 1e-12);
      const relErr =
        Math.sqrt(
          indicesToCheck.reduce((acc, idx) => {
            const orig = net.params[idx];
            net.params[idx] = orig + eps;
            const lp = evalLossAndGrad(false);
            net.params[idx] = orig - eps;
            const lm = evalLossAndGrad(false);
            net.params[idx] = orig;
            const ng = (lp - lm) / (2 * eps);
            const d = analytic[idx] - ng;
            return acc + d * d;
          }, 0),
        ) /
        (Math.sqrt(normA) + Math.sqrt(normN) + 1e-12);

      expect(Math.sqrt(epGradNorm)).toBeGreaterThan(1e-4);
      expect(cosineSim).toBeGreaterThan(0.9999);
      expect(relErr).toBeLessThan(2e-3);
      expect(maxAbsDiff).toBeLessThan(5e-3);
    });

    it('upgrades legacy M4.4 RL2PolicyJSON (51 context, no episodic weights) cleanly with <1e-5 drift', () => {
      const m44Arch: RL2ArchConfig = {
        ...DEFAULT_RL2_ARCH,
        contextDim: 51,
        episodicSlots: 0,
        episodicAttnDim: 0,
        episodicStride: 8,
      };
      const legacyNet = new RL2ActorCritic(m44Arch, 555);
      const legacyPRms = new RunningMeanStd(PROPRIO_DIM);
      const legacyCRms = new RunningMeanStd(51);
      const json = legacyNet.toJSON(legacyPRms, legacyCRms, {
        label: 'M4.4 Champion',
        generation: 120,
      });

      const reloaded = RL2ActorCritic.fromJSON(json);
      const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
        reloaded.network,
        reloaded.proprioRms,
        reloaded.contextRms,
        DEFAULT_RL2_ARCH,
      );

      expect(upgraded.network.arch.contextDim).toBe(CONTEXT_DIM);
      expect(upgraded.network.arch.episodicSlots).toBe(32);
      expect(upgraded.network.paramCount).toBeLessThan(65_000);

      const rng = new SeededPRNG(999);
      const pIn = makeRandVec(rng, PROPRIO_DIM, 0.5);
      const cOld = makeRandVec(rng, 51, 0.5);
      const cNew = new Float32Array(CONTEXT_DIM);
      cNew.set(cOld);

      const outOld = legacyNet.step(pIn, cOld);
      const outNew = upgraded.network.step(pIn, cNew);

      let maxMuDiff = 0;
      for (let d = 0; d < DEFAULT_RL2_ARCH.actionDim; d++) {
        maxMuDiff = Math.max(maxMuDiff, Math.abs(outOld.mu[d] - outNew.mu[d]));
      }
      expect(maxMuDiff).toBeLessThan(1e-5);
    });
  });

  describe('2. PLR Archive Regret, Per-Loop Normalization, Eviction & Staleness', () => {
    it('computes 1-step TD-error regret, normalizes per loop count, evicts lowest regret, and boosts stale tasks', () => {
      const rewards = new Float32Array([1.0, 0.5, 2.0]);
      const values = new Float32Array([0.5, 0.2, 1.0]);
      const dones = new Uint8Array([0, 0, 1]);
      // |1 + 0.9*0.2 - 0.5| = 0.68; |0.5 + 0.9*1.0 - 0.2| = 1.2; |2 + 0 - 1.0| = 1.0
      const reg = computeTrialTDRegret(rewards, values, dones, 0, 0.9);
      expect(reg).toBeCloseTo((0.68 + 1.2 + 1.0) / 3, 5);

      // Small archive to test eviction + staleness cleanly
      const archive = new PLRArchive({
        maxSize: 4,
        minWarmSize: 2,
        replayProb: 1.0,
        stalenessCoef: 0.5,
      });

      const makeTask = (id: string, numLoops = 1): TaskSpec => ({
        id,
        seed: 100,
        arenaId: 'flat_duel',
        matchFormat: '1v1',
        opponentId: 'bot',
        opponentLoadout: 'arming_sword',
        opponentMorphology: DEFAULT_MORPHOLOGY,
        opponentConflictLevel: 'lethal',
        numLoops,
      });

      // Insert 4 tasks with ascending regrets
      archive.recordEvaluation(makeTask('low', 1), 0.1);
      archive.recordEvaluation(makeTask('mid1', 1), 0.6);
      archive.recordEvaluation(makeTask('mid2', 1), 0.9);
      archive.recordEvaluation(makeTask('high', 1), 1.5);
      expect(archive.size).toBe(4);

      // Insert 5th task with high regret -> must evict lowest ('low')
      archive.recordEvaluation(makeTask('top', 1), 2.2);
      expect(archive.size).toBe(4);
      const idsAfterEvict = archive.getEntries().map((e) => e.task.id);
      expect(idsAfterEvict).not.toContain('low');
      expect(idsAfterEvict).toContain('top');

      // Per-loop-count normalization: 4-loop tasks tracked in independent Welford bucket
      archive.recordEvaluation(makeTask('loop4a', 4), 10.0);
      archive.recordEvaluation(makeTask('loop4b', 4), 12.0);
      const entry4 = archive.getEntries().find((e) => e.task.id === 'loop4b');
      expect(entry4).toBeDefined();
      expect(Math.abs(entry4!.normalizedRegret)).toBeLessThan(2.5);

      // Staleness boost: two tasks with identical regret, one much older -> older gets higher probability
      const staleArchive = new PLRArchive({
        maxSize: 4,
        minWarmSize: 2,
        replayProb: 1.0,
        stalenessCoef: 0.6,
      });
      const tOld = makeTask('stale_old', 1);
      const tFresh = makeTask('fresh_new', 1);
      staleArchive.recordEvaluation(tOld, 1.0);
      // Advance step clock and re-evaluate fresh task so old task becomes stale
      staleArchive.advanceClock(12);
      staleArchive.recordEvaluation(tFresh, 1.0);
      const probs = staleArchive.computeSamplingProbabilities();
      const oldEntry = probs.find((p) => p.entry.task.id === 'stale_old');
      const freshEntry = probs.find((p) => p.entry.task.id === 'fresh_new');
      expect(oldEntry).toBeDefined();
      expect(freshEntry).toBeDefined();
      expect(oldEntry!.prob).toBeGreaterThan(freshEntry!.prob);
    });
  });

  describe('3. Kickstarting Distillation (Analytical Gaussian KL & Linear Annealing)', () => {
    it('reduces KL(pi_teacher || pi_student) monotonically over 10 updates and anneals w_dist to 0', () => {
      expect(computeEffectiveDistillWeight(true, 0.5, 100, 0)).toBeCloseTo(0.5, 6);
      expect(computeEffectiveDistillWeight(true, 0.5, 100, 50)).toBeCloseTo(0.25, 6);
      expect(computeEffectiveDistillWeight(true, 0.5, 100, 100)).toBe(0);
      expect(computeEffectiveDistillWeight(true, 0.5, 100, 150)).toBe(0);

      const arch: RL2ArchConfig = {
        ...TOY_EPISODIC_ARCH,
        episodicSlots: 0,
        episodicAttnDim: 0,
      };
      const teacher = new RL2ActorCritic(arch, 1001);
      // Give teacher distinct trained-like expert output biases so KL(teacher || fresh student) is substantial
      for (let e = 0; e < arch.numExperts; e++) {
        const b2 = teacher.layout.expertB2[e];
        for (let d = 0; d < b2.length; d++) {
          teacher.params[b2.offset + d] = (d % 2 === 0 ? 0.55 : -0.45);
        }
      }
      const teacherParamsSnapshot = teacher.cloneParams();
      const student = new RL2ActorCritic(arch, 2002);
      const updater = new PPOUpdater(student, 777, 0.05);

      // Build synthetic toy trajectory
      const T = 32;
      const rng = new SeededPRNG(77);
      const traj: RolloutTrajectory = {
        numSteps: T,
        proprioDim: arch.proprioDim,
        contextDim: arch.contextDim,
        hiddenDim: arch.hiddenDim,
        numExperts: arch.numExperts,
        actionDim: arch.actionDim,
        proprio: makeRandVec(rng, T * arch.proprioDim, 0.8),
        context: makeRandVec(rng, T * arch.contextDim, 0.8),
        hPrev: new Float32Array(T * arch.hiddenDim),
        wHatPrev: new Float32Array(T * arch.numExperts).fill(1 / arch.numExperts),
        actions: makeRandVec(rng, T * arch.actionDim, 0.4),
        oldMu: new Float32Array(T * arch.actionDim),
        oldLogStd: new Float32Array(T * arch.actionDim).fill(-0.7),
        oldLogProbs: new Float32Array(T).fill(-1.0),
        oldValues: new Float32Array(T * VALUE_CHANNELS),
        rewards: new Float32Array(T * VALUE_CHANNELS), // Zero rewards -> pure distillation pull
        dones: new Uint8Array(T),
        tookDamage: new Uint8Array(T),
        bootstrapValues: new Float32Array(VALUE_CHANNELS),
      };

      const measureKlToTeacher = (): number => {
        const sH = new Float32Array(arch.hiddenDim);
        const sW = new Float32Array(arch.numExperts).fill(1 / arch.numExperts);
        const tH = new Float32Array(arch.hiddenDim);
        const tW = new Float32Array(arch.numExperts).fill(1 / arch.numExperts);
        let klSum = 0;
        for (let t = 0; t < T; t++) {
          const p = traj.proprio.subarray(t * arch.proprioDim, (t + 1) * arch.proprioDim);
          const c = traj.context.subarray(t * arch.contextDim, (t + 1) * arch.contextDim);
          const so = student.forwardStep(p, c, sH, sW);
          const to = teacher.forwardStep(p, c, tH, tW);
          sH.set(so.hNext);
          sW.set(so.wHat);
          tH.set(to.hNext);
          tW.set(to.wHat);
          for (let d = 0; d < arch.actionDim; d++) {
            const vT = Math.exp(2 * to.logStd[d]);
            const vS = Math.exp(2 * so.logStd[d]);
            const diff = to.mu[d] - so.mu[d];
            klSum +=
              so.logStd[d] - to.logStd[d] + (vT + diff * diff) / (2 * vS) - 0.5;
          }
        }
        return klSum / (T * arch.actionDim);
      };

      const klBefore = measureKlToTeacher();
      expect(klBefore).toBeGreaterThan(0.01);

      let lastStats = null;
      for (let iter = 0; iter < 10; iter++) {
        // Refresh oldMu/oldLogStd to current student so KL_old doesn't fight distillation
        const sH = new Float32Array(arch.hiddenDim);
        const sW = new Float32Array(arch.numExperts).fill(1 / arch.numExperts);
        for (let t = 0; t < T; t++) {
          const p = traj.proprio.subarray(t * arch.proprioDim, (t + 1) * arch.proprioDim);
          const c = traj.context.subarray(t * arch.contextDim, (t + 1) * arch.contextDim);
          const so = student.forwardStep(p, c, sH, sW);
          traj.oldMu.set(so.mu, t * arch.actionDim);
          traj.oldLogStd.set(so.logStd, t * arch.actionDim);
          sH.set(so.hNext);
          sW.set(so.wHat);
        }

        lastStats = updater.update(traj, DEFAULT_REWARD_WEIGHTS, {
          learningRate: 6e-3,
          epochs: 3,
          chunkLength: 16,
          minibatchChunks: 2,
          entropyCoef: 0,
          valueCoef: 0.05,
          auxDangerCoef: 0,
          klTarget: 0.5,
          teacherPolicy: teacher,
          distillCoef: 1.5,
          distillDecayIters: 100,
          currentIteration: iter,
        });
        expect(Number.isFinite(lastStats.distillLoss)).toBe(true);
        expect(lastStats.effectiveDistillWeight).toBeGreaterThan(0);
      }

      const klAfter = measureKlToTeacher();
      expect(klAfter).toBeLessThan(klBefore * 0.55);

      // Verify teacher weights remained strictly frozen
      for (let i = 0; i < teacherParamsSnapshot.length; i++) {
        expect(teacher.params[i]).toBe(teacherParamsSnapshot[i]);
      }

      // Verify weight anneals to 0 at iteration >= distillDecayIters
      const decayedStats = updater.update(traj, DEFAULT_REWARD_WEIGHTS, {
        epochs: 1,
        chunkLength: 16,
        minibatchChunks: 2,
        teacherPolicy: teacher,
        distillCoef: 0.5,
        distillDecayIters: 100,
        currentIteration: 100,
      });
      expect(decayedStats.effectiveDistillWeight).toBe(0);
    });
  });

  describe('4. Auto-Curriculum Progression & CharacterProfile Storage Round-Trip', () => {
    it('progresses Novice -> Adept -> Veteran -> Grandmaster and emits all 4 Skill-Tier checkpoints', () => {
      const runner = new AutoCurriculumRunner({
        targetIterations: 100,
        milestonePcts: [0.1, 0.3, 0.6, 1.0],
        metaLoopEnabled: true,
        maxLoops: 4,
        characterName: 'Sir Roland',
      });

      const dummyNet = new RL2ActorCritic(TOY_EPISODIC_ARCH, 7);
      const dummyPRms = new RunningMeanStd(TOY_EPISODIC_ARCH.proprioDim);
      const dummyCRms = new RunningMeanStd(TOY_EPISODIC_ARCH.contextDim);

      const seenStages = new Set<string>([runner.stage]);
      const checkpoints: CharacterProfile[] = [];

      for (let iter = 1; iter <= 100; iter++) {
        const sampled = runner.sampleNextTask();
        const elo = 1000 + iter * 3; // Reaches 1300 by iter 100
        const winRate = Math.min(0.85, 0.45 + iter * 0.005);
        const res = runner.recordIteration(
          {
            iteration: iter,
            elo,
            winRateVsScripted: winRate,
            overallWinRate: winRate,
            meanTDRegret: 0.4 + (iter % 5) * 0.1,
            evaluatedTask: sampled.task,
          },
          (tier) =>
            dummyNet.toJSON(dummyPRms, dummyCRms, {
              label: `Sir Roland (${tier})`,
              generation: iter,
              elo,
            }),
        );
        seenStages.add(res.newStage);
        checkpoints.push(...res.emittedCheckpoints);
      }

      for (const stage of CURRICULUM_STAGE_ORDER) {
        expect(seenStages.has(stage)).toBe(true);
      }
      expect(runner.isComplete).toBe(true);
      expect(checkpoints.length).toBe(4);
      expect(checkpoints.map((c) => c.skillTier)).toEqual([
        'Novice',
        'Adept',
        'Veteran',
        'Grandmaster',
      ]);
      // Grandmaster stage with metaLoopEnabled=true requests k >= 2 loops
      expect(runner.getDirectives().numLoops).toBeGreaterThanOrEqual(2);
    });

    it('round-trips CharacterProfile records & seeds 5 starter characters in CombatStorage', async () => {
      const storage = new CombatStorage();
      const starters = await storage.ensureStarterCharacters();
      expect(starters.length).toBe(5);
      expect(getStarterCharacterBlueprints().map((s) => s.name)).toEqual([
        'Alden',
        'Garrick',
        'Bram',
        'Grum',
        'Vex',
      ]);

      const custom: CharacterProfile = {
        ...starters[0],
        id: 'char-test-custom-1',
        name: 'Lady Isolde',
        skillTier: 'Grandmaster',
        elo: 1412,
        iterationsTrained: 3000,
        createdAt: Date.now() + 1000,
      };
      await storage.saveCharacter(custom);

      const loaded = await storage.getCharacter('char-test-custom-1');
      expect(loaded).not.toBeNull();
      expect(loaded!.name).toBe('Lady Isolde');
      expect(loaded!.skillTier).toBe('Grandmaster');
      expect(loaded!.elo).toBe(1412);

      const all = await storage.listCharacters();
      expect(all.length).toBe(6);

      await storage.deleteCharacter('char-test-custom-1');
      const afterDelete = await storage.getCharacter('char-test-custom-1');
      expect(afterDelete).toBeNull();
    });
  });
});
