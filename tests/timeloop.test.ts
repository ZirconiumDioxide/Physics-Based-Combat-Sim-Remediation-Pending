import { describe, expect, it } from 'vitest';
import { ACTION_DIM } from '../src/rl/actionAdapter';
import { DEFAULT_RL2_ARCH, RL2ActorCritic } from '../src/rl/v2/network';
import { RL2PolicyController } from '../src/rl/v2/policyController';
import type { CombatWorld } from '../src/sim/world';
import {
  evaluateRaisedCosineEnvelope,
  sampleLatentBiasSpline,
} from '../src/timeloop/cueController';
import { ENCOUNTER_LIST, ENCOUNTERS } from '../src/timeloop/encounters';
import { runSingleLoop } from '../src/timeloop/loopRunner';
import {
  runAdAInContextSequence,
  searchLoopsSync,
  updateEnemyTells,
} from '../src/timeloop/loopSearcher';
import {
  computeMentalStrain,
  createDefaultTimelinePlan,
  createInitialEnemyTells,
  LATENT_BIAS_KNOT_DIMS,
  LATENT_BIAS_TOTAL_LEN,
  type LoopGhostFrame,
  type TimelinePlan,
} from '../src/timeloop/types';

interface FighterPoseSnap {
  pos: [number, number, number];
  rot: [number, number, number, number];
}

function captureAllFighterPoses(
  world: CombatWorld,
): Record<string, FighterPoseSnap> {
  const out: Record<string, FighterPoseSnap> = {};
  for (const id of world.getFighterIds()) {
    const rig = world.getFighterRig(id);
    const p = rig.parts.pelvis.translation();
    const r = rig.parts.pelvis.rotation();
    out[id] = {
      pos: [p.x, p.y, p.z],
      rot: [r.x, r.y, r.z, r.w],
    };
  }
  return out;
}

function assertGhostFramesFinite(frames: LoopGhostFrame[]): void {
  expect(frames.length).toBeGreaterThan(0);
  for (const f of frames) {
    expect(Number.isFinite(f.t)).toBe(true);
    for (const v of [
      ...f.pelvisPos,
      ...f.pelvisRot,
      ...f.torsoPos,
      ...f.headPos,
      ...f.handLPos,
      ...f.handRPos,
      ...f.footLPos,
      ...f.footRPos,
      ...(f.weaponTipPos ?? []),
    ]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  }
}

describe('Milestone 4.6: Headless Time-Loop Core (src/timeloop/)', () => {
  it('1. Bit-Exact Prefix-Lock Determinism: t <= 2.0s matches within 1e-5 across all 3 fighters, cleanly diverges after 2.4s DUCK_EVADE', async () => {
    const enc = ENCOUNTERS.tavern_misunderstanding;
    const basePlan: TimelinePlan = createDefaultTimelinePlan(enc, 42, 'train_fast');

    let posesBaseAt2: Record<string, FighterPoseSnap> | null = null;
    let posesBaseAt3: Record<string, FighterPoseSnap> | null = null;

    const runBase = await runSingleLoop({
      encounter: enc,
      plan: basePlan,
      stopAtTime: 3.1,
      onControllerTick: (t, world) => {
        if (!posesBaseAt2 && t >= 2.0 - 1e-4) {
          posesBaseAt2 = captureAllFighterPoses(world);
        }
        if (!posesBaseAt3 && t >= 3.0 - 1e-4) {
          posesBaseAt3 = captureAllFighterPoses(world);
        }
      },
    });

    expect(posesBaseAt2).not.toBeNull();
    expect(posesBaseAt3).not.toBeNull();
    expect(runBase.actionTape.length).toBeGreaterThanOrEqual(60);

    // Lock the first 2.0s (60 ticks at 30 Hz) verbatim, then add a strong DUCK_EVADE at t = 2.4s
    const lockTime = 2.0;
    const lockSteps = Math.round(lockTime * 30);
    const branchedPlan: TimelinePlan = {
      ...basePlan,
      lockTime,
      lockedPrefixActions: runBase.actionTape
        .slice(0, lockSteps)
        .map((a) => new Float32Array(a)),
      cues: [
        {
          id: 'duck-24',
          startTime: 2.4,
          duration: 0.7,
          type: 'DUCK_EVADE',
          intensity: 1.0,
        },
      ],
    };

    let posesBranchAt2: Record<string, FighterPoseSnap> | null = null;
    let posesBranchAt3: Record<string, FighterPoseSnap> | null = null;

    await runSingleLoop({
      encounter: enc,
      plan: branchedPlan,
      stopAtTime: 3.1,
      onControllerTick: (t, world) => {
        if (!posesBranchAt2 && t >= 2.0 - 1e-4) {
          posesBranchAt2 = captureAllFighterPoses(world);
        }
        if (!posesBranchAt3 && t >= 3.0 - 1e-4) {
          posesBranchAt3 = captureAllFighterPoses(world);
        }
      },
    });

    expect(posesBranchAt2).not.toBeNull();
    expect(posesBranchAt3).not.toBeNull();

    // Assert ALL 3 fighters' positions & rotations at t = 2.0s match within 1e-5
    const ids = Object.keys(posesBaseAt2!);
    expect(ids.length).toBe(3);
    for (const id of ids) {
      const a = posesBaseAt2![id];
      const b = posesBranchAt2![id];
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(a.pos[i] - b.pos[i])).toBeLessThan(1e-5);
      }
      for (let i = 0; i < 4; i++) {
        expect(Math.abs(a.rot[i] - b.rot[i])).toBeLessThan(1e-5);
      }
    }

    // Assert clean divergence after t = 2.4s DUCK_EVADE cue (protagonist pelvis clearly shifted by t = 3.0s)
    const redA = posesBaseAt3!.red;
    const redB = posesBranchAt3!.red;
    const posDiff = Math.hypot(
      redA.pos[0] - redB.pos[0],
      redA.pos[1] - redB.pos[1],
      redA.pos[2] - redB.pos[2],
    );
    expect(posDiff).toBeGreaterThan(0.02);
  }, 30000);

  it('2. Smooth Raised-Cosine Cue Envelope, Spline Continuity & Compact <= 140 Ghost Frames', async () => {
    // Verify raised-cosine envelope is strictly in [0, 1], 0 outside, and continuous
    expect(evaluateRaisedCosineEnvelope(0.99, 1.0, 0.8)).toBe(0);
    expect(evaluateRaisedCosineEnvelope(1.0, 1.0, 0.8)).toBe(0);
    expect(evaluateRaisedCosineEnvelope(1.8, 1.0, 0.8)).toBe(0);
    expect(evaluateRaisedCosineEnvelope(1.4, 1.0, 0.8)).toBeCloseTo(1.0, 6);

    let prev = 0;
    for (let i = 0; i <= 100; i++) {
      const t = 0.9 + (i / 100) * 1.0;
      const val = evaluateRaisedCosineEnvelope(t, 1.0, 0.8);
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1);
      if (i > 0) {
        expect(Math.abs(val - prev)).toBeLessThan(0.12);
      }
      prev = val;
    }

    // Verify latent bias spline continuity across lockTime boundary
    const knots = new Float32Array(LATENT_BIAS_TOTAL_LEN).fill(0.5);
    const out = new Float32Array(LATENT_BIAS_KNOT_DIMS);
    expect(sampleLatentBiasSpline(knots, 1.5, 2.0, 7.5, out)).toBe(false);
    expect(sampleLatentBiasSpline(knots, 2.0, 2.0, 7.5, out)).toBe(true);
    expect(out[0]).toBeCloseTo(0, 6); // Smooth 0-entry at t === lockTime!
    sampleLatentBiasSpline(knots, 2.5, 2.0, 7.5, out);
    expect(out[0]).toBeCloseTo(0.5, 4);

    // Run full 7.5s tavern_misunderstanding loop with multiple cues
    const enc = ENCOUNTERS.tavern_misunderstanding;
    const plan: TimelinePlan = {
      ...createDefaultTimelinePlan(enc, 42, 'train_fast'),
      cues: [
        {
          id: 'c1',
          startTime: 0.6,
          duration: 0.7,
          type: 'SIDESTEP_LEFT',
          intensity: 0.9,
        },
        {
          id: 'c2',
          startTime: 1.8,
          duration: 0.6,
          type: 'FEINT_BAIT',
          intensity: 0.85,
        },
      ],
    };
    const res = await runSingleLoop({ encounter: enc, plan });

    assertGhostFramesFinite(res.ghostFrames);
    expect(res.ghostFrames.length).toBeLessThanOrEqual(140);
    expect(res.actionTape.length).toBeGreaterThan(0);
    for (const vec of res.actionTape) {
      expect(vec.length).toBe(ACTION_DIM);
      for (let i = 0; i < ACTION_DIM; i++) {
        expect(Number.isFinite(vec[i])).toBe(true);
      }
    }
    expect(Number.isFinite(res.loopScore)).toBe(true);
    expect(Number.isFinite(res.bioLedger.netFitness)).toBe(true);
    expect(typeof res.bioLedger.outcome).toBe('string');
  }, 20000);

  it('3. "Burn Loops" Search (N = 16) Improves/Preserves Score, Curates Ghost Archive & Replays Golden Plan Bit-Identically', async () => {
    const enc = ENCOUNTERS.tavern_misunderstanding;
    const basePlan = createDefaultTimelinePlan(enc, 42, 'train_fast');

    const loop1 = await runSingleLoop({ encounter: enc, plan: basePlan, loopNumber: 1 });
    const searchRes = await searchLoopsSync({
      encounter: enc,
      activePlan: basePlan,
      numCandidates: 16,
      searchSeed: 2026,
    });

    expect(searchRes.loopsBurned).toBe(16);
    expect(searchRes.allSummaries.length).toBe(16);
    expect(searchRes.bestLoop.loopScore).toBeGreaterThanOrEqual(loop1.loopScore - 1e-6);
    expect(searchRes.updatedGhostArchive.length).toBeGreaterThan(0);
    expect(searchRes.updatedGhostArchive.length).toBeLessThanOrEqual(6);

    // Re-running bestPlan reproduces the exact same loopScore & duration bit-identically!
    const goldenReplay = await runSingleLoop({
      encounter: enc,
      plan: searchRes.bestPlan,
      loopNumber: 99,
    });
    expect(goldenReplay.loopScore).toBe(searchRes.bestLoop.loopScore);
    expect(goldenReplay.duration).toBe(searchRes.bestLoop.duration);
    expect(goldenReplay.survived).toBe(searchRes.bestLoop.survived);
    expect(goldenReplay.victory).toBe(searchRes.bestLoop.victory);
  }, 120000);

  it('4. Diegetic Tell Unlocks Progress Across Clashes/Deaths & Mental Strain Scales Cleanly', async () => {
    const enc = ENCOUNTERS.tavern_misunderstanding;
    let tells = createInitialEnemyTells(enc);

    // Initially locked
    for (const t of Object.values(tells)) {
      expect(t.revealedMorphologyTraits).toBe(false);
      expect(t.revealedConflictLevel).toBe(false);
      expect(t.revealedNeuralMind).toBe(false);
    }

    const sampleLoop = await runSingleLoop({
      encounter: enc,
      plan: createDefaultTimelinePlan(enc, 42, 'train_fast'),
      stopAtTime: 1.5,
    });

    // Inject synthetic event markers to verify concrete event-note extraction too
    const syntheticLoop = {
      ...sampleLoop,
      survived: false,
      deathCause: 'MACE by Bran the Brawler',
      events: [
        ...sampleLoop.events,
        {
          id: 99901,
          time: 1.1,
          type: 'TRIPPED' as const,
          attacker: 'red',
          defender: 'blue',
          position: { x: 0, y: 0, z: 0 },
          normal: { x: 0, y: 1, z: 0 },
          forceVector: { x: 0, y: 0, z: 0 },
          impactSpeed: 0,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: 0,
          damage: 0,
          label: 'Tripped',
          heavy: false,
        },
        {
          id: 99902,
          time: 1.2,
          type: 'SURRENDER_EXECUTED' as const,
          attacker: 'blue_2',
          defender: 'red',
          position: { x: 0, y: 0, z: 0 },
          normal: { x: 0, y: 1, z: 0 },
          forceVector: { x: 0, y: 0, z: 0 },
          impactSpeed: 0,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: 0,
          damage: 20,
          label: 'Executed',
          heavy: true,
        },
      ],
    };

    // After 1 clash: traits + conflict level unlocked + notes recorded; neural mind still locked
    tells = updateEnemyTells(tells, enc, syntheticLoop);
    expect(tells.blue.revealedMorphologyTraits).toBe(true);
    expect(tells.blue.revealedConflictLevel).toBe(true);
    expect(tells.blue.revealedNeuralMind).toBe(false);
    expect(tells.blue.observedNotes).toContain('Tripped on cobblestone');
    expect(tells.blue_2.observedNotes).toContain('Executed yielded target');

    // After 3 clashes/deaths: revealedNeuralMind unlocks!
    tells = updateEnemyTells(tells, enc, syntheticLoop);
    tells = updateEnemyTells(tells, enc, syntheticLoop);
    expect(tells.blue.revealedNeuralMind).toBe(true);
    expect(tells.blue_2.revealedNeuralMind).toBe(true);
    expect(tells.blue.deathsToEnemy).toBeGreaterThanOrEqual(3);

    // Mental strain disabled stays strictly 0; enabled ramps cleanly after 10 deaths
    expect(computeMentalStrain(25, false)).toBe(0);
    expect(computeMentalStrain(5, true)).toBe(0);
    expect(computeMentalStrain(10, true)).toBe(0);
    expect(computeMentalStrain(25, true)).toBeCloseTo(0.5, 4);
    expect(computeMentalStrain(50, true)).toBe(1.0);
  }, 20000);

  it('5. AdA In-Context Multi-Loop Sequence (k = 3) Persists & Grows EpisodicMemory Across Trials, Wipes on Episode Reset', async () => {
    const enc = ENCOUNTERS.tavern_misunderstanding;
    const plan: TimelinePlan = {
      ...createDefaultTimelinePlan(enc, 42, 'train_fast'),
      maxDuration: 3.0,
      cues: [
        {
          id: 'ada-prompt-1',
          startTime: 0.4,
          duration: 0.6,
          type: 'SIDESTEP_RIGHT',
          intensity: 0.9,
        },
      ],
    };

    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 777);
    const protag = new RL2PolicyController(net, undefined, undefined, {
      name: 'AdA Test Policy',
      stochastic: false,
      seed: 777,
    });

    const seq = await runAdAInContextSequence({
      encounter: enc,
      plan,
      numLoops: 3,
      protagonistController: protag,
      applyCuesOnLoop1Only: true,
    });

    expect(seq.loops.length).toBe(3);
    expect(seq.episodicSlotsPerLoop.length).toBe(3);
    expect(seq.episodicSlotsPerLoop[0]).toBeGreaterThan(0);
    expect(seq.episodicSlotsPerLoop[1]).toBeGreaterThanOrEqual(
      seq.episodicSlotsPerLoop[0],
    );
    expect(seq.episodicSlotsPerLoop[2]).toBeGreaterThanOrEqual(
      seq.episodicSlotsPerLoop[1],
    );
    expect(net.episodicMemory.trialCount).toBeGreaterThanOrEqual(2);

    // Hard episode reset wipes EpisodicMemory completely
    protag.resetMemory('episode');
    expect(net.episodicMemory.count).toBe(0);
    expect(net.episodicMemory.trialCount).toBe(0);
  }, 30000);

  it('6. All 4 Encounter Presets Run Cleanly With Zero NaNs and Valid Ledgers', async () => {
    expect(ENCOUNTER_LIST.length).toBe(4);
    for (const enc of ENCOUNTER_LIST) {
      const plan = createDefaultTimelinePlan(enc, enc.defaultSeed, 'train_fast');
      const res = await runSingleLoop({ encounter: enc, plan });

      expect(res.duration).toBeGreaterThan(0);
      expect(Number.isFinite(res.loopScore)).toBe(true);
      expect(Number.isFinite(res.damageTaken)).toBe(true);
      expect(Number.isFinite(res.bioLedger.netFitness)).toBe(true);
      assertGhostFramesFinite(res.ghostFrames);
      expect(res.ghostFrames.length).toBeLessThanOrEqual(160);
    }
  }, 45000);
});
