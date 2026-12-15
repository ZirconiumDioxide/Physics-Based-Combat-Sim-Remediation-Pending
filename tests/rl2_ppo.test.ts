import { describe, expect, it } from 'vitest';
import { SeededPRNG } from '../src/rl/prng';
import { CombatWorld } from '../src/sim/world';
import {
  CONTEXT_DIM,
  DEFAULT_REWARD_WEIGHTS,
  PROPRIO_DIM,
} from '../src/rl/v2/factoredObs';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { PBTManager } from '../src/rl/v2/pbtManager';
import { RL2PolicyController } from '../src/rl/v2/policyController';
import {
  computeMultiChannelGAE,
  PPOUpdater,
  type RolloutTrajectory,
} from '../src/rl/v2/ppo';
import { PSI_SCENARIOS, PSISampler } from '../src/rl/v2/psiSampler';
import { getDefaultRewardWeightsForRuleset, VALUE_CHANNELS } from '../src/rl/v2/rewardChannels';
import { collectRL2RolloutBatch } from '../src/rl/v2/rolloutCollector';

const HALF_LOG_2PI = 0.9189385332046727;

describe('RL 2.0 DPPO, Multi-Channel GAE, PBT/PFSP, PSI & CombatWorld Integration', () => {
  it('1. Multi-channel GAE respects episode done boundaries & 15-step future danger labeling', () => {
    const T = 6;
    const traj: RolloutTrajectory = {
      numSteps: T,
      proprioDim: 2,
      contextDim: 2,
      hiddenDim: 2,
      numExperts: 2,
      actionDim: 1,
      proprio: new Float32Array(T * 2),
      context: new Float32Array(T * 2),
      hPrev: new Float32Array(T * 2),
      wHatPrev: new Float32Array(T * 2),
      actions: new Float32Array(T),
      oldMu: new Float32Array(T),
      oldLogStd: new Float32Array(T),
      oldLogProbs: new Float32Array(T),
      oldValues: new Float32Array(T * VALUE_CHANNELS),
      rewards: new Float32Array(T * VALUE_CHANNELS),
      dones: new Uint8Array([0, 0, 1, 0, 0, 0]),
      tookDamage: new Uint8Array([0, 0, 0, 0, 1, 0]),
      bootstrapValues: new Float32Array([1.0, 0, 0, 0]),
    };

    // Episode 1: steps 0, 1, 2 (done at 2) — prize=1.0 at step 2
    traj.rewards[2 * VALUE_CHANNELS + 0] = 1.0;
    // Episode 2: steps 3, 4, 5 (non-terminal, bootstrap prize=1.0) — injury=-2.0 at step 4
    traj.rewards[4 * VALUE_CHANNELS + 1] = -2.0;

    const gamma = 0.9;
    const lam = 0.5;
    const gae = computeMultiChannelGAE(
      traj,
      { prize: 1, injury: 1, death: 1, energy: 1 },
      gamma,
      lam,
      15,
    );

    // At step 2 (done=1), nonTerminal = 0 => prize advantage = 1.0 (no leakage from ep 2!)
    expect(gae.channelAdvantages[2 * VALUE_CHANNELS + 0]).toBeCloseTo(1.0, 5);
    expect(gae.channelAdvantages[2 * VALUE_CHANNELS + 1]).toBeCloseTo(0.0, 5);

    // At step 1, prize advantage = 0 + gamma * lam * 1.0 = 0.45
    expect(gae.channelAdvantages[1 * VALUE_CHANNELS + 0]).toBeCloseTo(0.45, 5);

    // At step 5 (non-terminal, bootstrap V_prize = 1.0): delta = 0 + 0.9 * 1.0 - 0 = 0.9
    expect(gae.channelAdvantages[5 * VALUE_CHANNELS + 0]).toBeCloseTo(0.9, 5);

    // Danger target: tookDamage at step 4 (episode 2).
    // Episode 2 steps 3 and 4 should be 1.0; step 5 (after damage) is 0.0;
    // Episode 1 steps 0..2 MUST be 0.0 (cut by done at step 2)!
    expect(gae.dangerTargets[0]).toBe(0);
    expect(gae.dangerTargets[1]).toBe(0);
    expect(gae.dangerTargets[2]).toBe(0);
    expect(gae.dangerTargets[3]).toBe(1);
    expect(gae.dangerTargets[4]).toBe(1);
    expect(gae.dangerTargets[5]).toBe(0);
  });

  it('2. Delayed-memory recurrent toy task converges decisively with Truncated BPTT DPPO', () => {
    const toyArch: RL2ArchConfig = {
      proprioDim: 4,
      contextDim: 4,
      proprioProjDim: 4,
      encDim: 12,
      hiddenDim: 12,
      numExperts: 3,
      expertHiddenDim: 8,
      actionDim: 2,
      valueChannels: 4,
      criticHiddenDim: 12,
      gateAlpha: 0.45,
    };

    const net = new RL2ActorCritic(toyArch, 1337);
    const updater = new PPOUpdater(net, 555, 0.15);
    const rng = new SeededPRNG(909);

    const epLen = 10;
    const episodesPerBatch = 20;
    const batchSteps = epLen * episodesPerBatch;

    const runToyBatch = (): { traj: RolloutTrajectory; meanEpReward: number } => {
      const traj: RolloutTrajectory = {
        numSteps: batchSteps,
        proprioDim: toyArch.proprioDim,
        contextDim: toyArch.contextDim,
        hiddenDim: toyArch.hiddenDim,
        numExperts: toyArch.numExperts,
        actionDim: toyArch.actionDim,
        proprio: new Float32Array(batchSteps * toyArch.proprioDim),
        context: new Float32Array(batchSteps * toyArch.contextDim),
        hPrev: new Float32Array(batchSteps * toyArch.hiddenDim),
        wHatPrev: new Float32Array(batchSteps * toyArch.numExperts),
        actions: new Float32Array(batchSteps * toyArch.actionDim),
        oldMu: new Float32Array(batchSteps * toyArch.actionDim),
        oldLogStd: new Float32Array(batchSteps * toyArch.actionDim),
        oldLogProbs: new Float32Array(batchSteps),
        oldValues: new Float32Array(batchSteps * VALUE_CHANNELS),
        rewards: new Float32Array(batchSteps * VALUE_CHANNELS),
        dones: new Uint8Array(batchSteps),
        tookDamage: new Uint8Array(batchSteps),
        bootstrapValues: new Float32Array(VALUE_CHANNELS),
      };

      let idx = 0;
      let totalReward = 0;
      const pBuf = new Float32Array(toyArch.proprioDim);
      const cBuf = new Float32Array(toyArch.contextDim);

      for (let ep = 0; ep < episodesPerBatch; ep++) {
        net.resetRecurrentState();
        const cue = ep % 2 === 0 ? 1.0 : -1.0;
        const targetA0 = 0.65 * cue;
        const targetA1 = -0.65 * cue;

        for (let t = 0; t < epLen; t++) {
          pBuf.fill(0);
          pBuf[0] = t / epLen;
          pBuf[1] = 1.0;

          cBuf.fill(0);
          // Cue is ONLY visible at step t=0! GRU must retain it across steps 1..9
          cBuf[0] = t === 0 ? cue : 0.0;
          cBuf[1] = t >= 2 ? 1.0 : 0.0;

          traj.proprio.set(pBuf, idx * toyArch.proprioDim);
          traj.context.set(cBuf, idx * toyArch.contextDim);
          traj.hPrev.set(net.hState, idx * toyArch.hiddenDim);
          traj.wHatPrev.set(net.wHatState, idx * toyArch.numExperts);

          const out = net.step(pBuf, cBuf);
          let logProb = 0;
          const aOff = idx * toyArch.actionDim;
          for (let d = 0; d < toyArch.actionDim; d++) {
            const mu = out.mu[d];
            const ls = out.logStd[d];
            const std = Math.exp(ls);
            const act = mu + std * rng.nextGaussian();
            traj.actions[aOff + d] = act;
            traj.oldMu[aOff + d] = mu;
            traj.oldLogStd[aOff + d] = ls;
            const z = (act - mu) / std;
            logProb += -0.5 * z * z - ls - HALF_LOG_2PI;
          }
          traj.oldLogProbs[idx] = logProb;
          traj.oldValues.set(out.values, idx * VALUE_CHANNELS);

          // Delayed tracking reward after cue disappears
          const a0 = traj.actions[aOff];
          const a1 = traj.actions[aOff + 1];
          const errSq = (a0 - targetA0) ** 2 + (a1 - targetA1) ** 2;
          const rPrize = t >= 2 ? 1.0 - errSq : 0.0;
          traj.rewards[idx * VALUE_CHANNELS + 0] = rPrize;
          traj.tookDamage[idx] = cue > 0 && t === epLen - 2 ? 1 : 0;
          traj.dones[idx] = t === epLen - 1 ? 1 : 0;
          totalReward += rPrize;
          idx += 1;
        }
      }

      return { traj, meanEpReward: totalReward / episodesPerBatch };
    };

    let initialReward = 0;
    let finalReward = 0;

    for (let iter = 0; iter < 24; iter++) {
      const { traj, meanEpReward } = runToyBatch();
      if (iter === 0) initialReward = meanEpReward;
      if (iter === 23) finalReward = meanEpReward;

      const stats = updater.update(traj, DEFAULT_REWARD_WEIGHTS, {
        learningRate: 3.5e-3,
        epochs: 4,
        chunkLength: epLen,
        minibatchChunks: 5,
        entropyCoef: 0.005,
        klTarget: 0.03,
      });

      expect(Number.isFinite(stats.approxKl)).toBe(true);
      expect(Number.isFinite(stats.entropy)).toBe(true);
      expect(Number.isFinite(stats.gradNorm)).toBe(true);
      expect(Number.isFinite(stats.policyLoss)).toBe(true);
    }

    expect(finalReward).toBeGreaterThan(initialReward + 2.0);
  });

  it('3. PBTManager PFSP prioritizes tough opponents & exploit/explore clones leader with Enc-only warm-up', () => {
    const pbt = new PBTManager(4, 2025, 8);
    const pRms = new RunningMeanStd(PROPRIO_DIM);
    const cRms = new RunningMeanStd(CONTEXT_DIM);
    const agent = pbt.agents[0];

    // Hard opponent (passive: 0.05 winrate) vs easy opponent (defensive: 0.95 winrate)
    agent.winRateVs['bot:passive'] = 0.05;
    agent.winRateVs['bot:aggressive'] = 0.5;
    agent.winRateVs['bot:defensive'] = 0.95;

    const draws = pbt.selectPFSPOpponents(agent, pRms, cRms, 400, 0);
    let passiveCount = 0;
    let defensiveCount = 0;
    for (const d of draws) {
      if (d.kind === 'held_out' && d.botId === 'passive') passiveCount += 1;
      if (d.kind === 'held_out' && d.botId === 'defensive') defensiveCount += 1;
    }
    expect(passiveCount).toBeGreaterThan(defensiveCount * 2.5);

    // Exploit / Explore check
    pbt.agents[0].elo = 1250;
    pbt.agents[1].elo = 1040;
    pbt.agents[2].elo = 920; // worst
    pbt.agents[3].elo = 1110;
    pbt.agents[0].params[0] = 0.4321;
    pbt.agents[2].params[0] = -0.9999;

    expect(pbt.maybeExploitAndExplore(7, true)).toBeNull();

    const ev = pbt.maybeExploitAndExplore(8, true);
    expect(ev).not.toBeNull();
    expect(ev!.sourceAgentId).toBe(0);
    expect(ev!.replacedAgentId).toBe(2);
    expect(pbt.agents[2].params[0]).toBeCloseTo(0.4321, 5);
    expect(pbt.agents[2].freezeWarmupRemaining).toBe(2);
  });

  it('4. Headless CombatWorld DPPO end-to-end integration (3 iters, PSI floors, zero NaNs, deterministic replay)', async () => {
    const simEnv = {
      rulesetId: 'hema_blossfechten' as const,
      arenaId: 'flat_duel' as const,
      redLoadout: 'arming_sword' as const,
      blueLoadout: 'arming_sword' as const,
    };
    const world = await CombatWorld.create({
      ...simEnv,
      seed: 4040,
    });

    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 4040);
    const updater = new PPOUpdater(net, 4041);
    const proprioRms = new RunningMeanStd(PROPRIO_DIM);
    const contextRms = new RunningMeanStd(CONTEXT_DIM);
    const psi = new PSISampler();
    const rewardWeights = getDefaultRewardWeightsForRuleset(simEnv.rulesetId);
    const rng = new SeededPRNG(4042);

    for (let iter = 0; iter < 3; iter++) {
      const scenarios = Array.from({ length: 6 }, () => psi.sample(() => rng.next(), true));
      const summary = collectRL2RolloutBatch({
        world,
        simEnv,
        policyParams: net.cloneParams(),
        proprioRms,
        contextRms,
        rewardWeights,
        opponents: [
          { kind: 'held_out', botId: 'aggressive', seed: 100 + iter, label: 'Aggressive Bot', elo: 1080 },
          { kind: 'held_out', botId: 'passive', seed: 200 + iter, label: 'Passive Bot', elo: 950 },
        ],
        scenarios,
        targetControlSteps: 96,
        maxSimSeconds: 2.2,
        shapingWeight: 1.0,
        fullBodyUnlock: 1.0,
        generation: iter + 1,
        seed: 5000 + iter * 73,
      });

      expect(summary.trajectory.numSteps).toBe(96);
      proprioRms.merge(RunningMeanStd.fromJSON(summary.proprioRmsDelta));
      contextRms.merge(RunningMeanStd.fromJSON(summary.contextRmsDelta));
      for (const o of summary.psiOutcomes) {
        psi.recordOutcome(o.scenario, o.failed);
      }

      const stats = updater.update(summary.trajectory, rewardWeights, {
        epochs: 2,
        chunkLength: 16,
        minibatchChunks: 3,
      });

      expect(Number.isFinite(stats.approxKl)).toBe(true);
      expect(Number.isFinite(stats.entropy)).toBe(true);
      expect(Number.isFinite(stats.gradNorm)).toBe(true);
      expect(stats.updateMs).toBeGreaterThan(0);

      for (let i = 0; i < net.params.length; i++) {
        expect(Number.isFinite(net.params[i])).toBe(true);
      }
    }

    // Verify PSI probability floor guarantees even under extreme failure asymmetry
    for (let k = 0; k < 25; k++) {
      psi.recordOutcome('standard_neutral', false);
      psi.recordOutcome('mid_lunge_defense', true);
    }
    const probs = psi.getProbabilities();
    let probSum = 0;
    for (const s of PSI_SCENARIOS) {
      probSum += probs[s];
      if (s === 'standard_neutral') {
        expect(probs[s]).toBeGreaterThanOrEqual(0.35 - 1e-6);
      } else {
        expect(probs[s]).toBeGreaterThanOrEqual(0.05 - 1e-6);
      }
    }
    expect(probSum).toBeCloseTo(1.0, 5);
    expect(probs.mid_lunge_defense).toBeGreaterThan(probs.blade_bind);

    // Deterministic replay check via RL2PolicyJSON round-trip
    const policyJson = JSON.parse(
      JSON.stringify(net.toJSON(proprioRms, contextRms, { label: 'Trained RL2', generation: 3 })),
    );
    const ctrlA = RL2PolicyController.fromJSON(policyJson, { stochastic: false });
    const ctrlB = RL2PolicyController.fromJSON(policyJson, { stochastic: false });

    world.reset(7777, true);
    const obs = world.getObservation('red');
    const actA = ctrlA.decide(obs, 1 / 30);
    const actB = ctrlB.decide(obs, 1 / 30);

    expect(actA.moveVelocityXZ.x).toBeCloseTo(actB.moveVelocityXZ.x, 6);
    expect(actA.moveVelocityXZ.z).toBeCloseTo(actB.moveVelocityXZ.z, 6);
    expect(actA.facingYaw).toBeCloseTo(actB.facingYaw, 6);
    expect(actA.torsoTwistYaw).toBeCloseTo(actB.torsoTwistYaw, 6);

    const mindA = ctrlA.getMindSnapshot();
    const mindB = ctrlB.getMindSnapshot();
    expect(mindA.pDanger).toBeCloseTo(mindB.pDanger, 6);
    expect(mindA.expertWeights.length).toBe(6);
    const wSum = mindA.expertWeights.reduce((a, b) => a + b, 0);
    expect(wSum).toBeCloseTo(1.0, 4);
  }, 30_000);
});
