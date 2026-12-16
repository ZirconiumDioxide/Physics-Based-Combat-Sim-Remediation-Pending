import { describe, expect, it } from 'vitest';
import { evaluateSingleBout } from '../src/rl/boutEvaluator';
import { NeuralPolicy } from '../src/rl/network';
import { NeuralPolicyController, PassiveSparringBot } from '../src/rl/policyController';
import { fillPerturbationFromSeed, SeededRng } from '../src/rl/prng';
import { runDefensiveProbeSuite } from '../src/rl/probeTask';
import { HUMANOID_PARTS } from '../src/sim/humanoid';
import { CombatWorld } from '../src/sim/world';

/**
 * Centered rank-based fitness shaping in [-0.5, +0.5] (Salimans et al. 2017 OpenAI-ES).
 */
function computeCenteredRanks(rewards: number[]): Float32Array {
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

describe('Aegis Milestone 2: Pure-TS Micro-RL & Zero-Leak Reset Verification', () => {
  it('1. Reset & Leak Stability Test: 100 consecutive bouts on 1 CombatWorld with disarms & zero NaNs', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      seed: 1001,
    });

    const redPolicy = new NeuralPolicy(undefined, 11);
    const bluePolicy = new NeuralPolicy(undefined, 22);
    const redCtrl = new NeuralPolicyController(redPolicy, { label: 'Red Test NN' });
    const blueCtrl = new NeuralPolicyController(bluePolicy, { label: 'Blue Test NN' });
    const rng = new SeededRng(4242);
    const noise = new Float32Array(redPolicy.paramCount);

    let disarmsTriggered = 0;
    const totalBouts = 100;

    for (let bout = 0; bout < totalBouts; bout++) {
      // Perturb weights slightly each bout to exercise varied postures & limb velocities
      if (bout % 5 === 0) {
        rng.fillGaussian(noise);
        const w = redPolicy.getParams();
        for (let i = 0; i < w.length; i++) w[i] = noise[i] * 0.15;
        rng.fillGaussian(noise);
        const bw = bluePolicy.getParams();
        for (let i = 0; i < bw.length; i++) bw[i] = noise[i] * 0.15;
      }

      const telemetry = evaluateSingleBout(world, redCtrl, blueCtrl, {
        episodeSeed: 5000 + bout,
        maxSimSeconds: 0.75, // 180 physics substeps per bout -> 18,000 substeps across 100 resets
        shapingWeight: 1.0,
        collectGuardSamples: bout % 10 === 0,
      });

      expect(Number.isFinite(telemetry.totalReward)).toBe(true);
      expect(telemetry.simSteps).toBeGreaterThan(0);

      // Verify zero NaNs across all 30 rigid body parts and both weapons
      for (const fighterId of ['red', 'blue'] as const) {
        const rig = world.getFighterRig(fighterId);
        for (const part of HUMANOID_PARTS) {
          const t = rig.parts[part.name].translation();
          const r = rig.parts[part.name].rotation();
          expect(Number.isFinite(t.x)).toBe(true);
          expect(Number.isFinite(t.y)).toBe(true);
          expect(Number.isFinite(t.z)).toBe(true);
          expect(Number.isFinite(r.w)).toBe(true);
        }
        const weapon = world.getWeaponRig(fighterId);
        if (weapon.bladeBody) {
          const wt = weapon.bladeBody.translation();
          expect(Number.isFinite(wt.x) && Number.isFinite(wt.y) && Number.isFinite(wt.z)).toBe(
            true,
          );
        }
      }

      // Periodically trigger physical disarm and verify next reset cleanly re-attaches weapon
      if (bout % 10 === 0) {
        const didDisarm = world.disarmFighter('red', { x: 0.8, y: 1.5, z: 0.3 });
        expect(didDisarm).toBe(true);
        expect(world.getWeaponRig('red').disarmed).toBe(true);
        expect(world.getWeaponRig('red').attachedToHand).toBe(false);
        expect(world.getWeaponRig('red').looseBody).not.toBeNull();
        disarmsTriggered++;

        world.reset(9000 + bout, true);
        expect(world.getWeaponRig('red').disarmed).toBe(false);
        expect(world.getWeaponRig('red').attachedToHand).toBe(true);
        expect(world.getWeaponRig('red').looseBody).toBeNull();
        expect(world.getFighterRig('red').physiology.consciousness).toBe(1.0);
        expect(world.getFighterRig('blue').physiology.consciousness).toBe(1.0);
        expect(world.getFighterRig('red').physiology.bloodFraction).toBe(1.0);
        expect(world.getFighterRig('blue').physiology.bloodFraction).toBe(1.0);
        expect(world.getBoutPhase()).toBe('ACTIVE');
      }
    }

    expect(disarmsTriggered).toBe(10);
    world.dispose();
  }, 45000);

  it('2. Policy Serialization & Determinism Test: toJSON -> fromJSON produces bit-identical recurrent actions', () => {
    const original = new NeuralPolicy(undefined, 777);
    expect(original.paramCount).toBeGreaterThan(2500);
    expect(original.paramCount).toBeLessThan(6000);

    const payload = original.toJSON({
      name: 'Test Champion',
      generation: 12,
      elo: 1185,
      rulesetId: 'hema_blossfechten',
    });
    const roundTrippedJson = JSON.parse(JSON.stringify(payload));
    const restored = NeuralPolicy.fromJSON(roundTrippedJson);

    expect(restored.paramCount).toBe(original.paramCount);

    const obsRng = new SeededRng(98765);
    const obsVec = new Float32Array(original.arch.obsDim);

    // Run 30 recurrent ticks and assert bit-identical Float32Array outputs at every step
    const firstPassOutputs: Float32Array[] = [];
    for (let tick = 0; tick < 30; tick++) {
      for (let i = 0; i < obsVec.length; i++) {
        obsVec[i] = obsRng.randn() * 0.5;
      }
      const a1 = new Float32Array(original.forward(obsVec));
      const a2 = new Float32Array(restored.forward(obsVec));
      firstPassOutputs.push(a1);

      expect(a1.length).toBe(original.arch.actionDim);
      for (let j = 0; j < a1.length; j++) {
        expect(a2[j]).toBe(a1[j]);
        expect(a1[j]).toBeGreaterThanOrEqual(-1);
        expect(a1[j]).toBeLessThanOrEqual(1);
      }
    }

    // Verify resetHiddenState reproduces identical recurrent sequence from scratch
    restored.resetHiddenState();
    const replayRng = new SeededRng(98765);
    for (let tick = 0; tick < 30; tick++) {
      for (let i = 0; i < obsVec.length; i++) {
        obsVec[i] = replayRng.randn() * 0.5;
      }
      const replayOut = restored.forward(obsVec);
      const expectedOut = firstPassOutputs[tick];
      for (let j = 0; j < replayOut.length; j++) {
        expect(replayOut[j]).toBe(expectedOut[j]);
      }
    }
  });

  it('3. Learning Sanity Check: 8-generation headless Antithetic OpenAI-ES improves fitness over Gen 0', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      seed: 2025,
    });

    const basePolicy = new NeuralPolicy(undefined, 31415);
    const paramCount = basePolicy.paramCount;
    const theta = new Float32Array(basePolicy.getParams());
    const adamM = new Float32Array(paramCount);
    const adamV = new Float32Array(paramCount);
    const grad = new Float32Array(paramCount);
    const eps = new Float32Array(paramCount);
    const candWeights = new Float32Array(paramCount);

    const evalPolicy = new NeuralPolicy(basePolicy.arch, 1, theta);
    const evalCtrl = new NeuralPolicyController(evalPolicy, { label: 'ES Candidate' });
    const opponent = new PassiveSparringBot(7001);

    const evaluateWeights = (weights: Float32Array, seeds: number[]): number => {
      evalPolicy.setParams(weights);
      let sum = 0;
      for (const s of seeds) {
        const res = evaluateSingleBout(world, evalCtrl, opponent, {
          episodeSeed: s,
          maxSimSeconds: 1.5,
          shapingWeight: 1.0,
        });
        sum += res.totalReward;
      }
      return sum / seeds.length;
    };

    const benchmarkSeeds = [301, 302];
    const gen0Fitness = evaluateWeights(theta, benchmarkSeeds);

    const numPairs = 6; // 12 antithetic candidates per generation
    const sigma = 0.05;
    const lr = 0.014;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const adamEps = 0.05; // damped Adam prevents tiny noisy coordinates from snapping to +/-1
    const generations = 8;

    let bestGenMean = -Infinity;

    for (let gen = 1; gen <= generations; gen++) {
      const seeds: number[] = [];
      const rewards: number[] = [];
      const episodeSeed = 8000 + gen * 17;

      for (let p = 0; p < numPairs; p++) {
        const noiseSeed = gen * 1009 + p * 73 + 7;
        seeds.push(noiseSeed);
        fillPerturbationFromSeed(noiseSeed, eps);

        // +eps
        for (let i = 0; i < paramCount; i++) candWeights[i] = theta[i] + sigma * eps[i];
        const rPos = evaluateWeights(candWeights, [episodeSeed]);

        // -eps
        for (let i = 0; i < paramCount; i++) candWeights[i] = theta[i] - sigma * eps[i];
        const rNeg = evaluateWeights(candWeights, [episodeSeed]);

        rewards.push(rPos, rNeg);
      }

      const genMean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
      if (genMean > bestGenMean) bestGenMean = genMean;

      // Centered rank shaping + antithetic ES gradient + damped Adam update
      const ranks = computeCenteredRanks(rewards);
      grad.fill(0);
      const scale = 1 / (2 * numPairs * sigma);

      for (let p = 0; p < numPairs; p++) {
        fillPerturbationFromSeed(seeds[p], eps);
        const diff = (ranks[2 * p] - ranks[2 * p + 1]) * scale;
        for (let i = 0; i < paramCount; i++) {
          grad[i] += diff * eps[i];
        }
      }

      const bc1 = 1 - Math.pow(beta1, gen);
      const bc2 = 1 - Math.pow(beta2, gen);
      for (let i = 0; i < paramCount; i++) {
        const g = grad[i] - 1e-4 * theta[i];
        adamM[i] = beta1 * adamM[i] + (1 - beta1) * g;
        adamV[i] = beta2 * adamV[i] + (1 - beta2) * g * g;
        const mHat = adamM[i] / bc1;
        const vHat = adamV[i] / bc2;
        theta[i] += (lr * mHat) / (Math.sqrt(vHat) + adamEps);
      }
    }

    const finalFitness = evaluateWeights(theta, benchmarkSeeds);
    expect(Number.isFinite(gen0Fitness)).toBe(true);
    expect(Number.isFinite(finalFitness)).toBe(true);
    expect(finalFitness).toBeGreaterThan(gen0Fitness);

    // 4. Also verify 15-attack Defensive Probe Suite executes cleanly on the reused CombatWorld
    const probe = runDefensiveProbeSuite(world, theta);
    expect(probe.totalTrials).toBe(15);
    expect(probe.parriedOrEvadedPct).toBeGreaterThanOrEqual(0);
    expect(probe.parriedOrEvadedPct).toBeLessThanOrEqual(100);
    const totalBucketTrials =
      probe.breakdown.highCuts.trials +
      probe.breakdown.midThrusts.trials +
      probe.breakdown.lowCuts.trials;
    expect(totalBucketTrials).toBe(15);

    world.dispose();
  }, 120000);
});
