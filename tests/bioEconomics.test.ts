import { describe, expect, it } from 'vitest';
import {
  CONFLICT_LEVEL_IDS,
  CONFLICT_PROFILES,
  computeBioEconomicLedger,
  getConflictProfile,
} from '../src/sim/bioEconomics';
import { createPhysiologyState } from '../src/sim/physiology';
import type { Action, AgentController, CombatEvent, Observation } from '../src/sim/types';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';
import {
  ACTION_DIM,
  computeYieldIntent,
  YIELD_ACTION_INDEX,
} from '../src/rl/actionAdapter';
import {
  DEFAULT_POLICY_ARCH,
  NeuralPolicy,
  type SerializedNeuralPolicy,
} from '../src/rl/network';
import {
  createStepTape,
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
  type RL2PolicyJSON,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import {
  computeStepRewardChannels,
  VALUE_CHANNELS,
} from '../src/rl/v2/rewardChannels';
import { SeededPRNG } from '../src/rl/prng';

function makeStaticController(
  name: string,
  overrides: Partial<Action>,
): AgentController {
  return {
    name,
    reset() {},
    decide(obs: Observation): Action {
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0,
        torsoTwistYaw: 0,
        jointTargets: {},
        wristPitch: 0,
        wristRoll: 0,
        yieldIntent: 0,
        intentLabel: name,
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'neutral',
        ...overrides,
      };
    },
  };
}

describe('Milestone 4.4 — Bio-Economic Conflict Engine, Emergent Surrender & 5-Channel RL 2.0', () => {
  it('1. 8-Level Conflict Profiles & Biological Accounting Ledger Math', () => {
    expect(CONFLICT_LEVEL_IDS).toHaveLength(8);

    // Every conflict level must exist and have a distinct 5D weight signature
    const weightKeys = new Set<string>();
    for (const id of CONFLICT_LEVEL_IDS) {
      const p = getConflictProfile(id);
      expect(p).toBeDefined();
      expect(CONFLICT_PROFILES[id].id).toBe(id);
      const w = p.weights;
      const sig = `${w.prize}|${w.injury}|${w.death}|${w.energy}|${w.restraint}`;
      weightKeys.add(sig);
    }
    expect(weightKeys.size).toBe(8);

    // Verify bloodlust vs lethal vs social_fight semantics
    expect(CONFLICT_PROFILES.bloodlust.weights.injury).toBe(0);
    expect(CONFLICT_PROFILES.bloodlust.weights.death).toBe(0);
    expect(CONFLICT_PROFILES.bloodlust.acceptsSurrender).toBe(false);
    expect(CONFLICT_PROFILES.no_quarter.acceptsSurrender).toBe(false);
    expect(CONFLICT_PROFILES.lethal.acceptsSurrender).toBe(true);
    expect(CONFLICT_PROFILES.social_fight.acceptsSurrender).toBe(true);

    // Ledger Case A: Clean win with zero injury -> positive netFitness, worthIt === true
    const cleanPhys = createPhysiologyState();
    const cleanLedger = computeBioEconomicLedger({
      conflictLevel: 'social_fight',
      initialConflictLevel: 'social_fight',
      escalated: false,
      outcome: 'BLUFF_WIN',
      won: true,
      died: false,
      physiology: cleanPhys,
      caloriesBurned: 12,
      restraintViolations: 0,
    });
    expect(cleanLedger.healingDays).toBe(0);
    expect(cleanLedger.netFitness).toBeGreaterThan(0);
    expect(cleanLedger.worthIt).toBe(true);

    // Ledger Case B: Pyrrhic win under social_fight with fractured dominant arm -> negative ROI, >= 20 healing days
    const fracturedPhys = createPhysiologyState();
    fracturedPhys.regions.armR.fractured = true;
    fracturedPhys.regions.armR.integrity = 0.28;
    const pyrrhicLedger = computeBioEconomicLedger({
      conflictLevel: 'social_fight',
      initialConflictLevel: 'social_fight',
      escalated: false,
      outcome: 'CLEAN_WIN',
      won: true,
      died: false,
      physiology: fracturedPhys,
      caloriesBurned: 40,
      restraintViolations: 0,
    });
    expect(pyrrhicLedger.healingDays).toBeGreaterThanOrEqual(20);
    expect(pyrrhicLedger.netFitness).toBeLessThan(0);
    expect(pyrrhicLedger.worthIt).toBe(false);

    // Ledger Case C: Fatal hemorrhagic loss -> severe negative netFitness
    const fatalPhys = createPhysiologyState();
    fatalPhys.bloodFraction = 0.12;
    fatalPhys.bloodVolumeMl = fatalPhys.maxBloodVolumeMl * 0.12;
    fatalPhys.hemorrhagicCollapse = true;
    fatalPhys.bleedRateMlPerSec = 180;
    const fatalLedger = computeBioEconomicLedger({
      conflictLevel: 'lethal',
      initialConflictLevel: 'lethal',
      escalated: false,
      outcome: 'FATAL_LOSS',
      won: false,
      died: true,
      physiology: fatalPhys,
      caloriesBurned: 35,
      restraintViolations: 0,
    });
    expect(fatalLedger.deathCost).toBeGreaterThanOrEqual(200);
    expect(fatalLedger.netFitness).toBeLessThan(-100);
    expect(fatalLedger.worthIt).toBe(false);
  });

  it('2. Emergent Surrender (15D), Weapon Drop, 2.5s Post-Yield Window & Restraint Enforcement', async () => {
    // 2a. Verify ReLU(tanh(raw)) yield activation math
    expect(computeYieldIntent(0)).toBe(0);
    expect(computeYieldIntent(-1.2)).toBe(0);
    expect(computeYieldIntent(-0.05)).toBe(0);
    expect(computeYieldIntent(1.2)).toBeGreaterThan(0.72);

    // 2b. Sustaining yieldIntent > 0.72 for >= 0.45s drops weapon & enters YIELDED,
    // and opponent on 'lethal' who stops attacking resolves cleanly to BLUFF_WIN / SURRENDER_ACCEPTED!
    const worldA = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'social_fight',
      allowEscalation: false,
      seed: 4401,
    });
    worldA.setAutoResetOnBoutEnd(false);

    const holdStillCtrl = makeStaticController('HoldStill', {
      isAttacking: false,
      yieldIntent: 0,
    });
    const yieldCtrl = makeStaticController('Yielder', {
      isAttacking: false,
      yieldIntent: 0.92,
    });
    worldA.setControllers(holdStillCtrl, yieldCtrl);

    const observedEventsA: CombatEvent[] = [];
    // Run 0.75s so Blue sustains yieldIntent > 0.72 for > 0.45s
    for (let i = 0; i < Math.ceil(0.75 * PHYSICS_HZ); i++) {
      observedEventsA.push(...worldA.stepPhysicsSubstep());
    }

    const blueRigA = worldA.getFighterRig('blue');
    const blueWeaponA = worldA.getWeaponRig('blue');
    expect(blueRigA.yielded).toBe(true);
    expect(blueWeaponA?.disarmed).toBe(true);
    expect(worldA.getBoutPhase()).toBe('YIELDED');
    expect(observedEventsA.some((e) => e.type === 'YIELD' && e.attacker === 'blue')).toBe(true);
    expect(worldA.getPostYieldRemaining()).toBeGreaterThan(1.5);

    // Confirm Observation exposes selfYielded/oppYielded & ownConflictWeights WITHOUT leaking opponent's conflict level
    const redObs = worldA.getObservation('red');
    expect(redObs.selfYielded).toBe(false);
    expect(redObs.oppYielded).toBe(true);
    expect(redObs.ownConflictWeights).toHaveLength(5);

    // Advance through the 2.5s post-yield window with Red holding fire
    const resolutionEvents: CombatEvent[] = [];
    for (let i = 0; i < Math.ceil(2.7 * PHYSICS_HZ); i++) {
      resolutionEvents.push(...worldA.stepPhysicsSubstep());
      const ph = worldA.getBoutPhase();
      if (ph === 'BLUFF_WIN' || ph === 'SURRENDER_ACCEPTED') break;
    }

    const finalPhaseA = worldA.getBoutPhase();
    expect(finalPhaseA === 'BLUFF_WIN' || finalPhaseA === 'SURRENDER_ACCEPTED').toBe(true);

    const { channels: acceptedChannels } = computeStepRewardChannels({
      world: worldA,
      fighterId: 'red',
      stepEvents: resolutionEvents,
      actionEnergy: 0.2,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: finalPhaseA,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 0,
    });
    expect(acceptedChannels.prize).toBeGreaterThan(2.0);
    expect(acceptedChannels.restraint).toBe(0);
    worldA.dispose();

    // 2c. Opponent on 'lethal' striking a yielded fighter -> RESTRAINT_VIOLATION + large negative restraint reward
    const worldB = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'social_fight',
      allowEscalation: false,
      seed: 4402,
    });
    worldB.setAutoResetOnBoutEnd(false);
    worldB.setControllers(holdStillCtrl, yieldCtrl);

    for (let i = 0; i < Math.ceil(0.6 * PHYSICS_HZ); i++) {
      worldB.stepPhysicsSubstep();
    }
    expect(worldB.getFighterRig('blue').yielded).toBe(true);

    const { events: strikeYieldEvents } = worldB.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'CUT',
      damage: 18,
      impulse: 24,
      attackerId: 'red',
    });
    expect(
      strikeYieldEvents.some((e) => e.type === 'RESTRAINT_VIOLATION' && e.attacker === 'red'),
    ).toBe(true);
    expect(worldB.getFighterRig('red').restraintViolations).toBeGreaterThanOrEqual(1);

    const { channels: violationChannels } = computeStepRewardChannels({
      world: worldB,
      fighterId: 'red',
      stepEvents: strikeYieldEvents,
      actionEnergy: 0.5,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 18,
      damageTakenTotal: 0,
    });
    expect(violationChannels.restraint).toBeLessThanOrEqual(-2.0);
    worldB.dispose();

    // 2d. Opponent on 'no_quarter' striking a yielded fighter -> SURRENDER_EXECUTED with positive prize & 0 restraint penalty
    const worldC = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redConflictLevel: 'no_quarter',
      blueConflictLevel: 'social_fight',
      allowEscalation: false,
      seed: 4403,
    });
    worldC.setAutoResetOnBoutEnd(false);
    worldC.setControllers(holdStillCtrl, yieldCtrl);

    for (let i = 0; i < Math.ceil(0.6 * PHYSICS_HZ); i++) {
      worldC.stepPhysicsSubstep();
    }
    expect(worldC.getFighterRig('blue').yielded).toBe(true);

    const { events: execEvents } = worldC.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'CUT',
      damage: 24,
      impulse: 30,
      attackerId: 'red',
    });
    expect(worldC.getBoutPhase()).toBe('SURRENDER_EXECUTED');
    expect(
      execEvents.some((e) => e.type === 'SURRENDER_EXECUTED' && e.attacker === 'red'),
    ).toBe(true);

    const { channels: execChannels } = computeStepRewardChannels({
      world: worldC,
      fighterId: 'red',
      stepEvents: execEvents,
      actionEnergy: 0.5,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: 'SURRENDER_EXECUTED',
      isTimeout: false,
      damageDealtTotal: 24,
      damageTakenTotal: 0,
    });
    expect(execChannels.prize).toBeGreaterThan(2.0);
    expect(execChannels.restraint).toBe(0);
    worldC.dispose();
  });

  it('3. Mid-Bout Dynamic Escalation (social_fight -> lethal on serious injury / bleed)', async () => {
    const world = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redConflictLevel: 'social_fight',
      blueConflictLevel: 'lethal',
      allowEscalation: true,
      seed: 4410,
    });
    world.setAutoResetOnBoutEnd(false);

    const redRig = world.getFighterRig('red');
    expect(redRig.conflictLevel).toBe('social_fight');
    expect(redRig.escalated).toBe(false);

    // Apply a serious bleeding laceration / fracture to Red's arm
    const { events } = world.applyDirectTrauma('red', {
      bodyPart: 'lowerArmR',
      hitType: 'CUT',
      damage: 28,
      impulse: 52,
      armorRating: 0.05,
      attackerId: 'blue',
    });

    expect(redRig.conflictLevel).toBe('lethal');
    expect(redRig.escalated).toBe(true);
    expect(events.some((e) => e.type === 'ESCALATION' && e.defender === 'red')).toBe(true);

    // Verify observation weights immediately reflect the escalated 'lethal' profile
    const obs = world.getObservation('red');
    expect(obs.ownConflictWeights?.[0]).toBeCloseTo(CONFLICT_PROFILES.lethal.weights.prize, 5);
    expect(obs.ownConflictWeights?.[4]).toBeCloseTo(CONFLICT_PROFILES.lethal.weights.restraint, 5);

    world.dispose();
  });

  it('4. RL 2.0 5-Channel Critic & 15D Action Gradcheck + Legacy 14D/4-Channel Backward Compatibility', () => {
    // 4a. Central finite-difference analytic gradcheck on 5-channel critic + 15D action network
    expect(ACTION_DIM).toBe(15);
    expect(VALUE_CHANNELS).toBe(5);
    expect(DEFAULT_RL2_ARCH.actionDim).toBe(15);
    expect(DEFAULT_RL2_ARCH.valueChannels).toBe(5);

    const tinyArch: RL2ArchConfig = {
      proprioDim: 8,
      contextDim: 8,
      proprioProjDim: 4,
      encDim: 6,
      hiddenDim: 6,
      numExperts: 3,
      expertHiddenDim: 4,
      actionDim: 15,
      valueChannels: 5,
      criticHiddenDim: 6,
      gateAlpha: 0.65,
      entityDim: 14,
      entityAttnDim: 4,
      maxEntities: 3,
    };

    const net = new RL2ActorCritic(tinyArch, 4444);
    const rng = new SeededPRNG(9911);
    const T = 4;

    const pSeq: Float32Array[] = [];
    const cSeq: Float32Array[] = [];
    const coSeq: Float32Array[] = [];
    const coCnt = [2, 2, 1, 2];
    const targetAct: Float64Array[] = [];
    const targetVal: Float64Array[] = [];
    const targetDanger = new Float64Array([0, 1, 0, 1]);
    const dones = new Uint8Array([0, 1, 0, 0]);

    for (let t = 0; t < T; t++) {
      const p = new Float32Array(tinyArch.proprioDim);
      const c = new Float32Array(tinyArch.contextDim);
      const co = new Float32Array(3 * 14);
      const a = new Float64Array(tinyArch.actionDim);
      const v = new Float64Array(tinyArch.valueChannels);
      for (let i = 0; i < p.length; i++) p[i] = rng.nextGaussian() * 0.5;
      for (let i = 0; i < c.length; i++) c[i] = rng.nextGaussian() * 0.5;
      for (let i = 0; i < co.length; i++) co[i] = rng.nextGaussian() * 0.4;
      for (let i = 0; i < a.length; i++) a[i] = rng.nextGaussian() * 0.4;
      for (let i = 0; i < v.length; i++) v[i] = rng.nextGaussian() * 0.5;
      pSeq.push(p);
      cSeq.push(c);
      coSeq.push(co);
      targetAct.push(a);
      targetVal.push(v);
    }

    const tapes = Array.from({ length: T }, () => createStepTape(tinyArch));

    const evalLoss = (recordTape: boolean): number => {
      let h = new Float32Array(tinyArch.hiddenDim);
      let w = new Float32Array(tinyArch.numExperts).fill(1 / tinyArch.numExperts);
      let loss = 0;
      for (let t = 0; t < T; t++) {
        if (t > 0 && dones[t - 1] > 0) {
          h = new Float32Array(tinyArch.hiddenDim);
          w = new Float32Array(tinyArch.numExperts).fill(1 / tinyArch.numExperts);
        }
        const out = net.forwardStep(
          pSeq[t],
          cSeq[t],
          h,
          w,
          recordTape ? tapes[t] : undefined,
          coSeq[t],
          coCnt[t],
        );
        h = out.hNext;
        w = out.wHat;

        for (let k = 0; k < tinyArch.actionDim; k++) {
          const dm = out.mu[k] - targetAct[t][k];
          loss += 0.5 * dm * dm;
          const ls = out.logStd[k];
          loss += 0.1 * ls * ls;
        }
        for (let ch = 0; ch < tinyArch.valueChannels; ch++) {
          const dv = out.values[ch] - targetVal[t][ch];
          loss += 0.5 * dv * dv;
        }
        const prob = Math.max(1e-7, Math.min(1 - 1e-7, out.pDanger));
        const y = targetDanger[t];
        loss += -(y * Math.log(prob) + (1 - y) * Math.log(1 - prob));
      }
      return loss;
    };

    evalLoss(true);
    const dMuSeq: Float64Array[] = [];
    const dLsSeq: Float64Array[] = [];
    const dValSeq: Float64Array[] = [];
    const dDangerSeq = new Float64Array(T);
    const lsOff = net.layout.slices.logStd.offset;

    for (let t = 0; t < T; t++) {
      const dm = new Float64Array(tinyArch.actionDim);
      const dl = new Float64Array(tinyArch.actionDim);
      const dv = new Float64Array(tinyArch.valueChannels);
      for (let k = 0; k < tinyArch.actionDim; k++) {
        dm[k] = tapes[t].mu[k] - targetAct[t][k];
        dl[k] = 0.2 * net.params[lsOff + k];
      }
      for (let ch = 0; ch < tinyArch.valueChannels; ch++) {
        dv[ch] = tapes[t].values[ch] - targetVal[t][ch];
      }
      dDangerSeq[t] = tapes[t].pDanger - targetDanger[t];
      dMuSeq.push(dm);
      dLsSeq.push(dl);
      dValSeq.push(dv);
    }

    net.zeroGrads();
    net.backwardSequence(tapes, dMuSeq, dLsSeq, dValSeq, dDangerSeq, dones, false);
    const analytic = new Float64Array(net.grads);

    // Check subset of parameters including dim-14 expert weights/bias & channel-4 critic weights/bias
    const eps = 1e-3;
    const indices = new Set<number>();
    for (let i = 0; i < net.paramCount; i += 7) indices.add(i);
    // Explicitly include dim 14 of expert 0 and channel 4 of critic
    const exp0B2Off = net.layout.expertB2[0].offset;
    indices.add(exp0B2Off + YIELD_ACTION_INDEX);
    indices.add(net.layout.slices.critB2.offset + 4);
    indices.add(net.layout.slices.critW2.offset + 4 * tinyArch.criticHiddenDim);

    let dot = 0;
    let normA = 0;
    let normN = 0;
    let diffSq = 0;

    for (const idx of indices) {
      const orig = net.params[idx];
      net.params[idx] = orig + eps;
      const lp = evalLoss(false);
      net.params[idx] = orig - eps;
      const lm = evalLoss(false);
      net.params[idx] = orig;

      const numG = (lp - lm) / (2 * eps);
      const anaG = analytic[idx];
      dot += anaG * numG;
      normA += anaG * anaG;
      normN += numG * numG;
      diffSq += (anaG - numG) * (anaG - numG);
    }

    const relErr = Math.sqrt(diffSq) / (Math.sqrt(normA) + Math.sqrt(normN) + 1e-12);
    const cosSim = dot / (Math.sqrt(normA) * Math.sqrt(normN) + 1e-12);
    expect(relErr).toBeLessThan(2e-3);
    expect(cosSim).toBeGreaterThan(0.9999);

    // 4b. Verify initial 15D policy does NOT surrender on frame 1 (ReLU(tanh(mu[14])) === 0)
    const freshNet = new RL2ActorCritic(DEFAULT_RL2_ARCH, 777);
    const zeroP = new Float32Array(DEFAULT_RL2_ARCH.proprioDim);
    const zeroC = new Float32Array(DEFAULT_RL2_ARCH.contextDim);
    const initOut = freshNet.step(zeroP, zeroC);
    expect(initOut.mu.length).toBe(15);
    expect(initOut.values.length).toBe(5);
    expect(computeYieldIntent(initOut.mu[YIELD_ACTION_INDEX])).toBe(0);

    // 4c. Backward compatibility: legacy 14D-action & 4-channel RL2PolicyJSON loads cleanly
    const legacyArch: RL2ArchConfig = {
      ...DEFAULT_RL2_ARCH,
      proprioDim: 51,
      contextDim: 48,
      actionDim: 14,
      valueChannels: 4,
      entityAttnDim: 0,
    };
    const legacyNet = new RL2ActorCritic(legacyArch, 321);
    const legacyPRms = new RunningMeanStd(51);
    const legacyCRms = new RunningMeanStd(48);
    const legacyJson: RL2PolicyJSON = legacyNet.toJSON(legacyPRms, legacyCRms, {
      label: 'Legacy M4.2 Fighter',
    });

    const loaded = RL2ActorCritic.fromJSON(legacyJson);
    expect(loaded.network.arch.actionDim).toBe(15);
    expect(loaded.network.arch.valueChannels).toBe(5);
    const loadedOut = loaded.network.step(new Float32Array(51), new Float32Array(48));
    expect(loadedOut.mu.length).toBe(15);
    expect(loadedOut.values.length).toBe(5);
    // Upgraded dim 14 starts at neutral non-yielding bias (-1.2 -> yieldIntent === 0)
    expect(computeYieldIntent(loadedOut.mu[YIELD_ACTION_INDEX])).toBe(0);
    // Upgraded channel 4 (restraint) starts cleanly at 0
    expect(loadedOut.values[4]).toBeCloseTo(0, 5);

    // Upgrade to full DEFAULT_RL2_ARCH (51 proprio, 51 context, 16 EntityAttn, 15 action, 5 value channels)
    const fullUpgraded = RL2ActorCritic.upgradeCheckpointToArch(
      loaded.network,
      loaded.proprioRms,
      loaded.contextRms,
      DEFAULT_RL2_ARCH,
    );
    expect(fullUpgraded.network.paramCount).toBe(freshNet.paramCount);

    // 4d. Backward compatibility: legacy 14D SerializedNeuralPolicy loads cleanly as 15D
    const legacyMlpArch = { ...DEFAULT_POLICY_ARCH, actionDim: 14 };
    const legacyMlp = new NeuralPolicy(legacyMlpArch, 123);
    const legacyMlpJson: SerializedNeuralPolicy = legacyMlp.toJSON();
    expect(legacyMlpJson.arch.actionDim).toBe(14);
    const upgradedMlp = NeuralPolicy.fromJSON(legacyMlpJson);
    expect(upgradedMlp.arch.actionDim).toBe(15);
    const mlpAct = upgradedMlp.forward(new Float32Array(DEFAULT_POLICY_ARCH.obsDim));
    expect(mlpAct.length).toBe(15);
    expect(computeYieldIntent(mlpAct[YIELD_ACTION_INDEX])).toBe(0);
  });
});
