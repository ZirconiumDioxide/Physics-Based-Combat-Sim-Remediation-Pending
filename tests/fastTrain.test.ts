import { describe, expect, it } from 'vitest';
import {
  ACTION_DIM,
  ActionAdapter,
  computeYieldIntent,
  encodeFighterActionToRL,
  MOTOR_ACTION_DIM,
  YIELD_ACTION_INDEX,
} from '../src/rl/actionAdapter';
import { SeededPRNG } from '../src/rl/prng';
import { AutoCurriculumRunner } from '../src/rl/v2/autoCurriculum';
import { DEFAULT_REWARD_WEIGHTS } from '../src/rl/v2/factoredObs';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { PBTManager } from '../src/rl/v2/pbtManager';
import { RL2PolicyController } from '../src/rl/v2/policyController';
import {
  computeBcLossAndGrad,
  computeDaggerBeta,
  computeEffectiveBcWeight,
  PPOUpdater,
  type RolloutTrajectory,
} from '../src/rl/v2/ppo';
import {
  computeFlatEngagementReward,
  computeStepRewardChannels,
  FLAT_ENGAGEMENT_RADIUS,
  VALUE_CHANNELS,
} from '../src/rl/v2/rewardChannels';
import { collectRL2RolloutBatch } from '../src/rl/v2/rolloutCollector';
import { ScriptedFighterController } from '../src/sim/controllers';
import { rotateVec3ByQuat } from '../src/sim/math';
import { cloneMorphology, DEFAULT_MORPHOLOGY, MORPHOLOGY_PRESETS } from '../src/sim/morphology';
import type { Action, AgentController, Observation, WeaponPresetId } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

/** Passive neutral guard controller for spawn stability & clinch stalemate tests. */
class PassiveNeutralGuardController implements AgentController {
  public readonly name = 'PassiveNeutralGuard';
  private readonly stayFacingYaw?: number;
  private readonly forwardPushSpeed: number;
  private readonly tuckArms: boolean;

  constructor(stayFacingYaw?: number, forwardPushSpeed = 0, tuckArms = false) {
    this.stayFacingYaw = stayFacingYaw;
    this.forwardPushSpeed = forwardPushSpeed;
    this.tuckArms = tuckArms;
  }

  public reset(): void {
    // stateless
  }

  public decide(obs: Observation): Action {
    const yaw = this.stayFacingYaw ?? obs.proprio.facingYaw;
    const vx = Math.sin(yaw) * this.forwardPushSpeed;
    const vz = Math.cos(yaw) * this.forwardPushSpeed;
    return {
      moveVelocityXZ: { x: vx, y: 0, z: vz },
      facingYaw: yaw,
      pelvisHeightOffset: 0,
      torsoLeanPitch: this.tuckArms ? 0 : 0.04,
      torsoTwistYaw: 0,
      jointTargets: this.tuckArms
        ? {
            shoulderR: { eulerXYZ: { x: 0.35, y: 0, z: -0.35 }, stiffness: 160, damping: 14 },
            elbowR: { eulerXYZ: { x: -0.5, y: 0, z: 0 }, stiffness: 120, damping: 10 },
            shoulderL: { eulerXYZ: { x: 0.35, y: 0, z: 0.35 }, stiffness: 160, damping: 14 },
            elbowL: { eulerXYZ: { x: -0.5, y: 0, z: 0 }, stiffness: 120, damping: 10 },
          }
        : {
            shoulderR: { eulerXYZ: { x: -1.12, y: 0.12, z: 0.05 }, stiffness: 200, damping: 12 },
            elbowR: { eulerXYZ: { x: -1.05, y: 0, z: 0 }, stiffness: 160, damping: 10 },
            wristR: { eulerXYZ: { x: 0.22, y: 0, z: 0 }, stiffness: 120, damping: 8 },
            shoulderL: { eulerXYZ: { x: -1.02, y: -0.18, z: -0.06 }, stiffness: 160, damping: 10 },
            elbowL: { eulerXYZ: { x: -1.1, y: 0, z: 0 }, stiffness: 140, damping: 9 },
            wristL: { eulerXYZ: { x: 0.1, y: 0, z: 0 }, stiffness: 80, damping: 6 },
          },
      wristPitch: 0.22,
      wristRoll: 0,
      yieldIntent: 0,
      intentLabel: 'Neutral Guard',
      isAttacking: false,
      attackPhase: 'idle',
      guardPose: 'pflug',
    };
  }
}

function getFootLowestWorldY(world: CombatWorld, fighterId: 'red' | 'blue'): number {
  const rig = world.getFighterRig(fighterId);
  let minY = Infinity;
  for (const part of ['footL', 'footR'] as const) {
    const body = rig.parts[part];
    const dims = rig.partSpecs[part].halfExtents;
    const pos = body.translation();
    const rot = body.rotation();
    const ax = Math.abs(rotateVec3ByQuat({ x: dims.x, y: 0, z: 0 }, rot).y);
    const ay = Math.abs(rotateVec3ByQuat({ x: 0, y: dims.y, z: 0 }, rot).y);
    const az = Math.abs(rotateVec3ByQuat({ x: 0, y: 0, z: dims.z }, rot).y);
    const low = pos.y - (ax + ay + az);
    if (low < minY) minY = low;
  }
  return minY;
}

function getTorsoUpY(world: CombatWorld, fighterId: 'red' | 'blue'): number {
  const rot = world.getFighterRig(fighterId).parts.chest.rotation();
  return rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, rot).y;
}

describe('Prompt 5.5: Fast Training Pipeline, Measure, Spawn Stability & BC Kickstart', () => {
  it('1. Zero Spawn Bunny-Hop across 3 morphologies x 3 weapons (spawn + reset)', async () => {
    const morphKeys: Array<keyof typeof MORPHOLOGY_PRESETS> = [
      'stocky_brawler',
      'standard_human',
      'ogre',
    ];
    const weapons: WeaponPresetId[] = ['arming_sword', 'longsword', 'spear'];

    for (const mKey of morphKeys) {
      const morph = cloneMorphology(MORPHOLOGY_PRESETS[mKey].profile);
      for (const weapon of weapons) {
        const world = await CombatWorld.create({
          seed: 5501,
          arenaId: 'flat_duel',
          physicsProfile: 'train_fast',
          redLoadout: weapon,
          blueLoadout: weapon,
          redMorphology: morph,
          blueMorphology: morph,
        });

        try {
          world.setAutoResetOnBoutEnd(false);
          world.setControllers(
            new PassiveNeutralGuardController(),
            new PassiveNeutralGuardController(),
          );

          const checkDuration = (phaseLabel: string) => {
            const redSpawnY = world.getFighterRig('red').spawnedPelvisY;
            const blueSpawnY = world.getFighterRig('blue').spawnedPelvisY;
            expect(redSpawnY).toBeGreaterThan(0.5);
            expect(blueSpawnY).toBeGreaterThan(0.5);

            // Frame 0 foot clearance check (no penetration into y=0 floor)
            expect(
              getFootLowestWorldY(world, 'red'),
              `${mKey}/${weapon} ${phaseLabel} frame0 red footY`,
            ).toBeGreaterThanOrEqual(-0.015);
            expect(
              getFootLowestWorldY(world, 'blue'),
              `${mKey}/${weapon} ${phaseLabel} frame0 blue footY`,
            ).toBeGreaterThanOrEqual(-0.015);

            const totalSubsteps = Math.round(0.6 / world.getFixedDt());
            let maxRedPop = -Infinity;
            let maxBluePop = -Infinity;
            let minFootY = Infinity;
            let minTorsoUp = Infinity;

            for (let s = 0; s < totalSubsteps; s++) {
              world.stepPhysicsSubstep();
              if (s % 4 === 0) {
                const rY = world.getFighterRig('red').parts.pelvis.translation().y;
                const bY = world.getFighterRig('blue').parts.pelvis.translation().y;
                maxRedPop = Math.max(maxRedPop, rY - redSpawnY);
                maxBluePop = Math.max(maxBluePop, bY - blueSpawnY);
                minFootY = Math.min(
                  minFootY,
                  getFootLowestWorldY(world, 'red'),
                  getFootLowestWorldY(world, 'blue'),
                );
                minTorsoUp = Math.min(
                  minTorsoUp,
                  getTorsoUpY(world, 'red'),
                  getTorsoUpY(world, 'blue'),
                );
              }
            }

            expect(
              maxRedPop,
              `${mKey}/${weapon} ${phaseLabel} red upward pop`,
            ).toBeLessThan(0.03);
            expect(
              maxBluePop,
              `${mKey}/${weapon} ${phaseLabel} blue upward pop`,
            ).toBeLessThan(0.03);
            expect(
              minFootY,
              `${mKey}/${weapon} ${phaseLabel} minFootY`,
            ).toBeGreaterThanOrEqual(-0.025);
            expect(
              minTorsoUp,
              `${mKey}/${weapon} ${phaseLabel} minTorsoUp`,
            ).toBeGreaterThan(0.8);
          };

          checkDuration('initial-spawn');

          // Also verify reset() reproduces identical clean non-bouncing start
          world.reset(5502, true);
          checkDuration('after-reset');
        } finally {
          world.dispose();
        }
      }
    }
  }, 20_000);

  it('2. Flat-Zone Engagement Reward (<= 2.2m flat 1.0) & > 3.0s Clinch Stalemate Break', async () => {
    // 2a. Flat engagement zone assertions
    expect(FLAT_ENGAGEMENT_RADIUS).toBe(2.2);
    for (const d of [0.6, 0.9, 1.2, 1.5, 2.0, 2.2]) {
      expect(computeFlatEngagementReward(d)).toBe(1.0);
    }
    const r26 = computeFlatEngagementReward(2.6);
    const r35 = computeFlatEngagementReward(3.5);
    const r45 = computeFlatEngagementReward(4.5);
    expect(r26).toBeLessThan(1.0);
    expect(r35).toBeLessThan(r26);
    expect(r45).toBeLessThan(r35);
    expect(r45).toBeGreaterThan(0);

    // 2b. Clinch stalemate detection, separation push & reward penalty
    const world = await CombatWorld.create({
      seed: 5510,
      arenaId: 'flat_duel',
      physicsProfile: 'train_fast',
      redLoadout: 'unarmed',
      blueLoadout: 'unarmed',
      terminateOnClinchStalemate: true,
    });

    try {
      world.setAutoResetOnBoutEnd(false);
      // Both fighters press chest-to-chest into a zero-damage clinch stalemate along X axis
      world.setControllers(
        new PassiveNeutralGuardController(Math.PI * 0.5, 1.4, true),
        new PassiveNeutralGuardController(-Math.PI * 0.5, 1.4, true),
      );

      // Place fighters chest-to-chest (0.36m apart < 0.45m clinch threshold)
      world.applyScenarioPlacement({
        redX: -0.18,
        redZ: 0,
        blueX: 0.18,
        blueZ: 0,
      });

      const substepsPerTick = world.getSubstepsPerControllerTick();
      const controlDt = substepsPerTick * world.getFixedDt();
      let clinchFired = false;
      let sawClinchPenalty = false;
      let firedAtSec = 0;

      for (let tick = 0; tick < Math.ceil(4.8 / controlDt); tick++) {
        const stepEvents = [];
        for (let s = 0; s < substepsPerTick; s++) {
          const evs = world.stepPhysicsSubstep();
          if (evs.length > 0) stepEvents.push(...evs);
          if (world.getBoutPhase() === 'CLINCH_RESET') {
            clinchFired = true;
            firedAtSec = world.getSimTime();
            break;
          }
        }

        if (clinchFired) {
          const rewardOut = computeStepRewardChannels({
            world,
            fighterId: 'red',
            stepEvents,
            actionEnergy: 0,
            controlDt,
            shapingWeight: 0.75,
            terminalPhase: 'CLINCH_RESET',
            isTimeout: false,
            damageDealtTotal: 0,
            damageTakenTotal: 0,
          });
          if (rewardOut.channels.energy < -0.5 && rewardOut.channels.injury < -0.25) {
            sawClinchPenalty = true;
          }
          break;
        }
      }

      expect(clinchFired).toBe(true);
      expect(firedAtSec).toBeGreaterThanOrEqual(2.95);
      expect(sawClinchPenalty).toBe(true);
      expect(world.isClinchStalemateTriggered()).toBe(true);
    } finally {
      world.dispose();
    }
  }, 15_000);

  it('3. Action Encode/Decode Round-Trip, BC Kickstart Gradcheck & 15-Iter BC Loss Drop > 40%', async () => {
    // 3a. Exact round-trip invertibility on ActionAdapter(alpha=0, fullBodyUnlock=1.0)
    const world = await CombatWorld.create({
      seed: 5520,
      arenaId: 'flat_duel',
      physicsProfile: 'train_fast',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
    });

    try {
      const scripted = new ScriptedFighterController(5521);
      const blueBot = new ScriptedFighterController(5522);
      world.setAutoResetOnBoutEnd(false);
      world.setControllers(scripted, blueBot);

      const dt = 1 / 30;
      const adapter = new ActionAdapter(0, 1.0);
      let maxRoundTripErr = 0;

      // Test 20 live combat frames of ScriptedFighterController
      for (let frame = 0; frame < 20; frame++) {
        const obs = world.getObservation('red');
        const scriptedAct = scripted.decide(obs, dt);
        const encoded = encodeFighterActionToRL(scriptedAct, obs, dt, 1.0);
        expect(encoded.length).toBe(ACTION_DIM);

        // First decode maps encoded vector back into Action space
        adapter.reset();
        const decoded = adapter.decode(encoded, obs, dt);

        // Second encode must be identical to first encode (exact inverse on representable manifold)
        const reEncoded = encodeFighterActionToRL(decoded, obs, dt, 1.0);
        for (let i = 0; i < MOTOR_ACTION_DIM; i++) {
          maxRoundTripErr = Math.max(maxRoundTripErr, Math.abs(reEncoded[i] - encoded[i]));
        }
        expect(Math.abs(computeYieldIntent(reEncoded[YIELD_ACTION_INDEX]) - decoded.yieldIntent!))
          .toBeLessThan(1e-4);

        // Also check direct velocity & arm target match against clamped ScriptedFighterController values
        const curYaw = obs.proprio.facingYaw;
        const maxTurn = 2.8 * dt;
        const yawDiff = Math.abs(scriptedAct.facingYaw - curYaw);
        if (yawDiff < maxTurn * 0.95) {
          expect(Math.abs(decoded.moveVelocityXZ.x - scriptedAct.moveVelocityXZ.x)).toBeLessThan(0.05);
          expect(Math.abs(decoded.moveVelocityXZ.z - scriptedAct.moveVelocityXZ.z)).toBeLessThan(0.05);
        }

        // Advance world 1 control step
        for (let s = 0; s < world.getSubstepsPerControllerTick(); s++) {
          world.stepPhysicsSubstep();
        }
      }
      expect(maxRoundTripErr).toBeLessThan(1e-4);

      // 3b. Central finite-difference gradcheck on computeBcLossAndGrad
      const tinyArch: RL2ArchConfig = {
        proprioDim: 6,
        contextDim: 5,
        proprioProjDim: 4,
        encDim: 6,
        hiddenDim: 6,
        numExperts: 3,
        expertHiddenDim: 5,
        actionDim: 4,
        valueChannels: VALUE_CHANNELS,
        criticHiddenDim: 5,
        gateAlpha: 0.65,
      };
      const tinyNet = new RL2ActorCritic(tinyArch, 4242);
      const rng = new SeededPRNG(9876);
      const T = 5;
      const tinyTraj: RolloutTrajectory = {
        numSteps: T,
        proprioDim: tinyArch.proprioDim,
        contextDim: tinyArch.contextDim,
        hiddenDim: tinyArch.hiddenDim,
        numExperts: tinyArch.numExperts,
        actionDim: tinyArch.actionDim,
        proprio: new Float32Array(T * tinyArch.proprioDim),
        context: new Float32Array(T * tinyArch.contextDim),
        hPrev: new Float32Array(T * tinyArch.hiddenDim),
        wHatPrev: new Float32Array(T * tinyArch.numExperts),
        actions: new Float32Array(T * tinyArch.actionDim),
        oldMu: new Float32Array(T * tinyArch.actionDim),
        oldLogStd: new Float32Array(T * tinyArch.actionDim),
        oldLogProbs: new Float32Array(T),
        oldValues: new Float32Array(T * VALUE_CHANNELS),
        rewards: new Float32Array(T * VALUE_CHANNELS),
        dones: new Uint8Array([0, 0, 1, 0, 0]),
        tookDamage: new Uint8Array(T),
        bootstrapValues: new Float32Array(VALUE_CHANNELS),
        scriptedTargetActions: new Float32Array(T * tinyArch.actionDim),
      };
      for (let i = 0; i < tinyTraj.proprio.length; i++) tinyTraj.proprio[i] = rng.nextGaussian() * 0.7;
      for (let i = 0; i < tinyTraj.context.length; i++) tinyTraj.context[i] = rng.nextGaussian() * 0.7;
      for (let i = 0; i < tinyTraj.hPrev.length; i++) tinyTraj.hPrev[i] = rng.nextGaussian() * 0.25;
      for (let t = 0; t < T; t++) {
        tinyTraj.wHatPrev[t * 3] = 0.5;
        tinyTraj.wHatPrev[t * 3 + 1] = 0.3;
        tinyTraj.wHatPrev[t * 3 + 2] = 0.2;
      }
      for (let i = 0; i < tinyTraj.scriptedTargetActions!.length; i++) {
        tinyTraj.scriptedTargetActions![i] = Math.max(-1, Math.min(1, rng.nextGaussian() * 0.6));
      }

      const wBc = 1.5;
      const baseRes = computeBcLossAndGrad(tinyNet, tinyTraj, wBc, false);
      expect(baseRes.loss).toBeGreaterThan(0);
      const anaGrads = new Float64Array(tinyNet.grads);

      const eps = 2e-3;
      let dot = 0;
      let normA = 0;
      let normN = 0;
      let maxRelErr = 0;

      for (const slice of tinyNet.layout.sliceList) {
        const sampleCount = Math.min(slice.length, 4);
        for (let k = 0; k < sampleCount; k++) {
          const localIdx =
            sampleCount === slice.length
              ? k
              : Math.floor((k * (slice.length - 1)) / Math.max(1, sampleCount - 1));
          const pIdx = slice.offset + localIdx;
          const orig = tinyNet.params[pIdx];

          tinyNet.params[pIdx] = orig + eps;
          const pPlus = tinyNet.params[pIdx];
          const lPlus = computeBcLossAndGrad(tinyNet, tinyTraj, wBc, false).loss;

          tinyNet.params[pIdx] = orig - eps;
          const pMinus = tinyNet.params[pIdx];
          const lMinus = computeBcLossAndGrad(tinyNet, tinyTraj, wBc, false).loss;

          tinyNet.params[pIdx] = orig;

          const numG = (lPlus - lMinus) / (pPlus - pMinus);
          const anaG = anaGrads[pIdx];
          dot += numG * anaG;
          normA += anaG * anaG;
          normN += numG * numG;

          const denom = Math.max(1e-4, Math.abs(numG) + Math.abs(anaG));
          const relErr = Math.abs(numG - anaG) / denom;
          if (relErr > maxRelErr) maxRelErr = relErr;
        }
      }

      const cosineSim = dot / (Math.sqrt(normA * normN) + 1e-12);
      expect(maxRelErr).toBeLessThan(5e-3);
      expect(cosineSim).toBeGreaterThan(0.9999);

      // Verify annealing helpers
      expect(computeEffectiveBcWeight(true, 1.5, 35, 0)).toBeCloseTo(1.5, 6);
      expect(computeEffectiveBcWeight(true, 1.5, 35, 35)).toBe(0);
      expect(computeDaggerBeta(0, 10)).toBeCloseTo(0.7, 6);
      expect(computeDaggerBeta(5, 10)).toBeCloseTo(0.35, 6);
      expect(computeDaggerBeta(10, 10)).toBe(0);

      // 3c. 15 real on-policy iterations of PPO + BC Kickstart + DAgger drop BC MSE by > 40%
      const prodNet = new RL2ActorCritic(DEFAULT_RL2_ARCH, 7777);
      const pRms = new RunningMeanStd(DEFAULT_RL2_ARCH.proprioDim);
      const cRms = new RunningMeanStd(DEFAULT_RL2_ARCH.contextDim);

      const collectKickstartBatch = (iterSeed: number, steps: number, daggerBeta: number) =>
        collectRL2RolloutBatch({
          world,
          simEnv: {
            arenaId: 'flat_duel',
            redLoadout: 'arming_sword',
            blueLoadout: 'arming_sword',
            redMorphology: cloneMorphology(DEFAULT_MORPHOLOGY),
            blueMorphology: cloneMorphology(DEFAULT_MORPHOLOGY),
          },
          policyParams: prodNet.cloneParams(),
          proprioRms: pRms,
          contextRms: cRms,
          rewardWeights: DEFAULT_REWARD_WEIGHTS,
          opponents: [
            {
              kind: 'held_out',
              botId: 'defensive',
              seed: 5529,
              label: 'Defensive Bot',
              elo: 1020,
            },
          ],
          scenarios: ['standard_neutral'],
          targetControlSteps: steps,
          maxSimSeconds: 6.5,
          shapingWeight: 0.75,
          fullBodyUnlock: 1.0,
          generation: iterSeed,
          seed: iterSeed,
          recordScriptedTargets: true,
          daggerBeta,
        });

      const evalBatch = collectKickstartBatch(5530, 96, 0.7);
      expect(evalBatch.trajectory.scriptedTargetActions).toBeDefined();
      const updater = new PPOUpdater(prodNet, 7777);

      const initialBcMse = computeBcLossAndGrad(prodNet, evalBatch.trajectory, 1.0, false).mse;
      let lastBcLoss = initialBcMse;
      for (let it = 0; it < 15; it++) {
        const iterBatch =
          it === 0
            ? evalBatch
            : collectKickstartBatch(5531 + it, 64, computeDaggerBeta(it, 10));
        const stats = updater.update(iterBatch.trajectory, DEFAULT_REWARD_WEIGHTS, {
          learningRate: 1.2e-3,
          epochs: 3,
          chunkLength: 16,
          minibatchChunks: 4,
          klTarget: 0.05,
          currentIteration: it,
          scriptedKickstartIters: 50,
          kickstartWeight: 1.5,
        });
        expect(Number.isFinite(stats.bcLoss)).toBe(true);
        lastBcLoss = stats.bcLoss;
      }
      const finalBcMse = computeBcLossAndGrad(prodNet, evalBatch.trajectory, 1.0, false).mse;

      expect(initialBcMse).toBeGreaterThan(0.02);
      expect(finalBcMse).toBeLessThan(initialBcMse * 0.6); // > 40% reduction!
      expect(lastBcLoss).toBeLessThan(initialBcMse);
    } finally {
      world.dispose();
    }
  }, 30_000);

  it('4. Single-Agent Stage 1 -> Auto-Fork PBT & Fast Physics (240Hz/6) to Visual High (360Hz/12) Transfer', async () => {
    // 4a. Single-Agent Stage 1 -> Auto-Fork PBT
    const pbt = new PBTManager(4, 6060, 8);
    const curriculum = new AutoCurriculumRunner({
      targetIterations: 500,
      fastStage1SingleAgent: true,
      scriptedKickstartIters: 35,
      characterName: 'ForkTest',
    });

    // While in Novice Stage 1, 100% of training slots route to Agent 0
    for (let k = 0; k < 6; k++) {
      expect(curriculum.getDirectives().singleAgentStage1Active).toBe(true);
      expect(curriculum.getDirectives().maxBoutSeconds).toBe(6.5);
      const selected = pbt.nextAgentToTrain(true);
      expect(selected.id).toBe(0);
    }

    // Perturb Agent 0 weights uniquely so we can prove exact fork cloning
    pbt.agents[0].params[0] = 0.424242;
    pbt.agents[0].elo = 1095;
    pbt.agents[0].iterations = 18;

    // Cross competence gate (winRateVsScripted >= 0.70)
    const rec = curriculum.recordIteration({
      iteration: 18,
      elo: 1095,
      winRateVsScripted: 0.75,
      overallWinRate: 0.75,
    });
    expect(rec.stageChanged).toBe(true);
    expect(rec.newStage).toBe('Adept');
    expect(rec.autoForkTriggered).toBe(true);
    expect(curriculum.getDirectives().singleAgentStage1Active).toBe(false);
    expect(curriculum.getDirectives().maxBoutSeconds).toBe(10.0);

    // Fork Agent 0 into all 4 PBT population slots
    pbt.forkAgentToPopulation(0, false, 18);
    expect(pbt.stage1Forked).toBe(true);

    const lrSet = new Set<number>();
    for (let i = 0; i < 4; i++) {
      expect(pbt.agents[i].params[0]).toBeCloseTo(0.424242, 5);
      expect(pbt.agents[i].elo).toBe(1095);
      lrSet.add(Number(pbt.agents[i].hyperparams.learningRate.toFixed(7)));
    }
    // Perturbed hyperparams across forked children
    expect(lrSet.size).toBeGreaterThanOrEqual(2);

    // Subsequent scheduling cycles across all 4 slots
    const visited = new Set<number>();
    for (let k = 0; k < 4; k++) {
      visited.add(pbt.nextAgentToTrain(false).id);
    }
    expect(visited.size).toBe(4);

    // 4b. Physics Profile Verification & train_fast -> visual_high transfer
    const fastWorld = await CombatWorld.create({
      seed: 6100,
      arenaId: 'flat_duel',
      physicsProfile: 'train_fast',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
    });
    const highWorld = await CombatWorld.create({
      seed: 6100,
      arenaId: 'flat_duel',
      physicsProfile: 'visual_high',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
    });

    try {
      expect(Math.round(1 / fastWorld.getFixedDt())).toBe(240);
      expect(fastWorld.getSolverIterations()).toBe(6);
      expect(fastWorld.getSubstepsPerControllerTick()).toBe(8);

      expect(Math.round(1 / highWorld.getFixedDt())).toBe(360);
      expect(highWorld.getSolverIterations()).toBe(12);
      expect(highWorld.getSubstepsPerControllerTick()).toBe(12);

      // Train a quick 1-step rollout on train_fast, then evaluate cleanly on visual_high
      const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 6101);
      const pRms = new RunningMeanStd(DEFAULT_RL2_ARCH.proprioDim);
      const cRms = new RunningMeanStd(DEFAULT_RL2_ARCH.contextDim);

      const fastBatch = collectRL2RolloutBatch({
        world: fastWorld,
        simEnv: {
          arenaId: 'flat_duel',
          redLoadout: 'arming_sword',
          blueLoadout: 'arming_sword',
          redMorphology: cloneMorphology(DEFAULT_MORPHOLOGY),
          blueMorphology: cloneMorphology(DEFAULT_MORPHOLOGY),
        },
        policyParams: net.cloneParams(),
        proprioRms: pRms,
        contextRms: cRms,
        rewardWeights: DEFAULT_REWARD_WEIGHTS,
        opponents: [
          {
            kind: 'held_out',
            botId: 'defensive',
            seed: 6102,
            label: 'Defensive Bot',
            elo: 1020,
          },
        ],
        scenarios: ['standard_neutral'],
        targetControlSteps: 64,
        maxSimSeconds: 6.5,
        shapingWeight: 0.75,
        fullBodyUnlock: 1.0,
        generation: 1,
        seed: 6103,
      });

      const updater = new PPOUpdater(net, 6103);
      updater.update(fastBatch.trajectory, DEFAULT_REWARD_WEIGHTS, {
        epochs: 2,
        chunkLength: 16,
        minibatchChunks: 4,
      });

      // Evaluate transferred policy on visual_high (360Hz/12) for 2.0s: zero NaNs & upright balance
      const evalCtrl = new RL2PolicyController(net, pRms, cRms, {
        name: 'Transferred Policy',
        label: 'Fast->High',
        fullBodyUnlock: 1.0,
        stochastic: false,
        rewardWeights: DEFAULT_REWARD_WEIGHTS,
      });
      highWorld.setAutoResetOnBoutEnd(false);
      highWorld.setControllers(evalCtrl, new ScriptedFighterController(6104));
      highWorld.reset(6105, true);

      const highSubsteps = Math.round(2.0 / highWorld.getFixedDt());
      let uprightSamples = 0;
      let totalSamples = 0;
      for (let s = 0; s < highSubsteps; s++) {
        highWorld.stepPhysicsSubstep();
        if (s % 12 === 0) {
          const p = highWorld.getFighterRig('red').parts.pelvis.translation();
          expect(Number.isFinite(p.x)).toBe(true);
          expect(Number.isFinite(p.y)).toBe(true);
          expect(Number.isFinite(p.z)).toBe(true);
          if (getTorsoUpY(highWorld, 'red') > 0.7) uprightSamples += 1;
          totalSamples += 1;
        }
      }
      expect(uprightSamples / Math.max(1, totalSamples)).toBeGreaterThan(0.8);
    } finally {
      fastWorld.dispose();
      highWorld.dispose();
    }
  }, 20_000);
});
