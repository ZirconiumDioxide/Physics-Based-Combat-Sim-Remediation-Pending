import { describe, expect, it } from 'vitest';
import { AutoCurriculumRunner } from '../src/rl/v2/autoCurriculum';
import { CONTEXT_DIM, PROPRIO_DIM } from '../src/rl/v2/factoredObs';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { PBTManager } from '../src/rl/v2/pbtManager';
import { computeCosineLearningRate } from '../src/rl/v2/ppo';
import { ScriptedFighterController } from '../src/sim/controllers';
import { createDefaultAction } from '../src/sim/humanoid';
import {
  addVec3,
  quatConjugate,
  quatFromEulerXYZ,
  quatMultiply,
  rotateVec3ByQuat,
  subVec3,
} from '../src/sim/math';
import {
  cloneMorphology,
  DEFAULT_MORPHOLOGY,
  MORPHOLOGY_PRESETS,
} from '../src/sim/morphology';
import { computeHillForceVelocity } from '../src/sim/physiology';
import type { Action, AgentController, Observation } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

class QuietStandController implements AgentController {
  public readonly name = 'QuietStand';
  constructor(private readonly facingYaw: number) {}
  public decide(_obs: Observation): Action {
    return createDefaultAction(this.facingYaw);
  }
  public reset(): void {}
}

class FlurryThenRestController implements AgentController {
  public readonly name = 'FlurryThenRest';
  private step = 0;
  constructor(
    private readonly facingYaw: number,
    private readonly flurrySteps = 240, // 8s at 30 Hz
  ) {}

  public decide(_obs: Observation): Action {
    this.step += 1;
    const base = createDefaultAction(this.facingYaw);
    if (this.step > this.flurrySteps) {
      return base;
    }
    const t = this.step / 30;
    const sideDir = Math.sin(t * 2.6) >= 0 ? 1 : -1;
    const fwdDir = Math.cos(t * 1.8) >= 0 ? 1 : -1;
    base.moveVelocityXZ = {
      x: fwdDir * 1.1,
      y: 0,
      z: sideDir * 2.5,
    };
    const swing = t * 8.5;
    const s = Math.sin(swing);
    const c = Math.cos(swing);
    base.torsoLeanPitch = 0.14 * s;
    base.torsoTwistYaw = 0.48 * c;
    base.pelvisHeightOffset = -0.05 + 0.05 * Math.sin(t * 4.5);
    base.jointTargets = {
      shoulderR: {
        eulerXYZ: { x: -1.15 + 0.65 * s, y: 0.32 + 0.35 * c, z: 0.12 + 0.32 * s },
        stiffness: 280,
      },
      elbowR: {
        eulerXYZ: { x: -1.05 + 0.55 * c, y: 0, z: 0 },
        stiffness: 200,
      },
      wristR: {
        eulerXYZ: { x: 0.35 + 0.45 * s, y: 0, z: 0.35 * c },
        stiffness: 150,
      },
      shoulderL: {
        eulerXYZ: { x: -0.95 + 0.5 * c, y: -0.25 + 0.3 * s, z: 0.25 },
        stiffness: 200,
      },
      elbowL: {
        eulerXYZ: { x: -1.1 + 0.45 * s, y: 0, z: 0 },
        stiffness: 160,
      },
    };
    base.isAttacking = true;
    base.attackPhase = s >= 0 ? 'active' : 'windup';
    return base;
  }

  public reset(): void {
    this.step = 0;
  }
}

describe('Simulation Stability, Bioenergetics Calibration & RL Collapse Guardrail Audit', () => {
  it('1. Match Setup hot-swapping propagates into active Showcase fighters[] overrides and survives resetBout(true)', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      fighters: [
        {
          id: 'red',
          team: 'red',
          label: 'Showcase Red',
          loadout: 'arming_sword',
          morphology: cloneMorphology(DEFAULT_MORPHOLOGY),
        },
        {
          id: 'blue',
          team: 'blue',
          label: 'Showcase Blue',
          loadout: 'arming_sword',
          morphology: cloneMorphology(DEFAULT_MORPHOLOGY),
        },
      ],
      seed: 9101,
    });

    const baseRedMass = world.getFighterRig('red').metrics.totalMassKg;
    expect(world.getWeaponRig('red').spec.id).toBe('arming_sword');

    // Hot-swap weapons & red morphology without passing fighters[] (simulating Match Setup UI)
    world.reconfigure({
      redLoadout: 'spear',
      blueLoadout: 'longsword',
      redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.ogre.profile),
    });

    expect(world.getWeaponRig('red').spec.id).toBe('spear');
    expect(world.getWeaponRig('blue').spec.id).toBe('longsword');
    expect(world.getFighterRig('red').metrics.totalMassKg).toBeGreaterThan(
      baseRedMass * 2.0,
    );

    // Resetting the bout must preserve user's selected weapons & Ogre build
    world.resetBout(true);
    expect(world.getWeaponRig('red').spec.id).toBe('spear');
    expect(world.getWeaponRig('blue').spec.id).toBe('longsword');
    expect(world.getFighterRig('red').metrics.totalMassKg).toBeGreaterThan(
      baseRedMass * 2.0,
    );

    world.dispose();
  });

  it('2. Passive neck anatomical ligaments prevent crippled/KO heads from inverting into the chest', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 9102,
      },
      {
        red: new QuietStandController(Math.PI * 0.5),
        blue: new QuietStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Settle for 0.5s
    for (let i = 0; i < 120; i++) world.stepPhysicsSubstep();

    const red = world.getFighterRig('red');
    // Severely fracture head/torso & knock out fighter (zero active muscle torque)
    red.physiology.regions.head.integrity = 0.01;
    red.physiology.regions.head.fractured = true;
    red.physiology.regions.torso.integrity = 0.2;
    red.physiology.cnsShock = 1.0;
    red.physiology.unconscious = true;
    red.isKnockedDown = true;

    // Apply strong forward/downward angular impulse trying to invert the head into the chest
    const headBody = red.parts.head;
    headBody.setAngvel({ x: 18, y: 4, z: 8 }, true);

    let maxAbsNeckPitch = 0;
    let maxAbsNeckRoll = 0;
    for (let i = 0; i < 480; i++) {
      world.stepPhysicsSubstep();
      const qTorso = red.parts.chest.rotation();
      const qHead = red.parts.head.rotation();
      const qRel = quatMultiply(quatConjugate(qTorso), qHead);
      // Extract local swing angles via rotated local up vector
      const headUpInTorso = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qRel);
      const pitch = Math.atan2(headUpInTorso.z, headUpInTorso.y);
      const roll = Math.atan2(-headUpInTorso.x, headUpInTorso.y);
      expect(Number.isFinite(pitch)).toBe(true);
      expect(Number.isFinite(roll)).toBe(true);
      maxAbsNeckPitch = Math.max(maxAbsNeckPitch, Math.abs(pitch));
      maxAbsNeckRoll = Math.max(maxAbsNeckRoll, Math.abs(roll));
    }

    // Neck ligaments must stop the head far short of inverting (1.57+ rad) into the chest
    expect(maxAbsNeckPitch).toBeLessThan(1.05);
    expect(maxAbsNeckRoll).toBeLessThan(0.95);
    world.dispose();
  });

  it('3. Spear outside-flank grip keeps the spear shaft out of the wielder torso interior across guard & thrusts', async () => {
    for (const morphKey of ['standard_human', 'ogre'] as const) {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: 'spear',
          blueLoadout: 'longsword',
          redMorphology: cloneMorphology(MORPHOLOGY_PRESETS[morphKey].profile),
          seed: morphKey === 'ogre' ? 9104 : 9103,
        },
        {
          red: new ScriptedFighterController(1337, false),
          blue: new QuietStandController(-Math.PI * 0.5),
        },
      );
      world.setAutoResetOnBoutEnd(false);

      const red = world.getFighterRig('red');
      const redWeapon = world.getWeaponRig('red');
      const torsoHalf = red.partSpecs.chest.halfExtents ?? { x: 0.165, y: 0.125, z: 0.105 };

      let deepPenetrationSamples = 0;
      let totalSamples = 0;

      // Simulate 3.5 seconds of spear guard + active thrusts
      for (let step = 0; step < 840; step++) {
        world.stepPhysicsSubstep();
        if (step % 6 !== 0) continue;
        const wBody = redWeapon.body;
        if (!wBody) continue;
        const wPos = wBody.translation();
        const wRot = wBody.rotation();
        const tPos = red.parts.chest.translation();
        const tRot = red.parts.chest.rotation();
        const tRotInv = quatConjugate(tRot);

        // Sample points along the spear shaft from rear butt (-0.58m) to front grip (+0.45m)
        for (const localY of [-0.58, -0.35, -0.15, 0.05, 0.25, 0.45]) {
          const offsetWorld = rotateVec3ByQuat({ x: 0, y: localY, z: 0 }, wRot);
          const ptWorld = {
            x: wPos.x + offsetWorld.x,
            y: wPos.y + offsetWorld.y,
            z: wPos.z + offsetWorld.z,
          };
          const relTorso = rotateVec3ByQuat(
            {
              x: ptWorld.x - tPos.x,
              y: ptWorld.y - tPos.y,
              z: ptWorld.z - tPos.z,
            },
            tRotInv,
          );
          totalSamples += 1;
          const insideCore =
            Math.abs(relTorso.x) < torsoHalf.x * 0.72 &&
            Math.abs(relTorso.y) < torsoHalf.y * 0.85 &&
            Math.abs(relTorso.z) < torsoHalf.z * 0.72;
          if (insideCore) {
            deepPenetrationSamples += 1;
          }
        }
      }

      const penetrationRatio = deepPenetrationSamples / Math.max(1, totalSamples);
      expect(penetrationRatio).toBeLessThan(0.02);
      world.dispose();
    }
  });

  it('4. Live combat bioenergetics visibly drains ATP-PCr reserve, rebounds on lull, and Hill f_v enforces eccentric bracing boost', async () => {
    // Eccentric vs concentric Hill force-velocity curve check
    const eccentricBoost = computeHillForceVelocity(-4.0, 12.0);
    const concentricRolloff = computeHillForceVelocity(4.0, 12.0);
    expect(eccentricBoost).toBeGreaterThan(1.05);
    expect(eccentricBoost).toBeLessThanOrEqual(1.22);
    expect(concentricRolloff).toBeLessThan(0.75);

    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'longsword',
        redMorphology: { ...MORPHOLOGY_PRESETS.standard_human.profile, vo2Max: 44 },
        seed: 9105,
      },
      {
        red: new FlurryThenRestController(Math.PI * 0.5, 240), // 8s flurry, then quiet rest
        blue: new QuietStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    let peakMet = 0;
    let minAtpPcr = 1.0;

    // 8s active flurry
    for (let i = 0; i < 1920; i++) {
      world.stepPhysicsSubstep();
      if (i % 8 === 0) {
        const bio = world.getFighterRig('red').bioenergetics;
        peakMet = Math.max(peakMet, bio.instantMET);
        minAtpPcr = Math.min(minAtpPcr, bio.atpPcrFraction);
      }
    }
    const atpAfterFlurry = world.getFighterRig('red').bioenergetics.atpPcrFraction;

    // 4s quiet lull -> ATP-PCr visibly rebounds
    for (let i = 0; i < 960; i++) {
      world.stepPhysicsSubstep();
    }
    const atpAfterLull = world.getFighterRig('red').bioenergetics.atpPcrFraction;

    expect(peakMet).toBeGreaterThanOrEqual(11.0);
    expect(peakMet).toBeLessThanOrEqual(30.5);
    expect(minAtpPcr).toBeLessThan(0.7);
    expect(atpAfterLull).toBeGreaterThan(atpAfterFlurry + 0.05);

    world.dispose();
  });

  it('5. Multi-fighter 1v3 afterblow continuity & high-speed head-to-floor impact head-G shock', async () => {
    // Part A: 1v3 bout does not prematurely end when only 1 of 3 enemies is incapacitated
    const multiWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        matchFormat: '1v3',
        redLoadout: 'longsword',
        blueLoadout: 'arming_sword',
        seed: 9106,
      },
      {
        red: new QuietStandController(Math.PI * 0.5),
        blue: new QuietStandController(-Math.PI * 0.5),
        blue_2: new QuietStandController(-Math.PI * 0.5),
        blue_3: new QuietStandController(-Math.PI * 0.5),
      },
    );
    multiWorld.setAutoResetOnBoutEnd(false);
    for (let i = 0; i < 60; i++) multiWorld.stepPhysicsSubstep();

    const blue1 = multiWorld.getFighterRig('blue');
    const blue2 = multiWorld.getFighterRig('blue_2');
    const blue3 = multiWorld.getFighterRig('blue_3');

    // Knock out only blue_1 and register a scoring hit while blue_2 & blue_3 are still fighting
    blue1.physiology.cnsShock = 1.0;
    blue1.physiology.unconscious = true;
    multiWorld.registerScoringHit('red', 'blue');
    for (let i = 0; i < 360; i++) multiWorld.stepPhysicsSubstep();

    const midSnap = multiWorld.getSnapshot();
    expect(midSnap.boutPhase).toBe('ACTIVE');

    // Now knock out the remaining two defenders & register the finishing blow -> afterblow opens & resolves
    blue2.physiology.cnsShock = 1.0;
    blue2.physiology.unconscious = true;
    blue3.physiology.cnsShock = 1.0;
    blue3.physiology.unconscious = true;
    multiWorld.registerScoringHit('red', 'blue_3');
    expect(multiWorld.getSnapshot().boutPhase).toBe('AFTERBLOW_WINDOW');
    for (let i = 0; i < 360; i++) multiWorld.stepPhysicsSubstep();

    const endSnap = multiWorld.getSnapshot();
    expect(endSnap.boutPhase).toBe('CLEAN_HIT');
    multiWorld.dispose();

    // Part B: Head slamming into arena floor at > 4.5 m/s triggers real headG & CNS shock
    const floorWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 9107,
      },
      {
        red: new QuietStandController(Math.PI * 0.5),
        blue: new QuietStandController(-Math.PI * 0.5),
      },
    );
    floorWorld.setAutoResetOnBoutEnd(false);
    for (let i = 0; i < 40; i++) floorWorld.stepPhysicsSubstep();

    const red = floorWorld.getFighterRig('red');
    // Put stunned fighter into a backward head-first fall (red faces +X, so +Z rotation pitches backward onto occiput)
    red.isKnockedDown = true;
    red.staggerTimer = 0.6;
    red.staggerStiffnessFloor = 0.15;
    const pelvisOrigin = red.parts.pelvis.translation();
    const supineQ = quatFromEulerXYZ(0, 0, Math.PI * 0.56);
    const supineTargetPelvis = { x: pelvisOrigin.x, y: 0.34, z: pelvisOrigin.z };
    for (const part of Object.values(red.parts)) {
      const p = part.translation();
      const q = part.rotation();
      const rel = subVec3(p, pelvisOrigin);
      const rotatedPos = addVec3(supineTargetPelvis, rotateVec3ByQuat(rel, supineQ));
      part.setTranslation(rotatedPos, true);
      part.setRotation(quatMultiply(supineQ, q), true);
      part.setLinvel({ x: 0, y: -6.5, z: 0 }, true);
      part.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }

    for (let i = 0; i < 60; i++) floorWorld.stepPhysicsSubstep();

    expect(red.physiology.peakHeadG).toBeGreaterThan(25);
    expect(red.physiology.cnsShock).toBeGreaterThan(0.05);
    floorWorld.dispose();
  });

  it('6. PPO smooth curriculum ramps, cosine LR decay, Peak-Elo preservation & >50 Elo collapse guardrail', () => {
    // Cosine LR decay monotonicity & floor
    const lrStart = computeCosineLearningRate(3e-4, 0, 1000, 0.15);
    const lrMid = computeCosineLearningRate(3e-4, 500, 1000, 0.15);
    const lrEnd = computeCosineLearningRate(3e-4, 1000, 1000, 0.15);
    expect(lrStart).toBeCloseTo(3e-4, 7);
    expect(lrMid).toBeLessThan(lrStart);
    expect(lrMid).toBeGreaterThan(lrEnd);
    expect(lrEnd).toBeCloseTo(3e-4 * 0.15, 7);

    // Smooth curriculum transitions & Elo collapse guardrail
    const curriculum = new AutoCurriculumRunner({
      targetIterations: 1000,
      seed: 9108,
    });

    // Advance into Adept via competence gate
    curriculum.recordIteration({
      iteration: 40,
      elo: 1050,
      winRateVsScripted: 0.75,
      overallWinRate: 0.65,
    });
    const dEarlyAdept = curriculum.getDirectives();
    expect(dEarlyAdept.stage).toBe('Adept');
    // PSI probability should start smoothly (not an abrupt 0 -> 1 cliff)
    expect(dEarlyAdept.psiProbability).toBeGreaterThan(0);
    expect(dEarlyAdept.psiProbability).toBeLessThan(0.35);

    // Climb to peak Elo 1320
    curriculum.recordIteration({
      iteration: 120,
      elo: 1200,
      winRateVsScripted: 0.85,
      overallWinRate: 0.7,
    });
    curriculum.recordIteration({
      iteration: 180,
      elo: 1320,
      winRateVsScripted: 0.9,
      overallWinRate: 0.72,
    });
    expect(curriculum.peakChampionElo).toBe(1320);

    // Simulate Elo collapse (>50 drop in rolling EMA below peakChampionElo)
    let triggered = false;
    let shouldRestore = false;
    let warmupIters = 0;
    for (let iter = 190; iter <= 215; iter += 5) {
      const res = curriculum.recordIteration({
        iteration: iter,
        elo: 1180,
        winRateVsScripted: 0.55,
        overallWinRate: 0.42,
      });
      if (res.stabilizationTriggered) {
        triggered = true;
        shouldRestore = res.shouldRestorePeakWeights;
        warmupIters = res.criticWarmupIters;
      }
    }
    expect(triggered).toBe(true);
    expect(shouldRestore).toBe(true);
    expect(warmupIters).toBeGreaterThanOrEqual(2);
    const postGuardrailDir = curriculum.getDirectives();
    expect(postGuardrailDir.klTargetScale).toBeLessThan(1.0);
    expect(postGuardrailDir.lrScale).toBeLessThan(0.5);

    // PBTManager Peak Champion recording, rollback & export preference
    const pbt = new PBTManager(2, 9109);
    const agent = pbt.agents[0];
    agent.elo = 1320;
    agent.params[0] = 0.777;
    expect(pbt.recordPeakChampion(agent, 180)).toBe(true);

    // Drift agent weights & drop Elo
    const prevLr = agent.hyperparams.learningRate;
    agent.params[0] = -0.333;
    agent.elo = 1190;
    expect(pbt.getChampionParamsForExport().elo).toBe(1320);
    expect(pbt.getChampionParamsForExport().params[0]).toBeCloseTo(0.777, 5);

    // Restore from peak Champion
    expect(pbt.restoreAgentFromPeakChampion(agent, 2)).toBe(true);
    expect(agent.params[0]).toBeCloseTo(0.777, 5);
    expect(agent.hyperparams.learningRate).toBeLessThan(prevLr);
    expect(agent.freezeWarmupRemaining).toBeGreaterThanOrEqual(2);
  });

  it('7. DAgger & provisional Glicko-2 ratings never poison peaks, teleport stages, false-fire on climbs, or loop rollbacks', () => {
    const curriculum = new AutoCurriculumRunner({
      targetIterations: 1000,
      scriptedKickstartIters: 35,
      fastStage1SingleAgent: true,
      seed: 9110,
    });

    // 1. Iterations 1..10 with DAgger active and inflated win/rating must NOT lock peak, trigger guardrail, or leave Novice
    for (let iter = 1; iter <= 10; iter++) {
      const res = curriculum.recordIteration({
        iteration: iter,
        elo: 1000 + iter * 35, // Simulated DAgger inflation up to 1350
        glicko: { rating: 1000 + iter * 35, rd: 95, volatility: 0.06, matchesPlayed: iter * 10 },
        winRateVsScripted: 0.9,
        overallWinRate: 0.9,
        daggerActive: true,
      });
      expect(res.newStage).toBe('Novice');
      expect(res.autoForkTriggered).toBe(false);
      expect(res.stabilizationTriggered).toBe(false);
    }
    expect(curriculum.peakChampionElo).toBe(1000);
    expect(curriculum.peakChampionIter).toBe(0);
    expect(curriculum.guardrailActivations).toBe(0);

    // 2. Provisional solo iteration (RD = 180 > 125) must NOT lock peak or promote
    const provRes = curriculum.recordIteration({
      iteration: 11,
      elo: 1280,
      glicko: { rating: 1280, rd: 180, volatility: 0.06, matchesPlayed: 6 },
      winRateVsScripted: 0.85,
      overallWinRate: 0.85,
      daggerActive: false,
    });
    expect(provRes.newStage).toBe('Novice');
    expect(curriculum.peakChampionElo).toBe(1000);

    // 3. Rapid upward solo climb with established RD must advance at most 1 stage per iter and NEVER false-fire collapse guardrail
    const climb1 = curriculum.recordIteration({
      iteration: 12,
      elo: 1140,
      glicko: { rating: 1140, rd: 90, volatility: 0.06, matchesPlayed: 20 },
      winRateVsScripted: 0.8,
      overallWinRate: 0.75,
      daggerActive: false,
    });
    expect(climb1.newStage).toBe('Adept'); // Single stage advance (never jumps straight to Veteran/Grandmaster)
    expect(climb1.autoForkTriggered).toBe(true);
    expect(climb1.stabilizationTriggered).toBe(false);

    // Immediate next iter has huge rating jump (+140 over EMA) — must NOT false-fire collapse guardrail while climbing!
    const climb2 = curriculum.recordIteration({
      iteration: 13,
      elo: 1300,
      glicko: { rating: 1300, rd: 80, volatility: 0.06, matchesPlayed: 32 },
      winRateVsScripted: 0.9,
      overallWinRate: 0.85,
      daggerActive: false,
    });
    expect(climb2.stabilizationTriggered).toBe(false);
    expect(climb2.newStage).toBe('Adept'); // Respects minimum stage dwell time
    expect(curriculum.peakChampionElo).toBe(1300);

    // 4. Sustained drop below an unrepeatable peak triggers at most 2 restores, then re-anchors instead of looping forever
    let restoreCount = 0;
    for (let iter = 25; iter <= 140; iter += 5) {
      const r = curriculum.recordIteration({
        iteration: iter,
        elo: 1160,
        glicko: { rating: 1160, rd: 70, volatility: 0.06, matchesPlayed: 60 },
        winRateVsScripted: 0.55,
        overallWinRate: 0.5,
        daggerActive: false,
      });
      if (r.shouldRestorePeakWeights) restoreCount += 1;
    }
    expect(restoreCount).toBe(2);
    // After re-anchoring, peak is reset near 1160 so training continues normally without further rollbacks
    expect(curriculum.peakChampionElo).toBeLessThanOrEqual(1200);

    // 5. PBTManager restore with mutateHyperparams=false avoids double-halving LR when AutoCurriculum scales LR,
    //    and Stage-1 single-agent PFSP excludes untrained sibling peers until auto-fork.
    const pbt = new PBTManager(3, 9111);
    const ag = pbt.agents[0];
    const stage1Opps = pbt.selectPFSPOpponents(ag, new RunningMeanStd(PROPRIO_DIM), new RunningMeanStd(CONTEXT_DIM), 12, 5, true);
    expect(stage1Opps.every((o) => o.kind === 'held_out')).toBe(true);

    ag.elo = 1260;
    ag.glicko.rating = 1260;
    ag.glicko.rd = 75;
    pbt.recordPeakChampion(ag, 30);
    const origLr = ag.hyperparams.learningRate;
    expect(pbt.restoreAgentFromPeakChampion(ag, 2, false)).toBe(true);
    expect(ag.hyperparams.learningRate).toBe(origLr);
    expect(ag.glicko.rd).toBeGreaterThanOrEqual(95);
  });
});

