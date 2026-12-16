import { describe, expect, it } from 'vitest';
import { SeededPRNG } from '../src/rl/prng';
import {
  CONTEXT_DIM,
  CONTEXT_IDX,
  FactoredObsEncoder,
  PROPRIO_DIM,
  PROPRIO_IDX,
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
  cloneMorphology,
  computeMorphologyMetrics,
  decodeMorphologyFromGenes,
  DEFAULT_MORPHOLOGY,
  MORPHOLOGY_BOUNDS,
  MORPHOLOGY_PRESETS,
  PBT_MAX_METABOLIC_COST_RATE,
} from '../src/sim/morphology';
import { createHeldOutBot } from '../src/rl/policyController';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';

describe('Milestone 4.1: Morphology Scaling, Asymmetric Latency, Metabolic Budget & PBT Co-Evolution', () => {
  it('1. Extreme morphologies (Ogre vs Glass Prodigy & Tall Outfighter vs Stocky Brawler) run 4s bouts stably with zero NaNs', async () => {
    const ogre = MORPHOLOGY_PRESETS.ogre.profile;
    const prodigy = MORPHOLOGY_PRESETS.glass_prodigy.profile;

    const ogreMetrics = computeMorphologyMetrics(ogre);
    const prodigyMetrics = computeMorphologyMetrics(prodigy);
    expect(ogreMetrics.totalMassKg).toBeGreaterThan(210);
    expect(ogreMetrics.totalMassKg).toBeLessThan(260);
    expect(prodigyMetrics.totalMassKg).toBeGreaterThan(44);
    expect(prodigyMetrics.totalMassKg).toBeLessThan(62);

    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'arming_sword',
      redMorphology: ogre,
      blueMorphology: prodigy,
      seed: 4101,
    });

    const redRig0 = world.getFighterRig('red');
    const blueRig0 = world.getFighterRig('blue');

    // Frame-0 spawn height & separation checks
    expect(redRig0.scaledSpecs.basePelvisY).toBeGreaterThan(
      blueRig0.scaledSpecs.basePelvisY * 1.25,
    );
    const spawnDist0 = Math.hypot(
      redRig0.parts.pelvis.translation().x - blueRig0.parts.pelvis.translation().x,
      redRig0.parts.pelvis.translation().z - blueRig0.parts.pelvis.translation().z,
    );
    expect(spawnDist0).toBeGreaterThan(2.35);

    const steps4s = PHYSICS_HZ * 4;
    let redGroundedTicks = 0;
    let blueGroundedTicks = 0;
    let ogreOffhandGripTicks = 0;
    let redAliveTicks = 0;
    let blueAliveTicks = 0;
    let redPelvisSumY = 0;
    let bluePelvisSumY = 0;

    for (let s = 0; s < steps4s; s++) {
      world.stepPhysicsSubstep();

      const rRig = world.getFighterRig('red');
      const bRig = world.getFighterRig('blue');
      const rWeapon = world.getWeaponRig('red');

      // Zero NaN check across all 18 body parts of both fighters
      for (const rig of [rRig, bRig]) {
        for (const body of Object.values(rig.parts)) {
          const t = body.translation();
          const v = body.linvel();
          expect(Number.isFinite(t.x) && Number.isFinite(t.y) && Number.isFinite(t.z)).toBe(true);
          expect(Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)).toBe(true);
        }
      }

      if (world.isFighterAlive('red')) {
        redAliveTicks += 1;
        redPelvisSumY += rRig.parts.pelvis.translation().y;
      }
      if (world.isFighterAlive('blue')) {
        blueAliveTicks += 1;
        bluePelvisSumY += bRig.parts.pelvis.translation().y;
      }
      if (rRig.footwork.leftFootGrounded || rRig.footwork.rightFootGrounded) redGroundedTicks += 1;
      if (bRig.footwork.leftFootGrounded || bRig.footwork.rightFootGrounded) blueGroundedTicks += 1;
      if (rWeapon.offhandGripActive) ogreOffhandGripTicks += 1;
    }

    expect(redAliveTicks).toBeGreaterThan(steps4s * 0.4);
    expect(blueAliveTicks).toBeGreaterThan(steps4s * 0.4);
    const avgRedPelvisY = redPelvisSumY / redAliveTicks;
    const avgBluePelvisY = bluePelvisSumY / blueAliveTicks;
    expect(avgRedPelvisY).toBeGreaterThan(redRig0.scaledSpecs.basePelvisY * 0.78);
    expect(avgBluePelvisY).toBeGreaterThan(blueRig0.scaledSpecs.basePelvisY * 0.78);
    // R1 glass_prodigy (heightScale 0.96) vs ogre (1.35) + R2 wounded-leg load sag during live leg cuts keeps Ogre >0.20m taller on average
    expect(avgRedPelvisY).toBeGreaterThan(avgBluePelvisY + 0.20);
    expect(redGroundedTicks).toBeGreaterThan(steps4s * 0.8);
    expect(blueGroundedTicks).toBeGreaterThan(steps4s * 0.8);
    expect(ogreOffhandGripTicks).toBe(0);

    // Second extreme matchup: Tall Outfighter (Spear) vs Stocky Brawler (Mace)
    world.reconfigure(
      {
        redLoadout: 'spear',
        blueLoadout: 'mace',
        redMorphology: MORPHOLOGY_PRESETS.tall_outfighter.profile,
        blueMorphology: MORPHOLOGY_PRESETS.stocky_brawler.profile,
        seed: 4102,
      },
      true,
    );

    const spearRig = world.getFighterRig('red');
    const brawlerRig = world.getFighterRig('blue');
    let spearOffhandTicks = 0;
    let spearPelvisSumY = 0;
    let spearAliveTicks = 0;
    let brawlerPelvisSumY = 0;
    let brawlerAliveTicks = 0;
    for (let s = 0; s < steps4s; s++) {
      world.stepPhysicsSubstep();
      if (world.getWeaponRig('red').offhandGripActive) spearOffhandTicks += 1;
      if (world.isFighterAlive('red')) {
        spearPelvisSumY += spearRig.parts.pelvis.translation().y;
        spearAliveTicks += 1;
      }
      if (world.isFighterAlive('blue')) {
        brawlerPelvisSumY += brawlerRig.parts.pelvis.translation().y;
        brawlerAliveTicks += 1;
      }
    }
    for (const rig of [spearRig, brawlerRig]) {
      for (const body of Object.values(rig.parts)) {
        const t = body.translation();
        expect(Number.isFinite(t.x) && Number.isFinite(t.y) && Number.isFinite(t.z)).toBe(true);
      }
    }
    expect(spearAliveTicks).toBeGreaterThan(120);
    expect(brawlerAliveTicks).toBeGreaterThan(120);
    expect(spearPelvisSumY / spearAliveTicks).toBeGreaterThan(
      spearRig.scaledSpecs.basePelvisY * 0.72,
    );
    expect(brawlerPelvisSumY / brawlerAliveTicks).toBeGreaterThan(
      brawlerRig.scaledSpecs.basePelvisY * 0.72,
    );
    expect(
      spearOffhandTicks > steps4s * 0.6 ||
        (spearRig.physiology.regions.armL.fractured && spearOffhandTicks > 240),
    ).toBe(true);
  }, 30_000);

  it('2. Asymmetric per-fighter reaction latency (80ms vs 260ms) causes Red to observe opponent shift ~180ms before Blue', async () => {
    const fastRed = cloneMorphology(DEFAULT_MORPHOLOGY);
    fastRed.superhumanOverride = true;
    fastRed.reactionDelayMs = 80;
    const slowBlue = cloneMorphology(DEFAULT_MORPHOLOGY);
    slowBlue.reactionDelayMs = 260;

    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      redMorphology: fastRed,
      blueMorphology: slowBlue,
      seed: 4103,
    });
    world.setControllers(
      createHeldOutBot('passive', 101),
      createHeldOutBot('passive', 202),
    );
    world.reset(4103, true);

    // Prime observation delay ring buffers for 0.40s
    for (let s = 0; s < Math.round(PHYSICS_HZ * 0.4); s++) {
      world.stepPhysicsSubstep();
    }

    const initRedObs = world.getObservation('red');
    const initBlueObs = world.getObservation('blue');
    const initBlueZForRed = initRedObs.entities.opponentPelvisPos.z;
    const initRedZForBlue = initBlueObs.entities.opponentPelvisPos.z;

    // Shift both fighters laterally along +Z by 0.95m simultaneously
    const shiftZ = 0.95;
    for (const fid of ['red', 'blue'] as const) {
      const rig = world.getFighterRig(fid);
      for (const body of Object.values(rig.parts)) {
        const p = body.translation();
        body.setTranslation({ x: p.x, y: p.y, z: p.z + shiftZ }, true);
      }
      const wRig = world.getWeaponRig(fid);
      if (wRig.primaryBody) {
        const p = wRig.primaryBody.translation();
        wRig.primaryBody.setTranslation({ x: p.x, y: p.y, z: p.z + shiftZ }, true);
      }
    }

    const tShift = world.getSimTime();

    // Own proprioception must reflect the shift immediately (zero delay)
    const immRedObs = world.getObservation('red');
    const immBlueObs = world.getObservation('blue');
    expect(Math.abs(immRedObs.proprio.pelvisPos.z - initRedZForBlue)).toBeGreaterThan(0.6);
    expect(Math.abs(immBlueObs.proprio.pelvisPos.z - initBlueZForRed)).toBeGreaterThan(0.6);

    let redDetectLatency: number | null = null;
    let blueDetectLatency: number | null = null;

    // Step 0.45s forward and measure exact detection times for delayed opponent observation
    const probeSteps = Math.round(PHYSICS_HZ * 0.45);
    for (let s = 0; s < probeSteps; s++) {
      world.stepPhysicsSubstep();
      const dtSinceShift = world.getSimTime() - tShift;
      if (redDetectLatency === null) {
        const rObs = world.getObservation('red');
        if (Math.abs(rObs.entities.opponentPelvisPos.z - initBlueZForRed) > 0.35) {
          redDetectLatency = dtSinceShift;
        }
      }
      if (blueDetectLatency === null) {
        const bObs = world.getObservation('blue');
        if (Math.abs(bObs.entities.opponentPelvisPos.z - initRedZForBlue) > 0.35) {
          blueDetectLatency = dtSinceShift;
        }
      }
      if (redDetectLatency !== null && blueDetectLatency !== null) break;
    }

    expect(redDetectLatency).not.toBeNull();
    expect(blueDetectLatency).not.toBeNull();
    const diffMs = (blueDetectLatency! - redDetectLatency!) * 1000;
    expect(redDetectLatency! * 1000).toBeGreaterThanOrEqual(55);
    expect(redDetectLatency! * 1000).toBeLessThanOrEqual(125);
    expect(blueDetectLatency! * 1000).toBeGreaterThanOrEqual(215);
    expect(blueDetectLatency! * 1000).toBeLessThanOrEqual(310);
    expect(diffMs).toBeGreaterThanOrEqual(130);
    expect(diffMs).toBeLessThanOrEqual(230);
  });

  it('3. Metabolic budget conservation prevents super-soldier genomes when enforceBudget = true', () => {
    const rng = new SeededPRNG(4109);
    const testGenomes: number[][] = [
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, 1, 1, -1],
      [1, 1, -1, 1, 1, 1],
      [-1, -1, -1, -1, -1, -1],
      [1, 0, 1, 1, 1, 1],
      [0, 0, 0, 0, 0, 0],
    ];
    for (let i = 0; i < 64; i++) {
      testGenomes.push(Array.from({ length: 6 }, () => rng.next() * 2 - 1));
    }

    for (const g of testGenomes) {
      const profile = decodeMorphologyFromGenes(g, true);
      const metrics = computeMorphologyMetrics(profile);

      expect(metrics.metabolicCostRate).toBeLessThanOrEqual(
        PBT_MAX_METABOLIC_COST_RATE + 1e-4,
      );

      // All traits strictly within defined bounds
      expect(profile.heightScale).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.heightScale.min);
      expect(profile.heightScale).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.heightScale.max);
      expect(profile.armLengthScale).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.armLengthScale.min);
      expect(profile.armLengthScale).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.armLengthScale.max);
      expect(profile.legLengthScale).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.legLengthScale.min);
      expect(profile.legLengthScale).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.legLengthScale.max);
      expect(profile.torsoBulk).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.torsoBulk.min);
      expect(profile.torsoBulk).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.torsoBulk.max);
      expect(profile.muscleStrengthScale).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.muscleStrengthScale.min);
      expect(profile.muscleStrengthScale).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.muscleStrengthScale.max);
      expect(profile.jointStiffnessScale).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.jointStiffnessScale.min);
      expect(profile.jointStiffnessScale).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.jointStiffnessScale.max);
      expect(profile.boneFragility).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.boneFragility.min);
      expect(profile.boneFragility).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.boneFragility.max);
      expect(profile.reactionDelayMs).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.reactionDelayMs.min);
      expect(profile.reactionDelayMs).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.reactionDelayMs.max);
      expect(profile.vo2Max).toBeGreaterThanOrEqual(MORPHOLOGY_BOUNDS.vo2Max.min);
      expect(profile.vo2Max).toBeLessThanOrEqual(MORPHOLOGY_BOUNDS.vo2Max.max);

      // No super-soldier: cannot simultaneously max height, bulk, strength, AND reflex speed
      const isSuperSoldier =
        profile.heightScale > 1.25 &&
        profile.torsoBulk > 1.35 &&
        profile.muscleStrengthScale > 1.55 &&
        profile.reactionDelayMs < 105;
      expect(isSuperSoldier).toBe(false);
    }

    // Unrestricted sandbox decode (enforceBudget = false) allows exceeding PBT metabolic ceiling
    const unconstrained = decodeMorphologyFromGenes([1, 1, 1, 1, 1, 1], false);
    const unconstrainedMetrics = computeMorphologyMetrics(unconstrained);
    expect(unconstrainedMetrics.metabolicCostRate).toBeGreaterThan(
      PBT_MAX_METABOLIC_COST_RATE + 0.5,
    );
  });

  it('4. PBT morphology co-evolution, factored obs morphology cues & Milestone 4.0 (45-dim) backward compatibility', async () => {
    // 4a. PBTManager morphology seeding, mutation on exploit, history & JSON round-trip
    const pbt = new PBTManager(4, 4111, 8);
    pbt.seedMorphologies(DEFAULT_MORPHOLOGY, true);

    pbt.agents[0].elo = 1280;
    pbt.agents[1].elo = 1090;
    pbt.agents[2].elo = 910; // worst
    pbt.agents[3].elo = 1040;
    const prevWorstGenes = [...pbt.agents[2].morphGenes];

    const exploitEv = pbt.maybeExploitAndExplore(8, true, true);
    expect(exploitEv).not.toBeNull();
    expect(exploitEv!.newMorphology).toBeDefined();
    expect(
      computeMorphologyMetrics(exploitEv!.newMorphology!).metabolicCostRate,
    ).toBeLessThanOrEqual(PBT_MAX_METABOLIC_COST_RATE + 1e-4);

    // Mutated genes should differ from old worst genes (and slightly from best)
    const geneDiff = pbt.agents[2].morphGenes.reduce(
      (acc, v, idx) => acc + Math.abs(v - prevWorstGenes[idx]),
      0,
    );
    expect(geneDiff).toBeGreaterThan(1e-4);

    const histPt = pbt.computeMorphologyHistoryPoint(8);
    expect(histPt.generation).toBe(8);
    expect(histPt.avgMass).toBeGreaterThan(45);
    expect(histPt.champMass).toBeGreaterThan(45);

    const restoredPbt = PBTManager.fromJSON(JSON.parse(JSON.stringify(pbt.toJSON())));
    expect(restoredPbt.agents[2].morphGenes).toEqual(pbt.agents[2].morphGenes);
    expect(restoredPbt.agents[2].morphology.heightScale).toBeCloseTo(
      pbt.agents[2].morphology.heightScale,
      5,
    );

    // 4b. FactoredObsEncoder populates own & delayed opponent morphology cues
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'arming_sword',
      redMorphology: MORPHOLOGY_PRESETS.ogre.profile,
      blueMorphology: MORPHOLOGY_PRESETS.glass_prodigy.profile,
      seed: 4112,
    });
    const encoder = new FactoredObsEncoder();
    const obsRed = world.getObservation('red');
    const encoded = encoder.encode(obsRed);
    expect(encoded.proprio.length).toBe(PROPRIO_DIM);
    expect(encoded.context.length).toBe(CONTEXT_DIM);
    // Ogre own heightScale - 1 = 0.35, armLengthScale - 1 = 0.20, massRatio - 1 > 1.8
    expect(encoded.proprio[PROPRIO_IDX.heightDelta]).toBeCloseTo(0.35, 2);
    expect(encoded.proprio[PROPRIO_IDX.armLengthDelta]).toBeCloseTo(0.20, 2);
    expect(encoded.proprio[PROPRIO_IDX.massRatioDelta]).toBeGreaterThan(1.5);
    // Delayed opponent (Glass Prodigy) is smaller than Ogre -> negative relative cues
    expect(encoded.context[CONTEXT_IDX.oppScaleStart]).toBeLessThan(-0.2);
    expect(encoded.context[CONTEXT_IDX.oppScaleStart + 2]).toBeLessThan(-0.5);

    // 4c. Backward compatibility: load a legacy Milestone 4.0 RL2PolicyJSON (contextDim = 45)
    const legacyArch: RL2ArchConfig = {
      ...DEFAULT_RL2_ARCH,
      contextDim: 45,
    };
    const legacyNet = new RL2ActorCritic(legacyArch, 4040);
    const legacyPRms = new RunningMeanStd(PROPRIO_DIM);
    const legacyCRms = new RunningMeanStd(45);
    const legacyJson = JSON.parse(
      JSON.stringify(
        legacyNet.toJSON(legacyPRms, legacyCRms, {
          label: 'Milestone 4.0 Legacy Champ',
          generation: 12,
          elo: 1215,
        }),
      ),
    );

    // Direct execution in RL2PolicyController without upgrading
    const legacyCtrl = RL2PolicyController.fromJSON(legacyJson, { stochastic: false });
    const legacyAction = legacyCtrl.decide(obsRed, 1 / 30);
    expect(Number.isFinite(legacyAction.moveVelocityXZ.x)).toBe(true);
    expect(Number.isFinite(legacyAction.facingYaw)).toBe(true);
    expect(Number.isFinite(legacyAction.torsoTwistYaw)).toBe(true);

    // Lossless upgrade to current DEFAULT_RL2_ARCH (for DPPOTrainer import/load)
    const parsedLegacy = RL2ActorCritic.fromJSON(legacyJson);
    const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
      parsedLegacy.network,
      parsedLegacy.proprioRms,
      parsedLegacy.contextRms,
      DEFAULT_RL2_ARCH,
    );
    expect(upgraded.network.arch.contextDim).toBe(CONTEXT_DIM);
    expect(upgraded.contextRms.dim).toBe(CONTEXT_DIM);

    // Verify exact output equivalence when extra context channels beyond 45 are zero
    const pTest = new Float32Array(PROPRIO_DIM).fill(0.15);
    const c45 = new Float32Array(45).fill(-0.1);
    const c48 = new Float32Array(CONTEXT_DIM);
    c48.set(c45, 0);
    const out45 = parsedLegacy.network.forwardStep(
      pTest,
      c45,
      new Float32Array(legacyArch.hiddenDim),
      new Float32Array(legacyArch.numExperts).fill(1 / legacyArch.numExperts),
    );
    const out48 = upgraded.network.forwardStep(
      pTest,
      c48,
      new Float32Array(DEFAULT_RL2_ARCH.hiddenDim),
      new Float32Array(DEFAULT_RL2_ARCH.numExperts).fill(1 / DEFAULT_RL2_ARCH.numExperts),
    );
    for (let i = 0; i < out45.mu.length; i++) {
      expect(out48.mu[i]).toBeCloseTo(out45.mu[i], 5);
    }
    for (let i = 0; i < out45.values.length; i++) {
      expect(out48.values[i]).toBeCloseTo(out45.values[i], 5);
    }
  });
});
