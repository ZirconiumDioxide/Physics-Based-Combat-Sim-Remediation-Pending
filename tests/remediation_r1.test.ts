import { describe, expect, it } from 'vitest';
import { getWeaponOffhandGripWorldPos } from '../src/sim/equipment';
import {
  computeScaledHumanoidSpecs,
  poseNeutralReadyStanceFK,
  readJointAngles,
} from '../src/sim/humanoid';
import { quatConjugate, quatDeltaRotationVector, quatMultiply } from '../src/sim/math';
import {
  clampMorphology,
  computeMorphologyMetrics,
  decodeMorphologyFromGenes,
  encodeMorphologyToGenes,
  HUMAN_REACTION_DELAY_BOUNDS,
  MORPHOLOGY_PRESETS,
  MORPHOLOGY_PRESET_LIST,
  type MorphologyPresetId,
} from '../src/sim/morphology';
import { createHeldOutBot } from '../src/rl/policyController';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';

describe('Remediation R1: Dossier I Rulings 1.1, 1.2, 1.4, and 1.7', () => {
  it('Ruling 1.1: enforces 160-320 ms human reflexes, reaction-invariant BMR, Wolff Law bones, gene round-trip, and superhumanOverride', () => {
    for (const preset of MORPHOLOGY_PRESET_LIST) {
      if (!preset.profile.superhumanOverride) {
        expect(preset.profile.reactionDelayMs).toBeGreaterThanOrEqual(HUMAN_REACTION_DELAY_BOUNDS.min);
        expect(preset.profile.reactionDelayMs).toBeLessThanOrEqual(HUMAN_REACTION_DELAY_BOUNDS.max);
      }
    }

    // Standard human cannot drop below 160 ms unless superhumanOverride === true
    const clampedHuman = clampMorphology({
      ...MORPHOLOGY_PRESETS.standard_human.profile,
      reactionDelayMs: 65,
      superhumanOverride: false,
    });
    expect(clampedHuman.reactionDelayMs).toBe(160);

    const superhuman = clampMorphology({
      ...MORPHOLOGY_PRESETS.standard_human.profile,
      reactionDelayMs: 65,
      muscleStrengthScale: 2.4,
      superhumanOverride: true,
    });
    expect(superhuman.reactionDelayMs).toBe(65);
    expect(superhuman.muscleStrengthScale).toBeCloseTo(2.4, 5);

    // Lean-mass metabolicCostRate must be invariant to reactionDelayMs
    const metricsSlow = computeMorphologyMetrics({
      ...MORPHOLOGY_PRESETS.standard_human.profile,
      reactionDelayMs: 320,
    });
    const metricsFast = computeMorphologyMetrics({
      ...MORPHOLOGY_PRESETS.standard_human.profile,
      reactionDelayMs: 160,
    });
    const metricsSuper = computeMorphologyMetrics({
      ...MORPHOLOGY_PRESETS.standard_human.profile,
      reactionDelayMs: 50,
      superhumanOverride: true,
    });
    expect(metricsFast.metabolicCostRate).toBeCloseTo(metricsSlow.metabolicCostRate, 8);
    expect(metricsSuper.metabolicCostRate).toBeCloseTo(metricsSlow.metabolicCostRate, 8);

    // Wolff's Law: higher skeletal bulk strictly lowers or holds boneFragility
    let prevFragility = Infinity;
    for (const g3 of [-1.0, -0.5, 0.0, 0.5, 1.0]) {
      const m = decodeMorphologyFromGenes([0, 0, 0, g3, 0, 0.5], true);
      expect(m.boneFragility).toBeLessThanOrEqual(prevFragility + 1e-6);
      prevFragility = m.boneFragility;
    }

    // Fast reflexes (g[5]) and max-budget overflow NEVER increase boneFragility
    const baselineReflex = decodeMorphologyFromGenes([0.8, 0.6, 0.5, 0.8, 1.0, -1.0], true);
    const maxReflex = decodeMorphologyFromGenes([0.8, 0.6, 0.5, 0.8, 1.0, 1.0], true);
    expect(maxReflex.boneFragility).toBeLessThanOrEqual(baselineReflex.boneFragility + 1e-6);

    // Encode -> decode inversion preserves human seed presets cleanly (< 0.05 error)
    const roundTripIds: MorphologyPresetId[] = [
      'standard_human',
      'tall_outfighter',
      'stocky_brawler',
      'glass_prodigy',
    ];
    for (const id of roundTripIds) {
      const target = MORPHOLOGY_PRESETS[id].profile;
      const genes = encodeMorphologyToGenes(target);
      const decoded = decodeMorphologyFromGenes(genes, true);
      expect(Math.abs(decoded.heightScale - target.heightScale)).toBeLessThan(0.05);
      expect(Math.abs(decoded.armLengthScale - target.armLengthScale)).toBeLessThan(0.05);
      expect(Math.abs(decoded.legLengthScale - target.legLengthScale)).toBeLessThan(0.05);
      expect(Math.abs(decoded.torsoBulk - target.torsoBulk)).toBeLessThan(0.05);
      expect(Math.abs(decoded.muscleStrengthScale - target.muscleStrengthScale)).toBeLessThan(0.05);
      expect(Math.abs(decoded.reactionDelayMs - target.reactionDelayMs)).toBeLessThanOrEqual(5);
    }
  });

  it('Ruling 1.2: enforces height-invariant healthy BMI presets and Galileo CSA torque scaling', () => {
    const stdMetrics = computeMorphologyMetrics(MORPHOLOGY_PRESETS.standard_human.profile);
    const tallMetrics = computeMorphologyMetrics(MORPHOLOGY_PRESETS.tall_outfighter.profile);
    const prodigyMetrics = computeMorphologyMetrics(MORPHOLOGY_PRESETS.glass_prodigy.profile);

    const stdBmi = stdMetrics.totalMassKg / (stdMetrics.heightMeters * stdMetrics.heightMeters);
    const tallBmi = tallMetrics.totalMassKg / (tallMetrics.heightMeters * tallMetrics.heightMeters);
    const prodigyBmi =
      prodigyMetrics.totalMassKg / (prodigyMetrics.heightMeters * prodigyMetrics.heightMeters);

    expect(stdBmi).toBeGreaterThanOrEqual(22.0);
    expect(stdBmi).toBeLessThanOrEqual(25.0);
    expect(tallBmi).toBeGreaterThanOrEqual(18.5);
    expect(tallBmi).toBeLessThanOrEqual(25.0);
    expect(prodigyBmi).toBeGreaterThanOrEqual(18.5);
    expect(prodigyBmi).toBeLessThanOrEqual(25.0);

    // Square-Cube Law: Ogre has > 2.2x shoulderR maxTorque yet strictly lower maxTorque/inertia angular acceleration
    const stdSpecs = computeScaledHumanoidSpecs(MORPHOLOGY_PRESETS.standard_human.profile);
    const ogreSpecs = computeScaledHumanoidSpecs(MORPHOLOGY_PRESETS.ogre.profile);

    const stdTorque = stdSpecs.jointSpecs.shoulderR.maxTorque;
    const ogreTorque = ogreSpecs.jointSpecs.shoulderR.maxTorque;
    expect(ogreTorque).toBeGreaterThan(stdTorque * 2.2);

    const stdAccelRatio = stdTorque / (stdSpecs.jointSpecs.shoulderR.inertiaRatio ?? 1);
    const ogreAccelRatio = ogreTorque / (ogreSpecs.jointSpecs.shoulderR.inertiaRatio ?? 1);
    expect(ogreAccelRatio).toBeLessThan(stdAccelRatio);
  });

  it('Ruling 1.4: spawns 18-part anatomical rig (~75.3 kg human) and keeps clavicles & 2H grips stable over 4s bouts', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'arming_sword',
      redMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
      blueMorphology: MORPHOLOGY_PRESETS.glass_prodigy.profile,
      seed: 1401,
    });

    const redRig = world.getFighterRig('red');
    expect(redRig.partSpecList.length).toBe(18);
    expect(Object.keys(redRig.parts).length).toBe(18);
    expect(redRig.parts.abdomen).toBeDefined();
    expect(redRig.parts.chest).toBeDefined();
    expect(redRig.parts.clavicleL).toBeDefined();
    expect(redRig.parts.clavicleR).toBeDefined();
    expect(redRig.totalMass).toBeCloseTo(75.3, 1);

    const trunkMass =
      redRig.partSpecs.abdomen.mass +
      redRig.partSpecs.chest.mass +
      redRig.partSpecs.clavicleL.mass +
      redRig.partSpecs.clavicleR.mass;
    expect(trunkMass).toBeCloseTo(22.0, 2);

    // Simulate two 4-second bouts covering arming_sword, longsword, spear, sword_buckler across standard_human, glass_prodigy, ogre
    const matchups = [
      {
        redLoadout: 'longsword' as const,
        blueLoadout: 'arming_sword' as const,
        redMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
        blueMorphology: MORPHOLOGY_PRESETS.glass_prodigy.profile,
        seed: 1402,
      },
      {
        redLoadout: 'spear' as const,
        blueLoadout: 'sword_buckler' as const,
        redMorphology: MORPHOLOGY_PRESETS.ogre.profile,
        blueMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
        seed: 1403,
      },
    ];

    for (const m of matchups) {
      world.reconfigure(m, true);
      world.setAutoResetOnBoutEnd(false);

      let twoHandActiveTicks = 0;
      let twoHandIntactTicks = 0;
      let clavTotalTicks = 0;
      let clavHighTicks = 0;

      for (let step = 0; step < PHYSICS_HZ * 4; step++) {
        world.stepPhysicsSubstep();
        for (const id of ['red', 'blue'] as const) {
          const rig = world.getFighterRig(id);
          for (const spec of rig.partSpecList) {
            const p = rig.parts[spec.name].translation();
            const v = rig.parts[spec.name].linvel();
            expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
            expect(Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)).toBe(true);
          }

          const chestRot = rig.parts.chest.rotation();
          const clavLRel = quatDeltaRotationVector(
            { x: 0, y: 0, z: 0, w: 1 },
            quatMultiply(quatConjugate(chestRot), rig.parts.clavicleL.rotation()),
          );
          const clavRRel = quatDeltaRotationVector(
            { x: 0, y: 0, z: 0, w: 1 },
            quatMultiply(quatConjugate(chestRot), rig.parts.clavicleR.rotation()),
          );

          // Sternoclavicular bounds + small solver tolerance margin
          const protractL = -clavLRel.y;
          const elevL = clavLRel.z;
          const twistL = clavLRel.x;
          expect(protractL).toBeGreaterThanOrEqual(-0.30);
          expect(protractL).toBeLessThanOrEqual(0.48);
          expect(elevL).toBeGreaterThanOrEqual(-0.18);
          expect(elevL).toBeLessThanOrEqual(0.50);
          expect(Math.abs(twistL)).toBeLessThanOrEqual(0.15);

          const protractR = clavRRel.y;
          const elevR = -clavRRel.z;
          const twistR = clavRRel.x;
          expect(protractR).toBeGreaterThanOrEqual(-0.30);
          expect(protractR).toBeLessThanOrEqual(0.48);
          expect(elevR).toBeGreaterThanOrEqual(-0.18);
          expect(elevR).toBeLessThanOrEqual(0.50);
          expect(Math.abs(twistR)).toBeLessThanOrEqual(0.15);

          // No sustained high-frequency clavicle spin jitter (allow brief impact spikes on lightweight R2 clavicles)
          const clavAngL = rig.parts.clavicleL.angvel();
          const clavAngR = rig.parts.clavicleR.angvel();
          const magL = Math.hypot(clavAngL.x, clavAngL.y, clavAngL.z);
          const magR = Math.hypot(clavAngR.x, clavAngR.y, clavAngR.z);
          expect(magL).toBeLessThan(45);
          expect(magR).toBeLessThan(45);
          clavTotalTicks++;
          if (magL >= 18 || magR >= 18) {
            clavHighTicks++;
          }
        }

        const rWeapon = world.getWeaponRig('red');
        if (rWeapon.offhandGripActive && !rWeapon.disarmed) {
          twoHandActiveTicks += 1;
          const gripPos = getWeaponOffhandGripWorldPos(rWeapon);
          if (gripPos) {
            const handL = world.getFighterRig('red').parts.handL.translation();
            const dGrip = Math.hypot(
              handL.x - gripPos.x,
              handL.y - gripPos.y,
              handL.z - gripPos.z,
            );
            if (dGrip < 0.28) {
              twoHandIntactTicks += 1;
            }
          }
        }
      }

      if (twoHandActiveTicks > 0) {
        expect(twoHandIntactTicks / twoHandActiveTicks).toBeGreaterThan(0.85);
      }
      expect(clavHighTicks / Math.max(1, clavTotalTicks)).toBeLessThan(0.02);
    }

    world.dispose();
  }, 30_000);

  it('Ruling 1.7: poses bent knees and raised guard clear of floor at 0 steps, with < 0.06 m pelvis pop over 0.5s', async () => {
    const cases = [
      { key: 'standard_human' as const, loadout: 'longsword' as const, seed: 1701 },
      { key: 'glass_prodigy' as const, loadout: 'arming_sword' as const, seed: 1702 },
      { key: 'ogre' as const, loadout: 'spear' as const, seed: 1703 },
    ];

    for (const c of cases) {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: c.loadout,
          blueLoadout: c.loadout,
          redMorphology: MORPHOLOGY_PRESETS[c.key].profile,
          blueMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
          seed: c.seed,
        },
        {
          red: createHeldOutBot('passive', 17),
          blue: createHeldOutBot('passive', 19),
        },
      );
      world.setAutoResetOnBoutEnd(false);

      // Verify right at spawn (0 physics steps) AND after reset() (0 physics steps)
      for (const phase of ['spawn', 'reset'] as const) {
        if (phase === 'reset') {
          world.reset(c.seed + 10, true);
        }
        const rig = world.getFighterRig('red');
        const angles = readJointAngles(rig);
        expect(Math.abs(angles.kneeL?.x ?? 0)).toBeGreaterThan(0.15);
        expect(Math.abs(angles.kneeR?.x ?? 0)).toBeGreaterThan(0.15);

        const handRY = rig.parts.handR.translation().y;
        expect(handRY).toBeGreaterThan(0.85 * rig.scaledSpecs.legScale);

        // Exact min foot bottom clearance above floor (0.0 m)
        for (const fName of ['footL', 'footR'] as const) {
          const foot = rig.parts[fName];
          const pos = foot.translation();
          const rot = foot.rotation();
          const he = rig.partSpecs[fName].halfExtents!;
          const minY =
            pos.y -
            (Math.abs(2 * (rot.x * rot.y + rot.w * rot.z) * he.x) +
              Math.abs((1 - 2 * (rot.x * rot.x + rot.z * rot.z)) * he.y) +
              Math.abs(2 * (rot.y * rot.z - rot.w * rot.x) * he.z));
          expect(minY).toBeGreaterThanOrEqual(-0.002);
        }
      }

      // Check pelvis bounce over first 0.5 s (120 substeps)
      const rig = world.getFighterRig('red');
      poseNeutralReadyStanceFK(rig, { x: -1.35, y: 0, z: 0 }, Math.PI * 0.5);
      const initialPelvisY = rig.parts.pelvis.translation().y;
      let maxPelvisY = initialPelvisY;
      for (let s = 0; s < PHYSICS_HZ * 0.5; s++) {
        world.stepPhysicsSubstep();
        maxPelvisY = Math.max(maxPelvisY, rig.parts.pelvis.translation().y);
      }
      expect(maxPelvisY - initialPelvisY).toBeLessThan(0.06);

      world.dispose();
    }
  }, 30_000);
});
