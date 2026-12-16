import { describe, expect, it } from 'vitest';
import {
  ANAEROBIC_CAPACITY_J_PER_KG,
  ATP_PCR_J_PER_KG,
  createBioenergeticsState,
  stepBioenergetics,
} from '../src/sim/bioenergetics';
import { createDefaultAction } from '../src/sim/humanoid';
import { DEFAULT_MORPHOLOGY } from '../src/sim/morphology';
import {
  ANATOMICAL_REGIONS,
  applyTraumaToPhysiology,
  bodyPartToRegion,
  computeAnalgesiaStaggerMultiplier,
  computeHeadShockFromImpact,
  computeJointActivationCap,
  computeProstheticLocomotionMultiplier,
  createPhysiologyState,
  HEMORRHAGIC_COLLAPSE_FRACTION,
  MAX_CARDIAC_BLEED_ML_PER_SEC,
  resolveIncapacitationReason,
  stepPhysiology,
  summarizeWounds,
} from '../src/sim/physiology';
import { CombatWorld, ensureRapierInitialized, PHYSICS_HZ } from '../src/sim/world';

describe('Remediation R4: Dossier III Rulings 3.1–3.6', () => {
  it('Ruling 3.1: enforces cardiac-bounded arterial/venous bleed tiers, Poiseuille decay, ATLS 0.62 syncope & mortality risk', () => {
    const phys = createPhysiologyState(undefined, undefined, 75);

    // Non-arterial minor flesh cut: 3–12 mL/s
    const minorCut = applyTraumaToPhysiology(phys, {
      bodyPart: 'upperArmL',
      hitType: 'CUT',
      damage: 11,
      impulse: 5,
      impactEnergyJ: 24,
      armorRating: 0,
      boneFragility: 1.0,
    });
    expect(minorCut.bleedAddedMlPerSec).toBeGreaterThanOrEqual(3);
    expect(minorCut.bleedAddedMlPerSec).toBeLessThanOrEqual(12);

    // Massive trunk thrusts never exceed individual arterial bounds or whole-body cardiac cap (140 mL/s for 75 kg)
    const t1 = applyTraumaToPhysiology(phys, {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 45,
      impulse: 12,
      impactEnergyJ: 85,
      armorRating: 0,
      boneFragility: 1.0,
      isSpearhead: true,
    });
    expect(t1.bleedAddedMlPerSec).toBeGreaterThanOrEqual(45);
    expect(t1.bleedAddedMlPerSec).toBeLessThanOrEqual(98);

    applyTraumaToPhysiology(phys, {
      bodyPart: 'abdomen',
      hitType: 'THRUST',
      damage: 45,
      impulse: 12,
      impactEnergyJ: 85,
      armorRating: 0,
      boneFragility: 1.0,
      isSpearhead: true,
    });
    applyTraumaToPhysiology(phys, {
      bodyPart: 'head',
      hitType: 'CUT',
      damage: 45,
      impulse: 12,
      impactEnergyJ: 85,
      armorRating: 0,
      boneFragility: 1.0,
    });
    expect(phys.bleedRateMlPerSec).toBeLessThanOrEqual(MAX_CARDIAC_BLEED_ML_PER_SEC + 0.01);

    // Poiseuille decay + venous clotting vs unstopped arterial bleeding + ATLS 0.62 upright syncope
    const poisPhys = createPhysiologyState(
      { arterialBleedRateMlPerSec: 80, venousBleedRateMlPerSec: 12 },
      undefined,
      75,
    );
    const rateAt100 = poisPhys.bleedRateMlPerSec;
    const initArt = poisPhys.arterialBleedRateMlPerSec;
    const initVen = poisPhys.venousBleedRateMlPerSec;

    let rateAtMid = rateAt100;
    let checkedAboveSyncope = false;
    for (let i = 0; i < 45 * 60; i++) {
      stepPhysiology(poisPhys, 1 / 60, { inDanger: false, isAttacking: false });
      if (!checkedAboveSyncope && poisPhys.bloodFraction <= 0.72) {
        checkedAboveSyncope = true;
        rateAtMid = poisPhys.bleedRateMlPerSec;
        // Not yet < 0.62 -> should NOT have collapsed prematurely
        expect(poisPhys.bloodFraction).toBeGreaterThanOrEqual(HEMORRHAGIC_COLLAPSE_FRACTION);
        expect(poisPhys.hemorrhagicCollapse).toBe(false);
        // Venous bleed tapers via -0.018/s clotting while arterial does not self-clot
        expect(poisPhys.venousBleedRateMlPerSec).toBeLessThan(initVen);
        expect(poisPhys.arterialBleedRateMlPerSec).toBeCloseTo(initArt, 4);
      }
      if (poisPhys.hemorrhagicCollapse) break;
    }

    expect(checkedAboveSyncope).toBe(true);
    expect(rateAtMid).toBeLessThan(rateAt100 * 0.7);
    expect(poisPhys.hemorrhagicCollapse).toBe(true);
    expect(poisPhys.bloodFraction).toBeLessThan(HEMORRHAGIC_COLLAPSE_FRACTION);
    expect(poisPhys.consciousness).toBe(0);
    expect(resolveIncapacitationReason(poisPhys)).toBe('HEMORRHAGIC_COLLAPSE');

    // Unstopped 50 mL/s arterial bleed at timer expiry before collapse projects severe mortality risk (> 0.6)
    const expiredPhys = createPhysiologyState(
      { bloodFraction: 0.85, arterialBleedRateMlPerSec: 50 },
      undefined,
      75,
    );
    expect(expiredPhys.hemorrhagicCollapse).toBe(false);
    expect(summarizeWounds(expiredPhys).projectedMortalityRisk).toBeGreaterThan(0.6);
  });

  it('Ruling 3.2: models contact-point rotational CNS shock, clinical thresholds, 9 anatomical regions, clavicle drop & visceral shock', async () => {
    // 1. Jaw/chin lateral offset produces strictly higher rotational acceleration & CNS shock than coaxial forehead strike
    const headCenterPos = { x: 0, y: 1.65, z: 0 };
    const impulseVector = { x: -14, y: 0, z: 0 };
    const centerForehead = computeHeadShockFromImpact({
      hitType: 'BLUNT',
      impulse: 14,
      damage: 18,
      armorRating: 0,
      isBareFist: true,
      contactPoint: { x: 0.09, y: 1.65, z: 0 },
      headCenterPos,
      impulseVector,
    });
    const lateralJaw = computeHeadShockFromImpact({
      hitType: 'BLUNT',
      impulse: 14,
      damage: 18,
      armorRating: 0,
      isBareFist: true,
      contactPoint: { x: 0, y: 1.6, z: 0.09 },
      headCenterPos,
      impulseVector,
    });
    expect(lateralJaw.headRotAccelRadS2).toBeGreaterThan(centerForehead.headRotAccelRadS2 * 5);
    expect(lateralJaw.cnsShockDelta).toBeGreaterThan(centerForehead.cnsShockDelta);

    // 2. Sub-clinical ~18 g tap yields zero CNS shock
    const lightTap = computeHeadShockFromImpact({
      hitType: 'BLUNT',
      impulse: 4.5,
      damage: 2,
      armorRating: 0,
      isBareFist: true,
      contactPoint: { x: 0.09, y: 1.65, z: 0 },
      headCenterPos,
      impulseVector: { x: -4.5, y: 0, z: 0 },
    });
    expect(lightTap.headG).toBeGreaterThan(10);
    expect(lightTap.headG).toBeLessThan(25);
    expect(lightTap.cnsShockDelta).toBe(0);

    // 3. Brain BrIC shear is completely independent of skull boneFragility
    const toughSkull = computeHeadShockFromImpact({
      hitType: 'BLUNT',
      impulse: 16,
      damage: 20,
      armorRating: 0,
      boneFragility: 0.5,
      isBareFist: true,
      contactPoint: { x: 0, y: 1.6, z: 0.09 },
      headCenterPos,
      impulseVector: { x: -16, y: 0, z: 0 },
    });
    const fragileSkull = computeHeadShockFromImpact({
      hitType: 'BLUNT',
      impulse: 16,
      damage: 20,
      armorRating: 0,
      boneFragility: 1.8,
      isBareFist: true,
      contactPoint: { x: 0, y: 1.6, z: 0.09 },
      headCenterPos,
      impulseVector: { x: -16, y: 0, z: 0 },
    });
    expect(fragileSkull.cnsShockDelta).toBe(toughSkull.cnsShockDelta);

    // 4. 10 light forearm cuts erode soft-tissue integrity cleanly without hallucinating a broken bone
    const softPhys = createPhysiologyState();
    for (let i = 0; i < 10; i++) {
      applyTraumaToPhysiology(softPhys, {
        bodyPart: 'lowerArmR',
        hitType: 'CUT',
        damage: 8,
        impulse: 3.5,
        impactEnergyJ: 14,
        armorRating: 0,
        boneFragility: 1.18,
      });
    }
    expect(softPhys.regions.armR.softTissueIntegrity).toBeLessThan(0.3);
    expect(softPhys.regions.armR.fractured).toBe(false);

    // 5. All 9 anatomical regions + clavicle fracture drops clavicle & attached shoulder torque by -60%
    expect(ANATOMICAL_REGIONS.length).toBe(9);
    expect(ANATOMICAL_REGIONS).toEqual([
      'head',
      'chest',
      'abdomen',
      'clavicleL',
      'clavicleR',
      'armL',
      'armR',
      'legL',
      'legR',
    ]);
    expect(bodyPartToRegion('chest')).toBe('chest');
    expect(bodyPartToRegion('abdomen')).toBe('abdomen');
    expect(bodyPartToRegion('clavicleR')).toBe('clavicleR');

    const clavPhys = createPhysiologyState();
    const healthyShoulderCap = computeJointActivationCap(clavPhys, 'shoulderL');
    const healthyClavCap = computeJointActivationCap(clavPhys, 'clavicleL');
    clavPhys.regions.clavicleR.fractured = true;
    clavPhys.regions.clavicleR.integrity = 0.32;
    const fracturedClavCap = computeJointActivationCap(clavPhys, 'clavicleR');
    const coupledShoulderCap = computeJointActivationCap(clavPhys, 'shoulderR');
    expect(fracturedClavCap).toBeLessThan(healthyClavCap * 0.45);
    expect(coupledShoulderCap).toBeCloseTo(healthyShoulderCap * 0.4, 2);

    // 6. Heavy unarmored abdomen blunt trauma triggers temporary 5-10s VISCERAL_KNOCKDOWN without breaking bone
    await ensureRapierInitialized();
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
    });
    const { outcome, events } = world.applyDirectTrauma('red', {
      bodyPart: 'abdomen',
      hitType: 'BLUNT',
      damage: 24,
      impulse: 12,
      impactEnergyJ: 55,
      armorRating: 0,
    });
    const redRig = world.getFighterRig('red');
    expect(outcome.visceralKnockdownNow).toBe(true);
    expect(events.some((e) => e.type === 'VISCERAL_KNOCKDOWN')).toBe(true);
    expect(redRig.physiology.visceralKnockdownTimer).toBeGreaterThanOrEqual(5);
    expect(redRig.physiology.visceralKnockdownTimer).toBeLessThanOrEqual(10);
    expect(redRig.isKnockedDown).toBe(true);
    expect(redRig.physiology.regions.abdomen.fractured).toBe(false);
    expect(world.isFighterAlive('red')).toBe(true);
    world.dispose();
  });

  it('Ruling 3.3: tracks composure-scaled starting stress, slow -0.015/s decay & stress analgesia on superficial cuts', async () => {
    await ensureRapierInitialized();
    const lethalWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redMorphology: { ...DEFAULT_MORPHOLOGY, composure: 0.15 },
      blueMorphology: { ...DEFAULT_MORPHOLOGY, composure: 0.85 },
    });
    const rookieStress = lethalWorld.getFighterRig('red').physiology.stress;
    const veteranStress = lethalWorld.getFighterRig('blue').physiology.stress;
    expect(rookieStress).toBeGreaterThan(0.5);
    expect(veteranStress).toBeLessThan(0.35);
    lethalWorld.dispose();

    const sportWorld = await CombatWorld.create({
      rulesetId: 'unarmed_boxing',
      arenaId: 'flat_duel',
      redLoadout: 'boxing_gloves',
      blueLoadout: 'boxing_gloves',
      redMorphology: { ...DEFAULT_MORPHOLOGY, composure: 0.15 },
    });
    expect(sportWorld.getFighterRig('red').physiology.stress).toBeLessThan(rookieStress * 0.6);
    sportWorld.dispose();

    // Slow -0.015/s catecholamine decay over 10s
    const decayPhys = createPhysiologyState({ stress: 0.6 });
    for (let i = 0; i < 600; i++) {
      stepPhysiology(decayPhys, 1 / 60, { inDanger: false, isAttacking: false });
    }
    expect(decayPhys.stress).toBeCloseTo(0.45, 2);

    // Acute analgesia dampens superficial cut stagger while leaving fractures & concussions unmasked
    const stressedPhys = createPhysiologyState({ stress: 0.7 });
    const superficialOutcome = {
      region: 'armR' as const,
      integrityDelta: 0.12,
      fracturedNow: false,
      bleedAddedMlPerSec: 6,
      bleedStartedNow: false,
      criticalBleedNow: false,
      concussedNow: false,
      concussionDuration: 0,
      headG: 0,
      headRotAccelRadS2: 0,
      cnsShockDelta: 0,
      cnsKnockoutNow: false,
      structuralCollapseNow: false,
      hemorrhagicCollapseNow: false,
      visceralKnockdownNow: false,
      stumpShockTransferred: false,
      stumpStaggerScale: 1,
    };
    const cutMult = computeAnalgesiaStaggerMultiplier(stressedPhys, superficialOutcome, 'CUT');
    expect(cutMult).toBeLessThan(0.75);
    expect(cutMult).toBeCloseTo(1 - 0.45 * ((0.7 - 0.25) / 0.55), 3);

    const fractureMult = computeAnalgesiaStaggerMultiplier(
      stressedPhys,
      { ...superficialOutcome, fracturedNow: true },
      'CUT',
    );
    expect(fractureMult).toBe(1.0);
  });

  it('Ruling 3.4: enforces 120 J/kg conserved ATP-PCr, First-Law recovery & exponential VO2 on-kinetics', () => {
    const warmed = createBioenergeticsState(75, 48);
    expect(ATP_PCR_J_PER_KG).toBe(120);
    expect(ANAEROBIC_CAPACITY_J_PER_KG).toBe(650);
    expect(warmed.atpPcrMaxJ).toBe(75 * 120);
    expect(warmed.anaerobicCapacityJ).toBe(75 * 650);

    // First-Law conservation: PCr resynthesis energy never exceeds actual aerobic surplus
    warmed.atpPcrJ = warmed.atpPcrMaxJ * 0.5;
    const pcrBefore = warmed.atpPcrJ;
    const restDt = 0.5;
    stepBioenergetics(warmed, 0, restDt, 1.0, 0, 0);
    const pcrGain = warmed.atpPcrJ - pcrBefore;
    const aerobicSurplusJ = (warmed.currentAerobicWatts - warmed.basalWatts) * restDt;
    const ceilingSurplusJ = (warmed.effectiveAerobicWatts - warmed.basalWatts) * restDt;
    expect(pcrGain).toBeGreaterThan(0);
    expect(pcrGain).toBeLessThanOrEqual(aerobicSurplusJ + 1e-6);
    expect(pcrGain).toBeLessThanOrEqual(ceilingSurplusJ + 1e-6);

    // Cold ambush (warmedUp: false) starts at 1 MET basalWatts and ramps VO2 exponentially
    const cold = createBioenergeticsState(75, 48, 1.0, { warmedUp: false });
    expect(cold.currentAerobicWatts).toBeCloseTo(cold.basalWatts, 5);
    expect(warmed.currentAerobicWatts).toBeGreaterThan(cold.basalWatts * 2);

    const pcrAtStart = cold.atpPcrJ;
    for (let i = 0; i < 40; i++) {
      stepBioenergetics(cold, 200, 0.05, 1.0, 0, 0);
    }
    // After 2s under high metabolic demand, VO2 rises smoothly from basal without jumping to ceiling
    expect(cold.currentAerobicWatts).toBeGreaterThan(cold.basalWatts * 1.1);
    expect(cold.currentAerobicWatts).toBeLessThan(cold.maxAerobicWatts * 0.6);
    // Opening Oxygen Deficit draws from local ATP-PCr reserve
    expect(cold.atpPcrJ).toBeLessThan(pcrAtStart - 500);
  });

  it('Ruling 3.5 & 3.6: computes real healing weeks, premodern vs modern sepsis, +20% prosthetic gait cost & blunt stump shock', async () => {
    // 1. Long-bone fracture recovery duration (>= 49 days)
    const fracPhys = createPhysiologyState({
      regions: { legR: { fractured: true, integrity: 0.3 } },
    });
    expect(summarizeWounds(fracPhys).estimatedHealingDays).toBeGreaterThanOrEqual(49);

    // 2. Penetrating open abdominal wound: dramatic sepsis contrast premodern vs modern
    const abdPhys = createPhysiologyState();
    applyTraumaToPhysiology(abdPhys, {
      bodyPart: 'abdomen',
      hitType: 'THRUST',
      damage: 28,
      impulse: 8,
      impactEnergyJ: 50,
      armorRating: 0,
      boneFragility: 1.0,
      isSpearhead: true,
    });
    const premodern = summarizeWounds(abdPhys, 'premodern');
    const modern = summarizeWounds(abdPhys, 'modern');
    expect(premodern.sepsisRisk).toBeGreaterThan(modern.sepsisRisk * 4);
    expect(premodern.projectedMortalityRisk).toBeGreaterThan(modern.projectedMortalityRisk);

    // 3. Prosthetic leg locomotion multiplier & stump blunt shock
    const healthyPhys = createPhysiologyState();
    const oneLegPhys = createPhysiologyState(undefined, [{ kind: 'prosthetic', region: 'legL' }]);
    const twoLegPhys = createPhysiologyState(undefined, [
      { kind: 'prosthetic', region: 'legL' },
      { kind: 'prosthetic', region: 'legR' },
    ]);
    expect(computeProstheticLocomotionMultiplier(healthyPhys)).toBeCloseTo(1.0, 5);
    expect(computeProstheticLocomotionMultiplier(oneLegPhys)).toBeCloseTo(1.2, 5);
    expect(computeProstheticLocomotionMultiplier(twoLegPhys)).toBeCloseTo(1.4, 5);

    const stressBefore = oneLegPhys.stress;
    const stumpHit = applyTraumaToPhysiology(oneLegPhys, {
      bodyPart: 'shinL',
      hitType: 'BLUNT',
      damage: 20,
      impulse: 12,
      impactEnergyJ: 55,
      armorRating: 0,
      boneFragility: 1.0,
      isMaceHead: true,
    });
    expect(stumpHit.stumpShockTransferred).toBe(true);
    expect(stumpHit.stumpStaggerScale).toBeCloseTo(0.35, 3);
    expect(oneLegPhys.stress).toBeGreaterThan(stressBefore);
    expect(oneLegPhys.regions.legL.fractured).toBe(false);
    expect(stumpHit.bleedAddedMlPerSec).toBe(0);

    // 4. Live CombatWorld walking comparison: 1 prosthetic leg burns > 1.12x kcal & kcal/m vs healthy at matched speed
    await ensureRapierInitialized();
    const runWalkComparison = async (withProsthetic: boolean) => {
      const world = await CombatWorld.create({
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'unarmed_bare',
        blueLoadout: 'unarmed_bare',
        redInitialPhysiology: withProsthetic
          ? { conditions: [{ kind: 'prosthetic', region: 'legL' }] }
          : undefined,
      });
      const redRig = world.getFighterRig('red');
      const startPelvis = redRig.parts.pelvis.translation();
      const startPos = { x: startPelvis.x, z: startPelvis.z };

      const targetSpeed = 1.6;
      const redFwd = {
        x: Math.sin(redRig.facingYaw) * targetSpeed,
        y: 0,
        z: Math.cos(redRig.facingYaw) * targetSpeed,
      };
      const redAction = {
        ...createDefaultAction(redRig.facingYaw),
        moveVelocityXZ: redFwd,
        guardPose: 'pflug' as const,
      };
      const blueRig = world.getFighterRig('blue');
      const blueBack = {
        ...createDefaultAction(blueRig.facingYaw),
        moveVelocityXZ: redFwd,
        guardPose: 'pflug' as const,
      };

      const steps = Math.round(2.5 * PHYSICS_HZ);
      world.setController('red', {
        name: 'WalkTestRed',
        reset: () => {},
        decide: () => redAction,
      });
      world.setController('blue', {
        name: 'WalkTestBlue',
        reset: () => {},
        decide: () => blueBack,
      });
      for (let i = 0; i < steps; i++) {
        world.stepPhysicsSubstep();
      }
      const endPelvis = redRig.parts.pelvis.translation();
      const dist = Math.hypot(endPelvis.x - startPos.x, endPelvis.z - startPos.z);
      const kcal = redRig.bioenergetics.kcalBurned;
      world.dispose();
      return { dist, kcal, costPerMeter: kcal / Math.max(0.25, dist) };
    };

    const healthyWalk = await runWalkComparison(false);
    const prostheticWalk = await runWalkComparison(true);
    expect(healthyWalk.dist).toBeGreaterThan(1.0);
    expect(prostheticWalk.dist).toBeGreaterThan(1.0);
    expect(prostheticWalk.costPerMeter).toBeGreaterThan(healthyWalk.costPerMeter * 1.12);
  });
});
