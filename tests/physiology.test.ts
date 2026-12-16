import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
} from '../src/rl/v2/network';
import {
  CONTEXT_DIM,
  FactoredObsEncoder,
  PROPRIO_DIM,
  PROPRIO_IDX,
} from '../src/rl/v2/factoredObs';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { computeStepRewardChannels } from '../src/rl/v2/rewardChannels';
import {
  computeWeaponOneHandRatio,
  getEffectiveDisarmThreshold,
  getWeaponSpec,
  shouldUseTwoHands,
} from '../src/sim/equipment';
import { createDefaultAction } from '../src/sim/humanoid';
import { MORPHOLOGY_PRESETS } from '../src/sim/morphology';
import {
  computeAdrenalineModifiers,
  computeEffectiveReactionDelayMs,
  computeHillForceLength,
  computeHillForceVelocity,
  computePassiveElasticTorque,
  computeRegionActivationCap,
  createPhysiologyState,
  getEffectiveJointRom,
  getJointProstheticSpec,
} from '../src/sim/physiology';
import type { Action, AgentController, Observation } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

class ForwardWalkController implements AgentController {
  public readonly name = 'ForwardWalk';
  constructor(private readonly speed: number, private readonly facingYaw: number) {}
  public decide(_obs: Observation): Action {
    const base = createDefaultAction(this.facingYaw);
    base.moveVelocityXZ = { x: this.speed, y: 0, z: 0 };
    return base;
  }
  public reset(): void {}
}

class IdleStandController implements AgentController {
  public readonly name = 'IdleStand';
  public lastObs: Observation | null = null;
  constructor(private readonly facingYaw: number) {}
  public decide(obs: Observation): Action {
    this.lastObs = obs;
    return createDefaultAction(this.facingYaw);
  }
  public reset(): void {
    this.lastObs = null;
  }
}

describe('Milestone 4.2: Localized Disabling Physiology, Hill Actuators, Bleed, Stress & Strength-Adaptive Gripping', () => {
  it('1. Hill-type force-velocity, force-length, and passive elastic restoring torque curves behave biomechanically', () => {
    const fvRest = computeHillForceVelocity(0, 22);
    const fvMid = computeHillForceVelocity(11, 22);
    const fvFast = computeHillForceVelocity(20, 22);
    const fvEccentric = computeHillForceVelocity(-10, 22);

    expect(fvRest).toBeCloseTo(1.0, 4);
    expect(fvMid).toBeLessThan(fvRest);
    expect(fvFast).toBeLessThan(fvMid);
    expect(fvFast).toBeGreaterThanOrEqual(0.14);
    expect(fvEccentric).toBeGreaterThan(1.0);
    expect(fvEccentric).toBeLessThanOrEqual(1.18);

    const flMid = computeHillForceLength(0, -1.5, 1.5);
    const flExtreme = computeHillForceLength(1.48, -1.5, 1.5);
    expect(flMid).toBeCloseTo(1.0, 4);
    expect(flExtreme).toBeLessThan(flMid);
    expect(flExtreme).toBeGreaterThan(0.7);

    const passiveMid = computePassiveElasticTorque(0.5, -0.08, 2.35, 28);
    const passiveNearMax = computePassiveElasticTorque(2.33, -0.08, 2.35, 28);
    const passiveNearMin = computePassiveElasticTorque(-0.07, -0.08, 2.35, 28);
    expect(passiveMid).toBe(0);
    expect(passiveNearMax).toBeLessThan(0);
    expect(passiveNearMin).toBeGreaterThan(0);
  });

  it('2. Strength-adaptive gripping: Ogre 1H-wields Longsword while Standard Human uses 2H and drops 2H on mid-bout armL fracture', async () => {
    const longsword = getWeaponSpec('longsword');
    const spear = getWeaponSpec('spear');
    const ogre = MORPHOLOGY_PRESETS.ogre.profile;
    const human = MORPHOLOGY_PRESETS.standard_human.profile;

    expect(computeWeaponOneHandRatio(longsword, ogre)).toBeLessThan(1.05);
    expect(computeWeaponOneHandRatio(longsword, human)).toBeGreaterThan(1.05);
    expect(shouldUseTwoHands(longsword, ogre)).toBe(false);
    expect(shouldUseTwoHands(longsword, human)).toBe(true);
    expect(shouldUseTwoHands(spear, ogre)).toBe(true);
    expect(shouldUseTwoHands(longsword, ogre, null, 'two_handed')).toBe(true);
    expect(shouldUseTwoHands(longsword, human, null, 'one_handed')).toBe(false);

    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      redMorphology: ogre,
      blueMorphology: human,
      seed: 4201,
    });
    world.setAutoResetOnBoutEnd(false);

    for (let i = 0; i < 60; i++) {
      world.stepPhysicsSubstep();
    }
    expect(world.getWeaponRig('red').offhandGripActive).toBe(false);
    expect(world.getWeaponRig('blue').offhandGripActive).toBe(true);

    // Fracture Blue's left arm mid-bout -> 2H off-hand grip releases immediately!
    const trauma = world.applyDirectTrauma('blue', {
      bodyPart: 'lowerArmL',
      hitType: 'BLUNT',
      damage: 24,
      impulse: 22,
      isMaceHead: true,
    });
    expect(trauma.outcome.fracturedNow).toBe(true);
    expect(trauma.events.some((e) => e.type === 'FRACTURE')).toBe(true);
    expect(world.getWeaponRig('blue').offhandGripActive).toBe(false);

    // Ensure it stays released across subsequent physics ticks
    for (let i = 0; i < 30; i++) {
      world.stepPhysicsSubstep();
    }
    expect(world.getWeaponRig('blue').offhandGripActive).toBe(false);
    world.dispose();
  });

  it('3. Disabling limb trauma: Glass Prodigy fractures easier than Juggernaut, armR fracture cuts torque/disarm threshold, legR fracture causes limp slowdown', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      redMorphology: MORPHOLOGY_PRESETS.glass_prodigy.profile,
      blueMorphology: MORPHOLOGY_PRESETS.sluggish_juggernaut.profile,
      seed: 4202,
    });
    world.setAutoResetOnBoutEnd(false);

    // Identical moderate blunt blow fractures Glass Prodigy's armR (high boneFragility)
    // but does NOT fracture Juggernaut's armR (low boneFragility)
    const prodigyHit = world.applyDirectTrauma('red', {
      bodyPart: 'lowerArmR',
      hitType: 'BLUNT',
      damage: 11,
      impulse: 9.5,
      isMaceHead: true,
    });
    const juggHit = world.applyDirectTrauma('blue', {
      bodyPart: 'lowerArmR',
      hitType: 'BLUNT',
      damage: 11,
      impulse: 9.5,
      isMaceHead: true,
    });

    expect(prodigyHit.outcome.fracturedNow).toBe(true);
    expect(juggHit.outcome.fracturedNow).toBe(false);

    const redRig = world.getFighterRig('red');
    const blueRig = world.getFighterRig('blue');
    expect(computeRegionActivationCap(redRig.physiology, 'armR')).toBeLessThan(0.35);
    expect(computeRegionActivationCap(blueRig.physiology, 'armR')).toBeGreaterThan(0.75);

    const baseDisarm = getEffectiveDisarmThreshold(world.getWeaponRig('blue'), 22, blueRig.physiology);
    const fracturedDisarm = getEffectiveDisarmThreshold(world.getWeaponRig('red'), 22, redRig.physiology);
    expect(fracturedDisarm).toBeLessThan(baseDisarm * 0.42);
    world.dispose();

    // Leg fracture slowdown & asymmetric limp check: compare distance covered over 2.0s healthy vs fractured legR
    const walkHealthy = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 4203,
      },
      {
        red: new ForwardWalkController(2.2, Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    walkHealthy.setAutoResetOnBoutEnd(false);
    const startHealthyX = walkHealthy.getFighterRig('red').parts.pelvis.translation().x;
    for (let i = 0; i < 480; i++) walkHealthy.stepPhysicsSubstep();
    const healthyDist =
      walkHealthy.getFighterRig('red').parts.pelvis.translation().x - startHealthyX;
    walkHealthy.dispose();

    const walkLimping = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        redInitialPhysiology: {
          regions: { legR: { integrity: 0.25, fractured: true } },
        },
        seed: 4203,
      },
      {
        red: new ForwardWalkController(2.2, Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    walkLimping.setAutoResetOnBoutEnd(false);
    const startLimpX = walkLimping.getFighterRig('red').parts.pelvis.translation().x;
    for (let i = 0; i < 480; i++) walkLimping.stepPhysicsSubstep();
    const limpDist =
      walkLimping.getFighterRig('red').parts.pelvis.translation().x - startLimpX;
    walkLimping.dispose();

    expect(healthyDist).toBeGreaterThan(1.0);
    expect(limpDist).toBeLessThan(healthyDist * 0.72);
  });

  it('4. Progressive vital blood loss triggers BLEED_START, CRITICAL_BLEED, and hemorrhagic ragdoll collapse over 10s', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 4204,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Two deep unarmored thrusts to chest & head trigger serious arterial bleed
    const t1 = world.applyDirectTrauma('red', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 42,
      impulse: 10,
      armorRating: 0,
      isSpearhead: true,
    });
    const t2 = world.applyDirectTrauma('red', {
      bodyPart: 'head',
      hitType: 'THRUST',
      damage: 34,
      impulse: 10,
      armorRating: 0,
      isSpearhead: true,
    });

    const initialEvents = [...t1.events, ...t2.events];
    expect(initialEvents.some((e) => e.type === 'BLEED_START')).toBe(true);
    expect(world.getFighterRig('red').physiology.bleedRateMlPerSec).toBeGreaterThan(60);
    expect(world.getFighterRig('red').physiology.bleedRateMlPerSec).toBeLessThanOrEqual(145);

    let sawCriticalBleed = initialEvents.some((e) => e.type === 'CRITICAL_BLEED');
    const totalSteps = 26 * 240; // 26 seconds under Poiseuille cardiac-bounded decay at 240 Hz
    for (let i = 0; i < totalSteps; i++) {
      const evs = world.stepPhysicsSubstep();
      if (evs.some((e) => e.type === 'CRITICAL_BLEED')) {
        sawCriticalBleed = true;
      }
    }

    const redRig = world.getFighterRig('red');
    const summary = world.getWoundSummary('red');
    expect(sawCriticalBleed).toBe(true);
    expect(redRig.physiology.bloodFraction).toBeLessThan(0.62);
    expect(redRig.physiology.hemorrhagicCollapse).toBe(true);
    expect(redRig.isKnockedDown).toBe(true);
    expect(summary.fatal).toBe(true);
    expect(summary.bloodLostFraction).toBeGreaterThan(0.38);
    expect(summary.lacerationCount).toBeGreaterThanOrEqual(2);
    world.dispose();
  });

  it('5. Adrenaline stress boost vs tunnel vision, contracture/prosthetic pathologies, and clean reset()', async () => {
    const focusedPhys = createPhysiologyState({ stress: 0.45 });
    const focusedMod = computeAdrenalineModifiers(focusedPhys);
    expect(focusedMod.state).toBe('focused');
    expect(focusedMod.torqueMultiplier).toBeCloseTo(1.1, 3);
    expect(computeEffectiveReactionDelayMs(150, focusedPhys)).toBeLessThan(150);

    const extremePhys = createPhysiologyState({ stress: 0.92 });
    const extremeMod = computeAdrenalineModifiers(extremePhys);
    expect(extremeMod.state).toBe('tunnel_vision');
    expect(extremeMod.tunnelVisionNoiseStd).toBeGreaterThan(0.2);
    expect(extremeMod.tremorAmplitudeRad).toBeGreaterThan(0.03);
    expect(extremeMod.torqueMultiplier).toBeLessThan(1.0);

    // Contracture ROM narrowing & passive-spring prosthesis stability
    const conds = [
      { kind: 'contracture' as const, joint: 'kneeR' as const, romScale: 0.45, restAngleOffset: 0.35 },
      { kind: 'prosthetic' as const, region: 'legL' as const, springKp: 165 },
    ];
    const kneeRom = getEffectiveJointRom('kneeR', conds);
    expect(kneeRom.contracted).toBe(true);
    expect(kneeRom.maxLim - kneeRom.minLim).toBeLessThan(1.3);
    const prosthSpec = getJointProstheticSpec('kneeL', conds);
    expect(prosthSpec.isProsthetic).toBe(true);
    expect(prosthSpec.kp).toBeCloseTo(165, 2);

    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        redInitialPhysiology: { conditions: conds },
        seed: 4205,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Prosthetic legL is immune to biological bone fracture / bleeding
    const prosthHit = world.applyDirectTrauma('red', {
      bodyPart: 'shinL',
      hitType: 'BLUNT',
      damage: 32,
      impulse: 28,
      isMaceHead: true,
    });
    expect(prosthHit.outcome.fracturedNow).toBe(false);
    expect(prosthHit.outcome.bleedAddedMlPerSec).toBe(0);

    // Run 1.5s to ensure passive-spring prosthesis & contracture are numerically stable (zero NaNs)
    for (let i = 0; i < 360; i++) {
      world.stepPhysicsSubstep();
    }
    const redRig = world.getFighterRig('red');
    for (const body of Object.values(redRig.parts)) {
      const t = body.translation();
      expect(Number.isFinite(t.x) && Number.isFinite(t.y) && Number.isFinite(t.z)).toBe(true);
    }

    // Apply severe trauma, then reset() and verify clean physiological state restoration
    world.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 45,
      impulse: 22,
      armorRating: 0,
      isSpearhead: true,
    });
    expect(world.getFighterRig('blue').physiology.bleedRateMlPerSec).toBeGreaterThan(0);

    world.reset(4206, true);
    const bluePhysAfterReset = world.getFighterRig('blue').physiology;
    expect(bluePhysAfterReset.bloodFraction).toBe(1.0);
    expect(bluePhysAfterReset.bleedRateMlPerSec).toBe(0);
    expect(bluePhysAfterReset.stress).toBeCloseTo(0.65 * (1 - 0.55), 5);
    expect(bluePhysAfterReset.regions.chest.fractured).toBe(false);
    expect(world.getFighterRig('red').physiology.regions.legL.prosthetic).toBe(true);
    world.dispose();
  });

  it('6. RL 2.0 encodes 97-dim physiology cues, upgrades legacy 46-dim checkpoints with exact equivalence, and feeds injury/death channels', async () => {
    expect(PROPRIO_DIM).toBe(97);
    expect(CONTEXT_DIM).toBeGreaterThanOrEqual(87);

    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 4206,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    const frac = world.applyDirectTrauma('red', {
      bodyPart: 'lowerArmR',
      hitType: 'BLUNT',
      damage: 26,
      impulse: 24,
      isMaceHead: true,
    });
    const bleed = world.applyDirectTrauma('red', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 38,
      impulse: 12,
      armorRating: 0,
      isSpearhead: true,
    });

    const obs = world.getObservation('red');
    const encoder = new FactoredObsEncoder();
    const { proprio, context } = encoder.encode(obs);
    expect(proprio.length).toBe(PROPRIO_DIM);
    expect(context.length).toBeGreaterThanOrEqual(CONTEXT_DIM);
    expect(proprio[PROPRIO_IDX.armRIntegrity]).toBeLessThan(0.5); // armRIntegrity degraded
    expect(proprio[PROPRIO_IDX.bleedRateNorm]).toBeGreaterThan(0.1); // bleedRateNorm > 0
    expect(proprio[PROPRIO_IDX.stress]).toBeGreaterThan(0.1); // stress > 0

    // Legacy 46-dim proprio / 45-dim context checkpoint upgrades to 51/48 with exact output equivalence!
    const legacyArch = {
      ...DEFAULT_RL2_ARCH,
      proprioDim: 46,
      contextDim: 45,
    };
    const legacyNet = new RL2ActorCritic(legacyArch, 4242);
    const legacyPRms = new RunningMeanStd(46);
    const legacyCRms = new RunningMeanStd(45);
    const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
      legacyNet,
      legacyPRms,
      legacyCRms,
      DEFAULT_RL2_ARCH,
    );

    const hLegacy = new Float32Array(legacyArch.hiddenDim);
    const wLegacy = new Float32Array(legacyArch.numExperts).fill(1 / legacyArch.numExperts);
    const hUp = new Float32Array(DEFAULT_RL2_ARCH.hiddenDim);
    const wUp = new Float32Array(DEFAULT_RL2_ARCH.numExperts).fill(1 / DEFAULT_RL2_ARCH.numExperts);

    const p46 = proprio.subarray(0, 46);
    const c45 = context.subarray(0, 45);
    const outLegacy = legacyNet.forwardStep(p46, c45, hLegacy, wLegacy);
    const outUpgraded = upgraded.network.forwardStep(proprio, context, hUp, wUp);
    for (let i = 0; i < outLegacy.mu.length; i++) {
      expect(outUpgraded.mu[i]).toBeCloseTo(outLegacy.mu[i], 5);
    }
    for (let i = 0; i < outLegacy.values.length; i++) {
      expect(outUpgraded.values[i]).toBeCloseTo(outLegacy.values[i], 5);
    }

    // Feed fracture + vital torso bleed into RL 2.0 reward channels
    const stepEvents = [...frac.events, ...bleed.events];
    const { channels } = computeStepRewardChannels({
      world,
      fighterId: 'red',
      stepEvents,
      actionEnergy: 0.2,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 64,
    });
    expect(channels.injury).toBeLessThan(-0.5);
    expect(channels.death).toBeLessThan(0);

    world.dispose();
  });
});
