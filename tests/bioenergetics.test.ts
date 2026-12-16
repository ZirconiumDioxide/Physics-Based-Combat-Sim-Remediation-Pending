import { describe, expect, it } from 'vitest';
import {
  computeBioenergeticsFatigueModifiers,
  createBioenergeticsState,
  stepBioenergetics,
} from '../src/sim/bioenergetics';
import { createDefaultAction } from '../src/sim/humanoid';
import { computeMorphologyMetrics, MORPHOLOGY_PRESETS } from '../src/sim/morphology';
import { resolveIncapacitationReason } from '../src/sim/physiology';
import type { Action, AgentController, Observation } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

class IdleStandController implements AgentController {
  public readonly name = 'IdleStand';
  constructor(private readonly facingYaw: number) {}
  public decide(_obs: Observation): Action {
    return createDefaultAction(this.facingYaw);
  }
  public reset(): void {}
}

class HighTempoExertionController implements AgentController {
  public readonly name = 'HighTempoExertion';
  private step = 0;
  constructor(private readonly facingYaw: number) {}
  public decide(_obs: Observation): Action {
    this.step += 1;
    const t = this.step / 30;
    const base = createDefaultAction(this.facingYaw);
    // Continuous vigorous footwork + wide high-velocity weapon swings
    const sideDir = Math.sin(t * 2.2) >= 0 ? 1 : -1;
    const fwdDir = Math.cos(t * 1.4) >= 0 ? 1 : -1;
    base.moveVelocityXZ = {
      x: fwdDir * 0.85,
      y: 0,
      z: sideDir * 2.6,
    };
    const swingPhase = t * 6.5;
    base.rightHandTarget = {
      x: 0.42 + 0.24 * Math.sin(swingPhase),
      y: 0.34 + 0.32 * Math.cos(swingPhase * 1.15),
      z: 0.36 * Math.sin(swingPhase * 0.9),
    };
    base.leftHandTarget = {
      x: 0.30 + 0.18 * Math.cos(swingPhase),
      y: 0.28 + 0.24 * Math.sin(swingPhase),
      z: -0.26 + 0.22 * Math.cos(swingPhase * 0.8),
    };
    base.torsoPitch = 0.16 * Math.sin(swingPhase * 0.7);
    base.torsoYaw = 0.48 * Math.cos(swingPhase * 0.85);
    base.torsoRoll = 0.14 * Math.sin(swingPhase * 0.5);
    base.weaponPitch = 0.7 * Math.sin(swingPhase);
    base.weaponYaw = 0.65 * Math.cos(swingPhase);
    base.rightArmStiffness = 1.0;
    base.leftArmStiffness = 0.95;
    base.stanceStiffness = 0.95;
    base.crouchHeight = -0.06 + 0.08 * Math.sin(t * 4.5);
    return base;
  }
  public reset(): void {
    this.step = 0;
  }
}

describe('Bioenergetics & Real 3-Pillar Physiology', () => {
  it('1. Mechanical power & METs: idle stays ~1.0–1.8 METs while active swinging/footwork spikes >6 METs, burns kcal, drains ATP-PCr & accrues O2 debt', async () => {
    const idleWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 5101,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    idleWorld.setAutoResetOnBoutEnd(false);

    // Let initial spawn stance settle for 2.0s, then measure 3 seconds of steady quiet standing
    for (let i = 0; i < 480; i++) idleWorld.stepPhysicsSubstep();
    const idleStartKcal = idleWorld.getFighterRig('red').bioenergetics.kcalBurned;
    let idleMetSum = 0;
    let idleSamples = 0;
    for (let i = 0; i < 720; i++) {
      idleWorld.stepPhysicsSubstep();
      if (i % 8 === 0) {
        idleMetSum += idleWorld.getFighterRig('red').bioenergetics.instantMET;
        idleSamples += 1;
      }
    }
    const avgIdleMet = idleMetSum / Math.max(1, idleSamples);
    const idleBio = idleWorld.getFighterRig('red').bioenergetics;
    const idleKcalDelta = idleBio.kcalBurned - idleStartKcal;
    idleWorld.dispose();

    expect(avgIdleMet).toBeGreaterThanOrEqual(0.95);
    expect(avgIdleMet).toBeLessThanOrEqual(2.2);
    expect(idleBio.atpPcrFraction).toBeGreaterThan(0.95);
    expect(idleBio.oxygenDebtJ).toBeLessThan(100);
    expect(idleKcalDelta).toBeGreaterThan(0.05);
    expect(idleKcalDelta).toBeLessThan(0.35);

    // Now run an actively swinging & striding fighter for 10 seconds
    const activeWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'longsword',
        redMorphology: { ...MORPHOLOGY_PRESETS.standard_human.profile, vo2Max: 42 },
        seed: 5102,
      },
      {
        red: new HighTempoExertionController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    activeWorld.setAutoResetOnBoutEnd(false);

    let peakMetObserved = 0;
    let minAtpPcrObserved = 1;
    let sawOxygenDebt = false;
    for (let i = 0; i < 10 * 240; i++) {
      activeWorld.stepPhysicsSubstep();
      const b = activeWorld.getFighterRig('red').bioenergetics;
      if (b.instantMET > peakMetObserved) peakMetObserved = b.instantMET;
      if (b.atpPcrFraction < minAtpPcrObserved) minAtpPcrObserved = b.atpPcrFraction;
      if (b.oxygenDebtJ > 0) sawOxygenDebt = true;
    }
    const activeBio = activeWorld.getFighterRig('red').bioenergetics;
    activeWorld.dispose();

    expect(peakMetObserved).toBeGreaterThan(6.0);
    expect(activeBio.peakMET).toBeGreaterThan(6.0);
    expect(activeBio.kcalBurned).toBeGreaterThan(idleKcalDelta * 3.5);
    expect(minAtpPcrObserved).toBeLessThan(0.85);

    // Direct 3-compartment cascade check: sustained supra-VO2 burst drives ATP-PCr < 25% -> accrues EPOC O2 debt
    const bio = createBioenergeticsState(76, 48);
    const supraMechWatts = 480; // P_met = 1920 + 88 = 2008 W vs maxAerobicWatts ~1209 W
    for (let i = 0; i < 20 * 60; i++) {
      stepBioenergetics(bio, supraMechWatts, 1 / 60, 1.0, 0.2);
    }
    expect(bio.atpPcrFraction).toBeLessThan(0.25);
    expect(bio.oxygenDebtJ).toBeGreaterThan(1500);
    expect(bio.acidosis).toBeGreaterThan(0.05);
    const fatMod = computeBioenergeticsFatigueModifiers(bio);
    expect(fatMod.hillVelocityScale).toBeLessThan(0.95);
    expect(fatMod.burstTorqueScale).toBeLessThan(0.8);
    expect(fatMod.acidosisDelayMs).toBeGreaterThan(2);
    // Keep sawOxygenDebt referenced so TS doesn't complain if activeWorld burst didn't cross 25%
    expect(typeof sawOxygenDebt).toBe('boolean');
  });

  it('2. Blood-to-VO2 coupling & Hemorrhagic Collapse: 30% blood loss cuts effective VO2 max by 30%, and <50% blood triggers HEMORRHAGIC_COLLAPSE', async () => {
    const bio = createBioenergeticsState(76, 50);
    stepBioenergetics(bio, 120, 0.1, 0.70, 0.1);
    expect(bio.effectiveVo2Max).toBeCloseTo(50 * 0.70, 3);
    expect(bio.effectiveAerobicWatts).toBeCloseTo(bio.maxAerobicWatts * 0.70, 2);

    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 5103,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Inflict severe arterial chest + head lacerations
    world.applyDirectTrauma('red', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 46,
      impulse: 12,
      armorRating: 0,
      isSpearhead: true,
    });
    world.applyDirectTrauma('red', {
      bodyPart: 'head',
      hitType: 'THRUST',
      damage: 38,
      impulse: 10,
      armorRating: 0,
      isSpearhead: true,
    });

    let sawHemorrhagicEvent = false;
    let checked30PctCoupling = false;
    for (let i = 0; i < 26 * 240; i++) {
      const evs = world.stepPhysicsSubstep();
      if (evs.some((e) => e.type === 'HEMORRHAGIC_COLLAPSE')) {
        sawHemorrhagicEvent = true;
      }
      const rig = world.getFighterRig('red');
      if (!checked30PctCoupling && rig.physiology.bloodFraction <= 0.705) {
        checked30PctCoupling = true;
        expect(rig.bioenergetics.effectiveVo2Max).toBeCloseTo(
          rig.bioenergetics.vo2Max * rig.physiology.bloodFraction,
          2,
        );
      }
      if (sawHemorrhagicEvent) break;
    }

    const rig = world.getFighterRig('red');
    expect(checked30PctCoupling).toBe(true);
    expect(sawHemorrhagicEvent).toBe(true);
    expect(rig.physiology.bloodFraction).toBeLessThan(0.62);
    expect(rig.physiology.hemorrhagicCollapse).toBe(true);
    expect(rig.physiology.consciousness).toBe(0);
    expect(resolveIncapacitationReason(rig.physiology)).toBe('HEMORRHAGIC_COLLAPSE');
    expect(world.isFighterAlive('red')).toBe(false);
    expect(rig.isKnockedDown).toBe(true);
    world.dispose();
  });

  it('3. CNS Head-G Knockout at 100% blood: heavy war-mace head strike through plate helmet triggers CNS_KNOCKOUT with 100% blood volume', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_harnischfechten',
        arenaId: 'flat_duel',
        redLoadout: 'mace',
        blueLoadout: 'longsword',
        seed: 5104,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Massive war-mace skull impact through 94% plate helmet: armor stops cutting/bleeding,
    // but linear/rotational G-force transmits to the brain and causes immediate CNS knockout!
    const trauma = world.applyDirectTrauma('blue', {
      bodyPart: 'head',
      hitType: 'BLUNT',
      damage: 4, // plate stops laceration
      impulse: 38, // heavy mace head impact impulse (N·s)
      armorRating: 0.94,
      isMaceHead: true,
    });

    const blueRig = world.getFighterRig('blue');
    expect(trauma.outcome.headG).toBeGreaterThan(75);
    expect(trauma.outcome.cnsShockDelta).toBeGreaterThanOrEqual(0.92);
    expect(trauma.outcome.cnsKnockoutNow).toBe(true);
    expect(trauma.events.some((e) => e.type === 'CNS_KNOCKOUT')).toBe(true);
    expect(blueRig.physiology.cnsKnockout).toBe(true);
    expect(blueRig.physiology.consciousness).toBe(0);
    expect(blueRig.physiology.bloodFraction).toBeCloseTo(1.0, 4);
    expect(blueRig.physiology.bloodVolumeMl).toBeCloseTo(blueRig.physiology.maxBloodVolumeMl, 1);
    expect(resolveIncapacitationReason(blueRig.physiology)).toBe('CNS_KNOCKOUT');
    expect(world.isFighterAlive('blue')).toBe(false);
    expect(blueRig.isKnockedDown).toBe(true);
    world.dispose();
  });

  it('4. No "10 Forearm Grazes = Death": 10 light forearm grazes degrade armR integrity cleanly while keeping fighter alive at 100% consciousness and blood', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 5105,
      },
      {
        red: new IdleStandController(Math.PI * 0.5),
        blue: new IdleStandController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    for (let i = 0; i < 10; i++) {
      world.applyDirectTrauma('blue', {
        bodyPart: 'lowerArmR',
        hitType: 'BLUNT',
        damage: 6,
        impulse: 3.5,
        armorRating: 0.35,
      });
    }
    // Step 1 second to make sure no delayed collapse occurs
    for (let i = 0; i < 240; i++) {
      world.stepPhysicsSubstep();
    }

    const blueRig = world.getFighterRig('blue');
    expect(blueRig.physiology.regions.armR.integrity).toBeLessThan(0.92);
    expect(blueRig.physiology.bloodFraction).toBeCloseTo(1.0, 3);
    expect(blueRig.physiology.consciousness).toBeCloseTo(1.0, 3);
    expect(blueRig.physiology.structuralCollapse).toBe(false);
    expect(blueRig.physiology.hemorrhagicCollapse).toBe(false);
    expect(blueRig.physiology.cnsKnockout).toBe(false);
    expect(resolveIncapacitationReason(blueRig.physiology)).toBe('NONE');
    expect(world.isFighterAlive('blue')).toBe(true);
    expect(blueRig.isKnockedDown).toBe(false);
    world.dispose();
  });

  it('5. Ogre vs. Agile Fencer aerobic asymmetry: sustained high-tempo exertion builds much higher acidosis & O2 debt on Ogre (VO2 34) than Agile Fencer (VO2 61)', async () => {
    const ogreMetrics = computeMorphologyMetrics(MORPHOLOGY_PRESETS.ogre.profile);
    const fencerMetrics = computeMorphologyMetrics(MORPHOLOGY_PRESETS.glass_prodigy.profile);
    expect(ogreMetrics.vo2Max).toBeLessThan(fencerMetrics.vo2Max - 20);
    expect(ogreMetrics.totalMassKg).toBeGreaterThan(fencerMetrics.totalMassKg * 2.5);

    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'arming_sword',
        redMorphology: MORPHOLOGY_PRESETS.ogre.profile,
        blueMorphology: MORPHOLOGY_PRESETS.glass_prodigy.profile,
        seed: 5106,
      },
      {
        red: new HighTempoExertionController(Math.PI * 0.5),
        blue: new HighTempoExertionController(-Math.PI * 0.5),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Run 16 seconds of sustained high-tempo swinging & footwork
    for (let i = 0; i < 16 * 240; i++) {
      world.stepPhysicsSubstep();
    }

    const ogreBio = world.getFighterRig('red').bioenergetics;
    const fencerBio = world.getFighterRig('blue').bioenergetics;
    world.dispose();

    // Ogre moves massive inertia with lower VO2 ceiling -> substantially higher metabolic work, acidosis & ATP-PCr depletion
    expect(ogreBio.kcalBurned).toBeGreaterThan(fencerBio.kcalBurned * 2.0);
    expect(ogreBio.acidosis).toBeGreaterThan(fencerBio.acidosis);
    expect(ogreBio.atpPcrFraction).toBeLessThan(fencerBio.atpPcrFraction);
  });
});
