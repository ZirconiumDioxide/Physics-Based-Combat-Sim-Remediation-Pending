import RAPIER from '@dimforge/rapier3d-compat';
import { describe, expect, it } from 'vitest';
import { ARMOR_PRESETS } from '../src/sim/armor';
import { getArena, sampleArenaHeightAt } from '../src/sim/arenas';
import { ScriptedFighterController } from '../src/sim/controllers';
import { evaluateCombatHit, evaluateHitPhysiologicalTrauma } from '../src/sim/damage';
import {
  detectSweptBladeSegmentHit,
  getBucklerWorldNormal,
  getWeaponSpec,
} from '../src/sim/equipment';
import { lenVec3 } from '../src/sim/math';
import { getRuleset } from '../src/sim/rulesets';
import { CombatWorld, ensureRapierInitialized } from '../src/sim/world';

describe('Remediation R3: Dossier II Rulings 2.1–2.6', () => {
  it('Ruling 2.1: evaluates double-edged false-edge cuts, low-inward draw-cuts, and non-zero blunt trauma without bleed on flat strikes', async () => {
    const bloss = getRuleset('hema_blossfechten');
    const longswordSpec = getWeaponSpec('longsword');
    expect(longswordSpec.isDoubleEdged).toBe(true);

    // 1. False-edge cut along -Z (opposite +Z true edge)
    const falseEdgeRes = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: -9.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: 1 },
      contactImpulse: 9.0,
      isBladed: true,
      isDoubleEdged: longswordSpec.isDoubleEdged,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0.03,
      ruleset: bloss,
    });
    expect(falseEdgeRes.hitType).toBe('CUT');
    expect(falseEdgeRes.label).toContain('FALSE-EDGE');
    expect(falseEdgeRes.edgeAlignment).toBeGreaterThan(0.95);
    expect(falseEdgeRes.damage).toBeGreaterThan(25);
    expect(falseEdgeRes.isScoringHit).toBe(true);

    // 2. Tangential draw-cut below 3.2 m/s inward chop threshold
    const drawCutRes = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 4.8, z: 0.85 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 2.2,
      isBladed: true,
      isDoubleEdged: true,
      weaponEffectiveMassKg: 1.25,
      bodyPart: 'lowerArmR',
      partDamageMultiplier: 0.9,
      armorRating: 0.03,
      ruleset: bloss,
    });
    expect(drawCutRes.hitType).toBe('CUT');
    expect(drawCutRes.label).toContain('DRAW-CUT');
    expect(drawCutRes.damage).toBeGreaterThan(8);
    expect(drawCutRes.isScoringHit).toBe(true);

    // 3. Fast 9.0 m/s flat steel strike inflicts non-zero blunt trauma & head-G shock with zero bleed
    const flatHeadRes = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 9.0, y: 0, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: -1, y: 0, z: 0 },
      contactImpulse: 10.5,
      isBladed: true,
      isDoubleEdged: true,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'head',
      partDamageMultiplier: 1.4,
      armorRating: 0.03,
      ruleset: bloss,
      headMassKg: 4.8,
    });
    expect(flatHeadRes.hitType).toBe('FLAT_SLAP');
    expect(flatHeadRes.damage).toBeGreaterThan(5);
    expect(flatHeadRes.headG).toBeGreaterThan(15);

    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      seed: 3101,
    });
    const trauma = world.applyDirectTrauma('blue', {
      bodyPart: 'head',
      hitType: 'FLAT_SLAP',
      damage: flatHeadRes.damage,
      impulse: flatHeadRes.impulse,
      armorRating: 0.03,
    });
    expect(trauma.outcome.bleedStartedNow).toBe(false);
    expect(world.getFighterRig('blue').physiology.bloodFraction).toBeCloseTo(1.0, 5);
    world.dispose();
  });

  it('Ruling 2.2: verifies historical sword PoB, compound cylinder buckler, bare vs gloves self-trauma, spear calibration & slender swept checks', async () => {
    await ensureRapierInitialized();

    // 1. Historical Sword PoB (longsword ~0.16 m, arming_sword ~0.14 m)
    for (const [preset, expectedComY] of [
      ['longsword', 0.16],
      ['arming_sword', 0.14],
    ] as const) {
      const world = await CombatWorld.create({
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: preset,
        blueLoadout: 'arming_sword',
        seed: 3201,
      });
      const wRig = world.getWeaponRig('red');
      expect(Math.abs(wRig.weaponComInWeapon.y - expectedComY)).toBeLessThanOrEqual(0.03);

      // Slender blade collider half-thickness <= 0.016 m
      const bladeCols = wRig.bladeColliders.filter((_, idx) => idx < 2);
      for (const c of bladeCols) {
        expect(c.halfExtents().x).toBeLessThanOrEqual(0.016);
      }

      expect(world.disarmFighter('red', { x: 0.2, y: 0.2, z: 0 })).toBe(true);
      const looseCom = wRig.looseBody!.localCom();
      expect(Math.abs(looseCom.y - expectedComY)).toBeLessThanOrEqual(0.03);
      world.dispose();
    }

    // 2. Compound cylinder buckler attached directly onto handL (zero FixedJoint)
    const sbWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'sword_buckler',
      blueLoadout: 'sword_buckler',
      seed: 3202,
    });
    const sbRig = sbWorld.getFighterRig('red');
    const sbWeapon = sbWorld.getWeaponRig('red');
    expect(sbWeapon.shieldJoint).toBeNull();
    expect(sbWeapon.shieldAttachedToHand).toBe(true);
    expect(sbWeapon.shieldBody).toBe(sbRig.parts.handL);
    expect(sbWeapon.shieldCollider?.shapeType()).toBe(RAPIER.ShapeType.Cylinder);
    expect(getBucklerWorldNormal(sbWeapon)).not.toBeNull();
    sbWorld.dispose();

    // 3. Spear 0.38 kg spearhead + 0.65 m offhand anchor
    const spearWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'spear',
      blueLoadout: 'longsword',
      seed: 3203,
    });
    const spearWeapon = spearWorld.getWeaponRig('red');
    expect(spearWeapon.spec.offhandAnchorY).toBeCloseTo(0.65, 3);
    expect(spearWeapon.spec.offhandGripOffset?.y).toBeCloseTo(0.65, 3);
    expect(spearWeapon.bladeColliders[1].mass()).toBeCloseTo(0.38, 2);
    spearWorld.dispose();

    // 4. Bare-knuckle vs boxing gloves collider size & high-impulse skull/helmet self-trauma
    const bareWorld = await CombatWorld.create({
      rulesetId: 'hema_harnischfechten',
      arenaId: 'flat_duel',
      redLoadout: 'unarmed_bare',
      blueLoadout: 'unarmed_bare',
      seed: 3204,
    });
    const bareWeapon = bareWorld.getWeaponRig('red');
    expect(bareWeapon.gloveColliders[0].radius()).toBeCloseTo(0.048, 3);

    const gloveWorld = await CombatWorld.create({
      rulesetId: 'hema_harnischfechten',
      arenaId: 'flat_duel',
      redLoadout: 'boxing_gloves',
      blueLoadout: 'boxing_gloves',
      seed: 3205,
    });
    const gloveWeapon = gloveWorld.getWeaponRig('red');
    expect(gloveWeapon.gloveColliders[0].radius()).toBeCloseTo(0.085, 3);

    // High-speed bare fist vs helmeted head inflicts real self-trauma on attacker's handR,
    // while padded boxing gloves protect the attacker's hand!
    const triggerHeadPunch = (w: CombatWorld) => {
      const att = w.getFighterRig('red');
      const def = w.getFighterRig('blue');
      const blueHeadCol = def.parts.head.collider(0);
      const redHandCol = att.parts.handR.collider(0);
      const hp = def.parts.head.translation();
      att.parts.handR.setTranslation({ x: hp.x - 0.14, y: hp.y, z: hp.z }, true);
      att.parts.handR.setLinvel({ x: 9.5, y: 0, z: 0 }, true);
      // Invoke contact handler through world internal physics step after positioning next to skull
      for (let i = 0; i < 6; i++) {
        w.stepPhysicsSubstep();
      }
      return { redHandCol, blueHeadCol, armRIntegrity: att.physiology.regions.armR.integrity };
    };

    const barePunchRes = triggerHeadPunch(bareWorld);
    const glovePunchRes = triggerHeadPunch(gloveWorld);
    expect(barePunchRes.armRIntegrity).toBeLessThan(1.0);
    expect(glovePunchRes.armRIntegrity).toBeGreaterThanOrEqual(0.999);
    bareWorld.dispose();
    gloveWorld.dispose();

    // 5. Swept-segment detector catches rapid swing skipping completely past a limb capsule
    const sweptHit = detectSweptBladeSegmentHit(
      { hilt: { x: 0, y: 1.2, z: -0.6 }, tip: { x: 0.9, y: 1.2, z: -0.6 } },
      { hilt: { x: 0, y: 1.2, z: 0.6 }, tip: { x: 0.9, y: 1.2, z: 0.6 } },
      { x: 0.45, y: 1.0, z: 0 },
      { x: 0.45, y: 1.4, z: 0 },
      0.08,
    );
    expect(sweptHit).not.toBeNull();
    expect(sweptHit!.hit).toBe(true);
    expect(sweptHit!.hitT).toBeCloseTo(0.5, 1);
  });

  it('Ruling 2.3: enforces 3-channel armor mechanics across mail, full_plate, and half_plate abdomen gap', () => {
    const harnisch = getRuleset('hema_harnischfechten');
    const bloss = getRuleset('hema_blossfechten');

    // Mail: blocks > 85% of sword cut while transmitting > 75% blunt energy
    const unarmoredCut = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 9.0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 9.0,
      isBladed: true,
      weaponEffectiveMassKg: 1.25,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0,
      armorMaterial: ARMOR_PRESETS.unarmored.chest,
      ruleset: { ...bloss, cutLethality: 1.0 },
    });
    const mailCut = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 9.0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 9.0,
      isBladed: true,
      weaponEffectiveMassKg: 1.25,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0.55,
      armorMaterial: ARMOR_PRESETS.mail.chest,
      ruleset: { ...bloss, cutLethality: 1.0 },
    });
    expect(mailCut.damage).toBeLessThan(unarmoredCut.damage * 0.15);

    const unarmoredMace = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 7.2 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 12.0,
      isBladed: false,
      isMaceHead: true,
      weaponEffectiveMassKg: 1.65,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0,
      armorMaterial: ARMOR_PRESETS.unarmored.chest,
      ruleset: harnisch,
    });
    const mailMace = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 7.2 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 12.0,
      isBladed: false,
      isMaceHead: true,
      weaponEffectiveMassKg: 1.65,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0.55,
      armorMaterial: ARMOR_PRESETS.mail.chest,
      ruleset: harnisch,
    });
    expect(mailMace.damage).toBeGreaterThan(unarmoredMace.damage * 0.75);

    // Full plate: blocks cut & thrust on chest; mitigates local chest mace damage while delivering strong helmet head-G shock
    const plateChestCut = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 9.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 10,
      isBladed: true,
      weaponEffectiveMassKg: 1.25,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0.91,
      armorMaterial: ARMOR_PRESETS.full_plate.chest,
      ruleset: harnisch,
    });
    const plateChestThrust = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 8.5, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: -1, z: 0 },
      contactImpulse: 10,
      isBladed: true,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0.91,
      armorMaterial: ARMOR_PRESETS.full_plate.chest,
      ruleset: harnisch,
    });
    expect(plateChestCut.hitType).toBe('ARMOR_DEFLECT');
    expect(plateChestCut.damage).toBe(0);
    expect(plateChestThrust.hitType).toBe('ARMOR_DEFLECT');
    expect(plateChestThrust.damage).toBe(0);

    expect(ARMOR_PRESETS.full_plate.chest.bluntResist).toBeGreaterThanOrEqual(0.65);
    const plateChestMace = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 7.2 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 12.0,
      isBladed: false,
      isMaceHead: true,
      weaponEffectiveMassKg: 1.65,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0.91,
      armorMaterial: ARMOR_PRESETS.full_plate.chest,
      ruleset: harnisch,
    });
    expect(plateChestMace.damage).toBeLessThan(unarmoredMace.damage * 0.4);
    expect(plateChestMace.staggerDuration).toBeGreaterThanOrEqual(0.45);

    const plateHelmetMace = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 8.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 22.0,
      isBladed: false,
      isMaceHead: true,
      weaponEffectiveMassKg: 1.65,
      bodyPart: 'head',
      partDamageMultiplier: 1.4,
      armorRating: 0.91,
      armorMaterial: ARMOR_PRESETS.full_plate.head,
      ruleset: harnisch,
      headMassKg: 4.8,
    });
    expect(plateHelmetMace.headG).toBeGreaterThan(40);
    expect(plateHelmetMace.headRotAccelRadS2).toBeGreaterThan(3000);
    expect(plateHelmetMace.cnsShockDelta).toBeGreaterThan(0.2);

    // Half-plate leaves abdomen gap vulnerable compared to armored chest
    const halfPlateChestThrust = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 8.0, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: -1, z: 0 },
      contactImpulse: 9.0,
      isBladed: true,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0.91,
      armorMaterial: ARMOR_PRESETS.half_plate.chest,
      ruleset: harnisch,
    });
    const halfPlateAbdomenThrust = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 8.0, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: -1, z: 0 },
      contactImpulse: 9.0,
      isBladed: true,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'abdomen',
      partDamageMultiplier: 1.05,
      armorRating: 0.35,
      armorMaterial: ARMOR_PRESETS.half_plate.abdomen,
      ruleset: harnisch,
    });
    expect(halfPlateChestThrust.hitType).toBe('ARMOR_DEFLECT');
    expect(halfPlateAbdomenThrust.hitType).toBe('THRUST');
    expect(halfPlateAbdomenThrust.damage).toBeGreaterThan(25);
  });

  it('Ruling 2.4: scales cut/blunt trauma monotonically via kinetic energy E_k (mass-dependent, cliff-free)', () => {
    const bloss = getRuleset('hema_blossfechten');
    const lightSword = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 5.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 6.0,
      isBladed: true,
      weaponEffectiveMassKg: 0.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0,
      ruleset: bloss,
    });
    const heavySword = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 5.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 6.0,
      isBladed: true,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0,
      ruleset: bloss,
    });
    expect(heavySword.impactEnergyJ).toBeGreaterThan(lightSword.impactEnergyJ * 2.5);
    expect(heavySword.damage).toBeGreaterThan(lightSword.damage * 2.5);

    const speeds = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0];
    const dmgs = speeds.map(
      (v) =>
        evaluateCombatHit({
          weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
          weaponVelocityAtContact: { x: 0, y: 0, z: v },
          targetVelocityAtContact: { x: 0, y: 0, z: 0 },
          contactNormal: { x: 0, y: 0, z: -1 },
          contactImpulse: 5.0,
          isBladed: true,
          weaponEffectiveMassKg: 1.25,
          bodyPart: 'chest',
          partDamageMultiplier: 1.0,
          armorRating: 0,
          ruleset: bloss,
        }).damage,
    );
    for (let i = 1; i < dmgs.length; i++) {
      expect(dmgs[i]).toBeGreaterThanOrEqual(dmgs[i - 1]);
      expect(dmgs[i] - dmgs[i - 1]).toBeLessThan(15);
    }
  });

  it('Ruling 2.5: enforces instantaneous lever-torque disarm physics and momentum-conserving weapon release', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      disarmThreshold: 14,
      seed: 3501,
    });

    // Light contact repeated does NOT accumulate a grip HP bar into disarming
    expect(world.injectWeaponExternalImpulse('red', 8.0, { x: 1, y: 0, z: 0 }, 0.45)).toBe(false);
    expect(world.injectWeaponExternalImpulse('red', 8.0, { x: 1, y: 0, z: 0 }, 0.45)).toBe(false);

    // Identical external impulse (10.5 N·s) at strong (0.15m) holds, at foible (0.85m) disarms!
    expect(world.injectWeaponExternalImpulse('red', 10.5, { x: 1, y: 0.2, z: 0 }, 0.15)).toBe(false);
    expect(world.getWeaponRig('red').disarmed).toBe(false);

    const handVelYBefore = world.getFighterRig('red').parts.handR.linvel().y;
    expect(world.injectWeaponExternalImpulse('red', 10.5, { x: 1, y: 0.2, z: 0 }, 0.85)).toBe(true);
    const wRig = world.getWeaponRig('red');
    expect(wRig.disarmed).toBe(true);
    expect(wRig.looseBody).not.toBeNull();
    expect(wRig.looseBody!.linvel().y - handVelYBefore).toBeLessThanOrEqual(1.0);
    world.dispose();
  });

  it('Ruling 2.6: filters sampleArenaHeightAt to walkable surfaces, encloses courtyard_ambush with an Escape Doorway & uses 5-collider compound tables', async () => {
    const courtyard = getArena('courtyard_ambush');
    // Exact center of courtyard_pillar_nw (height 2.9m) must sample walkable floor = 0.0
    expect(sampleArenaHeightAt(courtyard, -2.6, -2.75)).toBe(0);
    expect(sampleArenaHeightAt(getArena('elevated_ring'), 0, 0)).toBeCloseTo(1.2, 3);

    const walls = courtyard.staticBoxes.filter((b) => b.kind === 'wall');
    expect(walls.length).toBeGreaterThanOrEqual(4);
    expect(courtyard.escapeExits?.length).toBeGreaterThanOrEqual(1);
    expect(courtyard.escapeExits![0].width).toBeCloseTo(1.8, 2);

    const propWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'courtyard_ambush',
      seed: 3601,
    });
    const tableProp = propWorld.getDynamicProps().find((p) => p.spec.kind === 'table');
    expect(tableProp).toBeDefined();
    expect(tableProp!.body.numColliders()).toBe(5);
    expect(tableProp!.colliders.length).toBe(5);

    // Run 2s bout in walled courtyard cleanly with zero NaNs
    propWorld.setControllers(
      new ScriptedFighterController(3601, false),
      new ScriptedFighterController(3602, false),
    );
    for (let i = 0; i < 480; i++) {
      propWorld.stepPhysicsSubstep();
    }
    const snap = propWorld.getSnapshot();
    expect(Number.isFinite(snap.red.pelvisPos.y)).toBe(true);
    expect(Number.isFinite(snap.blue.pelvisPos.y)).toBe(true);
    propWorld.dispose();
  });
});
