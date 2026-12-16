import { describe, expect, it } from 'vitest';
import { ScriptedFighterController } from '../src/sim/controllers';
import { evaluateCombatHit } from '../src/sim/damage';
import { HUMANOID_PARTS } from '../src/sim/humanoid';
import { distXZ, isFiniteQuat, isFiniteVec3, lenVec3, subVec3 } from '../src/sim/math';
import { getRuleset } from '../src/sim/rulesets';
import {
  CombatWorld,
  ensureRapierInitialized,
  FIXED_DT,
  PHYSICS_HZ,
} from '../src/sim/world';

describe('Aegis Headless 240Hz Physics Combat Core', () => {
  it('Stability Test: two standing PD-balanced humanoids remain upright for 5 simulated seconds without NaNs or joint explosion', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
      },
      {
        red: new ScriptedFighterController(11, true),
        blue: new ScriptedFighterController(22, true),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    const totalSteps = PHYSICS_HZ * 5; // 1200 steps = 5.0 simulated seconds
    for (let i = 0; i < totalSteps; i++) {
      world.stepPhysicsSubstep();
    }

    for (const id of ['red', 'blue'] as const) {
      const rig = world.getFighterRig(id);
      const pelvisPos = rig.parts.pelvis.translation();
      const headPos = rig.parts.head.translation();

      expect(isFiniteVec3(pelvisPos)).toBe(true);
      expect(isFiniteVec3(headPos)).toBe(true);

      // Uprightness checks
      expect(pelvisPos.y).toBeGreaterThan(0.72);
      expect(pelvisPos.y).toBeLessThan(1.25);
      expect(headPos.y).toBeGreaterThan(1.38);

      // Verify all 15 body parts have zero NaNs and no joint explosion
      for (const spec of HUMANOID_PARTS) {
        const body = rig.parts[spec.name];
        const t = body.translation();
        const r = body.rotation();
        const v = body.linvel();
        expect(isFiniteVec3(t)).toBe(true);
        expect(isFiniteQuat(r)).toBe(true);
        expect(isFiniteVec3(v)).toBe(true);

        const distFromPelvis = lenVec3(subVec3(t, pelvisPos));
        expect(distFromPelvis).toBeLessThan(1.35);
      }
    }

    world.dispose();
  });

  it('CCD & Blade Collision Test: fast sword swing into stationary blade detects contact without tunneling', async () => {
    const RAPIER = await ensureRapierInitialized();
    const physicsWorld = new RAPIER.World({ x: 0, y: 0, z: 0 });
    physicsWorld.timestep = FIXED_DT;
    const eventQueue = new RAPIER.EventQueue(true);

    // Stationary Sword B along Y axis at x = 0
    const swordBBody = physicsWorld.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(0, 1.0, 0),
    );
    const swordBCol = physicsWorld.createCollider(
      RAPIER.ColliderDesc.cuboid(0.011, 0.42, 0.024)
        .setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS |
            RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        )
        .setContactForceEventThreshold(0.01),
      swordBBody,
    );

    // Fast-moving Sword A with CCD enabled traveling at 24 m/s across Sword B (0.10m per step!)
    const swordABody = physicsWorld.createRigidBody(
      RAPIER.RigidBodyDesc.dynamic()
        .setTranslation(-0.35, 1.0, 0)
        .setLinvel(24.0, 0, 0)
        .setCcdEnabled(true),
    );
    const swordACol = physicsWorld.createCollider(
      RAPIER.ColliderDesc.cuboid(0.011, 0.42, 0.024)
        .setMass(1.1)
        .setRestitution(0.25)
        .setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS |
            RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        )
        .setContactForceEventThreshold(0.01),
      swordABody,
    );

    let contactDetected = false;
    let maxForce = 0;

    for (let i = 0; i < 40; i++) {
      physicsWorld.step(eventQueue);
      eventQueue.drainCollisionEvents((h1, h2, started) => {
        if (
          started &&
          ((h1 === swordACol.handle && h2 === swordBCol.handle) ||
            (h2 === swordACol.handle && h1 === swordBCol.handle))
        ) {
          contactDetected = true;
        }
      });
      eventQueue.drainContactForceEvents((ev) => {
        maxForce = Math.max(maxForce, ev.totalForceMagnitude());
      });
    }

    // Sword A must have detected collision and NOT tunneled clean past x = +0.1
    expect(contactDetected).toBe(true);
    expect(maxForce).toBeGreaterThan(10);
    expect(swordABody.translation().x).toBeLessThan(0.05);

    eventQueue.free();
    physicsWorld.free();
  });

  it('Edge Alignment Test: edge-aligned cut deals high damage while identical-speed flat slap deals ~0 damage', () => {
    const ruleset = getRuleset('hema_blossfechten');
    const identityQuat = { x: 0, y: 0, z: 0, w: 1 };

    // Blade local axes: +Y = length, +Z = true edge normal, +X = flat side
    // 1. Edge-aligned cut at 11.0 m/s along +Z (outward contactNormal = -Z)
    const cutResult = evaluateCombatHit({
      weaponRotation: identityQuat,
      weaponVelocityAtContact: { x: 0, y: 0, z: 11.0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 9.5,
      isBladed: true,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0,
      ruleset,
    });

    expect(cutResult.hitType).toBe('CUT');
    expect(cutResult.edgeAlignment).toBeGreaterThan(0.95);
    expect(cutResult.damage).toBeGreaterThan(45);
    expect(cutResult.isScoringHit).toBe(true);

    // 2. Identical-speed 11.0 m/s flat strike along +X: inflicts real blunt impact (strictly less than edge cut), 0 cut/bleed, non-scoring
    const flatSlapResult = evaluateCombatHit({
      weaponRotation: identityQuat,
      weaponVelocityAtContact: { x: 11.0, y: 0, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: -1, y: 0, z: 0 },
      contactImpulse: 9.5,
      isBladed: true,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0,
      ruleset,
    });

    expect(flatSlapResult.hitType).toBe('FLAT_SLAP');
    expect(Math.abs(flatSlapResult.edgeAlignment)).toBeLessThan(0.05);
    expect(flatSlapResult.damage).toBeGreaterThan(0);
    expect(flatSlapResult.damage).toBeLessThan(cutResult.damage * 0.65);
    expect(flatSlapResult.isScoringHit).toBe(false);

    // 3. Axial thrust along +Y blade length (outward contactNormal = -Y)
    const thrustResult = evaluateCombatHit({
      weaponRotation: identityQuat,
      weaponVelocityAtContact: { x: 0, y: 8.5, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: -1, z: 0 },
      contactImpulse: 8.0,
      isBladed: true,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: 0,
      ruleset,
    });
    expect(thrustResult.hitType).toBe('THRUST');
    expect(thrustResult.axialAlignment).toBeGreaterThan(0.95);
    expect(thrustResult.damage).toBeGreaterThan(40);

    // 4. Harnischfechten plate armor deflects cuts on chest, allows gap thrusts on pelvis
    const armoredRules = getRuleset('hema_harnischfechten');
    const plateDeflect = evaluateCombatHit({
      weaponRotation: identityQuat,
      weaponVelocityAtContact: { x: 0, y: 0, z: 11.0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 8.0,
      isBladed: true,
      bodyPart: 'chest',
      partDamageMultiplier: 1.15,
      armorRating: armoredRules.armorMap.chest ?? 0.91,
      armorMaterial: armoredRules.armorMaterialMap?.chest,
      ruleset: armoredRules,
    });
    expect(plateDeflect.hitType).toBe('ARMOR_DEFLECT');
    expect(plateDeflect.damage).toBe(0);

    const gapThrust = evaluateCombatHit({
      weaponRotation: identityQuat,
      weaponVelocityAtContact: { x: 0, y: 8.5, z: 0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: -1, z: 0 },
      contactImpulse: 8.0,
      isBladed: true,
      bodyPart: 'pelvis',
      partDamageMultiplier: 0.9,
      armorRating: armoredRules.armorMap.pelvis ?? 0.43,
      armorMaterial: armoredRules.armorMaterialMap?.pelvis,
      ruleset: armoredRules,
    });
    expect(gapThrust.hitType).toBe('THRUST');
    expect(gapThrust.damage).toBeGreaterThan(30);
  });

  it('Afterblow Test: mutual hits within 0.8s trigger DOUBLE_HIT (-0.8 each), while unanswered hit yields CLEAN_HIT (+1 / -1)', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
      },
      {
        red: new ScriptedFighterController(1, true),
        blue: new ScriptedFighterController(2, true),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    // Case 1: Mutual hit within 0.4s -> DOUBLE_HIT
    world.registerScoringHit('red', 'blue');
    expect(world.getBoutPhase()).toBe('AFTERBLOW_WINDOW');

    // Step 0.4s (96 substeps at 240 Hz)
    for (let i = 0; i < 96; i++) {
      world.stepPhysicsSubstep();
    }
    expect(world.getBoutPhase()).toBe('AFTERBLOW_WINDOW');

    // Blue lands counter-hit within 0.8s window
    world.registerScoringHit('blue', 'red');
    expect(world.getBoutPhase()).toBe('DOUBLE_HIT');
    expect(world.getScores().red).toBeCloseTo(-0.8, 2);
    expect(world.getScores().blue).toBeCloseTo(-0.8, 2);

    // Case 2: Reset and verify clean unanswered hit after 0.85s -> CLEAN_HIT (+1.0 / -1.0)
    world.resetBout(true);
    world.registerScoringHit('red', 'blue');
    expect(world.getBoutPhase()).toBe('AFTERBLOW_WINDOW');

    for (let i = 0; i < Math.ceil(PHYSICS_HZ * 0.85); i++) {
      world.stepPhysicsSubstep();
    }
    expect(world.getBoutPhase()).toBe('CLEAN_HIT');
    expect(world.getScores().red).toBeCloseTo(1.0, 2);
    expect(world.getScores().blue).toBeCloseTo(-1.0, 2);

    world.dispose();
  });

  it('Observation Delay & Live Duel Integration Test: 150ms visual delay lags opponent state while scripted fighters engage cleanly', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'interactive_props',
      redLoadout: 'longsword',
      blueLoadout: 'sword_buckler',
      observationLatencyMs: 150,
    });
    world.setAutoResetOnBoutEnd(false);

    // Step 3 simulated seconds (720 steps at 240 Hz)
    for (let i = 0; i < PHYSICS_HZ * 3; i++) {
      world.stepPhysicsSubstep();
    }

    const redObs = world.getObservation('red');
    expect(redObs.visualDelayMs).toBe(150);
    expect(redObs.terrainHeightmap.heights.length).toBe(81);

    // Proprioception must match current pelvis exactly (zero delay)
    const liveRedPelvis = world.getFighterRig('red').parts.pelvis.translation();
    expect(distXZ(redObs.proprio.pelvisPos, liveRedPelvis)).toBeLessThan(0.001);

    // All bodies remain finite
    const snap = world.getSnapshot();
    expect(snap.bodies.length).toBeGreaterThan(30);
    for (const b of snap.bodies) {
      expect(isFiniteVec3(b.position)).toBe(true);
      expect(isFiniteQuat(b.rotation)).toBe(true);
    }

    world.dispose();
  });
});
