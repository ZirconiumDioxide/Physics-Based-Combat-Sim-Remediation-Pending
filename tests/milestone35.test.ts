import { describe, expect, it } from 'vitest';
import { ActionAdapter, RAW_ACTION_DIM } from '../src/rl/actionAdapter';
import { evaluateCombatHit } from '../src/sim/damage';
import { getWeaponSpec, getWeaponWorldTransform } from '../src/sim/equipment';
import { WRIST_PITCH_LIMIT, WRIST_ROLL_LIMIT } from '../src/sim/humanoid';
import {
  addVec3,
  clamp,
  crossVec3,
  dotVec3,
  lenVec3,
  normalizeVec3,
  rotateVec3ByQuat,
  subVec3,
} from '../src/sim/math';
import { getRuleset } from '../src/sim/rulesets';
import type { Action, AgentController, Observation, Vec3 } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

function makeIdleController(): AgentController {
  return {
    name: 'Idle Test Hold',
    reset() {},
    decide(obs: Observation): Action {
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.04,
        torsoTwistYaw: 0,
        jointTargets: {
          shoulderR: { eulerXYZ: { x: -0.9, y: 0.1, z: 0 }, stiffness: 200, damping: 14 },
          elbowR: { eulerXYZ: { x: -0.8, y: 0, z: 0 }, stiffness: 160, damping: 12 },
          wristR: { eulerXYZ: { x: 0, y: 0, z: 0 }, stiffness: 110, damping: 8 },
          shoulderL: { eulerXYZ: { x: -0.8, y: -0.1, z: 0 }, stiffness: 150, damping: 12 },
          elbowL: { eulerXYZ: { x: -0.9, y: 0, z: 0 }, stiffness: 120, damping: 10 },
        },
        intentLabel: 'Idle Hold',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'pflug',
      };
    },
  };
}

describe('Milestone 3.5 Audit & Physics Polish Verification', () => {
  it('Test 1: changing action.wristRoll rotates the weapon world edge normal and respects wrist limits', async () => {
    const runWithWristRoll = async (wristRoll: number): Promise<Vec3> => {
      const redController: AgentController = {
        name: 'Wrist Roll Probe',
        reset() {},
        decide(obs: Observation): Action {
          return {
            moveVelocityXZ: { x: 0, y: 0, z: 0 },
            facingYaw: obs.proprio.facingYaw,
            pelvisHeightOffset: 0,
            torsoLeanPitch: 0.04,
            torsoTwistYaw: 0,
            jointTargets: {
              shoulderR: {
                eulerXYZ: { x: -1.15, y: 0.05, z: 0 },
                stiffness: 240,
                damping: 16,
              },
              elbowR: {
                eulerXYZ: { x: -0.45, y: 0, z: 0 },
                stiffness: 190,
                damping: 14,
              },
              wristR: {
                eulerXYZ: { x: 0.1, y: 0, z: wristRoll },
                stiffness: 135,
                damping: 9,
              },
            },
            wristPitch: 0.1,
            wristRoll,
            intentLabel: 'Wrist Roll Probe',
            isAttacking: false,
            attackPhase: 'idle',
            guardPose: 'pflug',
          };
        },
      };

      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: 'arming_sword',
          blueLoadout: 'arming_sword',
        },
        { red: redController, blue: makeIdleController() },
      );

      // Step 0.75s (180 substeps at 240 Hz) to settle into target wrist roll
      for (let i = 0; i < 180; i++) {
        world.stepPhysicsSubstep();
      }
      const wRig = world.getWeaponRig('red');
      const wTrans = getWeaponWorldTransform(wRig);
      expect(wTrans).not.toBeNull();
      const edgeWorld = normalizeVec3(rotateVec3ByQuat({ x: 0, y: 0, z: 1 }, wTrans!.rotation));
      world.dispose();
      return edgeWorld;
    };

    const edgeNeg = await runWithWristRoll(-1.2);
    const edgePos = await runWithWristRoll(1.2);
    const cosAngle = clamp(dotVec3(edgeNeg, edgePos), -1, 1);
    const deltaRad = Math.acos(cosAngle);

    // Changing wristRoll from -1.2 to +1.2 rad must rotate the blade's world edge normal substantially
    expect(deltaRad).toBeGreaterThan(0.65);

    // Verify ActionAdapter clamps wristPitch [-1.1, 1.1] and wristRoll [-1.4, 1.4]
    const adapter = new ActionAdapter();
    const dummyWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
    });
    const obs = dummyWorld.getObservation('red');
    const extremeHi = new Float32Array(RAW_ACTION_DIM).fill(1);
    const extremeLo = new Float32Array(RAW_ACTION_DIM).fill(-1);
    let actHi = adapter.decode(extremeHi, obs, 1 / 30);
    for (let i = 0; i < 20; i++) actHi = adapter.decode(extremeHi, obs, 1 / 30);
    adapter.reset();
    let actLo = adapter.decode(extremeLo, obs, 1 / 30);
    for (let i = 0; i < 20; i++) actLo = adapter.decode(extremeLo, obs, 1 / 30);
    dummyWorld.dispose();

    expect(actHi.wristPitch).toBeLessThanOrEqual(WRIST_PITCH_LIMIT[1] + 1e-6);
    expect(actLo.wristPitch).toBeGreaterThanOrEqual(WRIST_PITCH_LIMIT[0] - 1e-6);
    expect(actHi.wristRoll).toBeLessThanOrEqual(WRIST_ROLL_LIMIT[1] + 1e-6);
    expect(actLo.wristRoll).toBeGreaterThanOrEqual(WRIST_ROLL_LIMIT[0] - 1e-6);
  });

  it('Test 2: rapid swinging of longsword and spear in empty air NEVER self-disarms, while real external impulse DOES disarm', async () => {
    for (const preset of ['longsword', 'spear'] as const) {
      let t = 0;
      const rapidSwingRed: AgentController = {
        name: 'Rapid Empty-Air Swinger',
        reset() {
          t = 0;
        },
        decide(obs: Observation, dt: number): Action {
          t += dt;
          const phase = t * 9.5;
          // Back up slightly away from opponent so all rapid swings happen in empty air
          return {
            moveVelocityXZ: { x: -1.1, y: 0, z: 0 },
            facingYaw: obs.proprio.facingYaw,
            pelvisHeightOffset: -0.02,
            torsoLeanPitch: 0.06,
            torsoTwistYaw: Math.sin(phase) * 0.55,
            jointTargets: {
              shoulderR: {
                eulerXYZ: {
                  x: -1.65 + Math.sin(phase) * 0.45,
                  y: Math.cos(phase) * 0.85,
                  z: Math.sin(phase * 1.3) * 0.55,
                },
                stiffness: 260,
                damping: 12,
              },
              elbowR: {
                eulerXYZ: { x: -0.65 + Math.cos(phase) * 0.45, y: 0, z: 0 },
                stiffness: 200,
                damping: 10,
              },
              wristR: {
                eulerXYZ: {
                  x: Math.sin(phase * 1.5) * 0.9,
                  y: 0,
                  z: Math.cos(phase * 1.5) * 1.2,
                },
                stiffness: 140,
                damping: 8,
              },
              shoulderL: {
                eulerXYZ: { x: -1.1, y: 0.2, z: -0.2 },
                stiffness: 160,
                damping: 12,
              },
              elbowL: {
                eulerXYZ: { x: -1.0, y: 0, z: 0 },
                stiffness: 130,
                damping: 10,
              },
            },
            wristPitch: Math.sin(phase * 1.5) * 0.9,
            wristRoll: Math.cos(phase * 1.5) * 1.2,
            intentLabel: 'Rapid Air Swing',
            isAttacking: true,
            attackPhase: 'active',
            guardPose: 'vom_tag',
          };
        },
      };

      const retreatBlue: AgentController = {
        name: 'Retreat Blue',
        reset() {},
        decide(obs: Observation): Action {
          const base = makeIdleController().decide(obs, 1 / 30);
          return {
            ...base,
            moveVelocityXZ: { x: 1.5, y: 0, z: 0 },
          };
        },
      };

      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: preset,
          blueLoadout: preset,
          disarmThreshold: 12, // tight threshold to catch any phantom self-disarm!
        },
        { red: rapidSwingRed, blue: retreatBlue },
      );

      // Start Blue outside Red's 2.2m spear/longsword swing arc so swings occur purely in empty air
      const blueRig = world.getFighterRig('blue');
      for (const body of Object.values(blueRig.parts)) {
        const bp = body.translation();
        body.setTranslation({ x: bp.x + 2.5, y: bp.y, z: bp.z }, true);
      }

      const spec = getWeaponSpec(preset);
      const tipLocalY = spec.isPolearm
        ? 0.31 + (spec.shaftLength ?? 1.86) * 0.5 + (spec.spearheadLength ?? 0.34)
        : spec.hiltLength * 0.35 + spec.bladeLength;

      let maxTipSpeed = 0;
      // Run 3.0 seconds (720 substeps) of rapid empty-air swinging
      for (let i = 0; i < 720; i++) {
        world.stepPhysicsSubstep();
        const wRig = world.getWeaponRig('red');
        const wTrans = getWeaponWorldTransform(wRig);
        if (wTrans) {
          const tipOffset = rotateVec3ByQuat({ x: 0, y: tipLocalY, z: 0 }, wTrans.rotation);
          const tipVel = addVec3(
            wTrans.linvel,
            crossVec3(wTrans.angvel, tipOffset),
          );
          const s = lenVec3(tipVel);
          if (s > maxTipSpeed) maxTipSpeed = s;
        }
      }

      const wRig = world.getWeaponRig('red');
      // Swings must actually be vigorous (> 5 m/s tip speed) yet NEVER self-disarm
      expect(maxTipSpeed).toBeGreaterThan(5.0);
      expect(wRig.disarmed).toBe(false);
      expect(wRig.attachedToHand).toBe(true);
      expect(wRig.looseBody).toBeNull();
      expect(wRig.accumulatedStress).toBe(0);

      // Sub-threshold external collision impulse should NOT disarm
      const subDisarm = world.injectWeaponExternalImpulse('red', 5.5);
      expect(subDisarm).toBe(false);
      expect(wRig.disarmed).toBe(false);

      // Real external collision impulse exceeding effective (1.9x 2H) threshold MUST disarm instantaneously
      const realDisarm = world.injectWeaponExternalImpulse('red', 25.0);
      expect(realDisarm).toBe(true);
      expect(wRig.disarmed).toBe(true);
      expect(wRig.attachedToHand).toBe(false);
      expect(wRig.looseBody).not.toBeNull();

      world.dispose();
    }
  });

  it('Test 3: both longsword and spear maintain compliant 2H grip with softened left-arm PD and zero NaNs', async () => {
    for (const preset of ['longsword', 'spear'] as const) {
      // Give conflicting left-arm target to prove softened left-arm PD complies with 2H spring-damper
      const conflictingController: AgentController = {
        name: '2H Compliance Test',
        reset() {},
        decide(obs: Observation): Action {
          return {
            moveVelocityXZ: { x: 0, y: 0, z: 0 },
            facingYaw: obs.proprio.facingYaw,
            pelvisHeightOffset: -0.02,
            torsoLeanPitch: 0.08,
            torsoTwistYaw: 0.15,
            jointTargets: {
              shoulderR: { eulerXYZ: { x: -1.1, y: 0.1, z: 0 }, stiffness: 220, damping: 14 },
              elbowR: { eulerXYZ: { x: -0.8, y: 0, z: 0 }, stiffness: 180, damping: 12 },
              wristR: { eulerXYZ: { x: 0.2, y: 0, z: 0 }, stiffness: 120, damping: 8 },
              // Deliberately pull left shoulder sideways/down; softened PD must let 2H grip win
              shoulderL: { eulerXYZ: { x: 0.4, y: -0.9, z: 0.8 }, stiffness: 190, damping: 11 },
              elbowL: { eulerXYZ: { x: -0.2, y: 0, z: 0 }, stiffness: 150, damping: 9 },
            },
            intentLabel: '2H Compliance Probe',
            isAttacking: false,
            attackPhase: 'idle',
            guardPose: 'pflug',
          };
        },
      };

      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: preset,
          blueLoadout: preset,
        },
        { red: conflictingController, blue: makeIdleController() },
      );

      for (let i = 0; i < 480; i++) {
        world.stepPhysicsSubstep();
      }

      const wRig = world.getWeaponRig('red');
      const fRig = world.getFighterRig('red');
      expect(wRig.spec.isTwoHanded).toBe(true);
      expect(wRig.offhandGripActive).toBe(true);
      expect(wRig.disarmed).toBe(false);
      const wTrans = getWeaponWorldTransform(wRig);
      expect(wTrans).not.toBeNull();
      const anchorPos = addVec3(
        wTrans!.position,
        rotateVec3ByQuat({ x: 0, y: wRig.spec.offhandAnchorY ?? -0.16, z: 0 }, wTrans!.rotation),
      );
      const handLPos = fRig.parts.handL.translation();
      const gripErr = lenVec3(subVec3(anchorPos, handLPos));

      expect(Number.isFinite(gripErr)).toBe(true);
      expect(gripErr).toBeLessThan(wRig.spec.isPolearm ? 0.65 : 0.48);

      world.dispose();
    }
  });

  it('Test 4: weighted flanged mace disrupts balance and delivers severe head-G shock against plate armor in hema_harnischfechten', async () => {
    const maceSpec = getWeaponSpec('mace');
    expect(maceSpec.mass).toBeCloseTo(1.5, 2);
    expect(maceSpec.bladeLength + maceSpec.hiltLength).toBeCloseTo(0.72, 2);
    expect(maceSpec.isBluntWeapon).toBe(true);
    expect(maceSpec.armorPenetration ?? 0).toBeLessThan(0.5);

    const armoredRuleset = getRuleset('hema_harnischfechten');
    const plateArmorRating = armoredRuleset.armorMap.chest ?? 0.91;

    // 1. Compare edge-aligned sword cut vs heavy flanged mace strike against full-plate chest & helmet
    const swordVsPlate = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 7.2 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 12.5,
      isBladed: true,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: plateArmorRating,
      armorMaterial: armoredRuleset.armorMaterialMap?.chest,
      ruleset: armoredRuleset,
    });

    const maceVsPlate = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 7.2 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 12.5,
      isBladed: false,
      isMaceHead: true,
      armorPenetration: maceSpec.armorPenetration,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: plateArmorRating,
      armorMaterial: armoredRuleset.armorMaterialMap?.chest,
      ruleset: armoredRuleset,
    });

    const maceVsHelmet = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 0, y: 0, z: 8.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: 0, y: 0, z: -1 },
      contactImpulse: 22.0,
      isBladed: false,
      isMaceHead: true,
      armorPenetration: maceSpec.armorPenetration,
      bodyPart: 'head',
      partDamageMultiplier: 1.4,
      armorRating: armoredRuleset.armorMap.head ?? 0.91,
      armorMaterial: armoredRuleset.armorMaterialMap?.head,
      ruleset: armoredRuleset,
      headMassKg: 4.8,
    });

    expect(swordVsPlate.hitType).toBe('ARMOR_DEFLECT');
    expect(swordVsPlate.isScoringHit).toBe(false);

    expect(maceVsPlate.hitType).toBe('BLUNT');
    expect(maceVsPlate.label).toContain('MACE CRUSH');
    expect(maceVsPlate.damage).toBeGreaterThan(8);
    expect(maceVsPlate.staggerDuration).toBeGreaterThanOrEqual(0.45);
    expect(maceVsPlate.isScoringHit).toBe(true);
    expect(maceVsHelmet.headG).toBeGreaterThan(40);
    expect(maceVsHelmet.headRotAccelRadS2).toBeGreaterThan(3000);

    // 2. Verify live headless CombatWorld simulation with mace in hema_harnischfechten
    const world = await CombatWorld.create({
      rulesetId: 'hema_harnischfechten',
      arenaId: 'flat_duel',
      redLoadout: 'mace',
      blueLoadout: 'longsword',
    });
    const initObs = world.getObservation('red');
    expect(initObs.proprio.hasPrimaryWeapon).toBe(true);
    expect(initObs.proprio.weaponHeld).toBe(true);

    for (let i = 0; i < 480; i++) {
      world.stepPhysicsSubstep();
    }
    const snap = world.getSnapshot();
    expect(snap.red.weaponPreset).toBe('mace');
    expect(Number.isFinite(snap.red.pelvisPos.y)).toBe(true);
    expect(Number.isFinite(snap.blue.pelvisPos.y)).toBe(true);
    world.dispose();
  });
});
