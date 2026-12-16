import { describe, expect, it } from 'vitest';
import { ScriptedFighterController } from '../src/sim/controllers';
import { getWeaponSpec, getWeaponWorldTransform } from '../src/sim/equipment';
import {
  applyHumanoidPDControl,
  createDefaultAction,
  HUMANOID_PARTS,
} from '../src/sim/humanoid';
import {
  addVec3,
  dotVec3,
  lenVec3,
  normalizeVec3,
  quatFromAxisAngle,
  quatFromEulerXYZ,
  quatMultiply,
  rotateVec3ByQuat,
  subVec3,
} from '../src/sim/math';
import { MORPHOLOGY_PRESETS } from '../src/sim/morphology';
import type { Action, AgentController, Observation } from '../src/sim/types';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';

function makeStaticPoseController(opts: {
  shoulderR: { x: number; y: number; z: number };
  elbowR: number;
  wristPitch: number;
  wristRoll?: number;
  shoulderL?: { x: number; y: number; z: number };
  elbowL?: number;
  guardPose?: Action['guardPose'];
}): AgentController {
  return {
    name: 'StaticPose',
    reset() {},
    decide(obs: Observation): Action {
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.05,
        torsoTwistYaw: 0,
        jointTargets: {
          shoulderR: {
            eulerXYZ: opts.shoulderR,
            stiffness: 240,
            damping: 16,
          },
          elbowR: {
            eulerXYZ: { x: opts.elbowR, y: 0, z: 0 },
            stiffness: 190,
            damping: 14,
          },
          wristR: {
            eulerXYZ: { x: opts.wristPitch, y: 0, z: opts.wristRoll ?? 0 },
            stiffness: 150,
            damping: 12,
          },
          shoulderL: {
            eulerXYZ: opts.shoulderL ?? { x: -0.65, y: -0.25, z: 0.25 },
            stiffness: 160,
            damping: 12,
          },
          elbowL: {
            eulerXYZ: { x: opts.elbowL ?? -1.2, y: 0, z: 0 },
            stiffness: 130,
            damping: 10,
          },
        },
        wristPitch: opts.wristPitch,
        wristRoll: opts.wristRoll ?? 0,
        intentLabel: 'Static Pose Test',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: opts.guardPose ?? 'pflug',
      };
    },
  };
}

describe('Remediation R2: Dossier I Rulings 1.3, 1.5, 1.6, 1.8, and 1.9', () => {
  it('Ruling 1.8: slashes distal rotational inertia floors (<= 0.006 on hands) and stays rock-solid with semi-implicit damping across extreme morphologies', async () => {
    const unarmedWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'unarmed',
      blueLoadout: 'unarmed',
      redMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
      blueMorphology: MORPHOLOGY_PRESETS.standard_human.profile,
      seed: 2801,
    });

    const rig = unarmedWorld.getFighterRig('red');
    const handLI = rig.parts.handL.principalInertia();
    const handRI = rig.parts.handR.principalInertia();
    expect(Math.max(handLI.x, handLI.y, handLI.z)).toBeLessThanOrEqual(0.006);
    expect(Math.max(handRI.x, handRI.y, handRI.z)).toBeLessThanOrEqual(0.006);
    unarmedWorld.dispose();

    for (const morphKey of ['glass_prodigy', 'standard_human', 'ogre'] as const) {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: morphKey === 'ogre' ? 'spear' : 'longsword',
          blueLoadout: 'arming_sword',
          redMorphology: MORPHOLOGY_PRESETS[morphKey].profile,
          blueMorphology: MORPHOLOGY_PRESETS[morphKey].profile,
          seed: 2802,
        },
        {
          red: new ScriptedFighterController(101, false),
          blue: new ScriptedFighterController(202, false),
        },
      );
      world.setAutoResetOnBoutEnd(false);

      let maxPartSpeed = 0;
      let maxAngVel = 0;
      let highAngVelTicks = 0;
      const totalSteps = PHYSICS_HZ * 3;
      for (let i = 0; i < totalSteps; i++) {
        world.stepPhysicsSubstep();
        let stepHasHighAngVel = false;
        for (const id of ['red', 'blue'] as const) {
          const r = world.getFighterRig(id);
          for (const spec of r.partSpecList) {
            const p = r.parts[spec.name].translation();
            const lv = r.parts[spec.name].linvel();
            const av = r.parts[spec.name].angvel();
            expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
            expect(Number.isFinite(lv.x) && Number.isFinite(lv.y) && Number.isFinite(lv.z)).toBe(true);
            expect(Number.isFinite(av.x) && Number.isFinite(av.y) && Number.isFinite(av.z)).toBe(true);
            maxPartSpeed = Math.max(maxPartSpeed, lenVec3(lv));
            const avMag = lenVec3(av);
            maxAngVel = Math.max(maxAngVel, avMag);
            if (avMag >= 33) {
              stepHasHighAngVel = true;
            }
          }
        }
        if (stepHasHighAngVel) {
          highAngVelTicks++;
        }
      }

      expect(maxPartSpeed).toBeLessThan(25);
      expect(maxAngVel).toBeLessThan(48);
      expect(highAngVelTicks / totalSteps).toBeLessThan(0.02);
      world.dispose();
    }
  });

  it('Ruling 1.3: enforces 100% L/R arm symmetry with <= 45 N*m (28 N*m target) wrist torque while holding Pflug cleanly within 12 deg', async () => {
    for (const preset of ['arming_sword', 'longsword'] as const) {
      const targetShoulder = { x: -1.18, y: 0.12, z: -0.08 };
      const targetElbow = -0.52;
      const targetWristPitch = 0.22;

      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: preset,
          blueLoadout: preset,
          seed: 2301,
        },
        {
          red: makeStaticPoseController({
            shoulderR: targetShoulder,
            elbowR: targetElbow,
            wristPitch: targetWristPitch,
            guardPose: 'pflug',
          }),
          blue: makeStaticPoseController({
            shoulderR: targetShoulder,
            elbowR: targetElbow,
            wristPitch: targetWristPitch,
            guardPose: 'pflug',
          }),
        },
      );

      const rig = world.getFighterRig('red');
      expect(rig.jointSpecs.clavicleL.maxTorque).toBeCloseTo(rig.jointSpecs.clavicleR.maxTorque, 6);
      expect(rig.jointSpecs.shoulderL.maxTorque).toBeCloseTo(rig.jointSpecs.shoulderR.maxTorque, 6);
      expect(rig.jointSpecs.elbowL.maxTorque).toBeCloseTo(rig.jointSpecs.elbowR.maxTorque, 6);
      expect(rig.jointSpecs.wristL.maxTorque).toBeCloseTo(rig.jointSpecs.wristR.maxTorque, 6);
      expect(rig.jointSpecs.wristR.maxTorque).toBeLessThanOrEqual(45);
      expect(rig.jointSpecs.wristR.maxTorque).toBeGreaterThanOrEqual(20);

      // Move blue out of interference range
      const blueRig = world.getFighterRig('blue');
      for (const part of HUMANOID_PARTS) {
        const bp = blueRig.parts[part.name].translation();
        blueRig.parts[part.name].setTranslation({ x: bp.x + 3.5, y: bp.y, z: bp.z }, true);
      }

      for (let i = 0; i < 300; i++) world.stepPhysicsSubstep();

      const wRig = world.getWeaponRig('red');
      let maxErrDeg = 0;
      let sumErrDeg = 0;
      const samples = 360;
      for (let i = 0; i < samples; i++) {
        world.stepPhysicsSubstep();
        const wTrans = getWeaponWorldTransform(wRig);
        expect(wTrans).not.toBeNull();
        const actualAxis = normalizeVec3(rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, wTrans!.rotation));

        const qClav = rig.parts.clavicleR.rotation();
        const qSh = quatMultiply(
          qClav,
          quatFromEulerXYZ(targetShoulder.x, targetShoulder.y, targetShoulder.z),
        );
        const qEl = quatMultiply(qSh, quatFromEulerXYZ(targetElbow, 0, 0));
        const qWr = quatMultiply(qEl, quatFromEulerXYZ(targetWristPitch, 0, 0));
        const qWTarget = quatMultiply(qWr, wRig.gripQuat);
        const targetAxis = normalizeVec3(rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qWTarget));

        const cosAng = Math.max(-1, Math.min(1, dotVec3(actualAxis, targetAxis)));
        const errDeg = (Math.acos(cosAng) * 180) / Math.PI;
        sumErrDeg += errDeg;
        maxErrDeg = Math.max(maxErrDeg, errDeg);
      }

      const avgErrDeg = sumErrDeg / samples;
      expect(avgErrDeg).toBeLessThan(12.0);
      expect(maxErrDeg).toBeLessThan(12.0);
      world.dispose();
    }
  });

  it('Ruling 1.6: internal joint gravity compensation bills isometric ATP (Longpoint > Alber) and fractured arm droops smoothly', async () => {
    const runGuardEnergy = async (
      pose: {
        shoulderR: { x: number; y: number; z: number };
        elbowR: number;
        wristPitch: number;
        guardPose: Action['guardPose'];
      },
      fractureArmR = false,
    ) => {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: 'longsword',
          blueLoadout: 'longsword',
          redInitialPhysiology: fractureArmR
            ? { regions: { armR: { integrity: 0.15, fractured: true } } }
            : undefined,
          seed: 2601,
        },
        {
          red: makeStaticPoseController(pose),
          blue: makeStaticPoseController({
            shoulderR: { x: 0.2, y: 0, z: -0.15 },
            elbowR: -0.3,
            wristPitch: 0.8,
            guardPose: 'alber',
          }),
        },
      );
      world.setAutoResetOnBoutEnd(false);

      const blueRig = world.getFighterRig('blue');
      for (const part of HUMANOID_PARTS) {
        const bp = blueRig.parts[part.name].translation();
        blueRig.parts[part.name].setTranslation({ x: bp.x + 3.5, y: bp.y, z: bp.z }, true);
      }

      for (let i = 0; i < 180; i++) world.stepPhysicsSubstep();
      const redRig = world.getFighterRig('red');
      const startKcal = redRig.bioenergetics.kcalBurned;
      let metSum = 0;
      let metSamples = 0;

      for (let i = 0; i < PHYSICS_HZ * 3; i++) {
        world.stepPhysicsSubstep();
        if (i % 8 === 0) {
          metSum += redRig.bioenergetics.instantMET;
          metSamples += 1;
        }
      }

      const kcalDelta = redRig.bioenergetics.kcalBurned - startKcal;
      const avgMet = metSum / Math.max(1, metSamples);
      const spec = getWeaponSpec('longsword');
      const wTrans = getWeaponWorldTransform(world.getWeaponRig('red'));
      const tipPos = wTrans
        ? addVec3(
            wTrans.position,
            rotateVec3ByQuat({ x: 0, y: spec.hiltLength * 0.35 + spec.bladeLength, z: 0 }, wTrans.rotation),
          )
        : { x: 0, y: 0, z: 0 };
      const relTipY = tipPos.y - redRig.parts.chest.translation().y;

      world.dispose();
      return { kcalDelta, avgMet, relTipY };
    };

    const longpointPose = {
      shoulderR: { x: -1.48, y: 0.35, z: 0.28 },
      elbowR: -0.10,
      wristPitch: 0.58,
      guardPose: 'pflug' as const,
    };
    const alberPose = {
      shoulderR: { x: -0.20, y: 0.48, z: 0.34 },
      elbowR: -0.35,
      wristPitch: 0.80,
      guardPose: 'alber' as const,
    };

    const [longpoint, alber, fracturedLongpoint] = await Promise.all([
      runGuardEnergy(longpointPose, false),
      runGuardEnergy(alberPose, false),
      runGuardEnergy(longpointPose, true),
    ]);

    expect(longpoint.kcalDelta).toBeGreaterThan(alber.kcalDelta * 1.15);
    expect(longpoint.avgMet).toBeGreaterThan(alber.avgMet);
    expect(longpoint.relTipY - fracturedLongpoint.relTipY).toBeGreaterThan(0.10);
  });

  it('Ruling 1.5: enforces zero airborne skyhook, Support-Polygon kuzushi toppling, and fractured-leg buckling', async () => {
    // A. Airborne 45-degree tilt test -> zero uprighting skyhook & zero net horizontal CoM drift
    const airWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 2501,
      },
      {
        red: makeStaticPoseController({
          shoulderR: { x: -0.8, y: 0.1, z: -0.1 },
          elbowR: -0.9,
          wristPitch: 0.15,
        }),
        blue: makeStaticPoseController({
          shoulderR: { x: -0.8, y: 0.1, z: -0.1 },
          elbowR: -0.9,
          wristPitch: 0.15,
        }),
      },
    );
    airWorld.setAutoResetOnBoutEnd(false);

    const airRig = airWorld.getFighterRig('red');
    const tiltQ = quatFromAxisAngle({ x: 0, y: 0, z: 1 }, Math.PI / 4);
    const basePelvis = airRig.parts.pelvis.translation();
    const liftY = 3.0;
    for (const spec of airRig.partSpecList) {
      const b = airRig.parts[spec.name];
      const rel = subVec3(b.translation(), basePelvis);
      const tiltedRel = rotateVec3ByQuat(rel, tiltQ);
      b.setTranslation(
        { x: basePelvis.x + tiltedRel.x, y: basePelvis.y + liftY + tiltedRel.y, z: basePelvis.z + tiltedRel.z },
        true,
      );
      b.setRotation(quatMultiply(tiltQ, b.rotation()), true);
      b.setLinvel({ x: 0, y: 0, z: 0 }, true);
      b.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }

    const initialTorsoUpY = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, airRig.parts.chest.rotation()).y;
    let maxAirComHorizSpeed = 0;
    for (let i = 0; i < 60; i++) {
      airWorld.stepPhysicsSubstep();
      expect(airRig.lastSupportStability).toBe(0);
      let sumVx = 0;
      let sumVz = 0;
      let sumM = 0;
      for (const spec of airRig.partSpecList) {
        const b = airRig.parts[spec.name];
        const m = b.mass();
        const lv = b.linvel();
        sumVx += lv.x * m;
        sumVz += lv.z * m;
        sumM += m;
      }
      maxAirComHorizSpeed = Math.max(maxAirComHorizSpeed, Math.hypot(sumVx / sumM, sumVz / sumM));
    }
    const finalTorsoUpY = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, airRig.parts.chest.rotation()).y;
    expect(finalTorsoUpY).toBeLessThan(0.78);
    expect(finalTorsoUpY).toBeLessThanOrEqual(initialTorsoUpY + 0.05);
    expect(maxAirComHorizSpeed).toBeLessThan(0.05);
    airWorld.dispose();

    // B. Lateral shove pushing whole-body CoM outside Support Polygon by > 0.35 m -> supportStability < 0.25 & topples
    const shoveWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 2502,
      },
      {
        red: makeStaticPoseController({
          shoulderR: { x: -0.6, y: 0.1, z: -0.1 },
          elbowR: -1.1,
          wristPitch: 0.1,
        }),
        blue: makeStaticPoseController({
          shoulderR: { x: -0.6, y: 0.1, z: -0.1 },
          elbowR: -1.1,
          wristPitch: 0.1,
        }),
      },
    );
    shoveWorld.setAutoResetOnBoutEnd(false);

    const blueShove = shoveWorld.getFighterRig('blue');
    for (const part of HUMANOID_PARTS) {
      const bp = blueShove.parts[part.name].translation();
      blueShove.parts[part.name].setTranslation({ x: bp.x + 4.0, y: bp.y, z: bp.z }, true);
    }

    for (let i = 0; i < 60; i++) shoveWorld.stepPhysicsSubstep();

    const shoveRig = shoveWorld.getFighterRig('red');
    // Apply heavy lateral shove perpendicular to narrow sagittal stance (+Z lateral relative to yaw=pi/2)
    for (const partName of ['pelvis', 'abdomen', 'chest', 'head'] as const) {
      const b = shoveRig.parts[partName];
      b.applyImpulse({ x: 0, y: 0, z: b.mass() * 5.8 }, true);
    }

    let sawLowSupportOutside = false;
    for (let i = 0; i < 360; i++) {
      shoveWorld.stepPhysicsSubstep();
      if (
        Number.isFinite(shoveRig.lastComOutsideDist) &&
        shoveRig.lastComOutsideDist > 0.35 &&
        shoveRig.lastSupportStability < 0.25
      ) {
        sawLowSupportOutside = true;
      }
    }
    const endPelvisY = shoveRig.parts.pelvis.translation().y;
    const endTorsoUpY = rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, shoveRig.parts.chest.rotation()).y;
    expect(sawLowSupportOutside).toBe(true);
    expect(shoveRig.isKnockedDown || endPelvisY < 0.62 || endTorsoUpY < 0.55).toBe(true);
    shoveWorld.dispose();

    // C. Standing with both legs fractured vs healthy legs -> visibly sags/buckles under body weight
    const measureStandPelvisY = async (fracturedLegs: boolean) => {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: 'arming_sword',
          blueLoadout: 'arming_sword',
          redInitialPhysiology: fracturedLegs
            ? {
                regions: {
                  legL: { integrity: 0.25, fractured: true },
                  legR: { integrity: 0.25, fractured: true },
                },
              }
            : undefined,
          seed: 2503,
        },
        {
          red: makeStaticPoseController({
            shoulderR: { x: -0.6, y: 0.1, z: -0.1 },
            elbowR: -1.1,
            wristPitch: 0.1,
          }),
          blue: makeStaticPoseController({
            shoulderR: { x: -0.6, y: 0.1, z: -0.1 },
            elbowR: -1.1,
            wristPitch: 0.1,
          }),
        },
      );
      world.setAutoResetOnBoutEnd(false);

      const rig = world.getFighterRig('red');
      for (let i = 0; i < 360; i++) {
        world.stepPhysicsSubstep();
      }
      const py = rig.parts.pelvis.translation().y;
      world.dispose();
      return py;
    };

    const [healthyPelvisY, fracturedPelvisY] = await Promise.all([
      measureStandPelvisY(false),
      measureStandPelvisY(true),
    ]);
    expect(healthyPelvisY - fracturedPelvisY).toBeGreaterThan(0.12);
  });

  it('Ruling 1.9: preserves yielded RL/custom agent action in applyHumanoidPDControl while ScriptedFighterController outputs defensive cover on selfYielded', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      seed: 2901,
    });
    world.setAutoResetOnBoutEnd(false);

    const rig = world.getFighterRig('red');
    rig.yielded = true;
    const customAction: Action = {
      ...createDefaultAction(rig.facingYaw),
      isAttacking: true,
      attackPhase: 'windup',
      guardPose: 'vom_tag',
      intentLabel: 'Custom RL Action',
    };
    applyHumanoidPDControl(rig, customAction, 1 / 240, () => 0);

    expect(rig.lastAction.guardPose).toBe('vom_tag');
    expect(rig.lastAction.intentLabel).toBe('Custom RL Action');
    expect(rig.lastAction.isAttacking).toBe(true);

    const obs = world.getObservation('red');
    obs.selfYielded = true;
    const ctrl = new ScriptedFighterController(777, false);
    const scriptedAction = ctrl.decide(obs, 1 / 30);

    expect(scriptedAction.guardPose).toBe('boxing_high');
    expect(scriptedAction.isAttacking).toBe(false);
    expect(scriptedAction.intentLabel).toBe('Yielded (Cover)');
    const fwdX = Math.sin(scriptedAction.facingYaw);
    const fwdZ = Math.cos(scriptedAction.facingYaw);
    const fwdDot = scriptedAction.moveVelocityXZ.x * fwdX + scriptedAction.moveVelocityXZ.z * fwdZ;
    expect(fwdDot).toBeLessThan(0);

    world.dispose();
  });
});
