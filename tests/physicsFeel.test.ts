// Milestone 3.6 & 3.7 Headless Physics Feel & Ergonomics Verification Suite:
// 1. Crisp Guard Hold (longsword & arming_sword): blade stays within 10 deg of target with zero droop/flail
// 2. Anti-Clip Penetration: full-power Zornhau into stationary opponent torso registers clean hit & does NOT clip through far side
// 3. Grounded Footwork & Zero Mid-Air Steering: suspended fighter cannot accelerate horizontally; walking stance foot has low ground slip
// 4. Disarm Compound Detach & Regression: fast air swings never self-disarm; high external impact spawns loose flying body; reset() re-attaches cleanly
// 5. (M3.7) True Two-Handed Arm IK + Grip & 1.9x Disarm Resistance (longsword & spear)
// 6. (M3.7) Weapon-Scaled Dynamic Spawn Distance & Zero Frame-0 Overlap
// 7. (M3.7) Buckler Orientation & I.33 Forward Guard Posture

import { describe, expect, it } from 'vitest';
import { ScriptedFighterController } from '../src/sim/controllers';
import {
  getBucklerWorldNormal,
  getEffectiveDisarmThreshold,
  getWeaponOffhandGripWorldPos,
  getWeaponSpec,
  getWeaponWorldTransform,
} from '../src/sim/equipment';
import { HUMANOID_PARTS, poseArmChainFK } from '../src/sim/humanoid';
import {
  addVec3,
  crossVec3,
  dotVec3,
  lenVec3,
  normalizeVec3,
  quatFromEulerXYZ,
  quatMultiply,
  rotateVec3ByQuat,
  subVec3,
} from '../src/sim/math';
import type { Action, AgentController, Observation } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';

function makeStaticGuardController(opts?: {
  shoulderR?: { x: number; y: number; z: number };
  elbowR?: number;
  wristPitch?: number;
  wristRoll?: number;
  moveX?: number;
}): AgentController {
  return {
    name: 'Static Guard Controller',
    reset() {},
    decide(obs: Observation): Action {
      return {
        moveVelocityXZ: { x: opts?.moveX ?? 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: -0.02,
        torsoLeanPitch: 0.06,
        torsoTwistYaw: 0,
        jointTargets: {
          shoulderR: {
            eulerXYZ: opts?.shoulderR ?? { x: -1.15, y: 0.12, z: -0.08 },
            stiffness: 240,
            damping: 16,
          },
          elbowR: {
            eulerXYZ: { x: opts?.elbowR ?? -0.55, y: 0, z: 0 },
            stiffness: 190,
            damping: 14,
          },
          wristR: {
            eulerXYZ: { x: opts?.wristPitch ?? 0.2, y: 0, z: opts?.wristRoll ?? 0 },
            stiffness: 150,
            damping: 12,
          },
          shoulderL: {
            eulerXYZ: { x: -0.85, y: -0.35, z: 0.25 },
            stiffness: 160,
            damping: 12,
          },
          elbowL: {
            eulerXYZ: { x: -1.1, y: 0, z: 0 },
            stiffness: 130,
            damping: 10,
          },
        },
        wristPitch: opts?.wristPitch ?? 0.2,
        wristRoll: opts?.wristRoll ?? 0,
        intentLabel: 'Longpoint Guard',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'pflug',
      };
    },
  };
}

describe('Milestone 3.6 Physics Fidelity & Grounded Locomotion Verification', () => {
  it('Test 1: Crisp Guard Hold (arming_sword & longsword) holds horizontal Pflug/Longpoint within 10 deg for 2s with zero flail', async () => {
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
          seed: 3601,
        },
        {
          red: makeStaticGuardController({
            shoulderR: targetShoulder,
            elbowR: targetElbow,
            wristPitch: targetWristPitch,
            wristRoll: 0,
          }),
          blue: makeStaticGuardController(),
        },
      );

      // Move Blue out of blade-clash range so Red's guard hold is tested in unobstructed space
      const blueRig = world.getFighterRig('blue');
      for (const part of HUMANOID_PARTS) {
        const bp = blueRig.parts[part.name].translation();
        blueRig.parts[part.name].setTranslation({ x: bp.x + 3.5, y: bp.y, z: bp.z }, true);
      }

      // Let fighter raise from hanging spawn pose and settle into guard over 1.25s (300 substeps)
      for (let i = 0; i < 300; i++) {
        world.stepPhysicsSubstep();
      }

      const wRig = world.getWeaponRig('red');
      const fRig = world.getFighterRig('red');
      expect(wRig.attachedToHand).toBe(true);
      expect(wRig.disarmed).toBe(false);

      // Compute expected world blade axis from current clavicleR orientation + target arm joint chain + gripQuat
      const computeTargetBladeAxis = () => {
        const qClav = fRig.parts.clavicleR.rotation();
        const qSh = quatMultiply(
          qClav,
          quatFromEulerXYZ(targetShoulder.x, targetShoulder.y, targetShoulder.z),
        );
        const qEl = quatMultiply(qSh, quatFromEulerXYZ(targetElbow, 0, 0));
        const qWr = quatMultiply(qEl, quatFromEulerXYZ(targetWristPitch, 0, 0));
        const qWeaponTarget = quatMultiply(qWr, wRig.gripQuat);
        return normalizeVec3(rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, qWeaponTarget));
      };

      // Hold for 2.0 full seconds (480 substeps) and track max angular deviation & wrist wobble
      let maxAngleErrDeg = 0;
      let sumAngleErrDeg = 0;
      let maxAngSpeed = 0;
      const sampleCount = 480;

      for (let i = 0; i < sampleCount; i++) {
        world.stepPhysicsSubstep();
        const wTrans = getWeaponWorldTransform(wRig);
        expect(wTrans).not.toBeNull();
        const actualBladeAxis = normalizeVec3(
          rotateVec3ByQuat({ x: 0, y: 1, z: 0 }, wTrans!.rotation),
        );
        const targetBladeAxis = computeTargetBladeAxis();
        const cosAng = Math.max(-1, Math.min(1, dotVec3(actualBladeAxis, targetBladeAxis)));
        const errDeg = (Math.acos(cosAng) * 180) / Math.PI;
        if (errDeg > maxAngleErrDeg) maxAngleErrDeg = errDeg;
        sumAngleErrDeg += errDeg;

        const angSpeed = lenVec3(wTrans!.angvel);
        if (angSpeed > maxAngSpeed) maxAngSpeed = angSpeed;
      }

      const avgAngleErrDeg = sumAngleErrDeg / sampleCount;
      expect(Number.isFinite(avgAngleErrDeg)).toBe(true);
      expect(avgAngleErrDeg).toBeLessThan(10.0);
      expect(maxAngleErrDeg).toBeLessThan(10.0);
      expect(maxAngSpeed).toBeLessThan(1.8);

      world.dispose();
    }
  });

  it('Test 2: Anti-Clip Penetration: full-power Zornhau into stationary opponent torso registers clean hit without clipping through far side', async () => {
    let elapsed = 0;
    const zornhauController: AgentController = {
      name: 'Full-Power Zornhau Attacker',
      reset() {
        elapsed = 0;
      },
      decide(obs: Observation, dt: number): Action {
        elapsed += dt;
        const phase = elapsed < 0.25 ? 'windup' : elapsed < 0.7 ? 'active' : 'recovery';
        const joints =
          phase === 'windup'
            ? {
                shoulderR: { eulerXYZ: { x: -2.15, y: -0.35, z: -0.55 }, stiffness: 260, damping: 16 },
                elbowR: { eulerXYZ: { x: -1.15, y: 0, z: 0 }, stiffness: 200, damping: 14 },
                wristR: { eulerXYZ: { x: -0.25, y: 0, z: 0.15 }, stiffness: 150, damping: 12 },
              }
            : {
                shoulderR: { eulerXYZ: { x: -0.45, y: 0.35, z: 0.1 }, stiffness: 320, damping: 16 },
                elbowR: { eulerXYZ: { x: -0.25, y: 0, z: 0 }, stiffness: 240, damping: 14 },
                wristR: { eulerXYZ: { x: 0.45, y: 0, z: 0.05 }, stiffness: 170, damping: 12 },
              };
        return {
          moveVelocityXZ: { x: phase === 'active' ? 1.5 : 0.4, y: 0, z: 0 },
          facingYaw: obs.proprio.facingYaw,
          pelvisHeightOffset: -0.04,
          torsoLeanPitch: 0.14,
          torsoTwistYaw: phase === 'windup' ? -0.35 : 0.45,
          jointTargets: joints,
          wristPitch: phase === 'windup' ? -0.25 : 0.45,
          wristRoll: 0.05,
          intentLabel: 'Zornhau Test',
          isAttacking: phase !== 'recovery',
          attackPhase: phase,
          guardPose: 'vom_tag',
        };
      },
    };

    // Run at live 360 Hz physics fidelity
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'arming_sword',
        physicsHz: 360,
        seed: 3602,
      },
      {
        red: zornhauController,
        blue: makeStaticGuardController({
          // Lower Blue's arms out of the way so Zornhau lands directly on Blue's torso
          shoulderR: { x: 0.1, y: -0.55, z: -0.55 },
          elbowR: -0.35,
        }),
      },
    );

    // Position fighters in tight striking measure (1.28 m apart) regardless of weapon-scaled spawn distance
    const redRig = world.getFighterRig('red');
    const blueRig = world.getFighterRig('blue');
    poseArmChainFK(blueRig, 'right', quatFromEulerXYZ(0.1, -0.55, -0.55), -0.35, { x: 0.1, y: 0, z: 0 });
    const redDx = -0.64 - redRig.parts.pelvis.translation().x;
    const blueDx = 0.64 - blueRig.parts.pelvis.translation().x;
    for (const part of HUMANOID_PARTS) {
      const rp = redRig.parts[part.name].translation();
      redRig.parts[part.name].setTranslation({ x: rp.x + redDx, y: rp.y, z: rp.z }, true);
      const bp = blueRig.parts[part.name].translation();
      blueRig.parts[part.name].setTranslation({ x: bp.x + blueDx, y: bp.y, z: bp.z }, true);
    }

    const redWeapon = world.getWeaponRig('red');
    const spec = getWeaponSpec('longsword');
    const bladeMidY = spec.hiltLength * 0.35 + spec.bladeLength * 0.5;
    const bladeTipY = spec.hiltLength * 0.35 + spec.bladeLength;

    let hitRegistered = false;
    let passedThroughFarSide = false;
    let arrestTriggered = false;

    for (let i = 0; i < 360; i++) {
      const events = world.stepPhysicsSubstep();
      for (const ev of events) {
        if (
          ev.attacker === 'red' &&
          ev.defender === 'blue' &&
          (ev.type === 'CUT' || ev.type === 'THRUST' || ev.type === 'BLUNT' || ev.type === 'FLAT_SLAP')
        ) {
          hitRegistered = true;
        }
      }

      if (redRig.weaponArrestTimer > 0) {
        arrestTriggered = true;
      }

      // Check that the blade's midpoint never passes through to the far side (+X beyond Blue's torso back)
      // while aligned at Blue's torso vertical band & lateral band
      const wTrans = getWeaponWorldTransform(redWeapon);
      if (wTrans) {
        const torsoPos = blueRig.parts.chest.translation();
        const midPos = addVec3(
          wTrans.position,
          rotateVec3ByQuat({ x: 0, y: bladeMidY, z: 0 }, wTrans.rotation),
        );
        const tipPos = addVec3(
          wTrans.position,
          rotateVec3ByQuat({ x: 0, y: bladeTipY, z: 0 }, wTrans.rotation),
        );
        // Check if blade midpoint penetrated past the far back plane of Blue's torso while inside torso Y/Z bounds
        const inTorsoY = Math.abs(midPos.y - torsoPos.y) < 0.18;
        const inTorsoZ = Math.abs(midPos.z - torsoPos.z) < 0.14;
        const handInFrontOfTorso = wTrans.position.x < torsoPos.x - 0.08;
        if (handInFrontOfTorso && inTorsoY && inTorsoZ && midPos.x > torsoPos.x + 0.18) {
          passedThroughFarSide = true;
        }
        // Also ensure tip itself didn't teleport deep through the exact center of the torso
        const tipInTorsoY = Math.abs(tipPos.y - torsoPos.y) < 0.15;
        const tipInTorsoZ = Math.abs(tipPos.z - torsoPos.z) < 0.12;
        if (handInFrontOfTorso && tipInTorsoY && tipInTorsoZ && tipPos.x > torsoPos.x + 0.28) {
          passedThroughFarSide = true;
        }
      }
    }

    expect(hitRegistered).toBe(true);
    expect(arrestTriggered).toBe(true);
    expect(passedThroughFarSide).toBe(false);

    world.dispose();
  });

  it('Test 3: Grounded Footwork & Zero Mid-Air Steering + Low Stance-Foot Slip', async () => {
    // Part A: Suspended fighter in mid-air CANNOT accelerate horizontally
    const airWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 3603,
      },
      {
        red: makeStaticGuardController({ moveX: 2.4 }),
        blue: makeStaticGuardController({ moveX: 0 }),
      },
    );

    const airRig = airWorld.getFighterRig('red');
    // Lift entire Red fighter 2.2m into the air with zero initial velocity
    for (const part of HUMANOID_PARTS) {
      const b = airRig.parts[part.name];
      const p = b.translation();
      b.setTranslation({ x: p.x, y: p.y + 2.2, z: p.z }, true);
      b.setLinvel({ x: 0, y: 0, z: 0 }, true);
      b.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }

    // Step 0.35s while completely airborne (pelvis stays well above floor)
    // Measure whole-body Center-of-Mass horizontal velocity (Newton's 3rd Law internal arm recoil
    // preserves CoM momentum = 0, whereas any mid-air jetpack force would accelerate CoM!)
    let maxAirComHorizSpeed = 0;
    for (let i = 0; i < 84; i++) {
      airWorld.stepPhysicsSubstep();
      if (!airRig.footwork.leftFootGrounded && !airRig.footwork.rightFootGrounded) {
        let sumVx = 0;
        let sumVz = 0;
        let sumMass = 0;
        for (const part of HUMANOID_PARTS) {
          const b = airRig.parts[part.name];
          const m = b.mass();
          const v = b.linvel();
          sumVx += v.x * m;
          sumVz += v.z * m;
          sumMass += m;
        }
        const comHorizSpeed = Math.hypot(sumVx / sumMass, sumVz / sumMass);
        if (comHorizSpeed > maxAirComHorizSpeed) maxAirComHorizSpeed = comHorizSpeed;
      }
    }
    expect(maxAirComHorizSpeed).toBeLessThan(0.05);
    airWorld.dispose();

    // Part B: Grounded fighter walks forward with low stance-foot slip & alternating steps
    const walkWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 3604,
      },
      {
        red: makeStaticGuardController({ moveX: 1.3 }),
        blue: makeStaticGuardController({ moveX: 0 }),
      },
    );

    const walkRig = walkWorld.getFighterRig('red');
    // Push Blue far away so Red walks unimpeded on flat floor
    const blueWalkRig = walkWorld.getFighterRig('blue');
    for (const part of HUMANOID_PARTS) {
      const bp = blueWalkRig.parts[part.name].translation();
      blueWalkRig.parts[part.name].setTranslation({ x: bp.x + 3.5, y: bp.y, z: bp.z }, true);
    }

    const startX = walkRig.parts.pelvis.translation().x;
    let stanceSlipSum = 0;
    let stanceSamples = 0;
    let pelvisSpeedSum = 0;
    const seenStanceFeet = new Set<'left' | 'right'>();

    for (let i = 0; i < 420; i++) {
      walkWorld.stepPhysicsSubstep();
      seenStanceFeet.add(walkRig.footwork.stanceFoot);
      const stanceFootBody =
        walkRig.footwork.stanceFoot === 'left'
          ? walkRig.parts.footL
          : walkRig.parts.footR;
      const stanceGrounded =
        walkRig.footwork.stanceFoot === 'left'
          ? walkRig.footwork.leftFootGrounded
          : walkRig.footwork.rightFootGrounded;

      if (stanceGrounded && i > 40) {
        const sv = stanceFootBody.linvel();
        const pv = walkRig.parts.pelvis.linvel();
        stanceSlipSum += Math.hypot(sv.x, sv.z);
        pelvisSpeedSum += Math.hypot(pv.x, pv.z);
        stanceSamples++;
      }
    }

    const endX = walkRig.parts.pelvis.translation().x;
    const avgStanceSlip = stanceSamples > 0 ? stanceSlipSum / stanceSamples : 99;
    const avgPelvisSpeed = stanceSamples > 0 ? pelvisSpeedSum / stanceSamples : 0;

    // Fighter must genuinely walk forward while planted stance foot grips with low slip
    expect(endX - startX).toBeGreaterThan(0.65);
    expect(seenStanceFeet.size).toBe(2); // Alternated between left and right stance feet!
    expect(avgStanceSlip).toBeLessThan(0.65);
    expect(avgStanceSlip).toBeLessThan(avgPelvisSpeed * 0.72);

    walkWorld.dispose();
  });

  it('Test 4: Disarm Compound Detach & Regression (no air-swing self-disarm, loose body spawns on disarm, reset re-attaches cleanly)', async () => {
    for (const preset of ['longsword', 'spear'] as const) {
      let t = 0;
      const fastAirSwingController: AgentController = {
        name: 'Fast Air Swinger',
        reset() {
          t = 0;
        },
        decide(obs: Observation, dt: number): Action {
          t += dt;
          const s = Math.sin(t * 14);
          return {
            moveVelocityXZ: { x: 0, y: 0, z: 0 },
            facingYaw: obs.proprio.facingYaw,
            pelvisHeightOffset: 0,
            torsoLeanPitch: 0.08,
            torsoTwistYaw: s * 0.45,
            jointTargets: {
              shoulderR: {
                eulerXYZ: { x: -1.15 + s * 0.85, y: s * 0.6, z: -s * 0.4 },
                stiffness: 290,
                damping: 14,
              },
              elbowR: {
                eulerXYZ: { x: -0.65 + s * 0.45, y: 0, z: 0 },
                stiffness: 220,
                damping: 12,
              },
              wristR: {
                eulerXYZ: { x: s * 0.65, y: 0, z: s * 0.85 },
                stiffness: 160,
                damping: 10,
              },
            },
            wristPitch: s * 0.65,
            wristRoll: s * 0.85,
            intentLabel: 'Air Swing Stress',
            isAttacking: true,
            attackPhase: 'active',
            guardPose: 'vom_tag',
          };
        },
      };

      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_blossfechten',
          arenaId: 'flat_duel',
          redLoadout: preset,
          blueLoadout: preset,
          disarmThreshold: 14,
          seed: 3605,
        },
        {
          red: fastAirSwingController,
          blue: makeStaticGuardController(),
        },
      );

      // Push Blue away so swings occur strictly in empty air
      const blueRig = world.getFighterRig('blue');
      for (const part of HUMANOID_PARTS) {
        const bp = blueRig.parts[part.name].translation();
        blueRig.parts[part.name].setTranslation({ x: bp.x + 4.5, y: bp.y, z: bp.z }, true);
      }

      const spec = getWeaponSpec(preset);
      const tipLocalY = spec.isPolearm
        ? 0.31 + (spec.shaftLength ?? 1.86) * 0.5 + (spec.spearheadLength ?? 0.34)
        : spec.hiltLength * 0.35 + spec.bladeLength;

      let maxTipSpeed = 0;
      for (let i = 0; i < 480; i++) {
        world.stepPhysicsSubstep();
        const wt = getWeaponWorldTransform(world.getWeaponRig('red'));
        if (wt) {
          const tipOffset = rotateVec3ByQuat({ x: 0, y: tipLocalY, z: 0 }, wt.rotation);
          const tipVel = addVec3(wt.linvel, crossVec3(wt.angvel, tipOffset));
          maxTipSpeed = Math.max(maxTipSpeed, lenVec3(tipVel));
        }
      }

      const wRig = world.getWeaponRig('red');
      const handR = world.getFighterRig('red').parts.handR;
      expect(maxTipSpeed).toBeGreaterThan(5.0);
      expect(wRig.disarmed).toBe(false);
      expect(wRig.attachedToHand).toBe(true);
      expect(wRig.looseBody).toBeNull();
      expect(wRig.bladeBody).toBe(handR);

      // Trigger high external impact exceeding effective (2H-scaled) threshold -> detaches compound colliders
      const effThreshold = getEffectiveDisarmThreshold(wRig, 14);
      const disarmed = world.injectWeaponExternalImpulse('red', effThreshold + 3.0, {
        x: 0.7,
        y: 1.0,
        z: 0.4,
      });
      expect(disarmed).toBe(true);
      expect(wRig.disarmed).toBe(true);
      expect(wRig.attachedToHand).toBe(false);
      expect(wRig.looseBody).not.toBeNull();
      expect(wRig.bladeBody).toBe(wRig.looseBody);

      // Step 0.4s and verify loose body flies independently away from handR
      for (let i = 0; i < 96; i++) {
        world.stepPhysicsSubstep();
      }
      const sepDist = lenVec3(
        subVec3(wRig.looseBody!.translation(), handR.translation()),
      );
      expect(Number.isFinite(sepDist)).toBe(true);
      expect(sepDist).toBeGreaterThan(0.25);

      // Reset -> cleanly destroys loose body & re-attaches compound colliders onto handR
      world.reset(7777, true);
      expect(wRig.disarmed).toBe(false);
      expect(wRig.attachedToHand).toBe(true);
      expect(wRig.looseBody).toBeNull();
      expect(wRig.bladeBody).toBe(handR);
      expect(wRig.bladeColliders.length).toBeGreaterThan(0);

      world.dispose();
    }
  });

  it('Test 5 (M3.7): Two-Handed Arm IK + Grip keeps handL seated on longsword & spear from Frame 0 across 3s active bout and enforces 1.9x disarm resistance', async () => {
    for (const preset of ['longsword', 'spear'] as const) {
      const world = await CombatWorld.create(
        {
          rulesetId: 'hema_harnischfechten',
          arenaId: 'flat_duel',
          redLoadout: preset,
          blueLoadout: preset,
          disarmThreshold: 14,
          seed: preset === 'longsword' ? 3701 : 3703,
        },
        {
          red: new ScriptedFighterController(preset === 'longsword' ? 3701 : 3703, false),
          blue: new ScriptedFighterController(preset === 'longsword' ? 3702 : 3704, false),
        },
      );

      const redRig = world.getFighterRig('red');
      const redWeapon = world.getWeaponRig('red');

      // Frame 0 check: handL must already be seated on the weapon's explicit offhandGripOffset
      const f0Anchor = getWeaponOffhandGripWorldPos(redWeapon);
      expect(f0Anchor).not.toBeNull();
      const f0Dist = lenVec3(subVec3(f0Anchor!, redRig.parts.handL.translation()));
      expect(f0Dist).toBeLessThan(0.05);
      expect(redWeapon.offhandGripActive).toBe(true);

      // Verify 1.9x effective disarm resistance while both hands grip the 2H weapon
      const effThreshold = getEffectiveDisarmThreshold(redWeapon, 14);
      expect(effThreshold).toBeCloseTo(14 * 1.9, 3);

      // Step 3.0s (720 substeps at 240 Hz) of live fighting
      let sumDist = 0;
      let maxDist = 0;
      let samples = 0;
      for (let i = 0; i < 720; i++) {
        world.stepPhysicsSubstep();
        if (!redWeapon.disarmed) {
          const anchor = getWeaponOffhandGripWorldPos(redWeapon);
          if (anchor) {
            const d = lenVec3(subVec3(anchor, redRig.parts.handL.translation()));
            sumDist += d;
            if (d > maxDist) maxDist = d;
            samples++;
          }
        }
      }

      const avgDist = samples > 0 ? sumDist / samples : 99;
      expect(samples).toBeGreaterThan(700);
      expect(redWeapon.disarmed).toBe(false);
      expect(avgDist).toBeLessThan(0.08);
      expect(maxDist).toBeLessThan(0.12);

      // Confirm a 1.1x single-hand impulse does NOT disarm a healthy 2H-gripped weapon, while >1.9x DOES
      redWeapon.accumulatedStress = 0;
      redRig.physiology.regions.armR.integrity = 1;
      redRig.physiology.regions.armR.fractured = false;
      redRig.physiology.regions.armL.integrity = 1;
      redRig.physiology.regions.armL.fractured = false;
      expect(redWeapon.offhandGripActive).toBe(true);
      const midHitDisarm = world.injectWeaponExternalImpulse('red', 15.5, { x: 0.6, y: 0.8, z: 0.2 });
      expect(midHitDisarm).toBe(false);
      expect(redWeapon.disarmed).toBe(false);

      const heavyHitDisarm = world.injectWeaponExternalImpulse('red', 28.5, {
        x: 0.6,
        y: 0.8,
        z: 0.2,
      });
      expect(heavyHitDisarm).toBe(true);
      expect(redWeapon.disarmed).toBe(true);

      // Reset must cleanly re-seat handL onto the offhand grip point on Frame 0
      world.reset(3799, true);
      expect(redWeapon.disarmed).toBe(false);
      const resetAnchor = getWeaponOffhandGripWorldPos(redWeapon);
      expect(resetAnchor).not.toBeNull();
      const resetDist = lenVec3(subVec3(resetAnchor!, redRig.parts.handL.translation()));
      expect(resetDist).toBeLessThan(0.05);

      world.dispose();
    }
  });

  it('Test 6 (M3.7): Weapon-Scaled Dynamic Spawn Distance prevents Frame 0-5 overlap across unarmed, sword, longsword & spear', async () => {
    const cases: Array<{
      red: 'unarmed' | 'arming_sword' | 'longsword' | 'spear';
      blue: 'unarmed' | 'arming_sword' | 'longsword' | 'spear';
      minDist: number;
      maxDist: number;
    }> = [
      { red: 'unarmed', blue: 'unarmed', minDist: 1.95, maxDist: 2.15 },
      { red: 'arming_sword', blue: 'arming_sword', minDist: 2.45, maxDist: 2.75 },
      { red: 'longsword', blue: 'longsword', minDist: 2.85, maxDist: 3.25 },
      { red: 'spear', blue: 'arming_sword', minDist: 3.8, maxDist: 4.4 },
    ];

    for (const c of cases) {
      const world = await CombatWorld.create({
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: c.red,
        blueLoadout: c.blue,
        seed: 3706,
      });

      const redPos = world.getFighterRig('red').parts.pelvis.translation();
      const bluePos = world.getFighterRig('blue').parts.pelvis.translation();
      const spawnDist = Math.hypot(bluePos.x - redPos.x, bluePos.z - redPos.z);

      expect(spawnDist).toBeGreaterThanOrEqual(c.minDist);
      expect(spawnDist).toBeLessThanOrEqual(c.maxDist);

      // Verify zero weapon-body or weapon-weapon overlap events across frames 0-5 (24 substeps)
      let earlyContacts = 0;
      for (let i = 0; i < 24; i++) {
        const events = world.stepPhysicsSubstep();
        earlyContacts += events.filter(
          (e) =>
            e.type === 'CUT' ||
            e.type === 'THRUST' ||
            e.type === 'BLUNT' ||
            e.type === 'FLAT_SLAP' ||
            e.type === 'PARRY' ||
            e.type === 'BIND',
        ).length;
      }
      expect(earlyContacts).toBe(0);

      world.dispose();
    }
  });

  it('Test 7 (M3.7): Buckler Orientation & I.33 Guard holds circular shield face toward opponent (dot > 0.7, |ny| < 0.4) at Frame 0 and 1.5s steady guard', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'sword_buckler',
        blueLoadout: 'sword_buckler',
        seed: 3707,
      },
      {
        red: new ScriptedFighterController(3707, true),
        blue: new ScriptedFighterController(3708, true),
      },
    );

    const checkBucklerFacing = (side: 'red' | 'blue') => {
      const opp: 'red' | 'blue' = side === 'red' ? 'blue' : 'red';
      const wRig = world.getWeaponRig(side);
      const selfTorso = world.getFighterRig(side).parts.chest.translation();
      const oppTorso = world.getFighterRig(opp).parts.chest.translation();
      const normal = getBucklerWorldNormal(wRig);
      expect(normal).not.toBeNull();
      const dirToOpp = normalizeVec3({
        x: oppTorso.x - selfTorso.x,
        y: 0,
        z: oppTorso.z - selfTorso.z,
      });
      const facingDot = dotVec3(normal!, dirToOpp);
      expect(facingDot).toBeGreaterThan(0.7);
      expect(Math.abs(normal!.y)).toBeLessThan(0.4);
    };

    // Frame 0 check on both fighters
    checkBucklerFacing('red');
    checkBucklerFacing('blue');

    // Steady-state 1.5s guard check (360 substeps at 240 Hz)
    for (let i = 0; i < 360; i++) {
      world.stepPhysicsSubstep();
    }
    checkBucklerFacing('red');
    checkBucklerFacing('blue');

    world.dispose();
  });
});
