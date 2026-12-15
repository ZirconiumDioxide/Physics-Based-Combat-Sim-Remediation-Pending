// Smooth continuous biomechanical ActionAdapter (14 motor outputs + 15th emergent yieldIntent)
// ZERO hardcoded martial arts macros — guards, cuts, thrusts, edge rotation, parries & surrender must emerge!

import { angleWrap, clamp } from '../sim/math';
import type { Action, Observation, WeaponPresetId } from '../sim/types';

export const ACTION_DIM = 15;
export const RL_ACTION_DIM = ACTION_DIM;
export const MOTOR_ACTION_DIM = 14;
export const YIELD_ACTION_INDEX = 14;
export const YIELD_INIT_BIAS = -1.2;

/**
 * Lee et al. (SIGGRAPH 2019) ReLU(tanh(raw)) activation for emergent surrender intent:
 * exact 0.0 when raw <= 0 (so default/negative bias yields zero surrender intent),
 * smoothly saturating toward 1.0 when raw > 0.
 */
export function computeYieldIntent(raw: number): number {
  if (!Number.isFinite(raw)) return 0;
  return Math.max(0, Math.tanh(raw));
}

export interface ActionEncodeOptions {
  facingYaw?: number;
  dt?: number;
  weaponPreset?: WeaponPresetId;
  fullBodyUnlock?: number;
}

/**
 * Inverse Action Encoder: maps a structured biomechanics `Action` (e.g. from `ScriptedFighterController`)
 * cleanly back into the exact 15D RL action space (`[-1, 1]^14` motor outputs + `yieldIntent ∈ [0, 1]`).
 * Exact analytical inverse of `ActionAdapter.decode()` (at `alpha = 0`).
 */
export function encodeFighterActionToRL(
  action: Action,
  obsOrOpts?: Observation | ActionEncodeOptions,
  dtFallback = 1 / 30,
  fullBodyUnlockFallback = 1.0,
): Float32Array {
  const out = new Float32Array(ACTION_DIM);

  const isObs = Boolean(obsOrOpts && 'proprio' in obsOrOpts);
  const obs = isObs ? (obsOrOpts as Observation) : null;
  const opts = !isObs ? (obsOrOpts as ActionEncodeOptions | undefined) : undefined;

  const curYaw = obs ? obs.proprio.facingYaw : (opts?.facingYaw ?? action.facingYaw);
  const dt = Math.max(1e-4, opts?.dt ?? dtFallback);
  const weaponPreset: WeaponPresetId =
    obs?.weaponPreset ?? opts?.weaponPreset ?? 'arming_sword';
  const unlock = clamp(opts?.fullBodyUnlock ?? fullBodyUnlockFallback, 0, 1);

  // 1. Facing turn rate & local forward/strafe velocity
  const dYaw = angleWrap(action.facingYaw - curYaw);
  const turnAction = clamp(dYaw / (2.8 * dt), -1, 1);
  out[2] = turnAction;

  // Match ActionAdapter.decode's exact facingYaw used to rotate forward/strafe into world XZ
  const effFacingYaw = angleWrap(curYaw + turnAction * 2.8 * dt);
  const sinY = Math.sin(effFacingYaw);
  const cosY = Math.cos(effFacingYaw);
  const vx = action.moveVelocityXZ.x;
  const vz = action.moveVelocityXZ.z;
  const forwardSpeed = sinY * vx + cosY * vz;
  const strafeSpeed = cosY * vx - sinY * vz;

  out[0] = clamp(forwardSpeed >= 0 ? forwardSpeed / 2.35 : forwardSpeed / 1.75, -1, 1);
  out[1] = clamp(strafeSpeed / 1.65, -1, 1);

  // 2. Pelvis height, torso lean & torso twist (scaled by fullBodyUnlock)
  const crouchScale = 0.2 + 0.8 * unlock;
  const leanScale = 0.28 + 0.72 * unlock;
  const twistScale = 0.4 + 0.6 * unlock;

  out[3] = clamp(
    (action.pelvisHeightOffset - (-0.02 - 0.04 * unlock)) / (0.14 * crouchScale),
    -1,
    1,
  );
  out[4] = clamp((action.torsoLeanPitch - 0.06) / (0.28 * leanScale), -1, 1);
  out[5] = clamp(action.torsoTwistYaw / (0.65 * twistScale), -1, 1);

  // 3. Primary weapon arm (shoulderR, elbowR, wristR)
  const shR = action.jointTargets.shoulderR?.eulerXYZ;
  out[6] = clamp(((shR?.x ?? -1.1) + 1.1) / 1.25, -1, 1);
  out[7] = clamp(((shR?.y ?? 0.1) - 0.1) / 0.72, -1, 1);
  out[8] = clamp((shR?.z ?? 0) / 0.72, -1, 1);

  const elRX = action.jointTargets.elbowR?.eulerXYZ?.x ?? -1.12;
  out[9] = clamp((elRX + 1.12) / 1.02, -1, 1);

  const wPitch = action.wristPitch ?? action.jointTargets.wristR?.eulerXYZ?.x ?? 0.18;
  const wRoll = action.wristRoll ?? action.jointTargets.wristR?.eulerXYZ?.z ?? 0;
  out[10] = clamp((wPitch - 0.18) / 0.67, -1, 1);
  out[11] = clamp(wRoll / 1.3, -1, 1);

  // 4. Secondary / off-hand arm (shoulderL, elbowL)
  const hasBuckler = weaponPreset === 'sword_buckler';
  const shL = action.jointTargets.shoulderL?.eulerXYZ;
  const elLX = action.jointTargets.elbowL?.eulerXYZ?.x;
  if (hasBuckler) {
    out[12] = clamp(((shL?.x ?? -1.32) + 1.32) / 0.65, -1, 1);
    out[13] = clamp(((elLX ?? -0.32) + 0.32) / 0.55, -1, 1);
  } else {
    out[12] = clamp(((shL?.x ?? -1.05) + 1.05) / 0.8, -1, 1);
    out[13] = clamp(((elLX ?? -1.1) + 1.1) / 0.95, -1, 1);
  }

  // 5. Emergent yieldIntent channel ∈ [0, 1]
  const y = clamp(action.yieldIntent ?? 0, 0, 1);
  out[YIELD_ACTION_INDEX] = y <= 1e-5 ? 0 : Math.min(1.0, Math.atanh(Math.min(y, 0.995)));

  return out;
}

// Continuous action indices:
//  0: forwardVel          [-1, 1] -> [-1.8, +2.4] m/s
//  1: strafeVel           [-1, 1] -> [-1.7, +1.7] m/s
//  2: turnRate            [-1, 1] -> [-2.6, +2.6] rad/s offset around opponent line
//  3: crouchOrLunge       [-1, 1] -> [-0.14, +0.06] m pelvis height offset
//  4: torsoLean           [-1, 1] -> [-0.18, +0.34] rad pitch
//  5: torsoTwist          [-1, 1] -> [-0.65, +0.65] rad yaw
//  6: shoulderPitch       [-1, 1] -> [-2.35, +0.15] rad (high overhead <-> low hanging)
//  7: shoulderYaw         [-1, 1] -> [-0.65, +0.85] rad (wide <-> cross-body)
//  8: shoulderRoll        [-1, 1] -> [-0.75, +0.75] rad (diagonal cut plane)
//  9: elbowFlex           [-1, 1] -> [-2.15, -0.08] rad (folded <-> extended thrust/cut)
// 10: wristPitch          [-1, 1] -> [-0.45, +1.35] rad (high guard <-> horizontal point)
// 11: wristRoll           [-1, 1] -> [-1.45, +1.45] rad (true edge vs flat rotation!)
// 12: offhandExtension    [-1, 1] -> [-1.85, -0.25] rad shoulderL pitch + elbow extension
// 13: offhandStrikeBrace  [-1, 1] -> lateral/extension control for boxing jabs & buckler guards
// 14: yieldIntent         raw -> Math.max(0, Math.tanh(raw)) in [0, 1] (emergent physical surrender)

export class ActionAdapter {
  public readonly dim = ACTION_DIM;
  public alpha: number;
  /** Progressive DoF unlocking [0.0 -> 1.0]: scales lower-body crouch/lunge & torso athleticism. */
  public fullBodyUnlock: number;
  private smoothed = new Float32Array(MOTOR_ACTION_DIM);
  private prevSmoothed = new Float32Array(MOTOR_ACTION_DIM);
  private initialized = false;
  public lastActionEnergy = 0;
  public lastYieldIntent = 0;

  constructor(smoothingAlpha = 0.65, fullBodyUnlock = 1.0) {
    this.alpha = clamp(smoothingAlpha, 0, 0.92);
    this.fullBodyUnlock = clamp(fullBodyUnlock, 0, 1);
  }

  public setFullBodyUnlock(unlock: number): void {
    this.fullBodyUnlock = clamp(unlock, 0, 1);
  }

  public reset(): void {
    this.smoothed.fill(0);
    this.prevSmoothed.fill(0);
    this.initialized = false;
    this.lastActionEnergy = 0;
    this.lastYieldIntent = 0;
  }

  public getSmoothedSnapshot(): Float32Array {
    return this.smoothed;
  }

  /**
   * Apply autoregressive smoothing a_hat_t = (1 - alpha) * a_t + alpha * a_hat_{t-1}
   * on the 14 biomechanical motor DoFs and ReLU(tanh) on the 15th emergent yieldIntent channel.
   */
  public decode(rawActions: Float32Array | number[], obs: Observation, dt: number): Action {
    const a = this.alpha;
    const oneMinusA = 1 - a;

    let energySum = 0;
    let deltaSum = 0;

    for (let i = 0; i < MOTOR_ACTION_DIM; i++) {
      const clamped = clamp(Number.isFinite(rawActions[i]) ? rawActions[i] : 0, -1, 1);
      this.prevSmoothed[i] = this.smoothed[i];
      if (!this.initialized) {
        this.smoothed[i] = clamped;
      } else {
        this.smoothed[i] = oneMinusA * clamped + a * this.smoothed[i];
      }
      const s = this.smoothed[i];
      const ds = s - this.prevSmoothed[i];
      energySum += s * s;
      deltaSum += ds * ds;
    }
    this.initialized = true;
    // Smoothness + torque energy metric for Won et al. style -r_energy penalty
    this.lastActionEnergy = energySum / MOTOR_ACTION_DIM + deltaSum * 2.5;

    const rawYield =
      rawActions.length > YIELD_ACTION_INDEX && Number.isFinite(rawActions[YIELD_ACTION_INDEX])
        ? rawActions[YIELD_ACTION_INDEX]
        : 0;
    const yieldIntent = computeYieldIntent(rawYield);
    this.lastYieldIntent = yieldIntent;

    const s = this.smoothed;
    const unlock = clamp(this.fullBodyUnlock, 0, 1);

    // 1. Locomotion & facing (centered gently around current yaw with continuous turnRate)
    const curYaw = obs.proprio.facingYaw;
    const facingYaw = angleWrap(curYaw + s[2] * 2.8 * dt);
    const sinY = Math.sin(facingYaw);
    const cosY = Math.cos(facingYaw);

    const forwardSpeed = s[0] >= 0 ? s[0] * 2.35 : s[0] * 1.75;
    const strafeSpeed = s[1] * 1.65;

    // Forward = (+sinY, +cosY), Left = (+cosY, -sinY)
    const vx = sinY * forwardSpeed + cosY * strafeSpeed;
    const vz = cosY * forwardSpeed - sinY * strafeSpeed;

    // Progressive DoF Unlock (Heess et al. 2017): smoothly scales crouch/lunge depth & torso lean/twist
    const crouchScale = 0.2 + 0.8 * unlock;
    const leanScale = 0.28 + 0.72 * unlock;
    const twistScale = 0.4 + 0.6 * unlock;
    const pelvisHeightOffset = -0.02 - 0.04 * unlock + s[3] * (0.14 * crouchScale);
    const torsoLeanPitch = 0.06 + s[4] * (0.28 * leanScale);
    const torsoTwistYaw = s[5] * (0.65 * twistScale);

    // 2. Continuous primary arm & weapon orientation (NO discrete guard/attack macros)
    const shoulderPitch = -1.1 + s[6] * 1.25; // [-2.35, +0.15]
    const shoulderYaw = 0.1 + s[7] * 0.72; // [-0.62, +0.82]
    const shoulderRoll = s[8] * 0.72; // [-0.72, +0.72]
    const elbowFlex = -1.12 + s[9] * 1.02; // [-2.14, -0.10]
    const wristPitch = clamp(0.18 + s[10] * 0.67, -0.85, 0.85); // [-0.85, +0.85]
    const wristRoll = clamp(s[11] * 1.3, -1.3, 1.3); // [-1.3, +1.3] controls true edge vs flat!

    // 3. Continuous secondary / off-hand arm control (boxing jab, buckler guard, balance)
    const hasBuckler = obs.weaponPreset === 'sword_buckler';
    const offShoulderPitch = hasBuckler ? -1.32 + s[12] * 0.65 : -1.05 + s[12] * 0.8;
    const offShoulderYaw = hasBuckler ? -0.22 + s[13] * 0.45 : -0.15 + s[13] * 0.55;
    const offShoulderRoll = hasBuckler ? 0.08 - s[13] * 0.22 : 0.18 - s[13] * 0.28;
    const offElbowFlex = hasBuckler
      ? clamp(-0.32 + s[13] * 0.55, -1.65, -0.08)
      : -1.1 + s[13] * 0.95; // [-2.05, -0.15]

    // Infer whether limb velocity is high purely for telemetry display (NOT affecting physics)
    const armDelta =
      Math.abs(s[6] - this.prevSmoothed[6]) +
      Math.abs(s[9] - this.prevSmoothed[9]) +
      Math.abs(s[13] - this.prevSmoothed[13]);
    const isAttacking = yieldIntent <= 0.72 && armDelta > 0.085;

    return {
      moveVelocityXZ: { x: vx, y: 0, z: vz },
      facingYaw,
      pelvisHeightOffset,
      torsoLeanPitch,
      torsoTwistYaw,
      jointTargets: {
        shoulderR: {
          eulerXYZ: { x: shoulderPitch, y: shoulderYaw, z: shoulderRoll },
          stiffness: 240,
          damping: 13,
        },
        elbowR: {
          eulerXYZ: { x: elbowFlex, y: 0, z: 0 },
          stiffness: 175,
          damping: 10,
        },
        wristR: {
          eulerXYZ: { x: wristPitch, y: 0, z: wristRoll },
          stiffness: 135,
          damping: 8,
        },
        shoulderL: {
          eulerXYZ: { x: offShoulderPitch, y: offShoulderYaw, z: offShoulderRoll },
          stiffness: 190,
          damping: 11,
        },
        elbowL: {
          eulerXYZ: { x: offElbowFlex, y: 0, z: 0 },
          stiffness: 150,
          damping: 9,
        },
        wristL: {
          eulerXYZ: hasBuckler ? { x: 0.04, y: 0.16, z: 0 } : { x: 0.1, y: 0, z: 0 },
          stiffness: hasBuckler ? 95 : 75,
          damping: 6,
        },
      },
      wristPitch,
      wristRoll,
      yieldIntent,
      intentLabel: yieldIntent > 0.72 ? 'Yielding' : 'Neural Policy',
      isAttacking,
      attackPhase: isAttacking ? 'active' : 'idle',
      guardPose: 'pflug',
    };
  }
}
