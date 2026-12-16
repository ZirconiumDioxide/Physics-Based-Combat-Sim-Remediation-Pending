// Smooth continuous anatomically symmetric 22D biomechanical ActionAdapter
// (21 symmetric motor outputs + 22nd emergent yieldIntent)
// ZERO hardcoded stiffness/damping overrides, ZERO preset-specific pose hacks, ZERO martial arts macros!

import { angleWrap, clamp } from '../sim/math';
import type { Action, Observation, WeaponPresetId } from '../sim/types';

export const ACTION_DIM = 22;
export const RL_ACTION_DIM = ACTION_DIM;
export const RAW_ACTION_DIM = ACTION_DIM;
export const MOTOR_ACTION_DIM = 21;
export const YIELD_ACTION_INDEX = 21;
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

/**
 * Remaps legacy 14D/15D action channel indices into the symmetric 22D layout
 * for seamless backward-compatible checkpoint upgrading.
 */
export function mapLegacyActionIndex(oldIdx: number, oldActionDim: number): number {
  if (oldActionDim >= ACTION_DIM || oldIdx < 0) return oldIdx;
  if (oldActionDim <= 15) {
    if (oldIdx <= 5) return oldIdx; // 0..5 locomotion & core pitch/twist preserved
    if (oldIdx <= 11) return oldIdx + 2; // 6..11 (R shoulder/elbow/wrist) -> 8..13
    if (oldIdx === 12) return 15; // old shoulderL pitch -> 15
    if (oldIdx === 13) return 18; // old elbowL flex -> 18
    if (oldIdx === 14) return YIELD_ACTION_INDEX; // old 15th yieldIntent -> 21
  }
  return oldIdx;
}

export interface ActionEncodeOptions {
  facingYaw?: number;
  dt?: number;
  weaponPreset?: WeaponPresetId;
  fullBodyUnlock?: number;
}

/**
 * Inverse Action Encoder: maps a structured biomechanics `Action` cleanly back into the
 * symmetric 22D RL action space (`[-1, 1]^21` motor outputs + `yieldIntent ∈ [0, 1]`).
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
  const unlock = clamp(opts?.fullBodyUnlock ?? fullBodyUnlockFallback, 0, 1);

  // 0..2: Facing turn rate & local forward/strafe velocity
  const dYaw = angleWrap(action.facingYaw - curYaw);
  const turnAction = clamp(dYaw / (2.8 * dt), -1, 1);
  out[2] = turnAction;

  const effFacingYaw = angleWrap(curYaw + turnAction * 2.8 * dt);
  const sinY = Math.sin(effFacingYaw);
  const cosY = Math.cos(effFacingYaw);
  const vx = action.moveVelocityXZ.x;
  const vz = action.moveVelocityXZ.z;
  const forwardSpeed = sinY * vx + cosY * vz;
  const strafeSpeed = cosY * vx - sinY * vz;

  out[0] = clamp(forwardSpeed >= 0 ? forwardSpeed / 2.35 : forwardSpeed / 1.75, -1, 1);
  out[1] = clamp(strafeSpeed / 1.65, -1, 1);

  // 3..6: Pelvis height, torso lean, torso twist, torso lateral bend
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
  out[6] = clamp((action.torsoLateralBend ?? 0) / (0.42 * twistScale), -1, 1);

  // 7..13: Right arm + clavicle chain (7D)
  const clavR = action.jointTargets.clavicleR?.eulerXYZ;
  out[7] = clamp(((clavR?.y ?? 0.05) - 0.05) / 0.2, -1, 1);

  const shR = action.jointTargets.shoulderR?.eulerXYZ;
  out[8] = clamp(((shR?.x ?? -1.1) + 1.1) / 1.25, -1, 1);
  out[9] = clamp(((shR?.y ?? 0.1) - 0.1) / 0.72, -1, 1);
  out[10] = clamp((shR?.z ?? 0) / 0.72, -1, 1);

  const elRX = action.jointTargets.elbowR?.eulerXYZ?.x ?? -1.12;
  out[11] = clamp((elRX + 1.12) / 1.02, -1, 1);

  const wRPitch = action.jointTargets.wristR?.eulerXYZ?.x ?? action.wristPitch ?? 0.18;
  const wRRoll = action.jointTargets.wristR?.eulerXYZ?.z ?? action.wristRoll ?? 0;
  out[12] = clamp((wRPitch - 0.18) / 0.67, -1, 1);
  out[13] = clamp(wRRoll / 1.3, -1, 1);

  // 14..20: Left arm + clavicle chain (7D — exact bilateral mirror of Right arm)
  const clavL = action.jointTargets.clavicleL?.eulerXYZ;
  out[14] = clamp((-(clavL?.y ?? -0.05) - 0.05) / 0.2, -1, 1);

  const shL = action.jointTargets.shoulderL?.eulerXYZ;
  out[15] = clamp(((shL?.x ?? -1.1) + 1.1) / 1.25, -1, 1);
  out[16] = clamp((-(shL?.y ?? -0.1) - 0.1) / 0.72, -1, 1);
  out[17] = clamp(-(shL?.z ?? 0) / 0.72, -1, 1);

  const elLX = action.jointTargets.elbowL?.eulerXYZ?.x ?? -1.12;
  out[18] = clamp((elLX + 1.12) / 1.02, -1, 1);

  const wLPitch = action.jointTargets.wristL?.eulerXYZ?.x ?? 0.18;
  const wLRoll = action.jointTargets.wristL?.eulerXYZ?.z ?? 0;
  out[19] = clamp((wLPitch - 0.18) / 0.67, -1, 1);
  out[20] = clamp(-wLRoll / 1.3, -1, 1);

  // 21: Emergent yieldIntent channel ∈ [0, 1]
  const y = clamp(action.yieldIntent ?? 0, 0, 1);
  out[YIELD_ACTION_INDEX] = y <= 1e-5 ? 0 : Math.min(1.0, Math.atanh(Math.min(y, 0.995)));

  return out;
}

// Symmetric 22D Continuous Action Indices:
//   0: forwardVel        [-1, 1] -> [-1.75, +2.35] m/s
//   1: strafeVel         [-1, 1] -> [-1.65, +1.65] m/s
//   2: turnRate          [-1, 1] -> [-2.8, +2.8] rad/s
//   3: pelvisHeight      [-1, 1] -> pelvis height offset
//   4: torsoLeanPitch    [-1, 1] -> forward/back pitch
//   5: torsoTwistYaw     [-1, 1] -> axial twist
//   6: torsoLateralBend  [-1, 1] -> lateral slip & evade bend
//   7: clavicleRDrive    [-1, 1] -> R shoulder-girdle protraction/elevation
//   8: shoulderRPitch    [-1, 1] -> [-2.35, +0.15] rad
//   9: shoulderRYaw      [-1, 1] -> [-0.62, +0.82] rad (+ = cross-body inward)
//  10: shoulderRRoll     [-1, 1] -> [-0.72, +0.72] rad
//  11: elbowRFlex        [-1, 1] -> [-2.14, -0.10] rad
//  12: wristRPitch       [-1, 1] -> [-0.49, +0.85] rad
//  13: wristRRoll        [-1, 1] -> [-1.30, +1.30] rad
//  14: clavicleLDrive    [-1, 1] -> L shoulder-girdle mirror
//  15: shoulderLPitch    [-1, 1] -> [-2.35, +0.15] rad
//  16: shoulderLYaw      [-1, 1] -> [+0.62, -0.82] rad (+ = cross-body inward mirror)
//  17: shoulderLRoll     [-1, 1] -> [+0.72, -0.72] rad (mirror)
//  18: elbowLFlex        [-1, 1] -> [-2.14, -0.10] rad
//  19: wristLPitch       [-1, 1] -> [-0.49, +0.85] rad
//  20: wristLRoll        [-1, 1] -> [+1.30, -1.30] rad (mirror)
//  21: yieldIntent       raw -> Math.max(0, Math.tanh(raw)) in [0, 1]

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
   * on the 21 symmetric biomechanical motor DoFs and ReLU(tanh) on the 22nd yieldIntent channel.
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
    this.lastActionEnergy = energySum / MOTOR_ACTION_DIM + deltaSum * 2.5;

    const rawYield =
      rawActions.length > YIELD_ACTION_INDEX && Number.isFinite(rawActions[YIELD_ACTION_INDEX])
        ? rawActions[YIELD_ACTION_INDEX]
        : 0;
    const yieldIntent = computeYieldIntent(rawYield);
    this.lastYieldIntent = yieldIntent;

    const s = this.smoothed;
    const unlock = clamp(this.fullBodyUnlock, 0, 1);

    // 1. Locomotion & Core (7D)
    const curYaw = obs.proprio.facingYaw;
    const facingYaw = angleWrap(curYaw + s[2] * 2.8 * dt);
    const sinY = Math.sin(facingYaw);
    const cosY = Math.cos(facingYaw);

    const forwardSpeed = s[0] >= 0 ? s[0] * 2.35 : s[0] * 1.75;
    const strafeSpeed = s[1] * 1.65;
    const vx = sinY * forwardSpeed + cosY * strafeSpeed;
    const vz = cosY * forwardSpeed - sinY * strafeSpeed;

    const crouchScale = 0.2 + 0.8 * unlock;
    const leanScale = 0.28 + 0.72 * unlock;
    const twistScale = 0.4 + 0.6 * unlock;
    const pelvisHeightOffset = -0.02 - 0.04 * unlock + s[3] * (0.14 * crouchScale);
    const torsoLeanPitch = 0.06 + s[4] * (0.28 * leanScale);
    const torsoTwistYaw = s[5] * (0.65 * twistScale);
    const torsoLateralBend = s[6] * (0.42 * twistScale);

    // 2. Right Arm + Clavicle (7D) — zero stiffness/damping overrides
    const clavRY = clamp(0.05 + s[7] * 0.2, -0.15, 0.25);
    const clavRZ = clamp(-0.1 - s[7] * 0.12, -0.22, 0.02);
    const shoulderRPitch = -1.1 + s[8] * 1.25;
    const shoulderRYaw = 0.1 + s[9] * 0.72;
    const shoulderRRoll = s[10] * 0.72;
    const elbowRFlex = -1.12 + s[11] * 1.02;
    const wristRPitch = clamp(0.18 + s[12] * 0.67, -0.85, 0.85);
    const wristRRoll = clamp(s[13] * 1.3, -1.3, 1.3);

    // 3. Left Arm + Clavicle (7D) — exact anatomical mirror of Right Arm
    const clavLY = clamp(-0.05 - s[14] * 0.2, -0.25, 0.15);
    const clavLZ = clamp(0.1 + s[14] * 0.12, -0.02, 0.22);
    const shoulderLPitch = -1.1 + s[15] * 1.25;
    const shoulderLYaw = -0.1 - s[16] * 0.72;
    const shoulderLRoll = -s[17] * 0.72;
    const elbowLFlex = -1.12 + s[18] * 1.02;
    const wristLPitch = clamp(0.18 + s[19] * 0.67, -0.85, 0.85);
    const wristLRoll = clamp(-s[20] * 1.3, -1.3, 1.3);

    const armDelta =
      Math.abs(s[8] - this.prevSmoothed[8]) +
      Math.abs(s[11] - this.prevSmoothed[11]) +
      Math.abs(s[15] - this.prevSmoothed[15]) +
      Math.abs(s[18] - this.prevSmoothed[18]);
    const isAttacking = yieldIntent <= 0.72 && armDelta * 0.85 > 0.085;

    return {
      moveVelocityXZ: { x: vx, y: 0, z: vz },
      facingYaw,
      pelvisHeightOffset,
      torsoLeanPitch,
      torsoTwistYaw,
      torsoLateralBend,
      jointTargets: {
        clavicleR: { eulerXYZ: { x: 0, y: clavRY, z: clavRZ } },
        shoulderR: { eulerXYZ: { x: shoulderRPitch, y: shoulderRYaw, z: shoulderRRoll } },
        elbowR: { eulerXYZ: { x: elbowRFlex, y: 0, z: 0 } },
        wristR: { eulerXYZ: { x: wristRPitch, y: 0, z: wristRRoll } },
        clavicleL: { eulerXYZ: { x: 0, y: clavLY, z: clavLZ } },
        shoulderL: { eulerXYZ: { x: shoulderLPitch, y: shoulderLYaw, z: shoulderLRoll } },
        elbowL: { eulerXYZ: { x: elbowLFlex, y: 0, z: 0 } },
        wristL: { eulerXYZ: { x: wristLPitch, y: 0, z: wristLRoll } },
      },
      wristPitch: wristRPitch,
      wristRoll: wristRRoll,
      yieldIntent,
      intentLabel: yieldIntent > 0.72 ? 'Yielding' : 'Neural Policy',
      isAttacking,
      attackPhase: isAttacking ? 'active' : 'idle',
      guardPose: 'pflug',
    };
  }
}
