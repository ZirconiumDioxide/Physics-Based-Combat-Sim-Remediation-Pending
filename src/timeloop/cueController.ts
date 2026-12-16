// Milestone 4.6: Dual-Mode Time-Loop Protagonist Controller
// Supports bit-exact prefix-lock replay (t < plan.lockTime), smooth raised-cosine
// TimelineCue blending, low-frequency latent bias splines, diegetic mental strain,
// action tape recording, and AdA multi-loop EpisodicMemory trial persistence.
// 100% headless TypeScript (zero React/DOM/Three.js imports)

import {
  ACTION_DIM,
  ActionAdapter,
  encodeFighterActionToRL,
  MOTOR_ACTION_DIM,
  YIELD_ACTION_INDEX,
} from '../rl/actionAdapter';
import { RL2PolicyController } from '../rl/v2/policyController';
import { angleWrap, clamp } from '../sim/math';
import type {
  Action,
  AgentController,
  ConflictLevelId,
  Observation,
} from '../sim/types';
import {
  LATENT_BIAS_KNOT_COUNT,
  LATENT_BIAS_KNOT_DIMS,
  LATENT_BIAS_TOTAL_LEN,
  type TimelineCue,
  type TimelinePlan,
} from './types';

/**
 * Smooth C1-continuous raised-cosine envelope in [0, 1].
 * Strictly 0 outside [startTime, startTime + duration], with smooth cosine
 * ramp-in and ramp-out so cues never produce harsh instantaneous snaps.
 */
export function evaluateRaisedCosineEnvelope(
  t: number,
  startTime: number,
  duration: number,
  rampFraction = 0.25,
): number {
  if (!Number.isFinite(t) || !Number.isFinite(startTime) || duration <= 1e-6) {
    return 0;
  }
  const endTime = startTime + duration;
  if (t <= startTime || t >= endTime) return 0;

  const ramp = Math.min(duration * 0.5, Math.max(0.06, duration * clamp(rampFraction, 0.05, 0.5)));
  const elapsed = t - startTime;
  const remaining = endTime - t;

  if (elapsed < ramp) {
    const u = elapsed / ramp;
    return 0.5 * (1 - Math.cos(Math.PI * u));
  }
  if (remaining < ramp) {
    const u = remaining / ramp;
    return 0.5 * (1 - Math.cos(Math.PI * u));
  }
  return 1.0;
}

/**
 * Smoothly interpolates 8 low-frequency latent bias knots (each 6D) across
 * [lockTime, maxDuration] using cosine interpolation plus a smooth 0.15s entry
 * ramp right after lockTime so transitions at t === lockTime are continuous.
 */
export function sampleLatentBiasSpline(
  knots: Float32Array | undefined,
  t: number,
  lockTime: number,
  maxDuration: number,
  out6: Float32Array,
): boolean {
  out6.fill(0);
  if (!knots || knots.length < LATENT_BIAS_TOTAL_LEN) return false;
  if (t < lockTime) return false;

  const span = Math.max(0.25, maxDuration - lockTime);
  const normT = clamp((t - lockTime) / span, 0, 1);
  const scaled = normT * (LATENT_BIAS_KNOT_COUNT - 1);
  const idx0 = Math.min(LATENT_BIAS_KNOT_COUNT - 2, Math.floor(scaled));
  const idx1 = idx0 + 1;
  const frac = scaled - idx0;
  const smoothFrac = 0.5 * (1 - Math.cos(Math.PI * frac));

  // Smooth entry ramp over first 0.15s after lockTime to eliminate discontinuity
  const entryFade =
    lockTime > 0
      ? clamp((t - lockTime) / 0.15, 0, 1)
      : 1.0;
  const smoothEntry = 0.5 * (1 - Math.cos(Math.PI * entryFade));

  const base0 = idx0 * LATENT_BIAS_KNOT_DIMS;
  const base1 = idx1 * LATENT_BIAS_KNOT_DIMS;
  for (let d = 0; d < LATENT_BIAS_KNOT_DIMS; d++) {
    const v0 = Number.isFinite(knots[base0 + d]) ? knots[base0 + d] : 0;
    const v1 = Number.isFinite(knots[base1 + d]) ? knots[base1 + d] : 0;
    out6[d] = (v0 + (v1 - v0) * smoothFrac) * smoothEntry;
  }
  return true;
}

function computeTargetTurnBias(
  obs: Observation,
  targetIndex: number | undefined,
): number {
  const coPlayers = obs.coPlayers ?? obs.entities.coPlayers;
  if (!coPlayers || coPlayers.length === 0) return 0;

  let chosen =
    targetIndex !== undefined &&
    targetIndex >= 0 &&
    targetIndex < coPlayers.length &&
    coPlayers[targetIndex].alive
      ? coPlayers[targetIndex]
      : undefined;

  if (!chosen) {
    // Pick nearest alive enemy
    let bestDistSq = Infinity;
    for (const cp of coPlayers) {
      if (cp.isAlly || !cp.alive) continue;
      const d2 = cp.relPos.x * cp.relPos.x + cp.relPos.z * cp.relPos.z;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        chosen = cp;
      }
    }
  }
  if (!chosen) return 0;

  // Heading-local angle: relPos.z is forward, relPos.x is left (+cosY, -sinY)
  // Positive turn rate increases facingYaw (turns toward +X in local frame)
  const relAngle = Math.atan2(chosen.relPos.x, Math.max(0.05, chosen.relPos.z));
  return clamp(angleWrap(relAngle) * 1.4, -1, 1);
}

export interface TimeLoopControllerOptions {
  plan: TimelinePlan;
  mentalStrain?: number;
  enableMentalStrain?: boolean;
  /** When true, cues are applied; can be toggled off on Loops 2..k in AdA Loop-1 prompt mode */
  cuesEnabled?: boolean;
  /** When true and baseController is RL2PolicyController, reset() calls resetMemory('trial') */
  preserveEpisodicMemoryOnReset?: boolean;
  name?: string;
}

/**
 * Dual-Mode Time-Loop Protagonist Controller wrapping any base AgentController
 * (RL2PolicyController with EpisodicMemory OR ScriptedFighterController).
 */
export class TimeLoopController implements AgentController {
  public readonly name: string;
  public readonly baseController: AgentController;

  private plan: TimelinePlan;
  private outputAdapter: ActionAdapter;
  private mentalStrain: number;
  private enableMentalStrain: boolean;
  private cuesEnabled: boolean;
  private preserveEpisodicMemoryOnReset: boolean;

  private stepIndex = 0;
  private resetArmed = true;
  private actionTape: Float32Array[] = [];
  private biasScratch = new Float32Array(LATENT_BIAS_KNOT_DIMS);
  private lastConflictOverride: ConflictLevelId | null = null;

  constructor(
    baseController: AgentController,
    options: TimeLoopControllerOptions,
  ) {
    this.baseController = baseController;
    this.name = options.name ?? `TimeLoop(${baseController.name})`;
    this.plan = options.plan;
    // Zero extra lag on top of base controller; guarantees analytical inverse fidelity
    // and bit-exact prefix replay through the identical decode path.
    this.outputAdapter = new ActionAdapter(0.0, 1.0);
    this.mentalStrain = clamp(options.mentalStrain ?? 0, 0, 1);
    this.enableMentalStrain = options.enableMentalStrain ?? false;
    this.cuesEnabled = options.cuesEnabled ?? true;
    this.preserveEpisodicMemoryOnReset =
      options.preserveEpisodicMemoryOnReset ?? false;
  }

  public setPlan(plan: TimelinePlan): void {
    this.plan = plan;
  }

  public getPlan(): TimelinePlan {
    return this.plan;
  }

  public setMentalStrain(strain: number, enabled?: boolean): void {
    this.mentalStrain = clamp(strain, 0, 1);
    if (enabled !== undefined) {
      this.enableMentalStrain = enabled;
    }
  }

  public setCuesEnabled(enabled: boolean): void {
    this.cuesEnabled = enabled;
  }

  public setPreserveEpisodicMemoryOnReset(preserve: boolean): void {
    this.preserveEpisodicMemoryOnReset = preserve;
  }

  public getActionTape(): Float32Array[] {
    return this.actionTape.map((v) => new Float32Array(v));
  }

  public getStepIndex(): number {
    return this.stepIndex;
  }

  /**
   * Returns any currently active temporary ConflictLevelId override from a
   * CONFLICT_SHIFT cue at timestamp `t`, or null when none is active.
   */
  public getActiveConflictOverride(t: number): ConflictLevelId | null {
    if (!this.cuesEnabled || t < this.plan.lockTime - 1e-6) return null;
    let bestWeight = 0;
    let chosen: ConflictLevelId | null = null;
    for (const cue of this.plan.cues) {
      if (cue.type !== 'CONFLICT_SHIFT' || !cue.conflictOverride) continue;
      const w =
        evaluateRaisedCosineEnvelope(t, cue.startTime, cue.duration) *
        clamp(cue.intensity, 0, 1);
      if (w > bestWeight) {
        bestWeight = w;
        chosen = cue.conflictOverride;
      }
    }
    return bestWeight > 0.15 ? chosen : null;
  }

  public getLastConflictOverride(): ConflictLevelId | null {
    return this.lastConflictOverride;
  }

  /**
   * Called by CombatWorld.reset(). Preserves EpisodicMemory across trials when
   * `preserveEpisodicMemoryOnReset` is active (AdA multi-loop adaptation).
   */
  public reset(): void {
    if (this.resetArmed) {
      if (
        this.preserveEpisodicMemoryOnReset &&
        this.baseController instanceof RL2PolicyController
      ) {
        this.baseController.resetMemory('trial');
      } else {
        this.baseController.reset();
      }
      this.resetArmed = false;
    }
    this.outputAdapter.reset();
    this.stepIndex = 0;
    this.actionTape = [];
    this.lastConflictOverride = null;
  }

  /**
   * Hard episode reset: wipes EpisodicMemory completely when starting a new
   * encounter or new AdA sequence.
   */
  public resetEpisode(): void {
    if (this.baseController instanceof RL2PolicyController) {
      this.baseController.resetMemory('episode');
    } else {
      this.baseController.reset();
    }
    this.resetArmed = false;
    this.outputAdapter.reset();
    this.stepIndex = 0;
    this.actionTape = [];
    this.lastConflictOverride = null;
  }

  public decide(obs: Observation, dt: number): Action {
    this.resetArmed = true;
    const t = obs.timestamp;
    const stepIdx = this.stepIndex;

    // 1. ALWAYS step the base controller forward even during locked prefix playback
    //    so GRU hidden state + EpisodicMemory (or scripted attack timers) are seamlessly
    //    warmed up at the exact boundary t === plan.lockTime.
    const baseAction = this.baseController.decide(obs, dt);

    const prefix = this.plan.lockedPrefixActions;
    const isPrefixLocked = Boolean(
      prefix &&
        this.plan.lockTime > 0 &&
        t < this.plan.lockTime - 1e-6 &&
        stepIdx < prefix.length,
    );

    let finalVec: Float32Array;
    let activeCueLabel: string | null = null;
    this.lastConflictOverride = null;

    if (isPrefixLocked && prefix) {
      // Bit-exact prefix replay: bypass cues, latent bias knots, and mental strain
      finalVec = new Float32Array(ACTION_DIM);
      const src = prefix[stepIdx];
      const copyLen = Math.min(ACTION_DIM, src.length);
      for (let i = 0; i < copyLen; i++) {
        finalVec[i] = src[i];
      }
      activeCueLabel = 'Prefix Lock';
    } else {
      // 2. Encode base action into canonical 22D continuous space
      finalVec = encodeFighterActionToRL(baseAction, obs, dt, 1.0);

      // 3. Smoothly blend active TimelineCues via raised-cosine envelopes
      if (this.cuesEnabled && this.plan.cues.length > 0) {
        let strongestCueWeight = 0;
        for (const cue of this.plan.cues) {
          const env = evaluateRaisedCosineEnvelope(t, cue.startTime, cue.duration);
          const w = env * clamp(cue.intensity, 0, 1);
          if (w <= 1e-5) continue;

          if (w > strongestCueWeight) {
            strongestCueWeight = w;
            activeCueLabel = cue.type;
          }
          this.applyCueToVector(finalVec, cue, w, t, obs);
        }
      }

      // 4. Apply low-frequency smooth latent bias spline over [lockTime, maxDuration]
      if (
        sampleLatentBiasSpline(
          this.plan.latentBiasKnots,
          t,
          this.plan.lockTime,
          this.plan.maxDuration,
          this.biasScratch,
        )
      ) {
        const b = this.biasScratch;
        // [0: forward, 1: strafe, 2: crouch, 3: attack, 4: guard, 5: expertShift]
        finalVec[0] += b[0] * 0.55;
        finalVec[1] += b[1] * 0.65;
        finalVec[2] += b[5] * 0.35;
        finalVec[3] += b[2] * 0.45;
        finalVec[4] += b[3] * 0.25 - b[4] * 0.15;
        finalVec[5] += b[3] * 0.35;
        finalVec[8] += b[3] * 0.4 - b[4] * 0.35;
        finalVec[11] += b[3] * 0.45 - b[4] * 0.25;
        finalVec[12] += b[3] * 0.25 + b[5] * 0.2;
        finalVec[15] += b[4] * 0.35;
      }

      // 5. Apply deterministic Diegetic Mental Strain (subtle tremor/hesitation after 10+ deaths)
      if (this.enableMentalStrain && this.mentalStrain > 0) {
        const s = this.mentalStrain;
        const phase = (this.plan.seed % 997) * 0.17 + t * 19.3;
        const tremorA = Math.sin(phase) * 0.12 * s;
        const tremorB = Math.cos(phase * 1.37 + 1.1) * 0.14 * s;
        // Slight guard/wrist tremor & micro-hesitation under severe mental strain
        finalVec[8] += tremorA * 0.65;
        finalVec[12] += tremorA;
        finalVec[13] += tremorB;
        finalVec[0] *= 1 - 0.12 * s;
      }

      // 6. Clamp to valid 22D domain
      for (let i = 0; i < MOTOR_ACTION_DIM; i++) {
        finalVec[i] = clamp(Number.isFinite(finalVec[i]) ? finalVec[i] : 0, -1, 1);
      }
      finalVec[YIELD_ACTION_INDEX] = clamp(
        Number.isFinite(finalVec[YIELD_ACTION_INDEX]) ? finalVec[YIELD_ACTION_INDEX] : 0,
        -1.5,
        1.5,
      );
    }

    // 7. Record executed 22D vector verbatim into the action tape
    this.actionTape.push(new Float32Array(finalVec));
    this.stepIndex += 1;

    // 8. Decode through the single canonical ActionAdapter
    const decoded = this.outputAdapter.decode(finalVec, obs, dt);
    decoded.intentLabel = activeCueLabel ?? baseAction.intentLabel;
    return decoded;
  }

  private applyCueToVector(
    vec: Float32Array,
    cue: TimelineCue,
    w: number,
    t: number,
    obs: Observation,
  ): void {
    const progress = clamp((t - cue.startTime) / Math.max(1e-4, cue.duration), 0, 1);
    const lerpToward = (idx: number, target: number, blend: number) => {
      vec[idx] = vec[idx] * (1 - blend) + target * blend;
    };

    switch (cue.type) {
      case 'SIDESTEP_LEFT': {
        lerpToward(1, 0.95, 0.88 * w);
        lerpToward(0, 0.12, 0.35 * w);
        lerpToward(5, -0.22, 0.4 * w);
        lerpToward(6, 0.22, 0.4 * w);
        break;
      }
      case 'SIDESTEP_RIGHT': {
        lerpToward(1, -0.95, 0.88 * w);
        lerpToward(0, 0.12, 0.35 * w);
        lerpToward(5, 0.22, 0.4 * w);
        lerpToward(6, -0.22, 0.4 * w);
        break;
      }
      case 'DUCK_EVADE': {
        // Low crouch + slight back/angled slip + protective tucked guard
        lerpToward(3, -0.96, 0.92 * w);
        lerpToward(4, 0.58, 0.75 * w);
        lerpToward(0, -0.42, 0.55 * w);
        lerpToward(1, 0.35, 0.4 * w);
        lerpToward(6, 0.2, 0.35 * w);
        lerpToward(8, -0.55, 0.6 * w);
        lerpToward(11, -0.65, 0.6 * w);
        break;
      }
      case 'FEINT_BAIT': {
        // First half: quick step-in & raised threat; second half: crisp pull-back & angle shift
        if (progress < 0.48) {
          lerpToward(0, 0.72, 0.8 * w);
          lerpToward(8, -0.72, 0.8 * w);
          lerpToward(11, 0.38, 0.65 * w);
        } else {
          lerpToward(0, -0.78, 0.85 * w);
          lerpToward(1, 0.62, 0.7 * w);
          lerpToward(8, -0.22, 0.6 * w);
          lerpToward(11, -0.45, 0.6 * w);
        }
        break;
      }
      case 'COMMIT_STRIKE': {
        const turnBias = computeTargetTurnBias(obs, cue.targetIndex);
        lerpToward(2, turnBias, 0.7 * w);
        lerpToward(0, 0.92, 0.85 * w);
        lerpToward(4, 0.52, 0.65 * w);
        lerpToward(5, 0.58, 0.7 * w);
        // Windup in first 30%, explosive cut/thrust extension in remainder
        if (progress < 0.3) {
          lerpToward(8, -0.78, 0.85 * w);
          lerpToward(11, -0.15, 0.6 * w);
        } else {
          lerpToward(7, 0.45, 0.6 * w);
          lerpToward(8, 0.55, 0.88 * w);
          lerpToward(11, 0.92, 0.88 * w);
          lerpToward(12, 0.48, 0.7 * w);
          lerpToward(13, 0.08, 0.6 * w);
        }
        break;
      }
      case 'DEFENSIVE_GUARD': {
        lerpToward(0, -0.35, 0.65 * w);
        lerpToward(3, -0.25, 0.5 * w);
        lerpToward(8, -0.35, 0.82 * w);
        lerpToward(9, 0.38, 0.75 * w);
        lerpToward(11, -0.42, 0.78 * w);
        lerpToward(12, 0.32, 0.7 * w);
        lerpToward(15, 0.45, 0.8 * w);
        lerpToward(18, 0.42, 0.75 * w);
        break;
      }
      case 'SHOVE_PROP': {
        // Drive toward nearest trippable hazard or target enemy with two-handed shove
        const trip = obs.nearestTrippable ?? obs.entities.nearestTrippable;
        if (trip && trip[2] < 3.5) {
          const tripAngle = Math.atan2(trip[0], Math.max(0.05, trip[1]));
          lerpToward(2, clamp(tripAngle * 1.4, -1, 1), 0.75 * w);
        } else {
          const turnBias = computeTargetTurnBias(obs, cue.targetIndex);
          lerpToward(2, turnBias, 0.65 * w);
        }
        lerpToward(0, 0.95, 0.88 * w);
        lerpToward(4, 0.62, 0.75 * w);
        lerpToward(8, -0.32, 0.75 * w);
        lerpToward(11, 0.85, 0.82 * w);
        lerpToward(15, -0.35, 0.8 * w);
        lerpToward(18, 0.88, 0.85 * w);
        break;
      }
      case 'BLUFF_INTIMIDATE': {
        // Tall aggressive posture, forward looming pressure, wide overhead weapon presentation
        const turnBias = computeTargetTurnBias(obs, cue.targetIndex);
        lerpToward(2, turnBias, 0.7 * w);
        lerpToward(0, 0.62, 0.72 * w);
        lerpToward(3, 0.55, 0.85 * w);
        lerpToward(4, -0.22, 0.7 * w);
        lerpToward(8, -0.85, 0.85 * w);
        lerpToward(9, -0.35, 0.7 * w);
        lerpToward(11, 0.42, 0.65 * w);
        break;
      }
      case 'CONFLICT_SHIFT': {
        const override = cue.conflictOverride;
        if (override && w > 0.15) {
          this.lastConflictOverride = override;
        }
        if (
          override === 'evasion_flight' ||
          override === 'passive_compliance'
        ) {
          lerpToward(0, -0.88, 0.82 * w);
          lerpToward(1, 0.45, 0.5 * w);
          if (override === 'passive_compliance') {
            vec[YIELD_ACTION_INDEX] = Math.max(vec[YIELD_ACTION_INDEX], 0.95 * w);
          }
        } else if (
          override === 'social_fight' ||
          override === 'combat_sport' ||
          override === 'submission'
        ) {
          lerpToward(8, -0.28, 0.55 * w);
          lerpToward(15, 0.35, 0.55 * w);
        } else if (
          override === 'bloodlust' ||
          override === 'no_quarter' ||
          override === 'lethal'
        ) {
          lerpToward(0, 0.75, 0.68 * w);
          lerpToward(11, 0.55, 0.6 * w);
          vec[YIELD_ACTION_INDEX] = -1.2;
        }
        break;
      }
    }
  }
}
