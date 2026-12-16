// Shared headless bout evaluator for Web Workers, ES optimizer, Co-Evolution, Tournaments, and Tests

import { getWeaponSpec, getWeaponWorldTransform } from '../sim/equipment';
import { distXZ, quatConjugate, rotateVec3ByQuat, subVec3 } from '../sim/math';
import type { AgentController, FighterId, Vec3 } from '../sim/types';
import { CombatWorld, PHYSICS_HZ, SUBSTEPS_PER_CONTROLLER_TICK } from '../sim/world';
import { NeuralPolicyController } from './policyController';

export interface ScheduledShove {
  timeSec: number;
  fighterId: FighterId;
  impulse: Vec3;
}

export interface BoutEvalOptions {
  episodeSeed: number;
  maxSimSeconds: number;
  shapingWeight: number;
  collectGuardSamples?: boolean;
  fullBodyUnlock?: number;
  floorFriction?: number;
  externalShoves?: ScheduledShove[];
}

export interface BoutTelemetry {
  totalReward: number;
  blueReward: number;
  win: number;
  loss: number;
  doubleHit: number;
  draw: number;
  ringOut: number;
  disarms: number;
  damageDealt: number;
  damageTaken: number;
  avgEdgeAlignment: number;
  edgeSampleCount: number;
  bladeBindSeconds: number;
  parryCount: number;
  parryRiposteCount: number;
  propHitCount: number;
  propKo: boolean;
  cleanLethalCut: boolean;
  comebackStagger: boolean;
  maxSingleHitDamage: number;
  redUprightRatio: number;
  redScore: number;
  blueScore: number;
  winner: 'red' | 'blue' | 'draw';
  avgDistance: number;
  simSteps: number;
  /** Weapon hand (localLeftRight X, localHeight Y) in agent's torso frame during neutral stance */
  neutralHandPositions: Array<[number, number]>;
}

/**
 * Run a single deterministic headless bout on a REUSED CombatWorld (zero WASM leaks!).
 * Evaluates Red (`candidateController`) against Blue (`opponentController`) and computes
 * symmetric rewards & rich highlight/robustness telemetry for both fighters.
 */
export function evaluateSingleBout(
  world: CombatWorld,
  candidateController: AgentController,
  opponentController: AgentController,
  options: BoutEvalOptions,
): BoutTelemetry {
  if (options.fullBodyUnlock !== undefined) {
    if (candidateController instanceof NeuralPolicyController) {
      candidateController.setFullBodyUnlock(options.fullBodyUnlock);
    }
    if (opponentController instanceof NeuralPolicyController) {
      opponentController.setFullBodyUnlock(options.fullBodyUnlock);
    }
  }

  world.setAutoResetOnBoutEnd(false);
  world.setControllers(candidateController, opponentController);
  world.reset(options.episodeSeed, true);

  if (options.floorFriction !== undefined) {
    world.setFloorFriction(options.floorFriction);
  }

  const cfg = world.getConfig();
  const redSpec = getWeaponSpec(cfg.redLoadout);
  const blueSpec = getWeaponSpec(cfg.blueLoadout);
  const optimalDist = redSpec.optimalRange;
  const blueOptimalDist = blueSpec.optimalRange;

  const maxSteps = Math.max(24, Math.floor(options.maxSimSeconds * PHYSICS_HZ));
  const controlDt = SUBSTEPS_PER_CONTROLLER_TICK / PHYSICS_HZ;

  const shovesFired = new Array<boolean>(options.externalShoves?.length ?? 0).fill(false);

  let redShaping = 0;
  let redCombat = 0;
  let blueShaping = 0;
  let blueCombat = 0;

  let damageDealt = 0;
  let damageTaken = 0;
  let edgeAlignSum = 0;
  let edgeSampleCount = 0;
  let bladeBindSeconds = 0;
  let parryCount = 0;
  let parryRiposteCount = 0;
  let propHitCount = 0;
  let propKo = false;
  let cleanLethalCut = false;
  let maxSingleHitDamage = 0;
  let redWasStaggered = false;
  let blueWasStaggered = false;
  let lastParryTime = -99;
  let disarms = 0;
  let distSum = 0;
  let distSamples = 0;
  let redUprightSamples = 0;
  const neutralHandPositions: Array<[number, number]> = [];

  let stepsExecuted = 0;
  let terminalPhase: string | null = null;

  for (let step = 0; step < maxSteps; step++) {
    const simTime = step / PHYSICS_HZ;
    if (options.externalShoves) {
      for (let si = 0; si < options.externalShoves.length; si++) {
        if (!shovesFired[si] && simTime >= options.externalShoves[si].timeSec) {
          shovesFired[si] = true;
          const sh = options.externalShoves[si];
          world.applyExternalTorsoShove(sh.fighterId, sh.impulse);
        }
      }
    }

    const events = world.stepPhysicsSubstep();
    stepsExecuted++;

    // Process events generated during this 240Hz substep
    for (const ev of events) {
      if (ev.type === 'PARRY') {
        parryCount++;
        bladeBindSeconds += 0.12;
        lastParryTime = ev.time;
        if (options.shapingWeight > 0) {
          redShaping += 0.04 * options.shapingWeight;
          blueShaping += 0.04 * options.shapingWeight;
        }
      } else if (ev.type === 'DISARM') {
        if (ev.attacker === 'red') {
          disarms++;
          redCombat += 0.45;
          blueCombat -= 0.45;
        } else if (ev.defender === 'red') {
          disarms++;
          redCombat -= 0.45;
          blueCombat += 0.45;
        }
      } else {
        if (ev.label.startsWith('PROP IMPACT')) {
          propHitCount++;
          if (ev.heavy || !world.isFighterAlive(ev.defender)) {
            propKo = true;
          }
        }
        if (ev.damage > maxSingleHitDamage) {
          maxSingleHitDamage = ev.damage;
        }
        if (
          (ev.type === 'CUT' || ev.type === 'THRUST') &&
          ev.damage >= 26
        ) {
          cleanLethalCut = true;
        }
        if (ev.damage >= 10 && ev.time - lastParryTime <= 1.15 && lastParryTime >= 0) {
          parryRiposteCount++;
          lastParryTime = -99;
        }

        if (ev.attacker === 'red') {
          if (ev.damage > 0) {
            damageDealt += ev.damage;
            redCombat += (ev.damage / 100) * 1.45;
            blueCombat -= (ev.damage / 100) * 1.35;
          }
          if (ev.type === 'CUT' || ev.type === 'FLAT_SLAP') {
            edgeAlignSum += Math.max(0, ev.edgeAlignment);
            edgeSampleCount++;
          }
        } else if (ev.defender === 'red') {
          if (ev.damage > 0) {
            damageTaken += ev.damage;
            redCombat -= (ev.damage / 100) * 1.35;
            blueCombat += (ev.damage / 100) * 1.45;
          }
        }
      }
    }

    // Sample shaping & emergence metrics at 30Hz (every 8 substeps)
    if (step % SUBSTEPS_PER_CONTROLLER_TICK === 0) {
      const redRig = world.getFighterRig('red');
      const blueRig = world.getFighterRig('blue');
      const redPelvis = redRig.parts.pelvis.translation();
      const bluePelvis = blueRig.parts.pelvis.translation();
      const d = distXZ(redPelvis, bluePelvis);
      distSum += d;
      distSamples++;

      if (!redRig.isKnockedDown && redPelvis.y > 0.52) {
        redUprightSamples++;
      }
      if (redRig.staggerTimer > 0.25) redWasStaggered = true;
      if (blueRig.staggerTimer > 0.25) blueWasStaggered = true;

      // Auxiliary Won et al. shaping (decays smoothly to 0 as Elo rises!)
      if (options.shapingWeight > 0.001) {
        const dx = bluePelvis.x - redPelvis.x;
        const dz = bluePelvis.z - redPelvis.z;
        const invD = d > 1e-4 ? 1 / d : 0;

        // Red shaping
        const distErrR = Math.abs(d - optimalDist * 0.88);
        const rCloseR = Math.exp(-distErrR * distErrR * 1.35);
        const fwdXR = Math.sin(redRig.facingYaw);
        const fwdZR = Math.cos(redRig.facingYaw);
        const rFacingR = Math.max(0, (dx * fwdXR + dz * fwdZR) * invD);

        const redWeapon = world.getWeaponRig('red');
        const redWT = getWeaponWorldTransform(redWeapon);
        const tipPosR = redWT
          ? redWT.position
          : redRig.parts.handR.translation();
        const oppTorsoB = blueRig.parts.chest.translation();
        const tipDistR = Math.hypot(
          tipPosR.x - oppTorsoB.x,
          tipPosR.y - oppTorsoB.y,
          tipPosR.z - oppTorsoB.z,
        );
        const rReachR = Math.exp(-tipDistR * tipDistR * 1.1);

        redShaping +=
          (0.32 * rCloseR + 0.18 * rFacingR + 0.35 * rReachR) * controlDt * options.shapingWeight;

        // Blue shaping (for symmetric co-evolution!)
        const distErrB = Math.abs(d - blueOptimalDist * 0.88);
        const rCloseB = Math.exp(-distErrB * distErrB * 1.35);
        const fwdXB = Math.sin(blueRig.facingYaw);
        const fwdZB = Math.cos(blueRig.facingYaw);
        const rFacingB = Math.max(0, (-dx * fwdXB - dz * fwdZB) * invD);

        const blueWeapon = world.getWeaponRig('blue');
        const blueWT = getWeaponWorldTransform(blueWeapon);
        const tipPosB = blueWT
          ? blueWT.position
          : blueRig.parts.handR.translation();
        const oppTorsoR = redRig.parts.chest.translation();
        const tipDistB = Math.hypot(
          tipPosB.x - oppTorsoR.x,
          tipPosB.y - oppTorsoR.y,
          tipPosB.z - oppTorsoR.z,
        );
        const rReachB = Math.exp(-tipDistB * tipDistB * 1.1);

        blueShaping +=
          (0.32 * rCloseB + 0.18 * rFacingB + 0.35 * rReachB) * controlDt * options.shapingWeight;
      }

      // Small biomechanical energy cost
      if (candidateController instanceof NeuralPolicyController) {
        redShaping -= 0.018 * candidateController.getLastActionEnergy() * controlDt;
      }
      if (opponentController instanceof NeuralPolicyController) {
        blueShaping -= 0.018 * opponentController.getLastActionEnergy() * controlDt;
      }

      // Uprightness stability penalty
      if (redRig.isKnockedDown) {
        redCombat -= 0.25 * controlDt;
      }
      if (blueRig.isKnockedDown) {
        blueCombat -= 0.25 * controlDt;
      }

      // Sample neutral-stance weapon-hand position in Red's local torso frame for Guard Heatmap
      if (
        options.collectGuardSamples &&
        !redRig.lastAction.isAttacking &&
        d > 0.95 &&
        d < 2.6 &&
        neutralHandPositions.length < 32
      ) {
        const torsoPos = redRig.parts.chest.translation();
        const torsoRot = redRig.parts.chest.rotation();
        const handPos = redRig.parts.handR.translation();
        const relWorld = subVec3(handPos, torsoPos);
        const relLocal = rotateVec3ByQuat(relWorld, quatConjugate(torsoRot));
        neutralHandPositions.push([-relLocal.x, relLocal.y]);
      }
    }

    // Check terminal bout outcomes
    const phase = world.getBoutPhase();
    if (
      phase === 'CLEAN_HIT' ||
      phase === 'DOUBLE_HIT' ||
      phase === 'KNOCKDOWN' ||
      phase === 'RING_OUT'
    ) {
      terminalPhase = phase;
      break;
    }
  }

  const scores = world.getScores();
  let win = 0;
  let loss = 0;
  let doubleHit = 0;
  let draw = 0;
  let ringOut = 0;
  let winner: 'red' | 'blue' | 'draw' = 'draw';

  if (terminalPhase === 'DOUBLE_HIT') {
    doubleHit = 1;
    redCombat -= 1.6;
    blueCombat -= 1.6;
  } else if (terminalPhase === 'RING_OUT') {
    ringOut = 1;
    if (scores.red > scores.blue) {
      win = 1;
      winner = 'red';
      redCombat += 2.5;
      blueCombat -= 2.5;
    } else {
      loss = 1;
      winner = 'blue';
      redCombat -= 2.5;
      blueCombat += 2.5;
    }
  } else if (terminalPhase === 'CLEAN_HIT' || terminalPhase === 'KNOCKDOWN') {
    if (scores.red > scores.blue) {
      win = 1;
      winner = 'red';
      redCombat += 2.4;
      blueCombat -= 2.4;
    } else if (scores.blue > scores.red) {
      loss = 1;
      winner = 'blue';
      redCombat -= 2.4;
      blueCombat += 2.4;
    } else {
      draw = 1;
    }
  } else {
    if (scores.red > scores.blue + 0.05 || damageDealt > damageTaken + 18) {
      win = 1;
      winner = 'red';
      redCombat += 0.9;
      blueCombat -= 0.9;
    } else if (scores.blue > scores.red + 0.05 || damageTaken > damageDealt + 18) {
      loss = 1;
      winner = 'blue';
      redCombat -= 0.9;
      blueCombat += 0.9;
    } else {
      draw = 1;
      redCombat -= 0.15;
      blueCombat -= 0.15;
    }
  }

  const comebackStagger =
    (winner === 'red' && redWasStaggered) || (winner === 'blue' && blueWasStaggered);

  const totalReward = Number.isFinite(redCombat + redShaping)
    ? redCombat + redShaping
    : -5;
  const blueReward = Number.isFinite(blueCombat + blueShaping)
    ? blueCombat + blueShaping
    : -5;

  return {
    totalReward,
    blueReward,
    win,
    loss,
    doubleHit,
    draw,
    ringOut,
    disarms,
    damageDealt,
    damageTaken,
    avgEdgeAlignment: edgeSampleCount > 0 ? edgeAlignSum / edgeSampleCount : 0,
    edgeSampleCount,
    bladeBindSeconds,
    parryCount,
    parryRiposteCount,
    propHitCount,
    propKo,
    cleanLethalCut,
    comebackStagger,
    maxSingleHitDamage,
    redUprightRatio: distSamples > 0 ? redUprightSamples / distSamples : 1,
    redScore: scores.red,
    blueScore: scores.blue,
    winner,
    avgDistance: distSamples > 0 ? distSum / distSamples : optimalDist,
    simSteps: stepsExecuted,
    neutralHandPositions,
  };
}
