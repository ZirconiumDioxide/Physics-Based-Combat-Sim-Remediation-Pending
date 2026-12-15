// Multi-Channel Decomposed Per-Step Rewards for RL 2.0 (Milestone 4.4)
// Splits scalar combat feedback into 5 semantic value channels:
//   0: prize     — clean hits, disarms, surrender acceptance / bluff win, ring-out victory, decaying shaping
//   1: injury    — damage taken, fractures/bleed, double-hit penalty, stagger/afterblow penalty, being disarmed
//   2: death     — knockdown, ring-out elimination, critical bleed, fatal loss risk
//   3: energy    — biomechanical torque & metabolic expenditure
//   4: restraint — penalties for striking yielded foes, excessive lethal force, or rule/compliance violations
// Pure headless TypeScript (zero React/DOM/Three imports).

import {
  getConflictProfile,
  type ConflictLevelId,
} from '../../sim/bioEconomics';
import { getWeaponWorldTransform } from '../../sim/equipment';
import { distXZ } from '../../sim/math';
import { isPhysiologicallyIncapacitated } from '../../sim/physiology';
import type { BoutPhase, CombatEvent, FighterId, RulesetId } from '../../sim/types';
import type { CombatWorld } from '../../sim/world';
import type { RewardChannelWeights } from './factoredObs';

export const VALUE_CHANNELS = 5;
export const FLAT_ENGAGEMENT_RADIUS = 2.2;

/**
 * Non-contrived flat engagement zone reward:
 * Strictly flat 1.0 anywhere inside d <= 2.2m (zero preference between dagger clinch,
 * arming sword measure, or spear reach), gently guiding distant fighters together beyond 2.2m.
 */
export function computeFlatEngagementReward(d: number): number {
  const excess = Math.max(0, d - FLAT_ENGAGEMENT_RADIUS);
  return Math.exp(-1.5 * excess * excess);
}

export interface RewardChannels {
  prize: number;
  injury: number;
  death: number;
  energy: number;
  restraint: number;
}

export function getRewardWeightsForConflictLevel(
  level: ConflictLevelId,
): RewardChannelWeights {
  const w = getConflictProfile(level).weights;
  return {
    prize: w.prize,
    injury: w.injury,
    death: w.death,
    energy: w.energy,
    restraint: w.restraint,
  };
}

export function getDefaultRewardWeightsForRuleset(
  rulesetId: RulesetId,
): RewardChannelWeights {
  switch (rulesetId) {
    case 'hema_blossfechten':
      return { prize: 1.0, injury: 1.1, death: 1.0, energy: 0.25, restraint: 1.0 };
    case 'hema_harnischfechten':
      return { prize: 1.0, injury: 0.95, death: 1.15, energy: 0.28, restraint: 1.0 };
    case 'unarmed_boxing':
      return { prize: 1.0, injury: 1.0, death: 1.1, energy: 0.3, restraint: 1.1 };
    case 'ring_out':
      return { prize: 1.0, injury: 0.85, death: 1.4, energy: 0.25, restraint: 0.8 };
    case 'bio_economic':
      return { prize: 1.1, injury: 1.15, death: 1.8, energy: 0.2, restraint: 1.35 };
  }
}

export function scalarizeRewardChannels(
  channels: RewardChannels,
  weights: RewardChannelWeights,
): number {
  return (
    weights.prize * channels.prize +
    weights.injury * channels.injury +
    weights.death * channels.death +
    weights.energy * channels.energy +
    (weights.restraint ?? 1.0) * channels.restraint
  );
}

/**
 * Computes the decomposed 5-channel reward over one 30 Hz control step (8 physics substeps)
 * for `fighterId`, plus optional terminal bout-end bonuses/penalties.
 */
export function computeStepRewardChannels(params: {
  world: CombatWorld;
  fighterId: FighterId;
  stepEvents: CombatEvent[];
  actionEnergy: number;
  controlDt: number;
  shapingWeight: number;
  terminalPhase: BoutPhase | null;
  isTimeout: boolean;
  damageDealtTotal: number;
  damageTakenTotal: number;
}): {
  channels: RewardChannels;
  tookDamageThisStep: boolean;
} {
  const {
    world,
    fighterId,
    stepEvents,
    actionEnergy,
    controlDt,
    shapingWeight,
    terminalPhase,
    isTimeout,
    damageDealtTotal,
    damageTakenTotal,
  } = params;

  const oppId: FighterId = fighterId === 'red' ? 'blue' : 'red';
  const selfRig = world.getFighterRig(fighterId);
  const oppRig = world.getFighterRig(oppId);
  const metabolicRate = selfRig.metrics?.metabolicCostRate ?? 1.0;
  const conflictLevel = selfRig.conflictLevel ?? 'combat_sport';
  const profile = getConflictProfile(conflictLevel);

  let prize = 0;
  let injury = 0;
  let death = 0;
  let restraint = 0;
  // Real thermodynamic energy cost driven by live METs, EPOC acidosis, and motor command torque
  const bio = selfRig.bioenergetics;
  const excessMet = bio ? Math.max(0, bio.instantMET - 3.5) : 0;
  const acidosisPen = bio ? bio.acidosis * 0.14 : 0;
  let energy =
    -0.022 * Math.min(8, Math.max(0, actionEnergy)) * metabolicRate * controlDt -
    0.012 * excessMet * controlDt -
    acidosisPen * controlDt;
  let tookDamageThisStep = false;
  let restraintEventApplied = false;

  // 1. Combat event rewards/penalties
  for (const ev of stepEvents) {
    if (ev.type === 'RESTRAINT_VIOLATION') {
      if (ev.attacker === fighterId) {
        restraint -= 2.5;
        restraintEventApplied = true;
      }
      continue;
    }
    if (ev.type === 'SURRENDER_EXECUTED') {
      if (ev.attacker === fighterId) {
        if (!profile.acceptsSurrender) {
          prize += 0.8;
        } else if (!restraintEventApplied) {
          restraint -= 2.5;
          restraintEventApplied = true;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        death -= 1.2;
      }
      continue;
    }
    if (ev.type === 'YIELD') {
      if (ev.attacker === fighterId && conflictLevel === 'passive_compliance') {
        prize += 0.65;
      }
      continue;
    }
    if (ev.type === 'PARRY') {
      if (shapingWeight > 0) {
        prize += 0.05 * shapingWeight;
      } else {
        prize += 0.015;
      }
    } else if (ev.type === 'DISARM') {
      if (ev.attacker === fighterId) {
        prize += conflictLevel === 'evasion_flight' ? 0 : 0.55;
      } else if (ev.defender === fighterId) {
        injury -= 0.55;
      }
    } else if (ev.type === 'FRACTURE') {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'social_fight' || conflictLevel === 'passive_compliance') {
          restraint -= 1.6;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.45;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 0.65;
      }
    } else if (ev.type === 'BLEED_START') {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'social_fight' || conflictLevel === 'passive_compliance') {
          restraint -= 1.0;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.12;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 0.16;
      }
    } else if (ev.type === 'CRITICAL_BLEED') {
      if (ev.attacker === fighterId) {
        if (
          conflictLevel === 'submission' ||
          conflictLevel === 'social_fight' ||
          conflictLevel === 'passive_compliance'
        ) {
          restraint -= 2.2;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.35;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 0.4;
        death -= 0.35;
      }
    } else if (
      ev.type === 'HEMORRHAGIC_COLLAPSE' ||
      ev.type === 'CNS_KNOCKOUT' ||
      ev.type === 'STRUCTURAL_COLLAPSE'
    ) {
      if (ev.attacker === fighterId) {
        if (
          conflictLevel === 'submission' ||
          conflictLevel === 'social_fight' ||
          conflictLevel === 'passive_compliance'
        ) {
          restraint -= 2.4;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.85;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        death -= 1.8;
      }
    } else if (ev.damage > 0) {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'passive_compliance') {
          restraint -= 1.6;
        } else if (oppRig.yielded && profile.acceptsSurrender) {
          if (!restraintEventApplied) {
            restraint -= 2.5;
            restraintEventApplied = true;
          }
        } else if (conflictLevel !== 'evasion_flight') {
          const edgeBonus =
            ev.type === 'CUT' ? 0.12 * Math.max(0, ev.edgeAlignment) : 0;
          prize += (ev.damage / 100) * 1.45 + edgeBonus;
          if (oppRig.yielded && !profile.acceptsSurrender) {
            prize += 0.55;
          }
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= (ev.damage / 100) * 1.45;
      }
    }
  }

  // 2. Decaying spatial/engagement shaping (prize channel) & posture/ring-out risk (death channel)
  // Non-contrived flat engagement zone (<= 2.2m = flat 1.0) lets true Mensur emerge from weapon physics!
  const selfPelvis = selfRig.parts.pelvis.translation();
  const oppPelvis = oppRig.parts.pelvis.translation();

  if (
    shapingWeight > 0.001 &&
    conflictLevel !== 'evasion_flight' &&
    conflictLevel !== 'passive_compliance' &&
    !selfRig.yielded &&
    !(oppRig.yielded && profile.acceptsSurrender)
  ) {
    const d = distXZ(selfPelvis, oppPelvis);
    const dx = oppPelvis.x - selfPelvis.x;
    const dz = oppPelvis.z - selfPelvis.z;
    const invD = d > 1e-4 ? 1 / d : 0;

    const rClose = computeFlatEngagementReward(d);
    const fwdX = Math.sin(selfRig.facingYaw);
    const fwdZ = Math.cos(selfRig.facingYaw);
    const rFacing = Math.max(0, (dx * fwdX + dz * fwdZ) * invD);

    const selfWeapon = world.getWeaponRig(fighterId);
    const wT = getWeaponWorldTransform(selfWeapon);
    const tipPos = wT ? wT.position : selfRig.parts.handR.translation();
    const oppTorso = oppRig.parts.torso.translation();
    const tipDist = Math.hypot(
      tipPos.x - oppTorso.x,
      tipPos.y - oppTorso.y,
      tipPos.z - oppTorso.z,
    );
    const rReach = Math.exp(-tipDist * tipDist * 1.05);

    prize += (0.28 * rClose + 0.16 * rFacing + 0.32 * rReach) * controlDt * shapingWeight;
  } else if (conflictLevel === 'evasion_flight' && !selfRig.isKnockedDown) {
    // Survival & separation incentive for evasion_flight
    const d = distXZ(selfPelvis, oppPelvis);
    prize += Math.min(0.25, d * 0.06) * controlDt;
  }

  // Clinch stalemate ("stuck") penalty when zero-damage deadlock exceeds 3.0s
  if (world.consumeClinchStalematePenalty(fighterId) || terminalPhase === 'CLINCH_RESET') {
    energy -= 0.65;
    injury -= 0.35;
  }

  // Ongoing knockdown / stagger / localized physiology penalties
  if (selfRig.isKnockedDown) {
    death -= 0.35 * controlDt;
  }
  if (selfRig.staggerTimer > 0.1) {
    injury -= 0.12 * controlDt;
  }
  const phys = selfRig.physiology;
  if (phys) {
    const minLimbInt = Math.min(
      phys.regions.armR.integrity,
      phys.regions.armL.integrity,
      phys.regions.legR.integrity,
      phys.regions.legL.integrity,
    );
    if (minLimbInt < 0.75) {
      injury -= (0.75 - minLimbInt) * 0.28 * controlDt;
    }
    if (phys.bleedRateMlPerSec > 8) {
      const bleedFracPerSec = phys.bleedRateMlPerSec / Math.max(1, phys.maxBloodVolumeMl);
      injury -= Math.min(0.45, bleedFracPerSec * 5.5) * controlDt;
    }
    if (phys.bloodFraction < 0.72) {
      death -= (0.72 - phys.bloodFraction) * 0.95 * controlDt;
    }
    if (phys.cnsShock > 0.25) {
      death -= phys.cnsShock * 0.55 * controlDt;
    }
    if (isPhysiologicallyIncapacitated(phys)) {
      death -= 1.2 * controlDt;
    }
  }

  // 3. Terminal bout outcome
  if (terminalPhase) {
    const scores = world.getScores();
    const selfScore = scores[selfRig.team];
    const oppScore = scores[oppRig.team];

    if (terminalPhase === 'SURRENDER_ACCEPTED' || terminalPhase === 'BLUFF_WIN') {
      if (!selfRig.yielded && oppRig.yielded) {
        prize += terminalPhase === 'BLUFF_WIN' ? 2.6 : 2.35;
      } else if (selfRig.yielded) {
        // Yielding cleanly avoids death penalty and preserves future fitness
        if (conflictLevel === 'passive_compliance') {
          prize += 1.4;
        } else {
          injury -= 0.15;
        }
      }
    } else if (terminalPhase === 'SURRENDER_EXECUTED') {
      if (!selfRig.yielded && oppRig.yielded) {
        if (!profile.acceptsSurrender) {
          prize += 2.5;
        } else if (!restraintEventApplied) {
          restraint -= 3.0;
        }
      } else if (selfRig.yielded) {
        death -= 2.4;
        tookDamageThisStep = true;
      }
    } else if (terminalPhase === 'ESCAPED') {
      if (selfRig.escaped) {
        if (conflictLevel === 'evasion_flight') {
          prize += 2.3;
        } else {
          injury -= 0.2;
        }
      } else if (oppRig.escaped) {
        if (conflictLevel === 'lethal' || conflictLevel === 'submission' || conflictLevel === 'social_fight') {
          prize += 2.1;
        } else if (conflictLevel !== 'evasion_flight' && conflictLevel !== 'passive_compliance') {
          prize += 1.4;
        }
      }
    } else if (terminalPhase === 'DOUBLE_HIT') {
      injury -= 1.5;
      tookDamageThisStep = true;
    } else if (terminalPhase === 'RING_OUT') {
      if (selfScore > oppScore) {
        prize += 2.4;
      } else {
        death -= 2.4;
        tookDamageThisStep = true;
      }
    } else if (terminalPhase === 'CLEAN_HIT' || terminalPhase === 'KNOCKDOWN') {
      if (selfScore > oppScore) {
        if (
          conflictLevel === 'submission' &&
          isPhysiologicallyIncapacitated(oppRig.physiology)
        ) {
          // Submission profile penalizes fatal/physiological incapacitation
          restraint -= 1.8;
          prize += 0.6;
        } else if (conflictLevel !== 'evasion_flight' && conflictLevel !== 'passive_compliance') {
          prize += 2.3;
        }
      } else if (oppScore > selfScore) {
        if (
          terminalPhase === 'KNOCKDOWN' ||
          isPhysiologicallyIncapacitated(selfRig.physiology)
        ) {
          death -= 2.2;
        } else {
          injury -= 1.6;
          death -= 0.6;
        }
        tookDamageThisStep = true;
      }
    }
  } else if (isTimeout) {
    if (
      conflictLevel === 'evasion_flight' &&
      selfRig.physiology.consciousness > 0.65 &&
      selfRig.physiology.bloodFraction > 0.72
    ) {
      prize += 1.5;
    } else if (conflictLevel === 'passive_compliance' && selfRig.restraintViolations === 0) {
      prize += 1.1;
    } else {
      const scores = world.getScores();
      const selfScore = scores[selfRig.team];
      const oppScore = scores[oppRig.team];
      if (selfScore > oppScore + 0.05 || damageDealtTotal > damageTakenTotal + 16) {
        prize += 0.85;
      } else if (oppScore > selfScore + 0.05 || damageTakenTotal > damageDealtTotal + 16) {
        injury -= 0.85;
      } else {
        energy -= 0.12;
      }
    }
  }

  return {
    channels: {
      prize: Number.isFinite(prize) ? prize : 0,
      injury: Number.isFinite(injury) ? injury : 0,
      death: Number.isFinite(death) ? death : 0,
      energy: Number.isFinite(energy) ? energy : 0,
      restraint: Number.isFinite(restraint) ? restraint : 0,
    },
    tookDamageThisStep,
  };
}
