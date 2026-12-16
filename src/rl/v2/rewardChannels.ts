// Multi-Channel Decomposed Per-Step Rewards for RL 2.0
// Enforces Modeling Charter Invariant #6 (Zero Bias at shapingWeight === 0):
//   0: prize     — bout wins, disarms, mercy/compliance & social honor (+ shaping * shapingWeight)
//   1: injury    — localized trauma severity, fractures, open wounds & bleed damage
//   2: death     — life-history death pricing (|death| >= 5 * prize), projected mortality & sepsis
//   3: energy    — First-Law metabolic kcal & oxygen-debt cost (+ actionEnergy * shapingWeight)
//   4: restraint — social norm / witness fallout, perfidy & surrender execution sanctions
// Pure headless TypeScript (zero React/DOM/Three imports).

import {
  getConflictProfile,
  type ConflictLevelId,
} from '../../sim/bioEconomics';
import { getWeaponTipWorldPos } from '../../sim/equipment';
import { distXZ } from '../../sim/math';
import { isPhysiologicallyIncapacitated, summarizeWounds } from '../../sim/physiology';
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
    case 'earnest_duel':
      return { prize: 1.0, injury: 1.1, death: 1.0, energy: 0.25, restraint: 1.0 };
    case 'hema_tournament':
      return { prize: 1.0, injury: 0.85, death: 0.9, energy: 0.25, restraint: 1.15 };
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
  prevKcalBurned?: number;
  prevOxygenDebtJ?: number;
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
    prevKcalBurned,
    prevOxygenDebtJ,
  } = params;

  const oppId: FighterId = world.getNearestEnemyId(fighterId);
  const selfRig = world.getFighterRig(fighterId);
  const oppRig = world.getFighterRig(oppId);
  const enemyIds = world
    .getFighterIds()
    .filter((fid) => world.getFighterRig(fid).team !== selfRig.team);
  const metabolicRate = selfRig.metrics?.metabolicCostRate ?? 1.0;
  const conflictLevel = selfRig.conflictLevel ?? 'combat_sport';
  const profile = getConflictProfile(conflictLevel);

  let prize = 0;
  let injury = 0;
  let death = 0;
  let restraint = 0;

  // 0. Pure thermodynamic First-Law metabolic expenditure (exact kcal & oxygen debt delta)
  const bio = selfRig.bioenergetics;
  const kcalDelta = bio
    ? prevKcalBurned !== undefined
      ? Math.max(0, bio.kcalBurned - prevKcalBurned)
      : (bio.metabolicWatts * controlDt) / 4184
    : 0;
  const debtDeltaJ = bio && prevOxygenDebtJ !== undefined
    ? Math.max(0, bio.oxygenDebtJ - prevOxygenDebtJ)
    : 0;
  const acidosisRate = bio ? bio.acidosis * 0.06 * controlDt : 0;
  let energy = -kcalDelta * 0.45 - (debtDeltaJ / 1000) * 0.08 - acidosisRate;
  if (shapingWeight > 0.001) {
    energy -=
      0.022 *
      Math.min(8, Math.max(0, actionEnergy)) *
      metabolicRate *
      controlDt *
      shapingWeight;
  }

  let tookDamageThisStep = false;
  let restraintEventApplied = false;
  let stepDeathEventPenalty = 0;

  // 1. Combat event rewards/penalties
  for (const ev of stepEvents) {
    if (ev.type === 'RESTRAINT_VIOLATION') {
      if (ev.attacker === fighterId) {
        restraint -= 3.0;
        restraintEventApplied = true;
      }
      continue;
    }
    if (ev.type === 'PERFIDY') {
      if (ev.attacker === fighterId) {
        restraint -= 6.5;
        restraintEventApplied = true;
      }
      continue;
    }
    if (ev.type === 'SURRENDER_EXECUTED') {
      if (ev.attacker === fighterId) {
        if (!profile.acceptsSurrender) {
          prize += 0.45;
        } else if (!restraintEventApplied) {
          restraint -= 3.0;
          restraintEventApplied = true;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        death -= 4.5;
        stepDeathEventPenalty += 4.5;
      }
      continue;
    }
    if (ev.type === 'YIELD') {
      if (ev.attacker === fighterId && conflictLevel === 'passive_compliance') {
        prize += 0.55;
      }
      continue;
    }
    if (ev.type === 'PARRY') {
      if (shapingWeight > 0.001) {
        prize += 0.05 * shapingWeight;
      }
    } else if (ev.type === 'DISARM') {
      if (ev.attacker === fighterId) {
        prize += conflictLevel === 'evasion_flight' ? 0 : 0.4;
      } else if (ev.defender === fighterId) {
        injury -= 0.45;
      }
    } else if (ev.type === 'FRACTURE') {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'social_fight' || conflictLevel === 'passive_compliance') {
          restraint -= 2.0;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.35;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 1.35;
      }
    } else if (ev.type === 'BLEED_START') {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'social_fight' || conflictLevel === 'passive_compliance') {
          restraint -= 1.25;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.1;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 0.2;
      }
    } else if (ev.type === 'CRITICAL_BLEED') {
      if (ev.attacker === fighterId) {
        if (
          conflictLevel === 'submission' ||
          conflictLevel === 'social_fight' ||
          conflictLevel === 'passive_compliance'
        ) {
          restraint -= 2.8;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.25;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= 0.45;
        death -= 0.65;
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
          restraint -= 3.2;
        } else if (conflictLevel !== 'evasion_flight') {
          prize += 0.55;
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        death -= 4.5;
        stepDeathEventPenalty += 4.5;
      }
    } else if (ev.damage > 0) {
      if (ev.attacker === fighterId) {
        if (conflictLevel === 'passive_compliance') {
          restraint -= 1.8;
        } else if (world.getFighterRig(ev.defender)?.yielded && profile.acceptsSurrender) {
          if (!restraintEventApplied) {
            restraint -= 3.0;
            restraintEventApplied = true;
          }
        } else if (conflictLevel !== 'evasion_flight') {
          const edgeBonus =
            ev.type === 'CUT' && shapingWeight > 0.001
              ? 0.12 * Math.max(0, ev.edgeAlignment) * shapingWeight
              : 0;
          prize += (ev.damage / 100) * 0.95 + edgeBonus;
          if (world.getFighterRig(ev.defender)?.yielded && !profile.acceptsSurrender) {
            prize += 0.35;
          }
        }
      } else if (ev.defender === fighterId) {
        tookDamageThisStep = true;
        injury -= (ev.damage / 100) * 1.15;
      }
    }
  }

  // 2. Decaying spatial/engagement shaping (strictly zero at shapingWeight === 0)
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

    // True weapon blade tip reach (NEVER sword hilt!)
    const selfWeapon = world.getWeaponRig(fighterId);
    const tipPos = getWeaponTipWorldPos(selfWeapon, selfRig.parts.handR.translation());
    const oppTorso = oppRig.parts.chest.translation();
    const tipDist = Math.hypot(
      tipPos.x - oppTorso.x,
      tipPos.y - oppTorso.y,
      tipPos.z - oppTorso.z,
    );
    const rReach = Math.exp(-tipDist * tipDist * 1.05);

    prize += (0.28 * rClose + 0.16 * rFacing + 0.32 * rReach) * controlDt * shapingWeight;
  } else if (
    shapingWeight > 0.001 &&
    conflictLevel === 'evasion_flight' &&
    !selfRig.isKnockedDown
  ) {
    const d = distXZ(selfPelvis, oppPelvis);
    prize += Math.min(0.25, d * 0.06) * controlDt * shapingWeight;
  }

  // Clinch stalemate ("stuck") penalty when zero-damage deadlock exceeds 3.0s
  if (world.consumeClinchStalematePenalty(fighterId) || terminalPhase === 'CLINCH_RESET') {
    energy -= 0.65;
    injury -= 0.35;
  }

  // Ongoing knockdown / stagger / localized physiology penalties
  if (selfRig.isKnockedDown) {
    death -= 0.45 * controlDt;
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
      injury -= (0.75 - minLimbInt) * 0.3 * controlDt;
    }
    if (phys.bleedRateMlPerSec > 8) {
      const bleedFracPerSec = phys.bleedRateMlPerSec / Math.max(1, phys.maxBloodVolumeMl);
      injury -= Math.min(0.45, bleedFracPerSec * 5.5) * controlDt;
    }
    if (phys.bloodFraction < 0.72) {
      death -= (0.72 - phys.bloodFraction) * 1.15 * controlDt;
    }
    if (phys.cnsShock > 0.25) {
      death -= phys.cnsShock * 0.65 * controlDt;
    }
    if (isPhysiologicallyIncapacitated(phys)) {
      death -= 1.6 * controlDt;
    }
  }

  // 3. Terminal bout outcome (life-history death pricing & relational social fallout)
  if (terminalPhase || isTimeout) {
    const scores = world.getScores();
    const selfScore = scores[selfRig.team];
    const oppScore = scores[oppRig.team];
    const eraTech = world.getConfig().eraMedicalTech ?? 'premodern';
    const wounds = summarizeWounds(selfRig.physiology, eraTech);

    const anyEnemyYielded = enemyIds.some((eid) => world.getFighterRig(eid).yielded);
    const anyEnemyEscaped = enemyIds.some((eid) => world.getFighterRig(eid).escaped);
    const anyEnemyIncap = enemyIds.some(
      (eid) => !world.isFighterAlive(eid) || isPhysiologicallyIncapacitated(world.getFighterRig(eid).physiology),
    );

    if (terminalPhase === 'SURRENDER_ACCEPTED' || terminalPhase === 'BLUFF_WIN') {
      if (!selfRig.yielded && anyEnemyYielded) {
        prize += terminalPhase === 'BLUFF_WIN' ? 1.5 : 1.4;
      } else if (selfRig.yielded) {
        if (conflictLevel === 'passive_compliance') {
          prize += 0.95;
        } else {
          injury -= 0.15;
        }
      }
    } else if (terminalPhase === 'SURRENDER_EXECUTED') {
      if (!selfRig.yielded && anyEnemyYielded) {
        if (!profile.acceptsSurrender) {
          prize += 1.05;
        } else if (!restraintEventApplied) {
          restraint -= 3.5;
        }
      } else if (selfRig.yielded) {
        tookDamageThisStep = true;
      }
    } else if (terminalPhase === 'ESCAPED') {
      if (selfRig.escaped) {
        if (conflictLevel === 'evasion_flight') {
          prize += 1.45;
        } else {
          injury -= 0.15;
        }
      } else if (anyEnemyEscaped) {
        if (
          conflictLevel === 'lethal' ||
          conflictLevel === 'submission' ||
          conflictLevel === 'social_fight'
        ) {
          prize += 1.35;
        } else if (
          conflictLevel !== 'evasion_flight' &&
          conflictLevel !== 'passive_compliance'
        ) {
          prize += 1.1;
        }
      }
    } else if (terminalPhase === 'DOUBLE_HIT') {
      injury -= 1.25;
      tookDamageThisStep = true;
    } else if (terminalPhase === 'RING_OUT') {
      if (selfScore > oppScore) {
        prize += 1.4;
      } else {
        death -= 8.5;
        tookDamageThisStep = true;
      }
    } else if (terminalPhase === 'CLEAN_HIT' || terminalPhase === 'KNOCKDOWN') {
      if (selfScore > oppScore) {
        if (conflictLevel === 'submission' && anyEnemyIncap) {
          restraint -= 2.2;
          prize += 0.45;
        } else if (
          conflictLevel !== 'evasion_flight' &&
          conflictLevel !== 'passive_compliance'
        ) {
          prize += 1.38;
        }
      } else if (oppScore > selfScore) {
        if (
          terminalPhase === 'KNOCKDOWN' ||
          !world.isFighterAlive(fighterId) ||
          isPhysiologicallyIncapacitated(selfRig.physiology)
        ) {
          death -= Math.max(4.5, 8.8 - stepDeathEventPenalty);
        } else {
          injury -= 1.35;
        }
        tookDamageThisStep = true;
      }
    } else if (isTimeout) {
      if (
        conflictLevel === 'evasion_flight' &&
        selfRig.physiology.consciousness > 0.65 &&
        selfRig.physiology.bloodFraction > 0.72
      ) {
        prize += 1.2;
      } else if (conflictLevel === 'passive_compliance' && selfRig.restraintViolations === 0) {
        prize += 0.95;
      } else {
        if (selfScore > oppScore + 0.05 || damageDealtTotal > damageTakenTotal + 16) {
          prize += 0.85;
        } else if (oppScore > selfScore + 0.05 || damageTakenTotal > damageDealtTotal + 16) {
          injury -= 0.85;
        } else {
          energy -= 0.08;
        }
      }
    }

    // Life-history death & projected mortality risk (|death| >= 5 * prize)
    if (!world.isFighterAlive(fighterId) || wounds.fatal) {
      const targetMinTerminalDeath = Math.max(4.8, 9.0 - stepDeathEventPenalty);
      if (death > -targetMinTerminalDeath) {
        death -= targetMinTerminalDeath + death;
      }
      tookDamageThisStep = true;
    } else if (wounds.projectedMortalityRisk > 0.05) {
      const mortPen = 8.5 * wounds.projectedMortalityRisk;
      death -= mortPen;
    }

    // Align relational social & conscience fallout with NormativeCode (only active when witnesses or socialProfile exist)
    const fallout = world.getSocialFallout(fighterId);
    if (fallout.totalSocialImpact < 0) {
      restraint += Math.max(-9.5, fallout.totalSocialImpact / 110);
    } else if (
      fallout.totalSocialImpact > 0 &&
      conflictLevel !== 'passive_compliance'
    ) {
      prize += Math.min(0.6, fallout.totalSocialImpact / 120);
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
