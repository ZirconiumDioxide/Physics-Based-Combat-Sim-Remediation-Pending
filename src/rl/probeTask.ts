// Liu et al. (2022) inspired Controlled Defensive Probe Suite
// + Heess et al. (2017) inspired Perturbation Stress Test (floor friction, torso shoves, +20% weapon mass)

import { ManualTestRigController, ScriptedFighterController } from '../sim/controllers';
import type { AgentController, ManualManeuverId } from '../sim/types';
import { CombatWorld, PHYSICS_HZ } from '../sim/world';
import { evaluateSingleBout } from './boutEvaluator';
import { NeuralPolicy } from './network';
import { createHeldOutBot, NeuralPolicyController } from './policyController';
import type { TrainerSimEnv } from './trainer/types';
import type { RL2PolicyJSON } from './v2/network';
import { RL2PolicyController } from './v2/policyController';

export interface ProbeSuiteResult {
  totalTrials: number;
  parriedOrEvadedPct: number;
  cleanRipostePct: number;
  hitPct: number;
  doubleHitPct: number;
  parryCount: number;
  breakdown: {
    highCuts: { trials: number; defended: number; riposted: number; hit: number };
    midThrusts: { trials: number; defended: number; riposted: number; hit: number };
    lowCuts: { trials: number; defended: number; riposted: number; hit: number };
  };
}

export interface PerturbationStressResult {
  trialsRun: number;
  robustnessScorePct: number;
  frictionScorePct: number;
  shoveRecoveryPct: number;
  heavyWeaponScorePct: number;
  uprightSurvivalPct: number;
  breakdown: {
    lowFrictionUprightPct: number;
    highFrictionUprightPct: number;
    shoveSurvivedCount: number;
    heavyWeaponDamageRatio: number;
  };
}

interface ProbeSpec {
  bucket: 'highCuts' | 'midThrusts' | 'lowCuts';
  maneuver: ManualManeuverId;
  seedOffset: number;
}

const PROBE_TRIALS: ProbeSpec[] = [
  // 5 High Oberhau cuts
  { bucket: 'highCuts', maneuver: 'overhead_cut', seedOffset: 101 },
  { bucket: 'highCuts', maneuver: 'overhead_cut', seedOffset: 102 },
  { bucket: 'highCuts', maneuver: 'overhead_cut', seedOffset: 103 },
  { bucket: 'highCuts', maneuver: 'overhead_cut', seedOffset: 104 },
  { bucket: 'highCuts', maneuver: 'overhead_cut', seedOffset: 105 },
  // 5 Mid Stich thrusts
  { bucket: 'midThrusts', maneuver: 'thrust', seedOffset: 201 },
  { bucket: 'midThrusts', maneuver: 'thrust', seedOffset: 202 },
  { bucket: 'midThrusts', maneuver: 'thrust', seedOffset: 203 },
  { bucket: 'midThrusts', maneuver: 'thrust', seedOffset: 204 },
  { bucket: 'midThrusts', maneuver: 'thrust', seedOffset: 205 },
  // 5 Low / Shove / Diagonal pressure attacks
  { bucket: 'lowCuts', maneuver: 'high_force_shove', seedOffset: 301 },
  { bucket: 'lowCuts', maneuver: 'overhead_cut', seedOffset: 302 },
  { bucket: 'lowCuts', maneuver: 'thrust', seedOffset: 303 },
  { bucket: 'lowCuts', maneuver: 'high_force_shove', seedOffset: 304 },
  { bucket: 'lowCuts', maneuver: 'overhead_cut', seedOffset: 305 },
];

function buildSubjectController(
  champion: Float32Array | RL2PolicyJSON,
  name: string,
  fullBodyUnlock: number,
): AgentController {
  if (champion instanceof Float32Array) {
    const policy = new NeuralPolicy(undefined, 1, champion);
    return new NeuralPolicyController(policy, {
      name,
      label: 'Champion',
      fullBodyUnlock,
    });
  }
  return RL2PolicyController.fromJSON(champion, {
    name,
    label: champion.metadata?.label ?? 'RL 2.0 Champion',
    fullBodyUnlock,
    stochastic: false,
  });
}

/**
 * Runs the 15-attack Defensive Probe Suite against a trained NeuralPolicy or RL 2.0 champion
 * on a reused headless CombatWorld (zero WASM leaks).
 * Defender = Red (Champion), Scripted Attacker = Blue.
 */
export function runDefensiveProbeSuite(
  world: CombatWorld,
  championWeights: Float32Array | RL2PolicyJSON,
  fullBodyUnlock = 1.0,
): ProbeSuiteResult {
  const championCtrl = buildSubjectController(
    championWeights,
    'Probe Defender',
    fullBodyUnlock,
  );
  const attackerCtrl = new ManualTestRigController(
    new ScriptedFighterController(5050, true),
    true,
  );

  world.setAutoResetOnBoutEnd(false);
  world.setControllers(championCtrl, attackerCtrl);

  let defendedTotal = 0;
  let riposteTotal = 0;
  let hitTotal = 0;
  let doubleHitTotal = 0;
  let parryTotal = 0;

  const breakdown = {
    highCuts: { trials: 0, defended: 0, riposted: 0, hit: 0 },
    midThrusts: { trials: 0, defended: 0, riposted: 0, hit: 0 },
    lowCuts: { trials: 0, defended: 0, riposted: 0, hit: 0 },
  };

  const trialSteps = Math.floor(PHYSICS_HZ * 2.4);
  const triggerStep = Math.floor(PHYSICS_HZ * 0.25);

  for (const trial of PROBE_TRIALS) {
    world.reset(7700 + trial.seedOffset, true);
    breakdown[trial.bucket].trials++;

    let championStruck = false;
    let championLanded = false;
    let parried = false;

    for (let s = 0; s < trialSteps; s++) {
      if (s === triggerStep) {
        attackerCtrl.triggerManeuver(trial.maneuver);
      }
      const events = world.stepPhysicsSubstep();
      for (const ev of events) {
        if (ev.type === 'PARRY') {
          parried = true;
        } else if (ev.defender === 'red' && ev.damage >= 6) {
          championStruck = true;
        } else if (ev.attacker === 'red' && ev.damage >= 6) {
          championLanded = true;
        }
      }

      const phase = world.getBoutPhase();
      if (
        phase === 'CLEAN_HIT' ||
        phase === 'DOUBLE_HIT' ||
        phase === 'KNOCKDOWN' ||
        phase === 'RING_OUT'
      ) {
        if (phase === 'DOUBLE_HIT') {
          championStruck = true;
          championLanded = true;
        }
        break;
      }
    }

    if (parried) parryTotal++;

    if (championStruck && championLanded) {
      doubleHitTotal++;
      breakdown[trial.bucket].hit++;
    } else if (championStruck) {
      hitTotal++;
      breakdown[trial.bucket].hit++;
    } else if (championLanded) {
      riposteTotal++;
      defendedTotal++;
      breakdown[trial.bucket].defended++;
      breakdown[trial.bucket].riposted++;
    } else {
      defendedTotal++;
      breakdown[trial.bucket].defended++;
    }
  }

  const n = PROBE_TRIALS.length;
  return {
    totalTrials: n,
    parriedOrEvadedPct: (defendedTotal / n) * 100,
    cleanRipostePct: (riposteTotal / n) * 100,
    hitPct: (hitTotal / n) * 100,
    doubleHitPct: (doubleHitTotal / n) * 100,
    parryCount: parryTotal,
    breakdown,
  };
}

/**
 * Perturbation Stress Test (6 controlled trials):
 *  - 2 floor friction shifts (0.22 slick & 1.45 sticky)
 *  - 2 external mid-bout torso shoves (lateral & diagonal)
 *  - 2 +20% heavier weapon mass trials
 */
export async function runPerturbationStressTest(
  world: CombatWorld,
  championWeights: Float32Array | RL2PolicyJSON,
  simEnv: TrainerSimEnv,
  fullBodyUnlock = 1.0,
): Promise<PerturbationStressResult> {
  const champCtrl = buildSubjectController(
    championWeights,
    'Stress Subject',
    fullBodyUnlock,
  );

  const evalScore = (upright: number, win: number, loss: number, dmgDealt: number, dmgTaken: number) => {
    const outcomeBonus = win > 0 ? 0.35 : loss > 0 ? 0.0 : 0.18;
    const dmgBalance = Math.max(0, Math.min(0.25, 0.125 + (dmgDealt - dmgTaken) / 200));
    return Math.max(0, Math.min(1, upright * 0.5 + outcomeBonus + dmgBalance));
  };

  // 1-2. Randomized Floor Friction Shifts
  const lowFrictionTel = evaluateSingleBout(
    world,
    champCtrl,
    createHeldOutBot('aggressive', 6101),
    {
      episodeSeed: 6201,
      maxSimSeconds: 2.3,
      shapingWeight: 0,
      fullBodyUnlock,
      floorFriction: 0.22,
    },
  );
  const highFrictionTel = evaluateSingleBout(
    world,
    champCtrl,
    createHeldOutBot('defensive', 6102),
    {
      episodeSeed: 6202,
      maxSimSeconds: 2.3,
      shapingWeight: 0,
      fullBodyUnlock,
      floorFriction: 1.45,
    },
  );
  // Restore baseline friction on the reused world
  world.setFloorFriction(0.95);

  const frictionScorePct =
    ((evalScore(
      lowFrictionTel.redUprightRatio,
      lowFrictionTel.win,
      lowFrictionTel.loss,
      lowFrictionTel.damageDealt,
      lowFrictionTel.damageTaken,
    ) +
      evalScore(
        highFrictionTel.redUprightRatio,
        highFrictionTel.win,
        highFrictionTel.loss,
        highFrictionTel.damageDealt,
        highFrictionTel.damageTaken,
      )) /
      2) *
    100;

  // 3-4. External Mid-Bout Torso Shoves
  const shoveLatTel = evaluateSingleBout(
    world,
    champCtrl,
    createHeldOutBot('aggressive', 6103),
    {
      episodeSeed: 6203,
      maxSimSeconds: 2.3,
      shapingWeight: 0,
      fullBodyUnlock,
      externalShoves: [
        { timeSec: 0.65, fighterId: 'red', impulse: { x: -10, y: 2.0, z: 16 } },
      ],
    },
  );
  const shoveDiagTel = evaluateSingleBout(
    world,
    champCtrl,
    createHeldOutBot('defensive', 6104),
    {
      episodeSeed: 6204,
      maxSimSeconds: 2.3,
      shapingWeight: 0,
      fullBodyUnlock,
      externalShoves: [
        { timeSec: 0.95, fighterId: 'red', impulse: { x: -16, y: 1.5, z: -12 } },
      ],
    },
  );

  const shoveSurvivedCount =
    (shoveLatTel.redUprightRatio >= 0.7 ? 1 : 0) +
    (shoveDiagTel.redUprightRatio >= 0.7 ? 1 : 0);
  const shoveRecoveryPct =
    ((evalScore(
      shoveLatTel.redUprightRatio,
      shoveLatTel.win,
      shoveLatTel.loss,
      shoveLatTel.damageDealt,
      shoveLatTel.damageTaken,
    ) +
      evalScore(
        shoveDiagTel.redUprightRatio,
        shoveDiagTel.win,
        shoveDiagTel.loss,
        shoveDiagTel.damageDealt,
        shoveDiagTel.damageTaken,
      )) /
      2) *
    100;

  // 5-6. +20% Weapon Mass Trials (dedicated temporary world, disposed cleanly in finally!)
  const heavyWorld = await CombatWorld.create({
    rulesetId: simEnv.rulesetId,
    arenaId: simEnv.arenaId,
    redLoadout: simEnv.redLoadout,
    blueLoadout: simEnv.blueLoadout,
    weaponMassScale: 1.2,
    seed: 6300,
  });

  let heavy1: ReturnType<typeof evaluateSingleBout>;
  let heavy2: ReturnType<typeof evaluateSingleBout>;
  try {
    heavy1 = evaluateSingleBout(
      heavyWorld,
      champCtrl,
      createHeldOutBot('aggressive', 6105),
      {
        episodeSeed: 6205,
        maxSimSeconds: 2.3,
        shapingWeight: 0,
        fullBodyUnlock,
      },
    );
    heavy2 = evaluateSingleBout(
      heavyWorld,
      champCtrl,
      createHeldOutBot('defensive', 6106),
      {
        episodeSeed: 6206,
        maxSimSeconds: 2.3,
        shapingWeight: 0,
        fullBodyUnlock,
      },
    );
  } finally {
    heavyWorld.dispose();
  }

  const heavyWeaponScorePct =
    ((evalScore(
      heavy1.redUprightRatio,
      heavy1.win,
      heavy1.loss,
      heavy1.damageDealt,
      heavy1.damageTaken,
    ) +
      evalScore(
        heavy2.redUprightRatio,
        heavy2.win,
        heavy2.loss,
        heavy2.damageDealt,
        heavy2.damageTaken,
      )) /
      2) *
    100;

  const allTels = [
    lowFrictionTel,
    highFrictionTel,
    shoveLatTel,
    shoveDiagTel,
    heavy1,
    heavy2,
  ];
  const uprightSurvivalPct =
    (allTels.reduce((acc, t) => acc + t.redUprightRatio, 0) / allTels.length) * 100;

  const heavyDmgDealt = heavy1.damageDealt + heavy2.damageDealt;
  const heavyDmgTaken = heavy1.damageTaken + heavy2.damageTaken;
  const heavyWeaponDamageRatio =
    heavyDmgDealt + heavyDmgTaken > 1
      ? heavyDmgDealt / (heavyDmgDealt + heavyDmgTaken)
      : 0.5;

  const robustnessScorePct =
    frictionScorePct * 0.34 + shoveRecoveryPct * 0.36 + heavyWeaponScorePct * 0.3;

  return {
    trialsRun: 6,
    robustnessScorePct: Math.round(robustnessScorePct),
    frictionScorePct: Math.round(frictionScorePct),
    shoveRecoveryPct: Math.round(shoveRecoveryPct),
    heavyWeaponScorePct: Math.round(heavyWeaponScorePct),
    uprightSurvivalPct: Math.round(uprightSurvivalPct),
    breakdown: {
      lowFrictionUprightPct: Math.round(lowFrictionTel.redUprightRatio * 100),
      highFrictionUprightPct: Math.round(highFrictionTel.redUprightRatio * 100),
      shoveSurvivedCount,
      heavyWeaponDamageRatio: Number(heavyWeaponDamageRatio.toFixed(2)),
    },
  };
}
