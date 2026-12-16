import { describe, expect, it } from 'vitest';
import { ARMOR_PRESETS } from '../src/sim/armor';
import { ARENAS } from '../src/sim/arenas';
import {
  computeBioEconomicLedger,
  LIFE_VALUE_BASE,
} from '../src/sim/bioEconomics';
import { evaluateCombatHit } from '../src/sim/damage';
import { getWeaponSpec } from '../src/sim/equipment';
import { type HumanoidRig } from '../src/sim/humanoid';
import {
  applyTraumaToPhysiology,
  createPhysiologyState,
  summarizeWounds,
} from '../src/sim/physiology';
import { getRuleset, RULESET_LIST } from '../src/sim/rulesets';
import {
  evaluateSocialFallout,
  NORMATIVE_CODES,
} from '../src/sim/socialModel';
import type { Action, AgentController, CombatEvent, Observation } from '../src/sim/types';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';

function makeCustomController(
  name: string,
  fn: (obs: Observation) => Partial<Action>,
): AgentController {
  return {
    name,
    reset() {},
    decide(obs: Observation): Action {
      const patch = fn(obs);
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.05,
        torsoTwistYaw: 0,
        torsoLateralBend: 0,
        jointTargets: {},
        intentLabel: name,
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'pflug',
        ...patch,
      };
    },
  };
}

function translateRigXZ(rig: HumanoidRig, targetX: number, targetZ: number): void {
  const cur = rig.parts.pelvis.translation();
  const dx = targetX - cur.x;
  const dz = targetZ - cur.z;
  for (const spec of rig.partSpecList) {
    const b = rig.parts[spec.name];
    const p = b.translation();
    b.setTranslation({ x: p.x + dx, y: p.y, z: p.z + dz }, true);
    b.setLinvel({ x: 0, y: 0, z: 0 }, true);
  }
}

function stepSeconds(world: CombatWorld, seconds: number): CombatEvent[] {
  const events: CombatEvent[] = [];
  const steps = Math.ceil(seconds * PHYSICS_HZ);
  for (let i = 0; i < steps; i++) {
    events.push(...world.stepPhysicsSubstep());
  }
  return events;
}

describe('Remediation R5: Dossier IV Rulings 4.1–4.6', () => {
  it('Ruling 4.1: uses life-history pricing (>=15x stake), single medical truth from WoundSummary, clean templates & negative ROI on witnessed murder', async () => {
    expect(LIFE_VALUE_BASE).toBeGreaterThanOrEqual(15 * 100);

    // Single Source of Medical Truth: WoundSummary -> computeBioEconomicLedger
    const phys = createPhysiologyState(undefined, undefined, 75);
    applyTraumaToPhysiology(phys, {
      bodyPart: 'shinL',
      hitType: 'BLUNT',
      damage: 26,
      impulse: 28,
      impactEnergyJ: 130,
      armorRating: 0,
      boneFragility: 1.0,
    });
    const wounds = summarizeWounds(phys, 'premodern');
    const unitLedger = computeBioEconomicLedger({
      conflictLevel: 'lethal',
      initialConflictLevel: 'lethal',
      escalated: false,
      outcome: 'CLEAN_WIN',
      won: true,
      wounds,
      physiology: phys,
      caloriesBurned: 12,
      oxygenDebtJ: 2000,
      bloodLostMl: phys.totalBloodLostMl,
      peakHeadG: phys.peakHeadG,
      restraintViolations: 0,
      opponentDealtZeroDamage: false,
      stakeValue: 90,
    });
    expect(unitLedger.healingDays).toBe(wounds.estimatedHealingDays);
    expect(unitLedger.sepsisRisk).toBe(wounds.sepsisRisk);
    expect(unitLedger.projectedMortalityRisk).toBe(wounds.projectedMortalityRisk);
    expect(unitLedger.deathCost).toBe(
      Math.round(LIFE_VALUE_BASE * wounds.projectedMortalityRisk),
    );
    expect(unitLedger.summary).not.toContain('${');

    // Witnessed bar-fight murder in peasant_commune yields strongly negative netFitness
    const world = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'longsword',
      blueLoadout: 'unarmed_bare',
      redConflictLevel: 'social_fight',
      blueConflictLevel: 'social_fight',
      stakeValue: 55,
      witnesses: [
        {
          id: 'villager_1',
          kind: 'bystander',
          communityId: 'peasant_commune',
          credibility: 0.95,
          consciousAndAlive: true,
        },
      ],
      seed: 5101,
    });
    world.setAutoResetOnBoutEnd(false);
    const still = makeCustomController('Still', () => ({ yieldIntent: 0 }));
    world.setControllers(still, still);

    world.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 45,
      impulse: 38,
      impactEnergyJ: 180,
      isSpearhead: true,
      attackerId: 'red',
    });
    world.applyDirectTrauma('blue', {
      bodyPart: 'head',
      hitType: 'BLUNT',
      damage: 45,
      impulse: 45,
      impactEnergyJ: 220,
      isMaceHead: true,
      attackerId: 'red',
    });
    stepSeconds(world, 0.25);

    const redLedger = world.getBioEconomicLedger('red');
    expect(redLedger.actsCommitted).toContain('KILL_IN_SOCIAL_FIGHT');
    expect(redLedger.worthIt).toBe(false);
    expect(redLedger.netFitness).toBeLessThan(0);
    expect(redLedger.enforcementCost).toBeGreaterThan(55);
    expect(redLedger.summary).not.toContain('${');
    expect(world.getSnapshot().boutBannerText).not.toContain('${');
    world.dispose();
  });

  it('Ruling 4.2: differentiates community normative codes, gates TestimonyPackets on witness survival, and preserves internal conscience', async () => {
    const execPeasant = evaluateSocialFallout({
      actorId: 'red',
      actsCommitted: ['EXECUTE_YIELDED_FOE'],
      witnesses: [
        {
          id: 'p1',
          kind: 'bystander',
          communityId: 'peasant_commune',
          credibility: 1.0,
          consciousAndAlive: true,
        },
      ],
      stakeValue: 50,
    });
    const execHidalgo = evaluateSocialFallout({
      actorId: 'red',
      actsCommitted: ['EXECUTE_YIELDED_FOE'],
      witnesses: [
        {
          id: 'h1',
          kind: 'bystander',
          communityId: 'hidalgo_honra',
          credibility: 1.0,
          consciousAndAlive: true,
        },
      ],
      stakeValue: 50,
    });
    const execBandolero = evaluateSocialFallout({
      actorId: 'red',
      actsCommitted: ['EXECUTE_YIELDED_FOE'],
      witnesses: [
        {
          id: 'b1',
          kind: 'bystander',
          communityId: 'bandolero_band',
          credibility: 1.0,
          consciousAndAlive: true,
        },
      ],
      stakeValue: 50,
    });

    expect(execPeasant.testimonyPackets[0].reputationDelta).toBeLessThan(0);
    expect(execHidalgo.testimonyPackets[0].reputationDelta).toBeLessThan(0);
    expect(execBandolero.testimonyPackets[0].reputationDelta).toBeGreaterThan(0);
    expect(execBandolero.externalSocialImpact).toBeGreaterThan(0);
    expect(NORMATIVE_CODES.hidalgo_honra.actValuations.YIELD_WITHOUT_INJURY).toBeLessThan(0);
    expect(NORMATIVE_CODES.peasant_commune.actValuations.YIELD_WITHOUT_INJURY).toBe(0);

    // Zero surviving conscious witnesses emit zero TestimonyPackets, while internalConscienceImpact still applies
    const world = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'mace',
      blueLoadout: 'unarmed_bare',
      redConflictLevel: 'social_fight',
      blueConflictLevel: 'social_fight',
      redSocialProfile: {
        homeCommunityId: 'peasant_commune',
        internalizedCodeId: 'peasant_commune',
        conscienceWeight: 0.8,
      },
      witnesses: [
        {
          id: 'combat_wit',
          kind: 'combatant',
          fighterId: 'blue',
          communityId: 'santa_hermandad',
          credibility: 1.0,
          consciousAndAlive: true,
        },
      ],
      seed: 5102,
    });
    world.setAutoResetOnBoutEnd(false);
    const still = makeCustomController('Still', () => ({ yieldIntent: 0 }));
    world.setControllers(still, still);

    // KO the only witness ('blue') via lethal head trauma
    world.applyDirectTrauma('blue', {
      bodyPart: 'head',
      hitType: 'BLUNT',
      damage: 42,
      impulse: 45,
      impactEnergyJ: 240,
      isMaceHead: true,
      attackerId: 'red',
    });
    expect(world.isFighterAliveAndConscious('blue')).toBe(false);

    const fallout = world.getSocialFallout('red');
    expect(fallout.testimonyPackets).toHaveLength(0);
    expect(fallout.externalSocialImpact).toBe(0);
    expect(fallout.enforcementCost).toBe(0);
    expect(fallout.internalConscienceImpact).toBeLessThan(0);
    world.dispose();
  });

  it('Ruling 4.3: removes world.ts passiveAutoYield, uses real execution threshold, supports revocable surrender vs PERFIDY, and allows armed retreat', async () => {
    // 1. passive_compliance does NOT auto-yield inside world.ts when controller sends yieldIntent = 0
    const worldPassive = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'passive_compliance',
      seed: 5103,
    });
    worldPassive.setAutoResetOnBoutEnd(false);
    const zeroYield = makeCustomController('NoYield', () => ({ yieldIntent: 0 }));
    worldPassive.setControllers(zeroYield, zeroYield);
    stepSeconds(worldPassive, 0.85);
    expect(worldPassive.getFighterRig('blue').yielded).toBe(false);
    expect(worldPassive.getFighterRig('blue').combatStatus).toBe('ACTIVE');
    worldPassive.dispose();

    // 2. Non-mortal 10-dmg scratch on yielded foe does NOT trigger SURRENDER_EXECUTED; justified revocation has zero PERFIDY
    const worldJustified = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redConflictLevel: 'no_quarter',
      blueConflictLevel: 'social_fight',
      allowEscalation: false,
      seed: 5104,
    });
    worldJustified.setAutoResetOnBoutEnd(false);
    let blueYield = 0.92;
    let blueAtk = false;
    worldJustified.setControllers(
      zeroYield,
      makeCustomController('BlueRevoker', () => ({
        yieldIntent: blueYield,
        isAttacking: blueAtk,
      })),
    );
    stepSeconds(worldJustified, 0.6);
    expect(worldJustified.getFighterRig('blue').yielded).toBe(true);

    const { events: scratchEvents } = worldJustified.applyDirectTrauma('blue', {
      bodyPart: 'upperArmR',
      hitType: 'BLUNT',
      damage: 10,
      impulse: 6,
      impactEnergyJ: 18,
      attackerId: 'red',
    });
    expect(scratchEvents.some((e) => e.type === 'SURRENDER_EXECUTED')).toBe(false);
    expect(worldJustified.getBoutPhase()).not.toBe('SURRENDER_EXECUTED');
    expect(worldJustified.getFighterRig('blue').yieldViolatedByOpponent).toBe(true);
    expect(worldJustified.getFighterRig('blue').yielded).toBe(false);

    blueYield = 0;
    blueAtk = true;
    const postRevokeEv = stepSeconds(worldJustified, 0.15);
    expect(postRevokeEv.some((e) => e.type === 'PERFIDY')).toBe(false);
    expect(worldJustified.getFighterRig('blue').socialActsCommitted).not.toContain(
      'PERFIDY_FALSE_SURRENDER',
    );
    worldJustified.dispose();

    // 3. Unprovoked false surrender -> revoking yield and attacking merciful enemy emits PERFIDY
    const worldPerfidy = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'social_fight',
      seed: 5105,
    });
    worldPerfidy.setAutoResetOnBoutEnd(false);
    let pYield = 0.92;
    let pAtk = false;
    worldPerfidy.setControllers(
      zeroYield,
      makeCustomController('FalseYielder', () => ({
        yieldIntent: pYield,
        isAttacking: pAtk,
      })),
    );
    stepSeconds(worldPerfidy, 0.6);
    expect(worldPerfidy.getFighterRig('blue').yielded).toBe(true);
    expect(worldPerfidy.getFighterRig('blue').yieldViolatedByOpponent).toBe(false);

    pYield = 0;
    pAtk = true;
    const perfidyEvents = stepSeconds(worldPerfidy, 0.12);
    expect(perfidyEvents.some((e) => e.type === 'PERFIDY' && e.attacker === 'blue')).toBe(
      true,
    );
    expect(worldPerfidy.getFighterRig('blue').socialActsCommitted).toContain(
      'PERFIDY_FALSE_SURRENDER',
    );
    worldPerfidy.dispose();

    // 4. Armed tactical retreat past courtyard_ambush escapeExits without dropping sword
    const worldEscape = await CombatWorld.create({
      arenaId: 'courtyard_ambush',
      rulesetId: 'bio_economic',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'lethal',
      seed: 5106,
    });
    worldEscape.setAutoResetOnBoutEnd(false);
    worldEscape.setControllers(zeroYield, zeroYield);

    const courtyardExit = ARENAS.courtyard_ambush.escapeExits![0];
    translateRigXZ(worldEscape.getFighterRig('blue'), 2.5, 0);
    translateRigXZ(
      worldEscape.getFighterRig('red'),
      courtyardExit.position.x,
      courtyardExit.position.z,
    );
    const escEvents = stepSeconds(worldEscape, 0.08);

    const redStatus = worldEscape.getSnapshot().fighters.find((f) => f.id === 'red')!;
    expect(escEvents.some((e) => e.type === 'ESCAPED' && e.attacker === 'red')).toBe(true);
    expect(redStatus.combatStatus).toBe('ESCAPED');
    expect(redStatus.weaponHeld).toBe(true);
    expect(worldEscape.getWeaponRig('red').disarmed).toBe(false);
    worldEscape.dispose();
  });

  it('Ruling 4.4: escalates on weapon_mismatch, yield_violated, cornered_assault, and cognitive_threat', async () => {
    // 1. weapon_mismatch + cognitive_threat
    const worldWep = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'unarmed_bare',
      blueLoadout: 'arming_sword',
      redConflictLevel: 'social_fight',
      blueConflictLevel: 'lethal',
      allowEscalation: true,
      seed: 5107,
    });
    worldWep.setAutoResetOnBoutEnd(false);
    const idleCtrl = makeCustomController('Idle', () => ({ yieldIntent: 0 }));
    worldWep.setControllers(idleCtrl, idleCtrl);
    translateRigXZ(worldWep.getFighterRig('red'), -0.8, 0);
    translateRigXZ(worldWep.getFighterRig('blue'), 0.8, 0);
    const mismatchEvents = stepSeconds(worldWep, 0.08);
    expect(worldWep.getFighterRig('red').conflictLevel).toBe('lethal');
    expect(mismatchEvents.some((e) => e.type === 'ESCALATION' && e.defender === 'red')).toBe(
      true,
    );
    worldWep.dispose();

    // 2. cognitive_threat via vDeathEstimate >= cognitiveEscalationThreshold
    const worldCog = await CombatWorld.create({
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      redConflictLevel: 'social_fight',
      blueConflictLevel: 'social_fight',
      allowEscalation: true,
      cognitiveEscalationThreshold: 0.65,
      seed: 5108,
    });
    worldCog.setAutoResetOnBoutEnd(false);
    worldCog.setControllers(
      makeCustomController('CogHigh', () => ({ vDeathEstimate: 0.82 })),
      idleCtrl,
    );
    stepSeconds(worldCog, 0.12);
    expect(worldCog.getFighterRig('red').conflictLevel).toBe('lethal');
    worldCog.dispose();

    // 3. yield_violated + cornered_assault in courtyard_ambush
    const worldCorner = await CombatWorld.create({
      arenaId: 'courtyard_ambush',
      rulesetId: 'bio_economic',
      redLoadout: 'arming_sword',
      blueLoadout: 'unarmed_bare',
      redConflictLevel: 'no_quarter',
      blueConflictLevel: 'passive_compliance',
      allowEscalation: true,
      seed: 5109,
    });
    worldCorner.setAutoResetOnBoutEnd(false);
    let cornerYield = 0.92;
    worldCorner.setControllers(
      idleCtrl,
      makeCustomController('BlueCorner', () => ({ yieldIntent: cornerYield })),
    );

    // Test yield_violated first
    stepSeconds(worldCorner, 0.6);
    expect(worldCorner.getFighterRig('blue').yielded).toBe(true);
    worldCorner.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'BLUNT',
      damage: 6,
      impulse: 8,
      attackerId: 'red',
    });
    expect(worldCorner.getFighterRig('blue').conflictLevel).toBe('lethal');
    expect(worldCorner.getFighterRig('blue').yielded).toBe(false);

    // Reset cornered_assault on a non-yielded passive_compliance fighter near north courtyard wall (z = -4.6)
    worldCorner.reset(5110, true);
    cornerYield = 0;
    translateRigXZ(worldCorner.getFighterRig('blue'), 0, -4.6);
    worldCorner.applyDirectTrauma('blue', {
      bodyPart: 'chest',
      hitType: 'BLUNT',
      damage: 5,
      impulse: 7,
      attackerId: 'red',
    });
    expect(worldCorner.getFighterRig('blue').conflictLevel).toBe('lethal');
    worldCorner.dispose();
  });

  it('Ruling 4.5: pure material physics truth (zero lethality multipliers), federschwert blunt training hits, zero knockdown bells on earnest rulesets, and normalized Z-axis clinch push', async () => {
    for (const rs of RULESET_LIST) {
      expect((rs as unknown as Record<string, unknown>).cutLethality).toBeUndefined();
      expect((rs as unknown as Record<string, unknown>).thrustLethality).toBeUndefined();
      expect((rs as unknown as Record<string, unknown>).bluntLethality).toBeUndefined();
    }

    const hitInput = {
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 8.5, y: 0, z: 2.0 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: -1, y: 0, z: 0 },
      contactImpulse: 9.0,
      isBladed: true,
      isDoubleEdged: true,
      weaponEffectiveMassKg: 1.4,
      bodyPart: 'chest' as const,
      partDamageMultiplier: 1.0,
      armorRating: 0,
      armorMaterial: ARMOR_PRESETS.unarmored.chest,
    };
    const rTourney = evaluateCombatHit({ ...hitInput, ruleset: getRuleset('hema_tournament') });
    const rEarnest = evaluateCombatHit({ ...hitInput, ruleset: getRuleset('earnest_duel') });
    const rBio = evaluateCombatHit({ ...hitInput, ruleset: getRuleset('bio_economic') });
    expect(rTourney.damage).toBe(rEarnest.damage);
    expect(rEarnest.damage).toBe(rBio.damage);

    // Federschwert evaluates as BLUNT training steel with zero bleed
    const federSpec = getWeaponSpec('federschwert');
    expect(federSpec.isBladed).toBe(false);
    expect(federSpec.isTrainingSteel).toBe(true);
    const federEval = evaluateCombatHit({
      weaponRotation: { x: 0, y: 0, z: 0, w: 1 },
      weaponVelocityAtContact: { x: 8.5, y: 0, z: 1.5 },
      targetVelocityAtContact: { x: 0, y: 0, z: 0 },
      contactNormal: { x: -1, y: 0, z: 0 },
      contactImpulse: 9.5,
      isBladed: federSpec.isBladed,
      isTrainingSteel: federSpec.isTrainingSteel,
      weaponEffectiveMassKg: 1.5,
      bodyPart: 'chest',
      partDamageMultiplier: 1.0,
      armorRating: 0.25,
      armorMaterial: ARMOR_PRESETS.gambeson.chest,
      ruleset: getRuleset('hema_tournament'),
    });
    expect(federEval.hitType).toBe('BLUNT');
    expect(federEval.label).toContain('FEDER HIT');

    // Earnest rulesets disable knockdown referee bell & automatic clinch breaks
    for (const rsId of ['bio_economic', 'earnest_duel', 'hema_harnischfechten'] as const) {
      const rs = getRuleset(rsId);
      expect(rs.knockdownEnabled).toBe(false);
      expect(rs.clinchResetEnabled).toBe(false);
      expect(rs.isSportRuleset).toBe(false);

      const wEarnest = await CombatWorld.create({
        rulesetId: rsId,
        arenaId: 'flat_duel',
        seed: 5112,
      });
      wEarnest.setAutoResetOnBoutEnd(false);
      wEarnest.getFighterRig('red').isKnockedDown = true;
      stepSeconds(wEarnest, 0.15);
      expect(wEarnest.getBoutPhase()).toBe('ACTIVE');
      wEarnest.dispose();
    }

    // Sport clinch push acts along normalized pelvis-to-pelvis Z axis when Z-aligned
    const wClinch = await CombatWorld.create({
      rulesetId: 'unarmed_boxing',
      arenaId: 'flat_duel',
      seed: 5113,
    });
    wClinch.setAutoResetOnBoutEnd(false);
    const idleCtrl = makeCustomController('StillClinch', () => ({ yieldIntent: 0 }));
    wClinch.setControllers(idleCtrl, idleCtrl);
    translateRigXZ(wClinch.getFighterRig('red'), 0, -0.15);
    translateRigXZ(wClinch.getFighterRig('blue'), 0, 0.15);
    // Step slightly past clinchDurationSec (4.0s) / stalemate (3.0s) keeping distance tight
    let clinchTriggered = false;
    for (let i = 0; i < Math.ceil(4.3 * PHYSICS_HZ); i++) {
      translateRigXZ(wClinch.getFighterRig('red'), 0, -0.15);
      translateRigXZ(wClinch.getFighterRig('blue'), 0, 0.15);
      wClinch.stepPhysicsSubstep();
      if (wClinch.getBoutPhase() === 'CLINCH_RESET') {
        clinchTriggered = true;
        break;
      }
    }
    expect(clinchTriggered).toBe(true);
    const rVel = wClinch.getFighterRig('red').parts.pelvis.linvel();
    const bVel = wClinch.getFighterRig('blue').parts.pelvis.linvel();
    expect(rVel.z).toBeLessThan(-0.05);
    expect(bVel.z).toBeGreaterThan(0.05);
    expect(Math.abs(bVel.x)).toBeLessThan(Math.abs(bVel.z) * 0.25);
    wClinch.dispose();
  });

  it('Ruling 4.6: explicit combatStatus lets 2v2 continue after 1 ally escapes and resolves 1v3 when all 3 enemies yield', async () => {
    // 2v2: Red 2 escapes while Red 1 stays ACTIVE -> bout remains ACTIVE
    const w2v2 = await CombatWorld.create({
      matchFormat: '2v2',
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redConflictLevel: 'evasion_flight',
      blueConflictLevel: 'lethal',
      seed: 5114,
    });
    w2v2.setAutoResetOnBoutEnd(false);
    const idleCtrl = makeCustomController('Idle2v2', () => ({ yieldIntent: 0 }));
    w2v2.setControllers(idleCtrl, idleCtrl);
    w2v2.setController('red_2', idleCtrl);
    w2v2.setController('blue_2', idleCtrl);

    translateRigXZ(w2v2.getFighterRig('red'), -0.8, 0);
    translateRigXZ(w2v2.getFighterRig('blue'), 1.0, 0);
    translateRigXZ(w2v2.getFighterRig('blue_2'), 1.2, -1.0);
    translateRigXZ(w2v2.getFighterRig('red_2'), 0, 4.2);

    stepSeconds(w2v2, 0.08);
    expect(w2v2.getFighterRig('red_2').combatStatus).toBe('ESCAPED');
    expect(w2v2.getTeamActiveFighters('red')).toEqual(['red']);
    expect(w2v2.getBoutPhase()).toBe('ACTIVE');
    expect(w2v2.getNearestEnemyId('blue')).toBe('red');
    w2v2.dispose();

    // 1v3: All 3 Blue enemies yield -> SURRENDER_ACCEPTED / BLUFF_WIN resolves cleanly for Red
    const w1v3 = await CombatWorld.create({
      matchFormat: '1v3',
      arenaId: 'flat_duel',
      rulesetId: 'bio_economic',
      redConflictLevel: 'lethal',
      blueConflictLevel: 'social_fight',
      seed: 5115,
    });
    w1v3.setAutoResetOnBoutEnd(false);
    const holdRed = makeCustomController('HoldRed', () => ({ yieldIntent: 0 }));
    const yieldBlue = makeCustomController('YieldBlue', () => ({ yieldIntent: 0.92 }));
    w1v3.setControllers(holdRed, yieldBlue);
    w1v3.setController('blue_2', yieldBlue);
    w1v3.setController('blue_3', yieldBlue);

    stepSeconds(w1v3, 0.7);
    expect(w1v3.getFighterRig('blue').combatStatus).toBe('YIELDED');
    expect(w1v3.getFighterRig('blue_2').combatStatus).toBe('YIELDED');
    expect(w1v3.getFighterRig('blue_3').combatStatus).toBe('YIELDED');
    expect(w1v3.getTeamActiveFighters('blue')).toHaveLength(0);

    stepSeconds(w1v3, 2.7);
    const phase1v3 = w1v3.getBoutPhase();
    expect(phase1v3 === 'SURRENDER_ACCEPTED' || phase1v3 === 'BLUFF_WIN').toBe(true);
    expect(w1v3.getScores().red).toBeGreaterThan(0);
    w1v3.dispose();
  });
});
