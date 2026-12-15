import { describe, expect, it } from 'vitest';
import { evaluateSingleBout } from '../src/rl/boutEvaluator';
import {
  buildHighlightPacket,
  evaluateHighlightExcitement,
} from '../src/rl/highlights';
import { DEFAULT_POLICY_ARCH, NeuralPolicy } from '../src/rl/network';
import { createHeldOutBot, NeuralPolicyController } from '../src/rl/policyController';
import { runPerturbationStressTest } from '../src/rl/probeTask';
import { HeadlessCoEvolutionRunner } from '../src/rl/trainer/coEvolution';
import {
  computeBoutActualScore,
  computeUpdatedElo,
  insertStratifiedHoFSnapshot,
  selectEloLadderMatches,
} from '../src/rl/trainer/eloLadder';
import {
  assembleTournamentPayoffMatrix,
  buildTournamentTasks,
  runTournamentMatchTask,
  type TournamentEntrant,
} from '../src/rl/trainer/tournament';
import { ScriptedFighterController } from '../src/sim/controllers';
import { HUMANOID_PARTS } from '../src/sim/humanoid';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';
import { AegisDatabase } from '../src/storage/db';

describe('Milestone 3: Expanded Arsenal, Co-Evolution, Curriculum, Persistence & Highlights', () => {
  it('1. Two-Handed Longsword: 5s compliant PD off-hand grip stability, zero NaNs, clean disarm release', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'longsword',
        seed: 3101,
      },
      {
        red: new ScriptedFighterController(101, false),
        blue: new ScriptedFighterController(202, false),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    const redWeapon = world.getWeaponRig('red');
    expect(redWeapon.spec.isTwoHanded).toBe(true);
    expect(redWeapon.offhandGripActive).toBe(true);

    // Run 5 full seconds (1,200 240Hz physics substeps)
    const steps = PHYSICS_HZ * 5;
    for (let i = 0; i < steps; i++) {
      world.stepPhysicsSubstep();
    }

    const snap = world.getSnapshot();
    for (const body of snap.bodies) {
      expect(Number.isFinite(body.position.x)).toBe(true);
      expect(Number.isFinite(body.position.y)).toBe(true);
      expect(Number.isFinite(body.position.z)).toBe(true);
      expect(Math.abs(body.position.y)).toBeLessThan(12);
    }

    // Trigger physical disarm and verify off-hand PD grip releases cleanly & ObsEncoder sees it
    const disarmed = world.disarmFighter('red', { x: 0.3, y: 1.0, z: 0.4 });
    expect(disarmed).toBe(true);
    expect(redWeapon.disarmed).toBe(true);
    expect(redWeapon.offhandGripActive).toBe(false);

    const obsAfterDisarm = world.getObservation('red');
    expect(obsAfterDisarm.proprio.hasPrimaryWeapon).toBe(false);

    world.dispose();
  });

  it('2. Spear / Polearm thrust mechanics & Sword-and-Buckler physical deflection block', async () => {
    const world = await CombatWorld.create(
      {
        rulesetId: 'hema_blossfechten',
        arenaId: 'flat_duel',
        redLoadout: 'spear',
        blueLoadout: 'sword_buckler',
        seed: 3202,
      },
      {
        red: new ScriptedFighterController(301, true),
        blue: new ScriptedFighterController(402, true),
      },
    );
    world.setAutoResetOnBoutEnd(false);

    const redWeapon = world.getWeaponRig('red');
    const blueWeapon = world.getWeaponRig('blue');
    expect(redWeapon.spec.isPolearm).toBe(true);
    expect(redWeapon.bladeColliders.length).toBe(2); // shaft + spearhead
    expect(blueWeapon.shieldBody).not.toBeNull();
    expect(blueWeapon.spec.shieldRadius).toBeCloseTo(0.175, 3);

    const blueObs = world.getObservation('blue');
    expect(blueObs.proprio.hasPrimaryWeapon).toBe(true);
    expect(blueObs.proprio.hasOffhandItem).toBe(true);

    // Controlled Buckler Block verification:
    // Move Red's ENTIRE articulated rig cohesively into buckler alignment so handJoint never yanks the blade away!
    const shieldBody = blueWeapon.shieldBody!;
    const bladeBody = redWeapon.bladeBody!;
    const sPos = shieldBody.translation();
    const bPos = bladeBody.translation();

    const targetBladePos = { x: sPos.x - 0.14, y: sPos.y - 0.12, z: sPos.z };
    const shift = {
      x: targetBladePos.x - bPos.x,
      y: targetBladePos.y - bPos.y,
      z: targetBladePos.z - bPos.z,
    };

    const redRig = world.getFighterRig('red');
    for (const part of HUMANOID_PARTS) {
      const pBody = redRig.parts[part.name];
      const cur = pBody.translation();
      pBody.setTranslation(
        { x: cur.x + shift.x, y: cur.y + shift.y, z: cur.z + shift.z },
        true,
      );
      pBody.setLinvel({ x: 5.5, y: 0, z: 0 }, true);
    }
    bladeBody.setTranslation(targetBladePos, true);
    bladeBody.setLinvel({ x: 8.5, y: 0, z: 0 }, true);

    let bucklerBlocked = false;
    const blueDamageBefore = world.getFighterRig('blue').damageTakenFromOpponent;

    for (let i = 0; i < 90; i++) {
      const events = world.stepPhysicsSubstep();
      for (const ev of events) {
        if (ev.type === 'PARRY' && ev.label.includes('BUCKLER BLOCK')) {
          bucklerBlocked = true;
        }
      }
      if (bucklerBlocked) break;
    }

    expect(bucklerBlocked).toBe(true);
    expect(world.getFighterRig('blue').damageTakenFromOpponent).toBe(blueDamageBefore);

    world.dispose();
  });

  it('3. Deterministic Highlight Replay reproduction across identical seed and policy weights', async () => {
    const redPolicy1 = new NeuralPolicy(DEFAULT_POLICY_ARCH, 777);
    const bluePolicy1 = new NeuralPolicy(DEFAULT_POLICY_ARCH, 888);
    const redPolicy2 = new NeuralPolicy(DEFAULT_POLICY_ARCH, 777);
    const bluePolicy2 = new NeuralPolicy(DEFAULT_POLICY_ARCH, 888);

    const redCtrl1 = new NeuralPolicyController(redPolicy1, {
      name: 'Replay Red',
      label: 'Red',
      fullBodyUnlock: 0.75,
    });
    const blueCtrl1 = new NeuralPolicyController(bluePolicy1, {
      name: 'Replay Blue',
      label: 'Blue',
      fullBodyUnlock: 0.75,
    });
    const redCtrl2 = new NeuralPolicyController(redPolicy2, {
      name: 'Replay Red',
      label: 'Red',
      fullBodyUnlock: 0.75,
    });
    const blueCtrl2 = new NeuralPolicyController(bluePolicy2, {
      name: 'Replay Blue',
      label: 'Blue',
      fullBodyUnlock: 0.75,
    });

    const worldA = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'sword_buckler',
      seed: 4444,
    });
    const worldB = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'sword_buckler',
      seed: 4444,
    });

    const run1 = evaluateSingleBout(worldA, redCtrl1, blueCtrl1, {
      episodeSeed: 4444,
      maxSimSeconds: 1.8,
      shapingWeight: 0,
      fullBodyUnlock: 0.75,
    });
    const pos1 = worldA.getFighterRig('red').parts.pelvis.translation();

    const run2 = evaluateSingleBout(worldB, redCtrl2, blueCtrl2, {
      episodeSeed: 4444,
      maxSimSeconds: 1.8,
      shapingWeight: 0,
      fullBodyUnlock: 0.75,
    });
    const pos2 = worldB.getFighterRig('red').parts.pelvis.translation();

    expect(run1.simSteps).toBe(run2.simSteps);
    expect(run1.damageDealt).toBeCloseTo(run2.damageDealt, 5);
    expect(run1.damageTaken).toBeCloseTo(run2.damageTaken, 5);
    expect(run1.redScore).toBe(run2.redScore);
    expect(run1.blueScore).toBe(run2.blueScore);
    expect(pos1.x).toBeCloseTo(pos2.x, 5);
    expect(pos1.z).toBeCloseTo(pos2.z, 5);

    worldA.dispose();
    worldB.dispose();
  });

  it('4. 5-Generation Asymmetric Co-Evolution (Spear vs Sword & Buckler) updates both species cleanly', async () => {
    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'spear',
      blueLoadout: 'sword_buckler',
      seed: 5500,
    });

    const runner = new HeadlessCoEvolutionRunner(202609);
    const summaries = [];
    for (let g = 0; g < 5; g++) {
      summaries.push(
        runner.runGeneration(world, {
          numPairs: 2,
          maxSimSeconds: 0.9,
          shapingWeight: 0.8,
          fullBodyUnlock: 0.5 + g * 0.1,
        }),
      );
    }

    expect(summaries.length).toBe(5);
    for (const s of summaries) {
      expect(Number.isFinite(s.redMeanFitness)).toBe(true);
      expect(Number.isFinite(s.blueMeanFitness)).toBe(true);
      expect(Number.isFinite(s.redElo)).toBe(true);
      expect(Number.isFinite(s.blueElo)).toBe(true);
    }
    // Both species must have updated their weight vectors
    expect(summaries.some((s) => s.redWeightDeltaL2 > 0)).toBe(true);
    expect(summaries.some((s) => s.blueWeightDeltaL2 > 0)).toBe(true);
    // Separate HoF pools accumulated checkpoints
    expect(runner.red.hof.length).toBeGreaterThanOrEqual(3);
    expect(runner.blue.hof.length).toBeGreaterThanOrEqual(3);

    world.dispose();
  }, 25000);

  it('5. Perturbation Stress Test (6 trials), Round-Robin Payoff Matrix, Highlight Scoring & DB Round-Trip', async () => {
    const simEnv = {
      rulesetId: 'hema_blossfechten' as const,
      arenaId: 'flat_duel' as const,
      redLoadout: 'longsword' as const,
      blueLoadout: 'sword_buckler' as const,
    };
    const world = await CombatWorld.create({
      ...simEnv,
      seed: 6100,
    });

    const policy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 909);

    // 5a. Perturbation Stress Test (6 trials: 2 friction, 2 torso shoves, 2 +20% mass)
    const stress = await runPerturbationStressTest(world, policy.getParams(), simEnv, 0.8);
    expect(stress.trialsRun).toBe(6);
    expect(stress.robustnessScorePct).toBeGreaterThanOrEqual(0);
    expect(stress.robustnessScorePct).toBeLessThanOrEqual(100);
    expect(stress.uprightSurvivalPct).toBeGreaterThanOrEqual(0);

    // 5b. Round-Robin Tournament Payoff Matrix across 3 entrants
    const entrants: TournamentEntrant[] = [
      {
        id: 'e-nn',
        name: 'Spear NN',
        kind: 'neural',
        loadout: 'spear',
        rulesetId: 'hema_blossfechten',
        elo: 1050,
        weights: Array.from(policy.getParams()),
      },
      {
        id: 'e-aggro',
        name: 'Buckler Aggro Bot',
        kind: 'held_out',
        loadout: 'sword_buckler',
        rulesetId: 'hema_blossfechten',
        elo: 1080,
        botId: 'aggressive',
        seed: 8100,
      },
      {
        id: 'e-def',
        name: 'Longsword Def Bot',
        kind: 'held_out',
        loadout: 'longsword',
        rulesetId: 'hema_blossfechten',
        elo: 1120,
        botId: 'defensive',
        seed: 9100,
      },
    ];
    const tasks = buildTournamentTasks(entrants, 1, simEnv, 70000);
    expect(tasks.length).toBe(3); // 3 choose 2 = 3 matchups

    const results = [];
    for (const t of tasks) {
      world.reconfigure(t.simEnv, true);
      results.push(runTournamentMatchTask(world, t, 1.2));
    }
    const matrix = assembleTournamentPayoffMatrix(entrants, results, 1);
    expect(matrix.standings.length).toBe(3);
    expect(matrix.winRates[0][0]).toBeNull();
    expect(matrix.winRates[0][1]).not.toBeNull();
    expect(matrix.winRates[1][0]).not.toBeNull();
    expect((matrix.winRates[0][1] ?? 0) + (matrix.winRates[1][0] ?? 0)).toBe(100);

    // 5c. Highlight excitement scoring + IndexedDB/Memory round-trip persistence
    const db = new AegisDatabase();
    const dummyTel = evaluateSingleBout(
      world,
      createHeldOutBot('aggressive', 8201),
      createHeldOutBot('passive', 7201),
      { episodeSeed: 6601, maxSimSeconds: 1.0, shapingWeight: 0 },
    );
    const excitedTel = { ...dummyTel, disarms: 1, damageDealt: 45, win: 1 };
    const hlEval = evaluateHighlightExcitement(excitedTel);
    expect(hlEval).not.toBeNull();
    expect(hlEval?.tag).toBe('PHYSICAL_DISARM');

    const packet = buildHighlightPacket({
      evalResult: hlEval!,
      telemetry: excitedTel,
      generation: 5,
      episodeSeed: 6601,
      maxSimSeconds: 2.5,
      simEnv,
      redController: {
        kind: 'neural',
        weights: Array.from(policy.getParams()),
        label: 'Red G5',
        fullBodyUnlock: 0.8,
      },
      blueController: {
        kind: 'held_out',
        botId: 'defensive',
        seed: 9100,
        label: 'Defensive Bot',
      },
    });
    await db.saveHighlight(packet);
    const savedHighlights = await db.listHighlights();
    expect(savedHighlights.length).toBe(1);
    expect(savedHighlights[0].tag).toBe('PHYSICAL_DISARM');

    await db.saveFighter({
      id: 'f-test-1',
      name: 'Spear Master G5',
      side: 'red',
      loadout: 'spear',
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      generation: 5,
      elo: 1185,
      fullBodyUnlock: 0.85,
      paramCount: policy.paramCount,
      weights: Array.from(policy.getParams()),
      createdAt: Date.now(),
    });
    const fighters = await db.listFighters();
    expect(fighters.length).toBe(1);
    expect(fighters[0].name).toBe('Spear Master G5');
    expect(fighters[0].weights.length).toBe(policy.paramCount);

    world.dispose();
  }, 25000);

  it('6. Adaptive Climbing Elo Ladder scales past 1300 against rated HoF milestones & protects peak rungs', () => {
    const hof = [
      {
        id: 'gen-0',
        generation: 0,
        elo: 1000,
        weights: new Float32Array(4),
        createdAt: 1,
      },
      {
        id: 'gen-10',
        generation: 10,
        elo: 1180,
        weights: new Float32Array(4),
        createdAt: 2,
      },
    ];

    // Simulate a steadily improving champion defeating past HoF milestones across 60 gens
    let elo = 1180;
    for (let gen = 11; gen <= 70; gen++) {
      const matches = selectEloLadderMatches({
        speciesElo: elo,
        generation: gen,
        side: 'red',
        ownHof: hof,
        coEvolutionEnabled: false,
        rngNext: () => 0.25,
      });
      expect(matches.length).toBe(3);
      expect(matches.some((m) => m.kind === 'hof')).toBe(true);

      // Champion wins HoF matches & beats anchor with strong damage lead
      const outcomes = matches.map((m) => ({
        opponentElo: m.opponentElo,
        actualScore:
          m.kind === 'anchor'
            ? computeBoutActualScore({
                win: 0,
                loss: 0,
                doubleHit: 0,
                damageDealt: 36,
                damageTaken: 4,
              })
            : 1.0,
        weight: m.weight,
      }));
      elo = computeUpdatedElo(elo, outcomes);

      const peakHoF = Math.max(...hof.map((h) => h.elo));
      if (gen % 3 === 0 || elo >= peakHoF + 40) {
        insertStratifiedHoFSnapshot(
          hof,
          {
            id: `gen-${gen}-${Math.round(elo)}`,
            generation: gen,
            elo: Math.round(elo),
            weights: new Float32Array(4),
            createdAt: gen,
          },
          20,
        );
      }
    }

    // Must break well past the old 1200-1300 scripted-bot ceiling
    expect(elo).toBeGreaterThan(1650);
    expect(hof.length).toBeLessThanOrEqual(20);
    // Peak ladder milestone must be protected by stratified HoF retention
    const maxHofElo = Math.max(...hof.map((h) => h.elo));
    expect(maxHofElo).toBeGreaterThan(1600);

    // Regressing champion losing to HoF milestones must lose Elo (no free inflation)
    const beforeLoss = elo;
    const lossMatches = selectEloLadderMatches({
      speciesElo: elo,
      generation: 71,
      side: 'red',
      ownHof: hof,
      coEvolutionEnabled: false,
      rngNext: () => 0.25,
    });
    const afterLoss = computeUpdatedElo(
      beforeLoss,
      lossMatches.map((m) => ({
        opponentElo: m.opponentElo,
        actualScore: 0.0,
        weight: m.weight,
      })),
    );
    expect(afterLoss).toBeLessThan(beforeLoss - 10);
  });
});
