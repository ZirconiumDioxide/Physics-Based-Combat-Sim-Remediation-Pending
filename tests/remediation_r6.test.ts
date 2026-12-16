import { describe, expect, it } from 'vitest';
import {
  ACTION_DIM,
  ActionAdapter,
  computeYieldIntent,
  encodeFighterActionToRL,
  MOTOR_ACTION_DIM,
  YIELD_ACTION_INDEX,
} from '../src/rl/actionAdapter';
import {
  DEFAULT_POLICY_ARCH,
  NeuralPolicy,
  type SerializedNeuralPolicy,
} from '../src/rl/network';
import {
  CONTEXT_DIM,
  CONTEXT_IDX,
  encodeCoPlayers,
  FactoredObsEncoder,
  PROPRIO_DIM,
  PROPRIO_IDX,
} from '../src/rl/v2/factoredObs';
import {
  createStepTape,
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
  type RL2PolicyJSON,
  type StepTape,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { ENTITY_TOKEN_DIM, MAX_CO_PLAYERS } from '../src/rl/v2/entityAttention';
import {
  computeStepRewardChannels,
  VALUE_CHANNELS,
} from '../src/rl/v2/rewardChannels';
import { SeededPRNG } from '../src/rl/prng';
import { ObservationBuilder, TACTILE_DELAY_SEC } from '../src/sim/observations';
import { CombatWorld } from '../src/sim/world';
import type { Action, AgentController, CombatEvent, Observation } from '../src/sim/types';

class StaticYawController implements AgentController {
  public readonly name = 'StaticYaw';
  constructor(private readonly yaw: number) {}
  public reset(): void {}
  public decide(obs: Observation): Action {
    return {
      moveVelocityXZ: { x: 0, y: 0, z: 0 },
      facingYaw: this.yaw,
      pelvisHeightOffset: 0,
      torsoLeanPitch: 0,
      torsoTwistYaw: 0,
      jointTargets: {},
      yieldIntent: 0,
      intentLabel: 'Static',
      isAttacking: false,
      attackPhase: 'idle',
      guardPose: 'alber',
    };
  }
}

describe('Remediation R6 — Dossier V Sensory Honesty, Symmetric 22D Control, FactoredObs v2 & Zero-Bias Rewards', () => {
  it('Ruling 5.1: eliminates telepathic attack flags, delays oppYielded, enforces head-gaze/pillar occlusion, emits coarse rear audio, and routes tactile forces at ~70ms', async () => {
    // 1. Check Observation schema has zero telepathic attack/phase fields & delays oppYielded
    let blueShouldYield = false;
    const blueCtrl: AgentController = {
      name: 'ToggleYield',
      reset() {},
      decide(obs: Observation): Action {
        return {
          moveVelocityXZ: { x: 0, y: 0, z: 0 },
          facingYaw: -Math.PI * 0.5,
          pelvisHeightOffset: 0,
          torsoLeanPitch: 0,
          torsoTwistYaw: 0,
          jointTargets: {},
          yieldIntent: blueShouldYield ? 1.0 : 0,
          intentLabel: blueShouldYield ? 'Yielding' : 'Static',
          isAttacking: false,
          attackPhase: 'idle',
          guardPose: 'alber',
        };
      },
    };
    const world = await CombatWorld.create(
      {
        rulesetId: 'bio_economic',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'longsword',
        redConflictLevel: 'lethal',
        blueConflictLevel: 'social_fight',
        observationLatencyMs: 210,
        seed: 6101,
      },
      {
        red: new StaticYawController(Math.PI * 0.5),
        blue: blueCtrl,
      },
    );
    world.setAutoResetOnBoutEnd(false);

    const obsInit = world.getObservation('red');
    expect('opponentIsAttacking' in obsInit.entities).toBe(false);
    expect('opponentAttackPhase' in obsInit.entities).toBe(false);
    expect(obsInit.entities.opponentVisible).toBe(true);
    expect(obsInit.entities.opponentVisibility).toBeCloseTo(1.0, 2);

    // Advance 1 controller tick (8 substeps) with blueShouldYield=true so lastActions.blue holds yieldIntent=1.0
    blueShouldYield = true;
    for (let s = 0; s < 8; s++) world.stepPhysicsSubstep();
    const blueRig = world.getFighterRig('blue');
    blueRig.yielded = true;
    const yieldFlipTime = world.getSimTime();

    // Advance 8 substeps (~33 ms < 210 ms visual delay): NOT observed yet!
    for (let s = 0; s < 8; s++) world.stepPhysicsSubstep();
    const obsTooSoon = world.getObservation('red');
    expect(world.getSimTime() - yieldFlipTime).toBeLessThan(0.15);
    expect(obsTooSoon.entities.opponentYielded).toBe(false);
    expect(obsTooSoon.oppYielded).toBe(false);

    // Advance past 250 ms (> 210 ms visual delay): oppYielded becomes visible!
    for (let s = 0; s < 64; s++) world.stepPhysicsSubstep();
    const obsAfterDelay = world.getObservation('red');
    expect(obsAfterDelay.entities.opponentYielded).toBe(true);
    expect(obsAfterDelay.oppYielded).toBe(true);
    world.dispose();

    // 2. Blind rear cone (> 100 deg) masks visibility, zeroes coPlayer token14, emits coarse audio when moving briskly
    const rearWorld = await CombatWorld.create(
      {
        rulesetId: 'earnest_duel',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 6102,
      },
      {
        red: new StaticYawController(-Math.PI * 0.5), // Facing away (-X)!
        blue: new StaticYawController(-Math.PI * 0.5),
      },
    );
    rearWorld.setAutoResetOnBoutEnd(false);
    rearWorld.applyScenarioPlacement({
      redX: -0.9,
      redZ: 0,
      blueX: 0.9,
      blueZ: 0,
      blueVelX: -2.6, // moving briskly behind Red's head!
    });
    // Settle 2 substeps so head rotation aligns with -PI/2 yaw (turning away from +X)
    for (let i = 0; i < 6; i++) rearWorld.stepPhysicsSubstep();

    // Rotate red head directly away for clean deterministic cone test
    const rHead = rearWorld.getFighterRig('red').parts.head;
    rHead.setRotation(
      { x: 0, y: Math.sin(-Math.PI * 0.25), z: 0, w: Math.cos(-Math.PI * 0.25) },
      true,
    );
    const rearObs = rearWorld.getObservation('red');
    expect(rearObs.entities.opponentVisible).toBe(false);
    expect(rearObs.entities.opponentVisibility).toBe(0);
    expect(rearObs.entities.opponentWeaponPos).toBeNull();
    expect(rearObs.entities.opponentArmorSummary?.headPlate ?? 0).toBe(0);
    // Co-player entry is occluded & token14 strictly zeroed
    expect(rearObs.coPlayers?.length).toBe(1);
    expect(rearObs.coPlayers?.[0].isVisible).toBe(false);
    expect(rearObs.coPlayers?.[0].token14.every((v) => v === 0)).toBe(true);
    expect(encodeCoPlayers(rearObs).count).toBe(0);
    // Coarse audio reports unseen moving threat behind head
    expect(rearObs.entities.audioPresence?.intensity ?? 0).toBeGreaterThan(0.1);
    rearWorld.dispose();

    // 3. Stone pillar LOS occlusion in pillars_obstacles
    const pillarWorld = await CombatWorld.create(
      {
        rulesetId: 'earnest_duel',
        arenaId: 'pillars_obstacles',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 6103,
      },
      {
        red: new StaticYawController(Math.PI), // Facing -Z directly toward pillar_nw (-2.4, -2.2)
        blue: new StaticYawController(0),
      },
    );
    pillarWorld.setAutoResetOnBoutEnd(false);
    pillarWorld.applyScenarioPlacement({
      redX: -2.4,
      redZ: 0.2,
      blueX: -2.4,
      blueZ: -4.2, // directly behind pillar_nw!
    });
    const pHead = pillarWorld.getFighterRig('red').parts.head;
    pHead.setRotation({ x: 0, y: 1, z: 0, w: 0 }, true); // +Z local rotated 180 deg -> -Z world (toward pillar_nw)
    const occObs = pillarWorld.getObservation('red');
    expect(occObs.entities.opponentVisible).toBe(false);
    expect(occObs.entities.opponentVisibility).toBe(0);
    pillarWorld.dispose();

    // 4. Tactile ~70 ms delay buffer verification
    const obsBuilder = new ObservationBuilder();
    const dummyWorld = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      seed: 6104,
    });
    const rRig = dummyWorld.getFighterRig('red');
    const bRig = dummyWorld.getFighterRig('blue');
    const rWep = dummyWorld.getWeaponRig('red');
    const bWep = dummyWorld.getWeaponRig('blue');
    const arena = {
      id: 'flat_duel' as const,
      name: 'Flat',
      description: '',
      floorY: 0,
      playableHalfWidth: 4,
      playableHalfDepth: 4,
      spawnDistance: 1.72,
      staticBoxes: [],
      dynamicProps: [],
    };

    obsBuilder.recordImmediateBladeContactForce('red', { x: 160, y: 0, z: 0 }, 0.5);
    const earlyTactile = obsBuilder.buildObservation({
      simTime: 0.53,
      visualDelayMs: 200,
      selfRig: rRig,
      selfWeapon: rWep,
      oppRig: bRig,
      oppWeapon: bWep,
      arena,
      rulesetId: 'hema_blossfechten',
      weaponPreset: 'longsword',
      dynamicPropStates: [],
    });
    expect(earlyTactile.proprio.bladeContactMagnitude).toBe(0);

    const arrivedTactile = obsBuilder.buildObservation({
      simTime: 0.5 + TACTILE_DELAY_SEC + 0.005,
      visualDelayMs: 200,
      selfRig: rRig,
      selfWeapon: rWep,
      oppRig: bRig,
      oppWeapon: bWep,
      arena,
      rulesetId: 'hema_blossfechten',
      weaponPreset: 'longsword',
      dynamicPropStates: [],
    });
    expect(arrivedTactile.proprio.bladeContactMagnitude).toBeGreaterThan(150);
    dummyWorld.dispose();
  });

  it('Ruling 5.3: enforces 22D symmetric ActionAdapter with zero joint stiffness/damping overrides, exact round-trip, and legacy 14D/15D migration', async () => {
    expect(ACTION_DIM).toBe(22);
    expect(MOTOR_ACTION_DIM).toBe(21);
    expect(YIELD_ACTION_INDEX).toBe(21);

    const world = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'sword_buckler',
      blueLoadout: 'arming_sword',
      seed: 6301,
    });
    const obsBuckler = world.getObservation('red');
    const obsSword = world.getObservation('blue');

    // Identical mirrored L/R raw inputs produce identical mirrored jointTargets on BOTH presets (zero sword_buckler hack!)
    const rawSym = new Float32Array(ACTION_DIM);
    rawSym[7] = 0.65; // clavicleR
    rawSym[8] = 0.45; // shoulderR pitch
    rawSym[9] = 0.35; // shoulderR yaw (cross-body)
    rawSym[10] = 0.25; // shoulderR roll
    rawSym[11] = -0.3; // elbowR flex
    rawSym[12] = 0.4; // wristR pitch
    rawSym[13] = 0.5; // wristR roll
    // Mirror exact values onto L arm (14..20)
    rawSym[14] = 0.65;
    rawSym[15] = 0.45;
    rawSym[16] = 0.35;
    rawSym[17] = 0.25;
    rawSym[18] = -0.3;
    rawSym[19] = 0.4;
    rawSym[20] = 0.5;

    const adapterA = new ActionAdapter(0, 1.0);
    const adapterB = new ActionAdapter(0, 1.0);
    const actBuckler = adapterA.decode(rawSym, obsBuckler, 1 / 30);
    const actSword = adapterB.decode(rawSym, obsSword, 1 / 30);

    // Zero hardcoded stiffness or damping overrides on ANY jointTarget
    for (const jt of Object.values(actBuckler.jointTargets)) {
      expect(jt?.stiffness).toBeUndefined();
      expect(jt?.damping).toBeUndefined();
    }

    // Pose matches across weapon presets (no sword_buckler override)
    expect(actBuckler.jointTargets.shoulderL?.eulerXYZ.x).toBeCloseTo(
      actSword.jointTargets.shoulderL!.eulerXYZ.x,
      6,
    );
    // Exact bilateral mirror symmetry between Right (7..13) & Left (14..20) chains
    expect(actBuckler.jointTargets.shoulderL?.eulerXYZ.x).toBeCloseTo(
      actBuckler.jointTargets.shoulderR!.eulerXYZ.x,
      6,
    );
    expect(actBuckler.jointTargets.shoulderL?.eulerXYZ.y).toBeCloseTo(
      -actBuckler.jointTargets.shoulderR!.eulerXYZ.y,
      6,
    );
    expect(actBuckler.jointTargets.shoulderL?.eulerXYZ.z).toBeCloseTo(
      -actBuckler.jointTargets.shoulderR!.eulerXYZ.z,
      6,
    );
    expect(actBuckler.jointTargets.elbowL?.eulerXYZ.x).toBeCloseTo(
      actBuckler.jointTargets.elbowR!.eulerXYZ.x,
      6,
    );
    expect(actBuckler.jointTargets.wristL?.eulerXYZ.x).toBeCloseTo(
      actBuckler.jointTargets.wristR!.eulerXYZ.x,
      6,
    );
    expect(actBuckler.jointTargets.wristL?.eulerXYZ.z).toBeCloseTo(
      -actBuckler.jointTargets.wristR!.eulerXYZ.z,
      6,
    );
    expect(actBuckler.jointTargets.clavicleL?.eulerXYZ.y).toBeCloseTo(
      -actBuckler.jointTargets.clavicleR!.eulerXYZ.y,
      6,
    );

    // Analytical round-trip invertibility < 1e-4 across full 22D space
    rawSym[0] = 0.6;
    rawSym[1] = -0.35;
    rawSym[2] = 0.25;
    rawSym[3] = -0.4;
    rawSym[4] = 0.3;
    rawSym[5] = -0.5;
    rawSym[6] = 0.55;
    rawSym[21] = 0.65;
    const dec = adapterA.decode(rawSym, obsSword, 1 / 30);
    const reEnc = encodeFighterActionToRL(dec, obsSword, 1 / 30, 1.0);
    let maxErr = 0;
    for (let i = 0; i < MOTOR_ACTION_DIM; i++) {
      maxErr = Math.max(maxErr, Math.abs(reEnc[i] - rawSym[i]));
    }
    expect(maxErr).toBeLessThan(1e-4);
    expect(computeYieldIntent(reEnc[YIELD_ACTION_INDEX])).toBeCloseTo(
      dec.yieldIntent!,
      4,
    );

    // Legacy 15D -> 22D RL2PolicyJSON & SerializedNeuralPolicy migration cleanly succeeds
    const leg15Arch: RL2ArchConfig = {
      ...DEFAULT_RL2_ARCH,
      proprioDim: 51,
      contextDim: 54,
      actionDim: 15,
    };
    const leg15Net = new RL2ActorCritic(leg15Arch, 6302);
    const leg15Json: RL2PolicyJSON = leg15Net.toJSON(
      new RunningMeanStd(51),
      new RunningMeanStd(54),
      { label: 'Pre-R6 15D Checkpoint' },
    );
    const migrated15 = RL2ActorCritic.fromJSON(leg15Json);
    expect(migrated15.network.arch.actionDim).toBe(22);
    const full15 = RL2ActorCritic.upgradeCheckpointToArch(
      migrated15.network,
      migrated15.proprioRms,
      migrated15.contextRms,
      DEFAULT_RL2_ARCH,
    );
    expect(full15.network.arch.proprioDim).toBe(PROPRIO_DIM);
    expect(full15.network.arch.contextDim).toBe(CONTEXT_DIM);
    expect(full15.network.arch.actionDim).toBe(22);

    const mlp15 = new NeuralPolicy({ ...DEFAULT_POLICY_ARCH, actionDim: 15 }, 6303);
    const mlpJson15: SerializedNeuralPolicy = mlp15.toJSON();
    const migratedMlp = NeuralPolicy.fromJSON(mlpJson15);
    expect(migratedMlp.arch.actionDim).toBe(22);

    world.dispose();
  });

  it('Rulings 5.4, 5.5 & 5.6: separates proprio slots cleanly, encodes armor & occlusion, applies deterministic seeded tunnel-vision noise, and computes obstacle rays, trippables & escape exits', async () => {
    // 1. Separate bleedRateNorm vs acidosisFraction & stress vs instantMetNorm, plus full_plate vs unarmored summary
    const armorWorld = await CombatWorld.create(
      {
        rulesetId: 'hema_harnischfechten',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 6401,
      },
      {
        red: new StaticYawController(Math.PI * 0.5),
        blue: new StaticYawController(-Math.PI * 0.5),
      },
    );
    armorWorld.setAutoResetOnBoutEnd(false);

    const encoder = new FactoredObsEncoder();
    const baseObs = armorWorld.getObservation('red');
    const baseEnc = encoder.encode(
      baseObs,
      undefined,
      undefined,
      new Float32Array(PROPRIO_DIM),
      new Float32Array(CONTEXT_DIM),
    );
    expect(baseEnc.proprio.length).toBe(PROPRIO_DIM);
    expect(baseEnc.context.length).toBe(CONTEXT_DIM);
    // full_plate blue opponent shows clear chest/head plate in contextVec when visible
    expect(baseEnc.context[CONTEXT_IDX.headPlate]).toBeGreaterThan(0.5);
    expect(baseEnc.context[CONTEXT_IDX.chestPlate]).toBeGreaterThan(0.5);

    // Bleed trauma changes bleedRateNorm without changing acidosisFraction
    const acidosisBefore = baseEnc.proprio[PROPRIO_IDX.acidosisFraction];
    const metBefore = baseEnc.proprio[PROPRIO_IDX.instantMetNorm];
    const stressBefore = baseEnc.proprio[PROPRIO_IDX.stress];
    armorWorld.applyDirectTrauma('red', {
      bodyPart: 'chest',
      hitType: 'THRUST',
      damage: 32,
      impulse: 14,
      armorRating: 0,
      isSpearhead: true,
    });
    const bleedObs = armorWorld.getObservation('red');
    const bleedEnc = encoder.encode(bleedObs);
    expect(bleedEnc.proprio[PROPRIO_IDX.bleedRateNorm]).toBeGreaterThan(0.15);
    expect(bleedEnc.proprio[PROPRIO_IDX.acidosisFraction]).toBeCloseTo(acidosisBefore, 4);
    // Stress increases from spike independently of instantMetNorm
    expect(bleedEnc.proprio[PROPRIO_IDX.stress]).toBeGreaterThan(stressBefore);
    expect(bleedEnc.proprio[PROPRIO_IDX.instantMetNorm]).toBeCloseTo(metBefore, 4);
    armorWorld.dispose();

    // 2. Deterministic seeded Gaussian noise & true peripheral tunnel vision (fovea sharp, >50 deg noisy)
    const makeNoiseFixture = async (yawBlueOffsetRad: number) => {
      const w = await CombatWorld.create({
        rulesetId: 'earnest_duel',
        arenaId: 'flat_duel',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 6501,
      });
      w.setAutoResetOnBoutEnd(false);
      // Place red at (0,0), facing +Z (yaw = 0)
      const r = w.getFighterRig('red');
      const b = w.getFighterRig('blue');
      const dist = 2.6;
      w.applyScenarioPlacement({
        redX: 0,
        redZ: 0,
        blueX: Math.sin(yawBlueOffsetRad) * dist,
        blueZ: Math.cos(yawBlueOffsetRad) * dist,
      });
      r.facingYaw = 0;
      r.parts.head.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
      r.physiology.stress = 0.96; // peak stress tunnel vision!
      return { w, r, b };
    };

    // Sample centered (0 deg) vs peripheral (60 deg) across 30 deterministic stepIndex draws
    const foveaFx = await makeNoiseFixture(0);
    const periFx = await makeNoiseFixture((60 * Math.PI) / 180);
    const builderA = new ObservationBuilder();
    const builderB = new ObservationBuilder();
    const arenaFlat = {
      id: 'flat_duel' as const,
      name: 'Flat',
      description: '',
      floorY: 0,
      playableHalfWidth: 4,
      playableHalfDepth: 4,
      spawnDistance: 1.72,
      staticBoxes: [],
      dynamicProps: [],
    };
    const trueBlueFovea = foveaFx.b.parts.pelvis.translation();
    const trueBluePeri = periFx.b.parts.pelvis.translation();

    let foveaErrSum = 0;
    let periErrSum = 0;
    const replaySampleA: number[] = [];
    const replaySampleB: number[] = [];

    for (let k = 0; k < 30; k++) {
      const obsF = builderA.buildObservation({
        simTime: k * 0.033,
        visualDelayMs: 200,
        selfRig: foveaFx.r,
        selfWeapon: foveaFx.w.getWeaponRig('red'),
        oppRig: foveaFx.b,
        oppWeapon: foveaFx.w.getWeaponRig('blue'),
        arena: arenaFlat,
        rulesetId: 'earnest_duel',
        weaponPreset: 'arming_sword',
        dynamicPropStates: [],
        worldSeed: 9001,
        stepIndex: k,
      });
      const obsP = builderB.buildObservation({
        simTime: k * 0.033,
        visualDelayMs: 200,
        selfRig: periFx.r,
        selfWeapon: periFx.w.getWeaponRig('red'),
        oppRig: periFx.b,
        oppWeapon: periFx.w.getWeaponRig('blue'),
        arena: arenaFlat,
        rulesetId: 'earnest_duel',
        weaponPreset: 'arming_sword',
        dynamicPropStates: [],
        worldSeed: 9001,
        stepIndex: k,
      });
      foveaErrSum += Math.hypot(
        obsF.entities.opponentPelvisPos.x - trueBlueFovea.x,
        obsF.entities.opponentPelvisPos.z - trueBlueFovea.z,
      );
      periErrSum += Math.hypot(
        obsP.entities.opponentPelvisPos.x - trueBluePeri.x,
        obsP.entities.opponentPelvisPos.z - trueBluePeri.z,
      );
      replaySampleA.push(obsP.entities.opponentPelvisPos.x);
    }

    // Re-run builderB with identical seed & steps -> 100% bit-exact deterministic replay
    const builderReplay = new ObservationBuilder();
    for (let k = 0; k < 30; k++) {
      const obsP2 = builderReplay.buildObservation({
        simTime: k * 0.033,
        visualDelayMs: 200,
        selfRig: periFx.r,
        selfWeapon: periFx.w.getWeaponRig('red'),
        oppRig: periFx.b,
        oppWeapon: periFx.w.getWeaponRig('blue'),
        arena: arenaFlat,
        rulesetId: 'earnest_duel',
        weaponPreset: 'arming_sword',
        dynamicPropStates: [],
        worldSeed: 9001,
        stepIndex: k,
      });
      replaySampleB.push(obsP2.entities.opponentPelvisPos.x);
    }

    expect(periErrSum / 30).toBeGreaterThan((foveaErrSum / 30) * 4);
    expect(replaySampleA).toEqual(replaySampleB);
    foveaFx.w.dispose();
    periFx.w.dispose();

    // 3. 8 Obstacle rays, nearestTrippable, and escapeExitBearing in courtyard_ambush
    const courtWorld = await CombatWorld.create(
      {
        rulesetId: 'bio_economic',
        arenaId: 'courtyard_ambush',
        redLoadout: 'arming_sword',
        blueLoadout: 'arming_sword',
        seed: 6601,
      },
      {
        red: new StaticYawController(Math.PI * 0.5), // Facing +X (east wall at x=5.0)
        blue: new StaticYawController(-Math.PI * 0.5),
      },
    );
    courtWorld.setAutoResetOnBoutEnd(false);
    // Place red near east wall (+X=4.0 -> wall ~1.0m forward, exit doorway far west -X=-5.0)
    courtWorld.applyScenarioPlacement({
      redX: 3.9,
      redZ: 0.0,
      blueX: -1.5,
      blueZ: 0.0,
    });
    const courtObs = courtWorld.getObservation('red');
    expect(courtObs.obstacleRays8?.length).toBe(8);
    // Ray 0 looks straight +X toward east wall ~1.1m away (< 0.5 normalized out of 4.5m)
    expect(courtObs.obstacleRays8![0]).toBeLessThan(0.45);
    // nearestTrippable detects cobblestone or floor prop cleanly
    expect(courtObs.nearestTrippable).toBeDefined();
    expect(courtObs.nearestTrippable![2]).toBeLessThan(8.0);
    // escapeExitBearing points toward west courtyard doorway (-X -> heading-local -Z!)
    expect(courtObs.escapeExitBearing).toBeDefined();
    expect(courtObs.escapeExitBearing![1]).toBeLessThan(-0.5);
    courtWorld.dispose();
  });

  it('Ruling 5.2 & RL2 22D Gradcheck: computes rReach from actual tip, zeros all shaping at shapingWeight=0, supports 1v3, aligns death >= 5*prize & social norms, and passes gradcheck < 2e-3', async () => {
    // 1. PARRY & actionEnergy at shapingWeight === 0 produce ZERO artificial shaping reward
    const w0 = await CombatWorld.create({
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'longsword',
      blueLoadout: 'longsword',
      seed: 6201,
    });
    w0.setAutoResetOnBoutEnd(false);
    const fakeParry: CombatEvent[] = [
      {
        id: 1,
        time: 0.2,
        type: 'PARRY',
        attacker: 'red',
        defender: 'blue',
        position: { x: 0, y: 1, z: 0 },
        normal: { x: 1, y: 0, z: 0 },
        forceVector: { x: 100, y: 0, z: 0 },
        impactSpeed: 5,
        edgeAlignment: 1,
        axialAlignment: 0,
        impulse: 10,
        damage: 0,
        label: 'PARRY',
        heavy: false,
      },
    ];
    const chZeroLowAct = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: fakeParry,
      actionEnergy: 0,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 0,
    });
    const chZeroHighAct = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: fakeParry,
      actionEnergy: 6,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 0,
    });
    expect(chZeroLowAct.channels.prize).toBe(0);
    expect(chZeroLowAct.channels.energy).toBeCloseTo(chZeroHighAct.channels.energy, 8);

    // 2. rReach uses true blade tip (rotating handR around Y so blade +Z aims AT blue torso vs away from blue torso at same hilt pos)
    const rRig = w0.getFighterRig('red');
    const bRig = w0.getFighterRig('blue');
    // Yaw +90 deg around Y maps handR weapon +Z axis to +X (straight toward Blue)
    rRig.parts.handR.setRotation(
      { x: 0, y: Math.sin(Math.PI * 0.25), z: 0, w: Math.cos(Math.PI * 0.25) },
      true,
    );
    const chTipToward = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: [],
      actionEnergy: 0,
      controlDt: 1 / 30,
      shapingWeight: 1.0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 0,
    });
    // Yaw -90 deg around Y maps handR weapon +Z axis to -X (away from Blue) at identical hand/hilt world position!
    rRig.parts.handR.setRotation(
      { x: 0, y: Math.sin(-Math.PI * 0.25), z: 0, w: Math.cos(-Math.PI * 0.25) },
      true,
    );
    const chTipAway = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: [],
      actionEnergy: 0,
      controlDt: 1 / 30,
      shapingWeight: 1.0,
      terminalPhase: null,
      isTimeout: false,
      damageDealtTotal: 0,
      damageTakenTotal: 0,
    });
    expect(chTipToward.channels.prize).toBeGreaterThan(chTipAway.channels.prize);

    // 3. Death penalty strictly dominates single-bout prize (|death| >= 5 * cleanWinPrize)
    bRig.yielded = true;
    const realWinRes = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: [],
      actionEnergy: 0,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: 'SURRENDER_ACCEPTED',
      isTimeout: false,
      damageDealtTotal: 20,
      damageTakenTotal: 0,
    });
    bRig.yielded = false;
    expect(realWinRes.channels.prize).toBeGreaterThan(1.2);
    expect(realWinRes.channels.restraint).toBe(0);

    // Trigger hemorrhagic collapse / arterial death on red
    rRig.physiology.bloodVolumeMl = rRig.physiology.maxBloodVolumeMl * 0.45;
    rRig.physiology.bloodFraction = 0.45;
    rRig.physiology.hemorrhagicCollapse = true;
    const deathRes = computeStepRewardChannels({
      world: w0,
      fighterId: 'red',
      stepEvents: [],
      actionEnergy: 0,
      controlDt: 1 / 30,
      shapingWeight: 0,
      terminalPhase: null,
      isTimeout: true,
      damageDealtTotal: 0,
      damageTakenTotal: 60,
    });
    expect(Math.abs(deathRes.channels.death)).toBeGreaterThanOrEqual(
      5 * realWinRes.channels.prize,
    );
    w0.dispose();

    // 4. Multi-fighter 1v3 computes finite distinct rewards for all 4 fighters
    const mWorld = await CombatWorld.create({
      rulesetId: 'earnest_duel',
      arenaId: 'flat_duel',
      matchFormat: '1v3',
      redLoadout: 'longsword',
      blueLoadout: 'arming_sword',
      seed: 6202,
    });
    mWorld.setAutoResetOnBoutEnd(false);
    for (const fid of ['red', 'blue', 'blue_2', 'blue_3']) {
      const res = computeStepRewardChannels({
        world: mWorld,
        fighterId: fid,
        stepEvents: [],
        actionEnergy: 0.2,
        controlDt: 1 / 30,
        shapingWeight: 0.5,
        terminalPhase: null,
        isTimeout: false,
        damageDealtTotal: 0,
        damageTakenTotal: 0,
      });
      expect(Number.isFinite(res.channels.prize)).toBe(true);
      expect(Number.isFinite(res.channels.energy)).toBe(true);
    }
    mWorld.dispose();

    // 5. Normative alignment: peasant_commune punishes executing yielded foe, bandolero_band rewards it
    const makeSocialExecWorld = async (communityId: 'peasant_commune' | 'bandolero_band') => {
      const sw = await CombatWorld.create({
        rulesetId: 'bio_economic',
        arenaId: 'flat_duel',
        redLoadout: 'longsword',
        blueLoadout: 'arming_sword',
        redConflictLevel: 'no_quarter',
        blueConflictLevel: 'social_fight',
        allowEscalation: false,
        witnesses: [
          {
            id: 'bystander_1',
            kind: 'bystander',
            communityId,
            credibility: 0.95,
            consciousAndAlive: true,
          },
        ],
        seed: 6203,
      });
      sw.setAutoResetOnBoutEnd(false);
      sw.getFighterRig('blue').yielded = true;
      sw.getFighterRig('red').socialActsCommitted.push('EXECUTE_YIELDED_FOE');
      const res = computeStepRewardChannels({
        world: sw,
        fighterId: 'red',
        stepEvents: [],
        actionEnergy: 0,
        controlDt: 1 / 30,
        shapingWeight: 0,
        terminalPhase: 'SURRENDER_EXECUTED',
        isTimeout: false,
        damageDealtTotal: 45,
        damageTakenTotal: 0,
      });
      sw.dispose();
      return res.channels;
    };
    const peasantCh = await makeSocialExecWorld('peasant_commune');
    const banditCh = await makeSocialExecWorld('bandolero_band');
    expect(peasantCh.restraint).toBeLessThan(-3.0);
    expect(banditCh.restraint).toBe(0);
    expect(banditCh.prize).toBeGreaterThan(peasantCh.prize);

    // 6. Central finite-difference gradcheck on 22D RL2ActorCritic + 97D/87D sizes
    const rng = new SeededPRNG(6299);
    const tinyArch: RL2ArchConfig = {
      proprioDim: 12,
      contextDim: 10,
      proprioProjDim: 6,
      encDim: 8,
      hiddenDim: 8,
      numExperts: 4,
      expertHiddenDim: 6,
      actionDim: ACTION_DIM, // 22D
      valueChannels: VALUE_CHANNELS, // 5
      criticHiddenDim: 8,
      gateAlpha: 0.65,
      entityDim: ENTITY_TOKEN_DIM,
      entityAttnDim: 6,
      maxEntities: MAX_CO_PLAYERS,
      episodicSlots: 6,
      episodicAttnDim: 4,
      episodicStride: 2,
    };
    const net = new RL2ActorCritic(tinyArch, 6299);
    const T = 4;
    const pSeq: Float32Array[] = [];
    const cSeq: Float32Array[] = [];
    const coSeq: Float32Array[] = [];
    const coCnt: number[] = [];
    const tgtMu: Float64Array[] = [];
    const tgtVal: Float64Array[] = [];
    const tgtDanger: number[] = [];
    const dones = new Uint8Array(T);
    const tapes: StepTape[] = Array.from({ length: T }, () => createStepTape(tinyArch));

    for (let t = 0; t < T; t++) {
      const p = new Float32Array(tinyArch.proprioDim);
      const c = new Float32Array(tinyArch.contextDim);
      const co = new Float32Array(MAX_CO_PLAYERS * ENTITY_TOKEN_DIM);
      for (let i = 0; i < p.length; i++) p[i] = rng.nextGaussian() * 0.4;
      for (let i = 0; i < c.length; i++) c[i] = rng.nextGaussian() * 0.4;
      for (let i = 0; i < co.length; i++) co[i] = rng.nextGaussian() * 0.3;
      pSeq.push(p);
      cSeq.push(c);
      coSeq.push(co);
      coCnt.push(2);
      const tm = new Float64Array(ACTION_DIM);
      for (let i = 0; i < ACTION_DIM; i++) tm[i] = rng.nextGaussian() * 0.4;
      tgtMu.push(tm);
      const tv = new Float64Array(VALUE_CHANNELS);
      for (let i = 0; i < VALUE_CHANNELS; i++) tv[i] = rng.nextGaussian() * 0.5;
      tgtVal.push(tv);
      tgtDanger.push(t % 2 === 0 ? 1 : 0);
    }

    const evalLoss = (record: boolean): number => {
      let h = new Float32Array(tinyArch.hiddenDim);
      let w = new Float32Array(tinyArch.numExperts).fill(1 / tinyArch.numExperts);
      let loss = 0;
      for (let t = 0; t < T; t++) {
        const out = net.forwardStep(
          pSeq[t],
          cSeq[t],
          h,
          w,
          record ? tapes[t] : undefined,
          coSeq[t],
          coCnt[t],
        );
        h = out.hNext;
        w = out.wHat;
        for (let k = 0; k < ACTION_DIM; k++) {
          const d = out.mu[k] - tgtMu[t][k];
          loss += 0.5 * d * d + 0.1 * out.logStd[k] * out.logStd[k];
        }
        for (let ch = 0; ch < VALUE_CHANNELS; ch++) {
          const d = out.values[ch] - tgtVal[t][ch];
          loss += 0.5 * d * d;
        }
        const pr = Math.max(1e-7, Math.min(1 - 1e-7, out.pDanger));
        loss += -(tgtDanger[t] * Math.log(pr) + (1 - tgtDanger[t]) * Math.log(1 - pr));
      }
      return loss;
    };

    evalLoss(true);
    const dMuSeq: Float64Array[] = [];
    const dLsSeq: Float64Array[] = [];
    const dValSeq: Float64Array[] = [];
    const dDangerSeq = new Float64Array(T);
    const lsOff = net.layout.slices.logStd.offset;
    for (let t = 0; t < T; t++) {
      const dm = new Float64Array(ACTION_DIM);
      const dl = new Float64Array(ACTION_DIM);
      const dv = new Float64Array(VALUE_CHANNELS);
      for (let k = 0; k < ACTION_DIM; k++) {
        dm[k] = tapes[t].mu[k] - tgtMu[t][k];
        dl[k] = 0.2 * net.params[lsOff + k];
      }
      for (let ch = 0; ch < VALUE_CHANNELS; ch++) {
        dv[ch] = tapes[t].values[ch] - tgtVal[t][ch];
      }
      dDangerSeq[t] = tapes[t].pDanger - tgtDanger[t];
      dMuSeq.push(dm);
      dLsSeq.push(dl);
      dValSeq.push(dv);
    }

    net.zeroGrads();
    net.backwardSequence(tapes, dMuSeq, dLsSeq, dValSeq, dDangerSeq, dones, false);
    const ana = new Float64Array(net.grads);

    const eps = 1e-3;
    let dot = 0;
    let nA = 0;
    let nN = 0;
    let diffSq = 0;
    for (let idx = 0; idx < net.paramCount; idx += 7) {
      const orig = net.params[idx];
      net.params[idx] = orig + eps;
      const lp = evalLoss(false);
      net.params[idx] = orig - eps;
      const lm = evalLoss(false);
      net.params[idx] = orig;
      const numG = (lp - lm) / (2 * eps);
      const aG = ana[idx];
      dot += aG * numG;
      nA += aG * aG;
      nN += numG * numG;
      diffSq += (aG - numG) * (aG - numG);
    }
    const relErr = Math.sqrt(diffSq) / (Math.sqrt(nA) + Math.sqrt(nN) + 1e-12);
    const cosSim = dot / (Math.sqrt(nA) * Math.sqrt(nN) + 1e-12);
    expect(relErr).toBeLessThan(2e-3);
    expect(cosSim).toBeGreaterThan(0.9999);
  }, 15_000);
});
