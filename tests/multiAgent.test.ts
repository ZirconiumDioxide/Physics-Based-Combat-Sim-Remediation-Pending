import { describe, expect, it } from 'vitest';
import { SeededPRNG } from '../src/rl/prng';
import {
  createEntityAttentionTape,
  ENTITY_TOKEN_DIM,
  forwardEntityAttention,
  MAX_CO_PLAYERS,
} from '../src/rl/v2/entityAttention';
import {
  CONTEXT_DIM,
  encodeCoPlayers,
  PROPRIO_DIM,
} from '../src/rl/v2/factoredObs';
import {
  createStepTape,
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2ArchConfig,
  type StepTape,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { RL2PolicyController } from '../src/rl/v2/policyController';
import { getArena } from '../src/sim/arenas';
import { ScriptedFighterController } from '../src/sim/controllers';
import { poseArmChainFK } from '../src/sim/humanoid';
import { distXZ, quatFromEulerXYZ } from '../src/sim/math';
import type { Action, AgentController, CombatEvent, MatchFormat, Observation } from '../src/sim/types';
import { CombatWorld, PHYSICS_HZ } from '../src/sim/world';

function assertFiniteSnapshot(world: CombatWorld): void {
  const snap = world.getSnapshot();
  expect(snap.fighters.length).toBeGreaterThanOrEqual(2);
  for (const f of snap.fighters) {
    expect(Number.isFinite(f.consciousness)).toBe(true);
    expect(Number.isFinite(f.staggerRemaining)).toBe(true);
    expect(Number.isFinite(f.physiology?.bloodFraction ?? 1)).toBe(true);
    expect(Number.isFinite(f.physiology?.stress ?? 0)).toBe(true);
    expect(Number.isFinite(f.bioenergetics?.instantMET ?? 1)).toBe(true);
  }
  for (const b of snap.bodies) {
    expect(Number.isFinite(b.position.x)).toBe(true);
    expect(Number.isFinite(b.position.y)).toBe(true);
    expect(Number.isFinite(b.position.z)).toBe(true);
    expect(Number.isFinite(b.rotation.x)).toBe(true);
    expect(Number.isFinite(b.rotation.y)).toBe(true);
    expect(Number.isFinite(b.rotation.z)).toBe(true);
    expect(Number.isFinite(b.rotation.w)).toBe(true);
  }
}

describe('Milestone 4.3-Core: Multi-Fighter Rooms, Friendly Fire, Trippable Debris & RL 2.0 EntityAttention', () => {
  it('1. 1v2, 1v3, and 2v2 bouts run 4s in courtyard_ambush with zero NaNs, clean frame-0 spawns & deterministic reset', async () => {
    const courtyard = getArena('courtyard_ambush');
    expect(courtyard.dynamicProps.filter((p) => p.isTrippable).length).toBeGreaterThanOrEqual(4);

    const formats: Array<{ format: MatchFormat; expectedCount: number }> = [
      { format: '1v2', expectedCount: 3 },
      { format: '1v3', expectedCount: 4 },
      { format: '2v2', expectedCount: 4 },
    ];

    for (const { format, expectedCount } of formats) {
      const world = await CombatWorld.create({
        matchFormat: format,
        arenaId: 'courtyard_ambush',
        redLoadout: 'longsword',
        blueLoadout: 'sword_buckler',
        friendlyFire: true,
        seed: 4301,
      });
      world.setAutoResetOnBoutEnd(false);

      const snap0 = world.getSnapshot();
      expect(snap0.matchFormat).toBe(format);
      expect(snap0.fighters.length).toBe(expectedCount);
      assertFiniteSnapshot(world);

      // Frame-0 spawn clearance check: every pair of fighters starts well separated (> 0.95 m)
      const ids = world.getFighterIds();
      for (let i = 0; i < ids.length; i++) {
        const pi = world.getFighterRig(ids[i]).parts.pelvis.translation();
        for (let j = i + 1; j < ids.length; j++) {
          const pj = world.getFighterRig(ids[j]).parts.pelvis.translation();
          expect(distXZ(pi, pj)).toBeGreaterThan(0.95);
        }
      }

      // First 10 settling substeps must produce zero frame-0 damage collisions
      let earlyDamageEvents = 0;
      for (let s = 0; s < 10; s++) {
        const evs = world.stepPhysicsSubstep();
        for (const ev of evs) {
          if (ev.damage > 0) earlyDamageEvents += 1;
        }
      }
      expect(earlyDamageEvents).toBe(0);

      // Multi-entity observation check
      const obsRed = world.getObservation('red');
      expect(obsRed.coPlayers.length).toBe(Math.min(MAX_CO_PLAYERS, expectedCount - 1));
      for (const cp of obsRed.coPlayers) {
        expect(cp.token14.length).toBe(ENTITY_TOKEN_DIM);
        for (const v of cp.token14) {
          expect(Number.isFinite(v)).toBe(true);
        }
      }
      expect(obsRed.nearestTrippable.length).toBe(3);
      for (const v of obsRed.nearestTrippable) {
        expect(Number.isFinite(v)).toBe(true);
      }

      // Run 4 full seconds (960 substeps at 240Hz)
      const totalSubsteps = PHYSICS_HZ * 4;
      for (let s = 10; s < totalSubsteps; s++) {
        world.stepPhysicsSubstep();
      }
      assertFiniteSnapshot(world);

      // Determinism check: in-place reset(seed) restores clean HP & sub-5mm deterministic trajectories
      world.reset(7777);
      for (let s = 0; s < 60; s++) world.stepPhysicsSubstep();
      const snapA = world.getSnapshot();

      world.reset(7777);
      for (let s = 0; s < 60; s++) world.stepPhysicsSubstep();
      const snapB = world.getSnapshot();

      expect(snapB.fighters.length).toBe(snapA.fighters.length);
      for (let i = 0; i < snapA.bodies.length; i++) {
        expect(Math.abs(snapB.bodies[i].position.x - snapA.bodies[i].position.x)).toBeLessThan(5e-3);
        expect(Math.abs(snapB.bodies[i].position.y - snapA.bodies[i].position.y)).toBeLessThan(5e-3);
        expect(Math.abs(snapB.bodies[i].position.z - snapA.bodies[i].position.z)).toBeLessThan(5e-3);
      }

      world.dispose();
    }
  });

  it('2. Real Friendly Fire: ally weapon swing damages teammate and emits FRIENDLY_FIRE when enabled, suppressed when disabled', async () => {
    const makeIdleController = (): AgentController => ({
      name: 'Idle',
      reset() {},
      decide(obs: Observation): Action {
        return {
          moveVelocityXZ: { x: 0, y: 0, z: 0 },
          facingYaw: obs.proprio.facingYaw,
          pelvisHeightOffset: 0,
          torsoLeanPitch: 0,
          torsoTwistYaw: 0,
          jointTargets: {
            shoulderR: { eulerXYZ: { x: 0.12, y: 0, z: -0.18 } },
            elbowR: { eulerXYZ: { x: -0.15, y: 0, z: 0 } },
            shoulderL: { eulerXYZ: { x: 0.12, y: 0, z: 0.18 } },
            elbowL: { eulerXYZ: { x: -0.15, y: 0, z: 0 } },
          },
          isAttacking: false,
          attackPhase: 'idle',
          guardPose: 'alber',
          intentLabel: 'Idle',
        };
      },
    });

    const makeOverheadSwingTowardAlly = (targetId: string): AgentController => ({
      name: 'AllySwinger',
      reset() {},
      decide(obs: Observation): Action {
        const ally = (obs.coPlayers ?? []).find((c) => c.id === targetId);
        const yaw = ally
          ? Math.atan2(
              ally.worldPelvisPos.x - obs.proprio.pelvisPos.x,
              ally.worldPelvisPos.z - obs.proprio.pelvisPos.z,
            )
          : obs.proprio.facingYaw;
        const cycleT = obs.timestamp % 0.65;
        const isWindup = cycleT < 0.28;
        const phase = isWindup ? 'windup' : 'active';
        return {
          moveVelocityXZ: { x: Math.sin(yaw) * 1.4, y: 0, z: Math.cos(yaw) * 1.4 },
          facingYaw: yaw,
          pelvisHeightOffset: isWindup ? 0 : -0.05,
          torsoLeanPitch: isWindup ? -0.06 : 0.22,
          torsoTwistYaw: isWindup ? -0.25 : 0.28,
          jointTargets: isWindup
            ? {
                shoulderR: { eulerXYZ: { x: -1.95, y: 0.15, z: -0.25 }, stiffness: 240 },
                elbowR: { eulerXYZ: { x: -1.15, y: 0, z: 0 }, stiffness: 180 },
                wristR: { eulerXYZ: { x: -0.25, y: 0, z: 0 }, stiffness: 140 },
              }
            : {
                shoulderR: { eulerXYZ: { x: -0.55, y: 0.18, z: 0.08 }, stiffness: 310, damping: 14 },
                elbowR: { eulerXYZ: { x: -0.35, y: 0, z: 0 }, stiffness: 220, damping: 10 },
                wristR: { eulerXYZ: { x: 0.5, y: 0, z: 0 }, stiffness: 165, damping: 8 },
              },
          wristPitch: isWindup ? -0.25 : 0.5,
          wristRoll: 0,
          isAttacking: true,
          attackPhase: phase,
          guardPose: 'vom_tag',
          intentLabel: 'Ally Overhead',
        };
      },
    });

    const runFriendlyFireTrial = async (friendlyFire: boolean) => {
      const world = await CombatWorld.create({
        arenaId: 'flat_duel',
        matchFormat: '1v2',
        friendlyFire,
        fighters: [
          {
            id: 'red',
            name: 'Red Solo',
            team: 'red',
            loadout: 'longsword',
          },
          {
            id: 'blue',
            name: 'Blue Attacker',
            team: 'blue',
            loadout: 'longsword',
          },
          {
            id: 'blue_2',
            name: 'Blue Victim',
            team: 'blue',
            loadout: 'unarmed',
          },
        ],
        seed: 4302,
      });
      world.setAutoResetOnBoutEnd(false);

      // Position Blue #2 directly 1.15m in front of Blue #1 (along Blue #1's actual facingYaw)
      // with lowered passive arms so Blue #1's overhead longsword cut connects squarely into teammate Blue #2!
      const b1Rig = world.getFighterRig('blue');
      const b2Rig = world.getFighterRig('blue_2');
      poseArmChainFK(b2Rig, 'left', quatFromEulerXYZ(0.12, 0, 0.18), -0.15);
      poseArmChainFK(b2Rig, 'right', quatFromEulerXYZ(0.12, 0, -0.18), -0.15);
      const b1Pos = b1Rig.parts.pelvis.translation();
      const b2Pos = b2Rig.parts.pelvis.translation();
      const targetX = b1Pos.x + Math.sin(b1Rig.facingYaw) * 1.15;
      const targetZ = b1Pos.z + Math.cos(b1Rig.facingYaw) * 1.15;
      const dx = targetX - b2Pos.x;
      const dz = targetZ - b2Pos.z;
      for (const part of Object.values(b2Rig.parts)) {
        const p = part.translation();
        part.setTranslation({ x: p.x + dx, y: p.y, z: p.z + dz }, true);
      }

      world.setController('red', makeIdleController());
      world.setController('blue', makeOverheadSwingTowardAlly('blue_2'));
      world.setController('blue_2', makeIdleController());

      const events: CombatEvent[] = [];
      for (let s = 0; s < PHYSICS_HZ * 1.4; s++) {
        const evs = world.stepPhysicsSubstep();
        if (evs.length > 0) events.push(...evs);
      }
      const victimPhys = world.getFighterRig('blue_2').physiology;
      const minVictimIntegrity = Math.min(
        ...Object.values(victimPhys.regions).map((r) => r.integrity),
      );
      const victimTrauma =
        (1 - minVictimIntegrity) +
        (1 - victimPhys.bloodFraction) +
        victimPhys.cnsShock;
      const scores = world.getScores();
      world.dispose();
      return { events, victimTrauma, scores };
    };

    const ffOn = await runFriendlyFireTrial(true);
    const ffEvents = ffOn.events.filter((e) => e.type === 'FRIENDLY_FIRE' && e.damage > 0);
    expect(ffEvents.length).toBeGreaterThanOrEqual(1);
    expect(ffEvents[0].attacker).toBe('blue');
    expect(ffEvents[0].defender).toBe('blue_2');
    expect(ffEvents[0].damage).toBeGreaterThan(0);
    expect(ffOn.victimTrauma).toBeGreaterThan(0);
    // Blue must NOT earn a match point by slicing its own teammate!
    expect(ffOn.scores.blue).toBe(0);

    const ffOff = await runFriendlyFireTrial(false);
    expect(ffOff.events.filter((e) => e.type === 'FRIENDLY_FIRE').length).toBe(0);
    expect(ffOff.victimTrauma).toBe(0);
  });

  it('3. Trippable debris triggers TRIPPED event, stumble balance-PD dip, and 1.0s cooldown without NaNs', async () => {
    const world = await CombatWorld.create({
      arenaId: 'courtyard_ambush',
      matchFormat: '1v1',
      redLoadout: 'unarmed',
      blueLoadout: 'unarmed',
      seed: 4303,
    });
    world.setAutoResetOnBoutEnd(false);

    // Find the first trippable cobblestone in courtyard_ambush
    const snap0 = world.getSnapshot();
    const stone = snap0.bodies.find((b) => b.isTrippable);
    expect(stone).toBeDefined();

    // Sprint Red directly across the cobblestone at > 1.8 m/s
    const sprintAtStone: AgentController = {
      name: 'Sprinter',
      reset() {},
      decide(obs: Observation): Action {
        const dx = stone!.position.x - obs.proprio.pelvisPos.x;
        const dz = stone!.position.z - obs.proprio.pelvisPos.z;
        const dist = Math.hypot(dx, dz);
        const dirX = dist > 0.05 ? dx / dist : 1;
        const dirZ = dist > 0.05 ? dz / dist : 0;
        const yaw = Math.atan2(dirX, dirZ);
        return {
          moveVelocityXZ: { x: dirX * 2.4, y: 0, z: dirZ * 2.4 },
          facingYaw: yaw,
          pelvisHeightOffset: 0,
          torsoLeanPitch: 0.1,
          torsoTwistYaw: 0,
          jointTargets: {
            shoulderR: { eulerXYZ: { x: 0.2, y: 0, z: 0 } },
            elbowR: { eulerXYZ: { x: -0.4, y: 0, z: 0 } },
            wristR: { eulerXYZ: { x: 0, y: 0, z: 0 } },
            shoulderL: { eulerXYZ: { x: 0.2, y: 0, z: 0 } },
            elbowL: { eulerXYZ: { x: -0.4, y: 0, z: 0 } },
          },
          isAttacking: false,
          attackPhase: 'idle',
          guardPose: 'high_guard',
          intentLabel: 'Sprint',
        };
      },
    };
    const idleBlue: AgentController = {
      name: 'Idle',
      reset() {},
      decide: (obs) => ({
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw: obs.proprio.facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0,
        torsoTwistYaw: 0,
        jointTargets: {
          shoulderR: { eulerXYZ: { x: 0.2, y: 0, z: 0 } },
          elbowR: { eulerXYZ: { x: -0.4, y: 0, z: 0 } },
          wristR: { eulerXYZ: { x: 0, y: 0, z: 0 } },
          shoulderL: { eulerXYZ: { x: 0.2, y: 0, z: 0 } },
          elbowL: { eulerXYZ: { x: -0.4, y: 0, z: 0 } },
        },
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'high_guard',
        intentLabel: 'Idle',
      }),
    };

    // Place Red 0.9 m away from the stone moving toward it so its moving foot strikes the stone cleanly
    const redRig = world.getFighterRig('red');
    const curPelvis = redRig.parts.pelvis.translation();
    const shiftX = stone!.position.x - 0.85 - curPelvis.x;
    const shiftZ = stone!.position.z - curPelvis.z;
    for (const part of Object.values(redRig.parts)) {
      const p = part.translation();
      part.setTranslation({ x: p.x + shiftX, y: p.y, z: p.z + shiftZ }, true);
      part.setLinvel({ x: 2.2, y: 0, z: 0 }, true);
    }

    world.setControllers(sprintAtStone, idleBlue);

    const tripEvents: CombatEvent[] = [];
    let maxTripTimerObserved = 0;
    for (let s = 0; s < PHYSICS_HZ * 2.0; s++) {
      const evs = world.stepPhysicsSubstep();
      for (const ev of evs) {
        if (ev.type === 'TRIPPED') tripEvents.push(ev);
      }
      if (redRig.tripBalanceTimer > maxTripTimerObserved) {
        maxTripTimerObserved = redRig.tripBalanceTimer;
      }
    }

    expect(tripEvents.length).toBeGreaterThanOrEqual(1);
    expect(tripEvents[0].defender).toBe('red');
    expect(maxTripTimerObserved).toBeGreaterThan(0.35);
    // Cooldown (1.0s) guarantees we don't fire dozens of trip events in 2 seconds
    expect(tripEvents.length).toBeLessThanOrEqual(3);
    assertFiniteSnapshot(world);

    // Also verify ScriptedFighterController flanking bias runs cleanly in 1v2
    const ctrl = new ScriptedFighterController(123, 'aggressive');
    const obs = world.getObservation('red');
    const act = ctrl.decide(obs, 1 / 30);
    expect(Number.isFinite(act.moveVelocityXZ.x)).toBe(true);
    expect(Number.isFinite(act.moveVelocityXZ.z)).toBe(true);

    world.dispose();
  });

  it('4. RL 2.0 EntityAttention: permutation invariance (<1e-5), zero-entity safety, analytic gradcheck & legacy 1v1 checkpoint upgrade', () => {
    const rng = new SeededPRNG(4304);

    // 4a. Permutation invariance across ALL 6 permutations of 3 distinct co-player 14D tokens
    const prodNet = new RL2ActorCritic(DEFAULT_RL2_ARCH, 4343);
    const proprio = new Float32Array(PROPRIO_DIM);
    const context = new Float32Array(CONTEXT_DIM);
    for (let i = 0; i < proprio.length; i++) proprio[i] = rng.nextGaussian() * 0.7;
    for (let i = 0; i < context.length; i++) context[i] = rng.nextGaussian() * 0.7;

    const e0 = new Float32Array(ENTITY_TOKEN_DIM);
    const e1 = new Float32Array(ENTITY_TOKEN_DIM);
    const e2 = new Float32Array(ENTITY_TOKEN_DIM);
    for (let k = 0; k < ENTITY_TOKEN_DIM; k++) {
      e0[k] = rng.nextGaussian() * 0.8 + 0.3;
      e1[k] = rng.nextGaussian() * 0.8 - 0.4;
      e2[k] = rng.nextGaussian() * 0.8 + 0.1 * (k % 3);
    }
    const entities = [e0, e1, e2];
    const perms = [
      [0, 1, 2],
      [0, 2, 1],
      [1, 0, 2],
      [1, 2, 0],
      [2, 0, 1],
      [2, 1, 0],
    ];

    const hInit = new Float32Array(DEFAULT_RL2_ARCH.hiddenDim);
    const wInit = new Float32Array(DEFAULT_RL2_ARCH.numExperts).fill(
      1 / DEFAULT_RL2_ARCH.numExperts,
    );

    const refPacked = new Float32Array(3 * ENTITY_TOKEN_DIM);
    refPacked.set(entities[0], 0);
    refPacked.set(entities[1], ENTITY_TOKEN_DIM);
    refPacked.set(entities[2], 2 * ENTITY_TOKEN_DIM);
    const refTape = createStepTape(DEFAULT_RL2_ARCH);
    const refOut = prodNet.forwardStep(proprio, context, hInit, wInit, refTape, refPacked, 3);
    const refMu = new Float32Array(refOut.mu);
    const refVals = new Float32Array(refOut.values);
    const refPDanger = refOut.pDanger;
    const refAttn = new Float64Array(refTape.entityAttn!.out);

    for (const perm of perms) {
      const packed = new Float32Array(3 * ENTITY_TOKEN_DIM);
      packed.set(entities[perm[0]], 0);
      packed.set(entities[perm[1]], ENTITY_TOKEN_DIM);
      packed.set(entities[perm[2]], 2 * ENTITY_TOKEN_DIM);
      const tape = createStepTape(DEFAULT_RL2_ARCH);
      const out = prodNet.forwardStep(proprio, context, hInit, wInit, tape, packed, 3);

      for (let d = 0; d < refAttn.length; d++) {
        expect(Math.abs(tape.entityAttn!.out[d] - refAttn[d])).toBeLessThan(1e-12);
      }
      for (let k = 0; k < refMu.length; k++) {
        expect(Math.abs(out.mu[k] - refMu[k])).toBeLessThan(1e-5);
      }
      for (let c = 0; c < refVals.length; c++) {
        expect(Math.abs(out.values[c] - refVals[c])).toBeLessThan(1e-5);
      }
      expect(Math.abs(out.pDanger - refPDanger)).toBeLessThan(1e-5);
    }

    // 4b. Zero-entity edge case produces exact zero attention output & finite policy output
    const zeroTape = createStepTape(DEFAULT_RL2_ARCH);
    const zeroOut = prodNet.forwardStep(proprio, context, hInit, wInit, zeroTape, undefined, 0);
    for (let d = 0; d < zeroTape.entityAttn!.out.length; d++) {
      expect(zeroTape.entityAttn!.out[d]).toBe(0);
    }
    expect(Number.isFinite(zeroOut.pDanger)).toBe(true);
    for (const m of zeroOut.mu) expect(Number.isFinite(m)).toBe(true);

    // Direct standalone forwardEntityAttention zero-count check
    const standaloneTape = createEntityAttentionTape(14, 72, 16, 3);
    const standaloneOut = forwardEntityAttention(
      prodNet.params,
      {
        eaEncW: prodNet.layout.slices.eaEncW.offset,
        eaEncB: prodNet.layout.slices.eaEncB.offset,
        eaValW: prodNet.layout.slices.eaValW.offset,
        eaValB: prodNet.layout.slices.eaValB.offset,
        eaQueryW: prodNet.layout.slices.eaQueryW.offset,
        eaQueryB: prodNet.layout.slices.eaQueryB.offset,
      },
      new Float64Array(72),
      undefined,
      0,
      standaloneTape,
    );
    expect(standaloneOut.every((v) => v === 0)).toBe(true);

    // 4c. Analytic vs Numerical Central Finite-Difference Gradient Check WITH EntityAttention active!
    const TINY_ATTN_ARCH: RL2ArchConfig = {
      proprioDim: 6,
      contextDim: 5,
      proprioProjDim: 4,
      encDim: 6,
      hiddenDim: 5,
      numExperts: 3,
      expertHiddenDim: 4,
      actionDim: 3,
      valueChannels: 4,
      criticHiddenDim: 4,
      gateAlpha: 0.65,
      entityDim: 5,
      entityAttnDim: 6,
      maxEntities: 3,
    };

    const net = new RL2ActorCritic(TINY_ATTN_ARCH, 2026);
    const T = 3;
    const dones = new Uint8Array([0, 1, 0]);
    const stepProprios: Float32Array[] = [];
    const stepContexts: Float32Array[] = [];
    const stepCoTokens: Float32Array[] = [];
    const stepCoCounts = [3, 2, 1];
    const targetMu: Float64Array[] = [];
    const targetVal: Float64Array[] = [];
    const targetDanger = new Float64Array([1, 0, 1]);

    for (let s = 0; s < T; s++) {
      const sp = new Float32Array(TINY_ATTN_ARCH.proprioDim);
      const sc = new Float32Array(TINY_ATTN_ARCH.contextDim);
      const st = new Float32Array(3 * TINY_ATTN_ARCH.entityDim!);
      const tm = new Float64Array(TINY_ATTN_ARCH.actionDim);
      const tv = new Float64Array(TINY_ATTN_ARCH.valueChannels);
      for (let i = 0; i < sp.length; i++) sp[i] = rng.nextGaussian() * 0.7;
      for (let i = 0; i < sc.length; i++) sc[i] = rng.nextGaussian() * 0.7;
      for (let i = 0; i < st.length; i++) st[i] = rng.nextGaussian() * 0.8;
      for (let i = 0; i < tm.length; i++) tm[i] = rng.nextGaussian() * 0.5;
      for (let i = 0; i < tv.length; i++) tv[i] = rng.nextGaussian() * 0.6;
      stepProprios.push(sp);
      stepContexts.push(sc);
      stepCoTokens.push(st);
      targetMu.push(tm);
      targetVal.push(tv);
    }

    const h0 = new Float32Array(TINY_ATTN_ARCH.hiddenDim).fill(0.12);
    const w0 = new Float32Array([0.45, 0.35, 0.2]);

    const evalLoss = (record: boolean): { loss: number; tapes: StepTape[] } => {
      const tapes: StepTape[] = [];
      const curH = new Float32Array(h0);
      const curW = new Float32Array(w0);
      let loss = 0;
      for (let s = 0; s < T; s++) {
        if (s > 0 && dones[s - 1] > 0) {
          curH.fill(0);
          curW.fill(1 / TINY_ATTN_ARCH.numExperts);
        }
        const tape = createStepTape(TINY_ATTN_ARCH);
        const out = net.forwardStep(
          stepProprios[s],
          stepContexts[s],
          curH,
          curW,
          tape,
          stepCoTokens[s],
          stepCoCounts[s],
        );
        curH.set(out.hNext);
        curW.set(out.wHat);
        if (record) tapes.push(tape);

        for (let k = 0; k < TINY_ATTN_ARCH.actionDim; k++) {
          const d = tape.mu[k] - targetMu[s][k];
          loss += 0.5 * d * d;
        }
        for (let c = 0; c < TINY_ATTN_ARCH.valueChannels; c++) {
          const d = tape.values[c] - targetVal[s][c];
          loss += 0.5 * d * d;
        }
        const pD = Math.max(1e-12, Math.min(1 - 1e-12, tape.pDanger));
        const yD = targetDanger[s];
        loss += -(yD * Math.log(pD) + (1 - yD) * Math.log(1 - pD));
      }
      return { loss, tapes };
    };

    const { tapes } = evalLoss(true);
    const dMuSeq = tapes.map((t, s) => {
      const d = new Float64Array(TINY_ATTN_ARCH.actionDim);
      for (let k = 0; k < d.length; k++) d[k] = t.mu[k] - targetMu[s][k];
      return d;
    });
    const dLsSeq = tapes.map(() => new Float64Array(TINY_ATTN_ARCH.actionDim));
    const dValSeq = tapes.map((t, s) => {
      const d = new Float64Array(TINY_ATTN_ARCH.valueChannels);
      for (let c = 0; c < d.length; c++) d[c] = t.values[c] - targetVal[s][c];
      return d;
    });
    const dDangerSeq = new Float64Array(tapes.map((t, s) => t.pDanger - targetDanger[s]));

    net.zeroGrads();
    net.backwardSequence(tapes, dMuSeq, dLsSeq, dValSeq, dDangerSeq, dones, false);
    const ana = new Float64Array(net.grads);

    const eps = 2e-3;
    let dot = 0;
    let normAna = 0;
    let normNum = 0;

    // Check every EntityAttention slice + pProj + encW thoroughly
    const prioritySlices = ['eaEncW', 'eaEncB', 'eaValW', 'eaValB', 'eaQueryW', 'eaQueryB', 'encW', 'pProjW', 'pProjB'];
    for (const slice of net.layout.sliceList) {
      const sampleCount = prioritySlices.includes(slice.name)
        ? Math.min(slice.length, 8)
        : Math.min(slice.length, 3);
      for (let idx = 0; idx < sampleCount; idx++) {
        const local =
          sampleCount === slice.length
            ? idx
            : Math.floor((idx * (slice.length - 1)) / Math.max(1, sampleCount - 1));
        const pIdx = slice.offset + local;
        const orig = net.params[pIdx];

        net.params[pIdx] = orig + eps;
        const pPlus = net.params[pIdx];
        const lPlus = evalLoss(false).loss;

        net.params[pIdx] = orig - eps;
        const pMinus = net.params[pIdx];
        const lMinus = evalLoss(false).loss;

        net.params[pIdx] = orig;

        const numG = (lPlus - lMinus) / (pPlus - pMinus);
        const anaG = ana[pIdx];
        const denom = Math.max(1e-4, Math.abs(numG) + Math.abs(anaG));
        const relErr = Math.abs(numG - anaG) / denom;
        expect(
          relErr,
          `EntityAttention gradcheck mismatch in ${slice.name}[${local}]: ana=${anaG}, num=${numG}`,
        ).toBeLessThan(5e-3);

        dot += anaG * numG;
        normAna += anaG * anaG;
        normNum += numG * numG;
      }
    }

    const cosSim = dot / (Math.sqrt(normAna * normNum) + 1e-12);
    expect(cosSim).toBeGreaterThan(0.9999);

    // 4d. Backward compatibility: Milestone 4.2 1v1 checkpoint (entityAttnDim omitted) loads & upgrades losslessly!
    const legacyM42Arch: RL2ArchConfig = {
      proprioDim: 51,
      contextDim: 48,
      proprioProjDim: DEFAULT_RL2_ARCH.proprioProjDim,
      encDim: DEFAULT_RL2_ARCH.encDim,
      hiddenDim: DEFAULT_RL2_ARCH.hiddenDim,
      numExperts: DEFAULT_RL2_ARCH.numExperts,
      expertHiddenDim: DEFAULT_RL2_ARCH.expertHiddenDim,
      actionDim: DEFAULT_RL2_ARCH.actionDim,
      valueChannels: DEFAULT_RL2_ARCH.valueChannels,
      criticHiddenDim: DEFAULT_RL2_ARCH.criticHiddenDim,
      gateAlpha: DEFAULT_RL2_ARCH.gateAlpha,
      // entityAttnDim omitted (0) just like Milestone 4.0-4.2 checkpoints!
    };
    const legacyNet = new RL2ActorCritic(legacyM42Arch, 4200);
    const legacyPRms = new RunningMeanStd(51);
    const legacyCRms = new RunningMeanStd(48);
    const legacyJson = JSON.parse(
      JSON.stringify(legacyNet.toJSON(legacyPRms, legacyCRms, { label: 'M4.2 1v1 Champion' })),
    );

    // Direct load via fromJSON works seamlessly
    const loadedLegacy = RL2ActorCritic.fromJSON(legacyJson);
    expect(loadedLegacy.network.paramCount).toBe(legacyNet.paramCount);

    // Upgrade to DEFAULT_RL2_ARCH (with EntityAttention) preserves EXACT 1v1 outputs even with coPlayers supplied!
    const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
      loadedLegacy.network,
      loadedLegacy.proprioRms,
      loadedLegacy.contextRms,
      DEFAULT_RL2_ARCH,
    );
    expect(upgraded.network.arch.entityAttnDim).toBe(DEFAULT_RL2_ARCH.entityAttnDim);

    const outLegacy = loadedLegacy.network.forwardStep(proprio, context, hInit, wInit);
    const outUpgraded = upgraded.network.forwardStep(
      proprio,
      context,
      hInit,
      wInit,
      undefined,
      refPacked,
      3,
    );
    for (let k = 0; k < outLegacy.mu.length; k++) {
      expect(Math.abs(outUpgraded.mu[k] - outLegacy.mu[k])).toBeLessThan(1e-5);
    }
    for (let c = 0; c < outLegacy.values.length; c++) {
      expect(Math.abs(outUpgraded.values[c] - outLegacy.values[c])).toBeLessThan(1e-5);
    }
    expect(Math.abs(outUpgraded.pDanger - outLegacy.pDanger)).toBeLessThan(1e-5);

    // Verify encodeCoPlayers handles empty/missing gracefully
    const mockCtrl = RL2PolicyController.fromJSON(legacyJson, { stochastic: false });
    expect(mockCtrl.network.paramCount).toBe(legacyNet.paramCount);
    const emptyEncoded = encodeCoPlayers({ coPlayers: [] } as unknown as Observation);
    expect(emptyEncoded.count).toBe(0);
    expect(emptyEncoded.tokens.length).toBe(MAX_CO_PLAYERS * ENTITY_TOKEN_DIM);
  });
});
