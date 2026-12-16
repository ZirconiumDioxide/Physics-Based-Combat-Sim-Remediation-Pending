// Milestone 4.6: Deterministic Headless Time-Loop Runner
// Executes a single deterministic bout on a reused leak-free CombatWorld honoring
// TimelinePlan.physicsProfile, records 15 Hz LoopGhostFrames + 15D actionTape,
// computes BioEconomicLedger & loopScore, and never imports React/DOM/Three.js.

import type { EpisodicMajorEvent } from '../rl/v2/episodicMemory';
import { RL2PolicyController } from '../rl/v2/policyController';
import { ScriptedFighterController } from '../sim/controllers';
import { getWeaponWorldTransform } from '../sim/equipment';
import { addVec3, rotateVec3ByQuat } from '../sim/math';
import type {
  AgentController,
  BioEconomicLedger,
  CombatEvent,
  ConflictLevelId,
  FighterId,
} from '../sim/types';
import { CombatWorld } from '../sim/world';
import { TimeLoopController } from './cueController';
import {
  buildEncounterSimConfig,
  getEncounterConfig,
  resolveEncounterSim,
} from './encounters';
import type {
  EncounterCharacterOverrides,
  EncounterConfig,
  GhostEventMarker,
  LoopGhostFrame,
  LoopResult,
  ResolvedEncounterSim,
  TimelinePlan,
} from './types';

function toTuple3(v: { x: number; y: number; z: number }): [number, number, number] {
  return [
    Number.isFinite(v.x) ? v.x : 0,
    Number.isFinite(v.y) ? v.y : 0,
    Number.isFinite(v.z) ? v.z : 0,
  ];
}

function toTuple4(q: { x: number; y: number; z: number; w: number }): [number, number, number, number] {
  return [
    Number.isFinite(q.x) ? q.x : 0,
    Number.isFinite(q.y) ? q.y : 0,
    Number.isFinite(q.z) ? q.z : 0,
    Number.isFinite(q.w) ? q.w : 1,
  ];
}

/**
 * Extracts a compact 15 Hz pose snapshot of the Protagonist for the
 * Prompt 7 Failed Loop Ghost Renderer.
 */
export function extractGhostFrame(
  world: CombatWorld,
  protagonistId: FighterId,
  eventMarker?: GhostEventMarker,
): LoopGhostFrame {
  const rig = world.getFighterRig(protagonistId);
  const wRig = world.getWeaponRig(protagonistId);

  const pelvisT = rig.parts.pelvis.translation();
  const pelvisR = rig.parts.pelvis.rotation();
  const torsoT = rig.parts.chest.translation();
  const headT = rig.parts.head.translation();
  const handLT = rig.parts.handL.translation();
  const handRT = rig.parts.handR.translation();
  const footLT = rig.parts.footL.translation();
  const footRT = rig.parts.footR.translation();

  let weaponTipPos: [number, number, number] | undefined;
  if (wRig && wRig.attachedToHand && wRig.bladeBody) {
    const wt = getWeaponWorldTransform(wRig);
    if (wt) {
      const tipLocal = { x: 0, y: wRig.spec.bladeLength, z: 0 };
      const tipWorld = addVec3(wt.position, rotateVec3ByQuat(tipLocal, wt.rotation));
      weaponTipPos = toTuple3(tipWorld);
    }
  }

  return {
    t: world.getSimTime(),
    pelvisPos: toTuple3(pelvisT),
    pelvisRot: toTuple4(pelvisR),
    torsoPos: toTuple3(torsoT),
    headPos: toTuple3(headT),
    handLPos: toTuple3(handLT),
    handRPos: toTuple3(handRT),
    footLPos: toTuple3(footLT),
    footRPos: toTuple3(footRT),
    weaponTipPos,
    eventMarker,
  };
}

/**
 * Creates a fresh CombatWorld configured for an encounter & TimelinePlan.
 */
export async function createEncounterWorld(
  resolved: ResolvedEncounterSim,
  plan: TimelinePlan,
): Promise<CombatWorld> {
  const simConfig = buildEncounterSimConfig(resolved, plan);
  const world = await CombatWorld.create(simConfig);
  world.setAutoResetOnBoutEnd(false);
  return world;
}

/**
 * Checks whether an existing CombatWorld matches the target physicsProfile and
 * can be reused in-place via reconfigure/reset.
 */
export function isWorldCompatibleWithPlan(
  world: CombatWorld,
  plan: TimelinePlan,
): boolean {
  const expectedHz = plan.physicsProfile === 'visual_high' ? 360 : 240;
  return world.getPhysicsHz() === expectedHz;
}

export interface LoopScoreInputs {
  victory: boolean;
  survived: boolean;
  duration: number;
  maxDuration: number;
  enemiesNeutralized: number;
  enemiesYielded: number;
  friendlyFireHits: number;
  enemyTrips: number;
  fracturesSustained: number;
  bleedEventsOnProtagonist: number;
  selfFalls: number;
  damageTaken: number;
  allySurvived?: boolean;
  bioLedger: BioEconomicLedger;
}

/**
 * Scalar loop quality metric for Time-Loop search optimization.
 * Strongly rewards victory, neutralized/yielded enemies, survival, friendly-fire
 * & trip chains, and Bio-Economic net fitness, while penalizing injuries/falls.
 */
export function computeLoopScore(inp: LoopScoreInputs): number {
  const speedFrac = Math.max(
    0,
    Math.min(1, 1 - inp.duration / Math.max(0.5, inp.maxDuration)),
  );
  let score = 0;

  if (inp.victory) {
    score += 120 + 18 * speedFrac;
  }
  if (inp.survived) {
    score += 40;
  } else {
    // Reward surviving longer even in failed loops so search climbs out of early deaths
    score += Math.min(24, inp.duration * 4.0);
  }

  score += inp.enemiesNeutralized * 45;
  score += inp.enemiesYielded * 18;
  score += inp.friendlyFireHits * 28;
  score += inp.enemyTrips * 16;

  if (inp.allySurvived === true) {
    score += 32;
  } else if (inp.allySurvived === false) {
    score -= 36;
  }

  const netFit = Number.isFinite(inp.bioLedger.netFitness)
    ? inp.bioLedger.netFitness
    : 0;
  score += netFit * 20;

  score -= inp.damageTaken * 0.65;
  score -= inp.fracturesSustained * 18;
  score -= inp.bleedEventsOnProtagonist * 12;
  score -= inp.selfFalls * 14;

  return Number.isFinite(score) ? score : -100;
}

export interface RunSingleLoopOptions {
  encounter: EncounterConfig | string;
  plan: TimelinePlan;
  loopNumber?: number;
  /** Optional reusable CombatWorld (must match plan.physicsProfile) */
  world?: CombatWorld;
  /** Optional CharacterProfile overrides for any fighter slot */
  characterOverrides?: EncounterCharacterOverrides;
  /** Optional persistent protagonist base controller (e.g. RL2PolicyController for AdA multi-loop) */
  protagonistBaseController?: AgentController;
  /** Diegetic mental strain in [0, 1] */
  mentalStrain?: number;
  enableMentalStrain?: boolean;
  /** Toggle cue application (true by default; false on Loops 2..k in AdA Loop-1 prompt mode) */
  cuesEnabled?: boolean;
  /** Preserve RL2 EpisodicMemory across CombatWorld.reset() */
  preserveEpisodicMemoryOnReset?: boolean;
  /** Optional hard stop timestamp (seconds) — disables early victory/death termination before stopAtTime if needed */
  stopAtTime?: number;
  /** Optional per-controller-tick hook (useful for deterministic prefix-lock assertions in tests) */
  onControllerTick?: (simTime: number, world: CombatWorld) => void;
}

function buildFrozenNpcController(
  resolved: ResolvedEncounterSim,
  fighterId: FighterId,
  seed: number,
): AgentController {
  const offset = resolved.fighterSeedOffsets[fighterId] ?? 200;
  const policyJSON = resolved.fighterPolicies[fighterId];
  if (policyJSON) {
    return RL2PolicyController.fromJSON(policyJSON, {
      name: `FrozenRL2(${fighterId})`,
      label: String(fighterId),
      stochastic: false,
      seed: (seed + offset) >>> 0,
    });
  }
  return new ScriptedFighterController((seed + offset) >>> 0);
}

function buildProtagonistBaseController(
  resolved: ResolvedEncounterSim,
  protagonistId: FighterId,
  seed: number,
  provided?: AgentController,
): AgentController {
  if (provided) return provided;
  const offset = resolved.fighterSeedOffsets[protagonistId] ?? 101;
  const policyJSON = resolved.fighterPolicies[protagonistId];
  if (policyJSON) {
    return RL2PolicyController.fromJSON(policyJSON, {
      name: `ProtagonistRL2`,
      label: 'Protagonist',
      stochastic: false,
      seed: (seed + offset) >>> 0,
    });
  }
  return new ScriptedFighterController((seed + offset) >>> 0);
}

function mapEventToEpisodicMajor(ev: CombatEvent): EpisodicMajorEvent | null {
  switch (ev.type) {
    case 'FRACTURE':
    case 'STRUCTURAL_COLLAPSE':
      return 'FRACTURE';
    case 'CNS_KNOCKOUT':
    case 'HEMORRHAGIC_COLLAPSE':
      return 'HIT';
    case 'TRIPPED':
      return 'TRIPPED';
    case 'YIELD':
    case 'SURRENDER_ACCEPTED':
      return 'YIELDED';
    case 'CUT':
    case 'THRUST':
    case 'BLUNT':
      return ev.damage >= 6 ? 'HIT' : null;
    default:
      return null;
  }
}

/**
 * Runs one deterministic Time-Loop bout on a reused (or freshly created) CombatWorld.
 * Guarantees zero NaNs, compact <= 15 Hz ghostFrames, exact 15D actionTape recording,
 * and strict adherence to `plan.physicsProfile`.
 */
export async function runSingleLoop(
  options: RunSingleLoopOptions,
): Promise<LoopResult> {
  const encounter =
    typeof options.encounter === 'string'
      ? getEncounterConfig(options.encounter)
      : options.encounter;
  const { plan } = options;
  const resolved = resolveEncounterSim(encounter, options.characterOverrides);
  const protagonistId = encounter.protagonistId;

  let world = options.world;
  let ownsWorld = false;
  if (!world || !isWorldCompatibleWithPlan(world, plan)) {
    world = await createEncounterWorld(resolved, plan);
    ownsWorld = true;
  } else {
    world.setAutoResetOnBoutEnd(false);
  }

  try {
    // If reusing a CombatWorld that already stepped, rebuild its Rapier3D world in-place
    // (freeing the previous WASM world/eventQueue leak-free) to wipe hidden Rapier contact
    // warm-starting impulses & island arena indices so Golden Run replay is 100% bit-exact!
    if (world.getSimTime() > 0) {
      const prevCtrl = world.getController(protagonistId);
      if (prevCtrl instanceof TimeLoopController) {
        const noopCtrl: AgentController = {
          name: 'noop',
          reset() {},
          decide() {
            throw new Error('noop controller should never be invoked');
          },
        };
        world.setController(protagonistId, noopCtrl);
      }
      world.reconfigure({}, true);
    }

    // Wire Protagonist TimeLoopController & Frozen NPC controllers
    const baseProtag = buildProtagonistBaseController(
      resolved,
      protagonistId,
      plan.seed,
      options.protagonistBaseController,
    );
    const cueController = new TimeLoopController(baseProtag, {
      plan,
      mentalStrain: options.mentalStrain ?? 0,
      enableMentalStrain: options.enableMentalStrain ?? false,
      cuesEnabled: options.cuesEnabled ?? true,
      preserveEpisodicMemoryOnReset: options.preserveEpisodicMemoryOnReset ?? false,
    });

    const fighterIds = world.getFighterIds();
    world.setController(protagonistId, cueController);
    for (const id of fighterIds) {
      if (id === protagonistId) continue;
      world.setController(id, buildFrozenNpcController(resolved, id, plan.seed));
    }

    // Reset deterministically with resetScores = true so roundNumber === 1 always!
    world.reset(plan.seed, true);

    const protagonistRig = world.getFighterRig(protagonistId);
    const initialConflictLevel: ConflictLevelId = protagonistRig.conflictLevel;

    const enemyIds = resolved.roster
      .filter((f) => f.team !== protagonistRig.team)
      .map((f) => f.id);
    const allyIds = resolved.roster
      .filter((f) => f.team === protagonistRig.team && f.id !== protagonistId)
      .map((f) => f.id);

    const substepsPerTick = world.getSubstepsPerControllerTick();
    const fixedDt = world.getFixedDt();
    const targetDuration = Math.max(
      0.1,
      options.stopAtTime ?? plan.maxDuration,
    );
    const totalSubsteps = Math.round(targetDuration / fixedDt);

    // 15 Hz ghost capture: every 2 controller ticks (30 Hz / 2 = 15 Hz)
    const ghostTickStride = 2;

    const allEvents: CombatEvent[] = [];
    const ghostFrames: LoopGhostFrame[] = [];
    let pendingGhostMarker: GhostEventMarker | undefined;

    let friendlyFireHits = 0;
    let enemyTrips = 0;
    let fracturesSustained = 0;
    let bleedEventsOnProtagonist = 0;
    let selfFalls = 0;
    let deathTime: number | undefined;
    let deathCause: string | undefined;
    let lastAttackerOnProtagonist: string | undefined;
    let lastHitTypeOnProtagonist: string | undefined;
    let wasProtagKnockedDown = false;

    // Frame 0 ghost snapshot
    ghostFrames.push(extractGhostFrame(world, protagonistId));

    let tickCount = 0;
    let prevConflictOverride: ConflictLevelId | null = null;

    for (let sub = 0; sub < totalSubsteps; sub++) {
      const isControllerTick = sub % substepsPerTick === 0;

      if (isControllerTick) {
        // Apply/restore temporary CONFLICT_SHIFT cue override cleanly
        const simTime = world.getSimTime();
        const override = cueController.getActiveConflictOverride(simTime);
        if (override !== prevConflictOverride) {
          protagonistRig.conflictLevel = override ?? initialConflictLevel;
          prevConflictOverride = override;
        }
      }

      const stepEvents = world.stepPhysicsSubstep();
      if (stepEvents.length > 0) {
        for (const ev of stepEvents) {
          allEvents.push(ev);

          if (ev.type === 'FRIENDLY_FIRE') {
            const atkRig = world.getFighterRig(ev.attacker);
            if (atkRig && atkRig.team !== protagonistRig.team) {
              friendlyFireHits += 1;
            }
          }
          if (ev.type === 'TRIPPED') {
            if (ev.defender === protagonistId) {
              selfFalls += 1;
            } else if (enemyIds.includes(ev.defender)) {
              enemyTrips += 1;
            }
          }
          if (ev.defender === protagonistId) {
            if (ev.damage > 0) {
              lastAttackerOnProtagonist = ev.attacker;
              lastHitTypeOnProtagonist = ev.type;
            }
            if (ev.type === 'FRACTURE') {
              fracturesSustained += 1;
              pendingGhostMarker = 'FRACTURE';
            } else if (
              ev.type === 'BLEED_START' ||
              ev.type === 'CRITICAL_BLEED'
            ) {
              bleedEventsOnProtagonist += 1;
              pendingGhostMarker = 'BLEED';
            } else if (ev.type === 'DISARM') {
              pendingGhostMarker = 'DISARM';
            } else if (ev.type === 'YIELD') {
              pendingGhostMarker = 'YIELD';
            }
          }

          if (baseProtag instanceof RL2PolicyController) {
            const major = mapEventToEpisodicMajor(ev);
            if (major) {
              baseProtag.notifyMajorEvent(major);
            }
          }
        }
      }

      if ((sub + 1) % substepsPerTick === 0) {
        tickCount += 1;

        if (options.onControllerTick) {
          options.onControllerTick(world.getSimTime(), world);
        }

        const protagDown = protagonistRig.isKnockedDown;
        if (protagDown && !wasProtagKnockedDown) {
          selfFalls += 1;
        }
        wasProtagKnockedDown = protagDown;

        const protagAlive = world.isFighterAlive(protagonistId);
        const protagYielded = protagonistRig.yielded;

        // Check if every enemy is neutralized (dead, yielded, or escaped)
        let neutralizedNow = 0;
        for (const eid of enemyIds) {
          const eRig = world.getFighterRig(eid);
          const eAlive = world.isFighterAlive(eid);
          if (!eAlive || eRig.yielded || eRig.escaped) {
            neutralizedNow += 1;
          }
        }
        const allEnemiesDown = enemyIds.length > 0 && neutralizedNow === enemyIds.length;

        // 15 Hz ghost capture (or major event marker)
        if (tickCount % ghostTickStride === 0 || pendingGhostMarker !== undefined) {
          // Enforce strict <= 15 Hz spacing unless a critical event occurred
          const lastT = ghostFrames.length > 0 ? ghostFrames[ghostFrames.length - 1].t : -1;
          if (world.getSimTime() - lastT >= 1 / 16 || pendingGhostMarker !== undefined) {
            ghostFrames.push(
              extractGhostFrame(world, protagonistId, pendingGhostMarker),
            );
            pendingGhostMarker = undefined;
          }
        }

        // Early stop on terminal bout outcome unless caller requested exact stopAtTime
        if (options.stopAtTime === undefined) {
          if (!protagAlive || protagYielded) {
            deathTime = world.getSimTime();
            if (protagYielded) {
              deathCause = 'Forced to yield';
            } else if (protagonistRig.physiology.cnsKnockout) {
              deathCause = `CNS Knockout (${Math.round(protagonistRig.physiology.peakHeadG)}G head impact)`;
            } else if (
              protagonistRig.physiology.hemorrhagicCollapse ||
              protagonistRig.physiology.bloodFraction < 0.5
            ) {
              deathCause = 'Hemorrhagic collapse (blood loss)';
            } else if (protagonistRig.physiology.structuralCollapse) {
              deathCause = 'Structural collapse (severe trauma)';
            } else if (protagonistRig.parts.pelvis.translation().y < -0.1) {
              deathCause = 'Ring-out fall';
            } else if (lastAttackerOnProtagonist) {
              const atkName =
                resolved.roster.find((r) => r.id === lastAttackerOnProtagonist)?.name ??
                String(lastAttackerOnProtagonist);
              deathCause = `${lastHitTypeOnProtagonist ?? 'Strike'} by ${atkName}`;
            } else {
              deathCause = 'Incapacitated';
            }
            ghostFrames.push(
              extractGhostFrame(world, protagonistId, protagYielded ? 'YIELD' : 'DEATH'),
            );
            break;
          }

          if (allEnemiesDown) {
            ghostFrames.push(extractGhostFrame(world, protagonistId, 'WIN'));
            break;
          }
        }
      }
    }

    // Restore initial conflict level cleanly before ledger computation
    protagonistRig.conflictLevel = initialConflictLevel;

    const duration = world.getSimTime();
    const survived = world.isFighterAlive(protagonistId) && !protagonistRig.yielded;
    let enemiesNeutralized = 0;
    let enemiesYielded = 0;
    for (const eid of enemyIds) {
      const eRig = world.getFighterRig(eid);
      const eAlive = world.isFighterAlive(eid);
      if (eRig.yielded) enemiesYielded += 1;
      if (!eAlive || eRig.yielded || eRig.escaped) {
        enemiesNeutralized += 1;
      }
    }

    let allySurvived: boolean | undefined;
    if (allyIds.length > 0) {
      allySurvived = allyIds.every((aid) => world!.isFighterAlive(aid));
    }

    const victory =
      survived &&
      enemyIds.length > 0 &&
      enemiesNeutralized === enemyIds.length &&
      (allySurvived !== false);

    const damageTaken = Math.max(0, protagonistRig.damageTakenFromOpponent);
    const bioLedger = world.getBioEconomicLedger(protagonistId);

    const loopScore = computeLoopScore({
      victory,
      survived,
      duration,
      maxDuration: plan.maxDuration,
      enemiesNeutralized,
      enemiesYielded,
      friendlyFireHits,
      enemyTrips,
      fracturesSustained,
      bleedEventsOnProtagonist,
      selfFalls,
      damageTaken,
      allySurvived,
      bioLedger,
    });

    return {
      loopNumber: options.loopNumber ?? 1,
      seed: plan.seed,
      duration,
      survived,
      victory,
      enemiesNeutralized,
      enemiesYielded,
      friendlyFireHits,
      enemyTrips,
      fracturesSustained,
      damageTaken,
      bioLedger,
      loopScore,
      deathTime,
      deathCause,
      events: allEvents,
      ghostFrames,
      actionTape: cueController.getActionTape(),
    };
  } finally {
    if (ownsWorld && world) {
      world.dispose();
    }
  }
}
