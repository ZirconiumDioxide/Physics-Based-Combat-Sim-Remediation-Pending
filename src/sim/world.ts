// 100% Headless CombatWorld: 240 Hz fixed physics timestep, 30 Hz controller ticks,
// blade binds, edge-alignment damage, physical disarms, afterblow/double-hit rulesets.

import RAPIER from '@dimforge/rapier3d-compat';
import { armorMaterialToScalar, type ArmorMaterialProfile } from './armor';
import {
  computeDynamicSpawnDistance,
  computeMultiFighterSpawns,
  getArena,
  sampleArenaHeightAt,
} from './arenas';
import {
  type BioEconomicLedger,
  type BioEconomicOutcome,
  computeBioEconomicLedger,
  type ConflictLevelId,
  type EscalationTrigger,
  getConflictProfile,
  resolveConflictLevelSelection,
  resolveEscalationTarget,
} from './bioEconomics';
import {
  computeBioenergeticsFatigueModifiers,
  toBioenergeticsSnapshot,
} from './bioenergetics';
import {
  type ColliderMeta,
  getArenaCollisionGroups,
  getPropCollisionGroups,
} from './collisionGroups';
import { ManualTestRigController, ScriptedFighterController } from './controllers';
import { evaluateCombatHit, evaluateHitPhysiologicalTrauma } from './damage';
import {
  applyTwoHandedOffhandGrip,
  attachEquipmentToFighter,
  closestPointsBetweenSegments,
  decayWeaponStress,
  detectSweptBladeSegmentHit,
  DISARM_REF_LEVER_ARM_M,
  type EquippedWeaponRig,
  evaluateLeverTorqueDisarm,
  getShieldWorldTransform,
  getWeaponBladeSegmentWorld,
  getWeaponOffhandGripWorldPos,
  getWeaponSpec,
  getWeaponWorldTransform,
  isForcedWeakOneHanded,
  isHeldPrimaryWeapon,
  isPaddedGlovePreset,
  isUnarmedPreset,
  resetEquipmentInPlace,
  shouldUseTwoHands,
  triggerPhysicalDisarm,
  type WeaponBladeSegment,
} from './equipment';
import {
  applyHumanoidPDControl,
  HUMANOID_JOINTS,
  HUMANOID_PARTS,
  type HumanoidRig,
  PART_SPECS_MAP,
  poseArmChainFK,
  resetHumanoidInPlace,
  seatLeftArmOnTargetWorld,
  spawnHumanoid,
} from './humanoid';
import {
  addVec3,
  crossVec3,
  distXZ,
  dotVec3,
  lenVec3,
  normalizeVec3,
  quatFromEulerXYZ,
  rotateVec3ByQuat,
  subVec3,
} from './math';
import { cloneMorphology } from './morphology';
import { ObservationBuilder } from './observations';
import {
  addStressSpike,
  bodyPartToRegion,
  computeAnalgesiaStaggerMultiplier,
  computeEffectiveReactionDelayMs,
  computeHeadShockFromImpact,
  HEMORRHAGIC_COLLAPSE_FRACTION,
  HEMORRHAGIC_DEATH_FRACTION,
  isPhysiologicallyIncapacitated,
  stepPhysiology,
  summarizeWounds,
  toPhysiologySnapshot,
  type EraMedicalTech,
  type TraumaOutcome,
  type WoundSummary,
} from './physiology';
import { getRuleset } from './rulesets';
import {
  evaluateSocialFallout,
  getNormativeCode,
  type EncounterWitness,
  type SocialActType,
  type SocialFalloutResult,
} from './socialModel';
import type {
  Action,
  AgentController,
  ArenaConfig,
  ArenaDynamicProp,
  BodyConfig,
  BodyPartName,
  BodyTransformSnapshot,
  BoutPhase,
  CombatEvent,
  CombatStatus,
  FighterId,
  FighterSpawnSpec,
  FighterStatusSnapshot,
  HeightmapObservation,
  HitType,
  ManualManeuverId,
  MatchFormat,
  ObservableSocialCues,
  Observation,
  Ruleset,
  SimConfig,
  TeamId,
  Vec3,
  WeaponPresetId,
  WorldSnapshot,
} from './types';

export const PHYSICS_HZ = 240;
export const FIXED_DT = 1 / PHYSICS_HZ; // 0.00416667 s
export const SUBSTEPS_PER_VISUAL_FRAME = 4; // 60 Hz visual frame -> 4 x 240 Hz substeps
export const CONTROLLER_HZ = 30;
export const SUBSTEPS_PER_CONTROLLER_TICK = PHYSICS_HZ / CONTROLLER_HZ; // 8 substeps

let rapierReadyPromise: Promise<void> | null = null;

export async function ensureRapierInitialized(): Promise<typeof RAPIER> {
  if (!rapierReadyPromise) {
    rapierReadyPromise = RAPIER.init();
  }
  await rapierReadyPromise;
  return RAPIER;
}

interface PendingAfterblow {
  firstAttacker: FighterId;
  firstDefender: FighterId;
  openedAt: number;
  expiresAt: number;
}

interface PendingPostYield {
  yieldedFighterId: FighterId;
  yieldedTeam: TeamId;
  startedAt: number;
  expiresAt: number;
}

interface DynamicPropRuntime {
  spec: ArenaDynamicProp;
  body: RAPIER.RigidBody;
  collider: RAPIER.Collider;
  colliders: RAPIER.Collider[];
}

export class CombatWorld {
  private rapier: typeof RAPIER;
  private world!: RAPIER.World;
  private eventQueue!: RAPIER.EventQueue;

  private config: SimConfig;
  private ruleset!: Ruleset;
  private arena!: ArenaConfig;

  private colliderRegistry = new Map<number, ColliderMeta>();
  private roster: FighterSpawnSpec[] = [];
  private fighterOrder: FighterId[] = ['red', 'blue'];
  private redPrimaryId: FighterId = 'red';
  private bluePrimaryId: FighterId = 'blue';
  private matchFormat: MatchFormat = '1v1';
  private friendlyFireEnabled = false;
  private fighters: Record<string, HumanoidRig> = {};
  private weapons: Record<string, EquippedWeaponRig> = {};
  private controllers: Record<string, AgentController> = {};
  private lastActions: Record<string, Action> = {};
  private dynamicProps: DynamicPropRuntime[] = [];
  private staticFloorColliders: RAPIER.Collider[] = [];
  private shieldBlockUntil: Record<string, number> = { red: -1, blue: -1 };
  private ringedOutFighters = new Set<FighterId>();

  private obsBuilder = new ObservationBuilder();
  private lastRedHeightmap: HeightmapObservation | null = null;

  private simTime = 0;
  private stepCount = 0;
  private physicsHz: number;
  private fixedDt: number;
  private substepsPerVisualFrame: number;
  private substepsPerControllerTick: number;
  private eventCounter = 0;
  private recentEvents: CombatEvent[] = [];
  private activeForceVectors: Array<{
    origin: Vec3;
    vector: Vec3;
    kind: 'parry' | 'hit' | 'disarm';
    ttl: number;
  }> = [];

  // Per-pair contact cooldown to prevent 240Hz/360Hz multi-frame duplicate damage from one swing
  private hitCooldowns = new Map<string, number>();
  // Pre-step head velocities snapshotted before Rapier resolves floor/pillar bounce impulses
  private preStepHeadVel: Record<string, Vec3> = {};
  // Pre-step blade segments snapshotted for deterministic swept-segment anti-tunneling
  private prevWeaponSegments: Partial<Record<FighterId, WeaponBladeSegment>> = {};
  // Pre-step weapon, hand & body-part kinematics snapshotted before Rapier resolves contact bounces
  private preStepWeaponKin: Record<string, { pos: Vec3; linvel: Vec3; angvel: Vec3 }> = {};
  private preStepHandKin: Record<
    string,
    {
      handR: { pos: Vec3; linvel: Vec3; angvel: Vec3 };
      handL: { pos: Vec3; linvel: Vec3; angvel: Vec3 };
    }
  > = {};

  // Bout state & team scoring (red vs blue teams)
  private scores: Record<TeamId, number> = { red: 0, blue: 0 };
  private boutPhase: BoutPhase = 'ACTIVE';
  private boutBannerText = 'ACTIVE BOUT';
  private pendingAfterblow: PendingAfterblow | null = null;
  private pendingPostYield: PendingPostYield | null = null;
  private resolvedLedgers: Record<string, BioEconomicLedger> = {};
  private lastWinnerTeam: TeamId | null = null;
  private roundNumber = 1;
  private boutEndResetTimer = 0;
  private clinchDuration = 0;
  private clinchStalemateTimer = 0;
  private clinchLastDamageTotal = 0;
  private clinchStalematePulseTimer = 0;
  private clinchPenaltyPending = new Set<FighterId>();
  private autoResetOnBoutEnd = true;
  private witnesses: EncounterWitness[] = [];

  private constructor(
    rapier: typeof RAPIER,
    config: SimConfig,
    controllers?: Record<string, AgentController | undefined>,
  ) {
    this.rapier = rapier;
    this.config = { ...config };
    const defaultHzForProfile =
      config.physicsProfile === 'visual_high'
        ? 360
        : config.physicsProfile === 'train_fast'
          ? 240
          : PHYSICS_HZ;
    this.physicsHz = Math.max(
      120,
      Math.min(480, Math.round(config.physicsHz ?? defaultHzForProfile)),
    );
    this.fixedDt = 1 / this.physicsHz;
    this.substepsPerVisualFrame = Math.max(1, Math.round(this.physicsHz / 60));
    this.substepsPerControllerTick = Math.max(1, Math.round(this.physicsHz / CONTROLLER_HZ));
    this.controllers = {
      red:
        controllers?.red ??
        new ManualTestRigController(new ScriptedFighterController(config.seed + 101)),
      blue:
        controllers?.blue ??
        new ScriptedFighterController(config.seed + 202),
    };
    if (controllers) {
      for (const [k, ctrl] of Object.entries(controllers)) {
        if (ctrl) this.controllers[k] = ctrl;
      }
    }
    this.rebuildWorld(true);
  }

  public static async create(
    partialConfig?: Partial<SimConfig>,
    controllers?: Record<string, AgentController | undefined>,
  ): Promise<CombatWorld> {
    const rapier = await ensureRapierInitialized();
    const defaultConfig: SimConfig = {
      rulesetId: 'hema_blossfechten',
      arenaId: 'flat_duel',
      redLoadout: 'arming_sword',
      blueLoadout: 'arming_sword',
      jointStiffnessScale: 1.0,
      disarmThreshold: 22,
      observationLatencyMs: 150,
      seed: 1337,
      ...partialConfig,
    };
    return new CombatWorld(rapier, defaultConfig, controllers);
  }

  public setAutoResetOnBoutEnd(enabled: boolean): void {
    this.autoResetOnBoutEnd = enabled;
  }

  public setController(id: FighterId, controller: AgentController): void {
    this.controllers[id] = controller;
    controller.reset();
  }

  public setControllers(
    redController: AgentController,
    blueController: AgentController,
  ): void {
    this.controllers[this.redPrimaryId] = redController;
    this.controllers[this.bluePrimaryId] = blueController;
    this.controllers.red = redController;
    this.controllers.blue = blueController;
    redController.reset();
    blueController.reset();
  }

  public getController(id: FighterId): AgentController {
    return this.controllers[id];
  }

  public getFighterIds(): FighterId[] {
    return [...this.fighterOrder];
  }

  public getRoster(): FighterSpawnSpec[] {
    return this.roster.map((f) => ({ ...f }));
  }

  public getMatchFormat(): MatchFormat {
    return this.matchFormat;
  }

  public isFriendlyFireEnabled(): boolean {
    return this.friendlyFireEnabled;
  }

  public triggerManualManeuver(fighterId: FighterId, maneuver: ManualManeuverId): void {
    const ctrl = this.controllers[fighterId];
    if (ctrl instanceof ManualTestRigController) {
      ctrl.triggerManeuver(maneuver);
    }
  }

  public setManualOnlyMode(fighterId: FighterId, enabled: boolean): void {
    const ctrl = this.controllers[fighterId];
    if (ctrl instanceof ManualTestRigController) {
      ctrl.setManualOnly(enabled);
    }
  }

  public getConfig(): SimConfig {
    return { ...this.config };
  }

  public getPhysicsHz(): number {
    return this.physicsHz;
  }

  public getFixedDt(): number {
    return this.fixedDt;
  }

  public getSubstepsPerControllerTick(): number {
    return this.substepsPerControllerTick;
  }

  public getSolverIterations(): number {
    return this.world ? this.world.integrationParameters.numSolverIterations : 12;
  }

  public getClinchStalemateTimer(): number {
    return this.clinchStalemateTimer;
  }

  public isClinchStalemateTriggered(): boolean {
    return this.clinchStalematePulseTimer > 0;
  }

  public consumeClinchStalematePenalty(fighterId: FighterId): boolean {
    if (this.clinchPenaltyPending.has(fighterId)) {
      this.clinchPenaltyPending.delete(fighterId);
      return true;
    }
    return false;
  }

  public updateRuntimeParams(
    params: Partial<
      Pick<
        SimConfig,
        | 'jointStiffnessScale'
        | 'disarmThreshold'
        | 'observationLatencyMs'
        | 'friendlyFire'
        | 'allowEscalation'
      >
    >,
  ): void {
    if (params.jointStiffnessScale !== undefined) {
      this.config.jointStiffnessScale = params.jointStiffnessScale;
      for (const id of this.fighterOrder) {
        if (this.fighters[id]) {
          this.fighters[id].config.jointStiffnessScale = params.jointStiffnessScale;
        }
      }
    }
    if (params.disarmThreshold !== undefined) {
      this.config.disarmThreshold = params.disarmThreshold;
    }
    if (params.friendlyFire !== undefined) {
      this.config.friendlyFire = params.friendlyFire;
      this.friendlyFireEnabled = params.friendlyFire;
    }
    if (params.allowEscalation !== undefined) {
      this.config.allowEscalation = params.allowEscalation;
      for (const id of this.fighterOrder) {
        if (this.fighters[id]) {
          this.fighters[id].allowEscalation = params.allowEscalation;
        }
      }
    }
    if (params.observationLatencyMs !== undefined) {
      this.config.observationLatencyMs = params.observationLatencyMs;
      if (this.config.redMorphology) {
        this.config.redMorphology = {
          ...this.config.redMorphology,
          reactionDelayMs: params.observationLatencyMs,
        };
      }
      if (this.config.blueMorphology) {
        this.config.blueMorphology = {
          ...this.config.blueMorphology,
          reactionDelayMs: params.observationLatencyMs,
        };
      }
      for (const id of this.fighterOrder) {
        if (this.fighters[id]) {
          this.fighters[id].morphology = {
            ...this.fighters[id].morphology,
            reactionDelayMs: params.observationLatencyMs,
          };
        }
      }
    }
  }

  public reconfigure(
    next: Partial<
      Pick<
        SimConfig,
        | 'rulesetId'
        | 'arenaId'
        | 'redLoadout'
        | 'blueLoadout'
        | 'redMorphology'
        | 'blueMorphology'
        | 'redGripMode'
        | 'blueGripMode'
        | 'redInitialPhysiology'
        | 'blueInitialPhysiology'
        | 'redConflictLevel'
        | 'blueConflictLevel'
        | 'allowEscalation'
        | 'fighters'
        | 'matchFormat'
        | 'friendlyFire'
      >
    >,
    resetScores = true,
  ): void {
    if (next.rulesetId) this.config.rulesetId = next.rulesetId;
    if (next.arenaId) this.config.arenaId = next.arenaId;
    if (next.redLoadout) this.config.redLoadout = next.redLoadout;
    if (next.blueLoadout) this.config.blueLoadout = next.blueLoadout;
    if (next.redMorphology) this.config.redMorphology = cloneMorphology(next.redMorphology);
    if (next.blueMorphology) this.config.blueMorphology = cloneMorphology(next.blueMorphology);
    if (next.redGripMode !== undefined) this.config.redGripMode = next.redGripMode;
    if (next.blueGripMode !== undefined) this.config.blueGripMode = next.blueGripMode;
    if (next.redInitialPhysiology !== undefined) {
      this.config.redInitialPhysiology = next.redInitialPhysiology;
    }
    if (next.blueInitialPhysiology !== undefined) {
      this.config.blueInitialPhysiology = next.blueInitialPhysiology;
    }
    if (next.redConflictLevel !== undefined) {
      this.config.redConflictLevel = next.redConflictLevel;
    }
    if (next.blueConflictLevel !== undefined) {
      this.config.blueConflictLevel = next.blueConflictLevel;
    }
    if (next.allowEscalation !== undefined) {
      this.config.allowEscalation = next.allowEscalation;
    }
    if (next.matchFormat !== undefined) {
      this.config.matchFormat = next.matchFormat;
      if (next.fighters === undefined) {
        this.config.fighters = undefined;
      }
    }
    if (next.fighters !== undefined) {
      this.config.fighters = next.fighters.map((f) => ({
        ...f,
        morphology: f.morphology ? cloneMorphology(f.morphology) : undefined,
      }));
    } else if (this.config.fighters && this.config.fighters.length > 0) {
      // Keep active Showcase/custom roster synchronized when user hot-swaps weapons, body builds,
      // grip modes, or conflict mindsets in Match Setup so stale Showcase specs never shadow edits.
      this.config.fighters = this.config.fighters.map((f) => {
        const isRed = f.team === 'red';
        const updated = { ...f };
        if (isRed) {
          if (next.redLoadout !== undefined) updated.loadout = next.redLoadout;
          if (next.redMorphology !== undefined) {
            updated.morphology = cloneMorphology(next.redMorphology);
          }
          if (next.redGripMode !== undefined) updated.gripMode = next.redGripMode;
          if (next.redConflictLevel !== undefined) {
            updated.conflictLevel = next.redConflictLevel;
          }
        } else {
          if (next.blueLoadout !== undefined) updated.loadout = next.blueLoadout;
          if (next.blueMorphology !== undefined) {
            updated.morphology = cloneMorphology(next.blueMorphology);
          }
          if (next.blueGripMode !== undefined) updated.gripMode = next.blueGripMode;
          if (next.blueConflictLevel !== undefined) {
            updated.conflictLevel = next.blueConflictLevel;
          }
        }
        if (next.allowEscalation !== undefined) {
          updated.allowEscalation = next.allowEscalation;
        }
        return updated;
      });
    }
    if (next.friendlyFire !== undefined) {
      this.config.friendlyFire = next.friendlyFire;
    }
    this.rebuildWorld(resetScores);
  }

  public resetBout(resetScores = false): void {
    this.reset(undefined, resetScores);
  }

  /**
   * Fast, deterministic, zero-WASM-leak in-place reset of the existing Rapier3D world.
   * Reuses all rigid bodies & colliders, re-attaches disarmed weapons, resets props & timers.
   */
  public reset(seed?: number, resetScores = false): void {
    if (seed !== undefined) {
      this.config.seed = seed >>> 0;
    }

    // Deterministic subtle spawn offset from seed (0 when seed not explicitly varied)
    let jitterZ = 0;
    let jitterDist = 0;
    if (seed !== undefined) {
      const s = ((seed ^ 0x9e3779b9) >>> 0);
      const u1 = ((Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
      const u2 = ((Math.imul(s ^ 0x5bf03635, 1664525) + 1013904223) >>> 0) / 4294967296;
      jitterZ = (u1 - 0.5) * 0.16;
      jitterDist = (u2 - 0.5) * 0.18;
    }

    this.hitCooldowns.clear();
    this.ringedOutFighters.clear();
    this.preStepHeadVel = {};
    this.prevWeaponSegments = {};
    this.preStepWeaponKin = {};
    this.preStepHandKin = {};
    for (const id of this.fighterOrder) {
      this.shieldBlockUntil[id] = -1;
    }
    this.recentEvents = [];
    this.activeForceVectors = [];
    this.pendingAfterblow = null;
    this.pendingPostYield = null;
    this.resolvedLedgers = {};
    this.lastWinnerTeam = null;
    this.witnesses = (this.config.witnesses ?? []).map((w) => ({ ...w }));
    this.boutPhase = 'ACTIVE';
    this.boutBannerText = 'ACTIVE BOUT';
    this.boutEndResetTimer = 0;
    this.clinchDuration = 0;
    this.clinchStalemateTimer = 0;
    this.clinchLastDamageTotal = 0;
    this.clinchStalematePulseTimer = 0;
    this.clinchPenaltyPending.clear();
    this.simTime = 0;
    this.stepCount = 0;
    this.eventQueue.clear();
    this.obsBuilder.reset();

    if (resetScores) {
      this.scores = { red: 0, blue: 0 };
      this.roundNumber = 1;
    } else {
      this.roundNumber += 1;
    }

    // Preserve bit-exact 1v1 spawns for backward compatibility; use multi-fighter formations for N > 2 or custom offsets
    const isClassic1v1 =
      this.roster.length === 2 &&
      this.matchFormat === '1v1' &&
      !this.roster[0].spawnOffset &&
      !this.roster[1].spawnOffset;

    const spawnMap = new Map<FighterId, { position: Vec3; yaw: number }>();
    if (isClassic1v1) {
      const rId = this.redPrimaryId;
      const bId = this.bluePrimaryId;
      const redPreset = this.getEffectiveLoadout(rId);
      const bluePreset = this.getEffectiveLoadout(bId);
      const dynamicDist = computeDynamicSpawnDistance(
        this.arena,
        redPreset,
        bluePreset,
        this.fighters[rId].morphology,
        this.fighters[bId].morphology,
      );
      const halfDist = dynamicDist * 0.5 + jitterDist;
      spawnMap.set(rId, {
        position: { x: -halfDist, y: this.arena.floorY, z: jitterZ },
        yaw: Math.PI * 0.5,
      });
      spawnMap.set(bId, {
        position: { x: halfDist, y: this.arena.floorY, z: -jitterZ },
        yaw: -Math.PI * 0.5,
      });
    } else {
      const effectiveRoster = this.roster.map((spec) => ({
        ...spec,
        loadout: this.getEffectiveLoadout(spec.id),
        morphology: this.fighters[spec.id]?.morphology ?? spec.morphology,
      }));
      const spawns = computeMultiFighterSpawns(
        this.arena,
        effectiveRoster,
        this.matchFormat,
        jitterDist,
        jitterZ,
      );
      for (const sp of spawns) {
        spawnMap.set(sp.id, { position: sp.position, yaw: sp.yaw });
      }
    }

    for (let slotIdx = 0; slotIdx < this.fighterOrder.length; slotIdx++) {
      const id = this.fighterOrder[slotIdx];
      const rig = this.fighters[id];
      const wRig = this.weapons[id];
      const spec = this.roster[slotIdx];
      const preset = this.getEffectiveLoadout(id);
      const sp = spawnMap.get(id) ?? {
        position: { x: 0, y: this.arena.floorY, z: 0 },
        yaw: rig.team === 'red' ? Math.PI * 0.5 : -Math.PI * 0.5,
      };
      const resolvedLevel = this.resolveFighterConflictLevel(
        spec,
        rig.team,
        (this.config.seed + this.roundNumber * 313 + slotIdx * 97) >>> 0,
      );
      rig.initialConflictLevel = resolvedLevel;
      rig.allowEscalation = spec?.allowEscalation ?? this.config.allowEscalation ?? false;
      resetHumanoidInPlace(rig, sp.position, sp.yaw, {
        encounterThreat: this.resolveEncounterThreat(resolvedLevel),
        warmedUp: this.config.warmedUp ?? true,
      });
      const use2H = shouldUseTwoHands(
        getWeaponSpec(preset),
        rig.morphology,
        rig.physiology,
        rig.gripMode,
      );
      this.seatInitialArmPoseForPreset(rig, preset, use2H);
      resetEquipmentInPlace(
        this.rapier,
        this.world,
        wRig,
        rig.parts.handR,
        rig.parts.handL,
        this.colliderRegistry,
        use2H,
      );
      this.seatTwoHandedOffhandOnWeapon(rig, wRig);
      this.controllers[id]?.reset();
      this.lastActions[id] = rig.lastAction;
    }

    // Reset dynamic arena props cleanly in place
    const zero = { x: 0, y: 0, z: 0 };
    const identity = { x: 0, y: 0, z: 0, w: 1 };
    for (const prop of this.dynamicProps) {
      prop.body.setTranslation(prop.spec.position, true);
      prop.body.setRotation(identity, true);
      prop.body.setLinvel(zero, true);
      prop.body.setAngvel(zero, true);
      prop.body.resetForces(true);
      prop.body.resetTorques(true);
    }

    // Flush stale Rapier narrow-phase contact manifolds & island warm-start caches from the previous round
    // using a zero-dt step with bodies disabled, then step once enabled (dt = 0) so freshly re-attached
    // weapon colliders retain exact collider-derived mass & inertia before substep 0 runs.
    const savedTimestep = this.world.timestep;
    this.world.timestep = 0;
    this.world.forEachRigidBody((body) => body.setEnabled(false));
    this.world.step();
    this.world.forEachRigidBody((body) => body.setEnabled(true));
    this.world.step();
    this.world.timestep = savedTimestep;
    this.eventQueue.clear();
  }

  public dispose(): void {
    if (this.eventQueue) {
      this.eventQueue.free();
    }
    if (this.world) {
      this.world.free();
    }
  }

  private resolveRoster(): FighterSpawnSpec[] {
    if (this.config.fighters && this.config.fighters.length >= 2) {
      return this.config.fighters.slice(0, 4).map((f) => ({
        ...f,
        name: f.name ?? String(f.id).toUpperCase(),
        morphology: f.morphology ? cloneMorphology(f.morphology) : undefined,
      }));
    }

    const fmt: MatchFormat = this.config.matchFormat ?? '1v1';
    const redMorph = this.config.redMorphology
      ? cloneMorphology(this.config.redMorphology)
      : undefined;
    const blueMorph = this.config.blueMorphology
      ? cloneMorphology(this.config.blueMorphology)
      : undefined;

    const red1: FighterSpawnSpec = {
      id: 'red',
      name: fmt === '2v2' ? 'Red 1' : 'Red',
      team: 'red',
      loadout: this.config.redLoadout,
      morphology: redMorph,
      initialPhysiology: this.config.redInitialPhysiology,
      gripMode: this.config.redGripMode,
      conflictLevel: this.config.redConflictLevel,
      allowEscalation: this.config.allowEscalation,
      socialProfile: this.config.redSocialProfile,
    };
    const blue1: FighterSpawnSpec = {
      id: 'blue',
      name: fmt === '1v1' ? 'Blue' : 'Blue 1',
      team: 'blue',
      loadout: this.config.blueLoadout,
      morphology: blueMorph,
      initialPhysiology: this.config.blueInitialPhysiology,
      gripMode: this.config.blueGripMode,
      conflictLevel: this.config.blueConflictLevel,
      allowEscalation: this.config.allowEscalation,
      socialProfile: this.config.blueSocialProfile,
    };

    if (fmt === '1v2') {
      return [
        red1,
        blue1,
        {
          id: 'blue_2',
          name: 'Blue 2',
          team: 'blue',
          loadout: this.config.blueLoadout,
          morphology: blueMorph ? cloneMorphology(blueMorph) : undefined,
          gripMode: this.config.blueGripMode,
          conflictLevel: this.config.blueConflictLevel,
          allowEscalation: this.config.allowEscalation,
          socialProfile: this.config.blueSocialProfile,
        },
      ];
    }
    if (fmt === '1v3') {
      return [
        red1,
        blue1,
        {
          id: 'blue_2',
          name: 'Blue 2',
          team: 'blue',
          loadout: this.config.blueLoadout,
          morphology: blueMorph ? cloneMorphology(blueMorph) : undefined,
          gripMode: this.config.blueGripMode,
          conflictLevel: this.config.blueConflictLevel,
          allowEscalation: this.config.allowEscalation,
          socialProfile: this.config.blueSocialProfile,
        },
        {
          id: 'blue_3',
          name: 'Blue 3',
          team: 'blue',
          loadout: this.config.blueLoadout,
          morphology: blueMorph ? cloneMorphology(blueMorph) : undefined,
          gripMode: this.config.blueGripMode,
          conflictLevel: this.config.blueConflictLevel,
          allowEscalation: this.config.allowEscalation,
          socialProfile: this.config.blueSocialProfile,
        },
      ];
    }
    if (fmt === '2v2') {
      return [
        red1,
        {
          id: 'red_2',
          name: 'Red 2',
          team: 'red',
          loadout: this.config.redLoadout,
          morphology: redMorph ? cloneMorphology(redMorph) : undefined,
          gripMode: this.config.redGripMode,
          conflictLevel: this.config.redConflictLevel,
          allowEscalation: this.config.allowEscalation,
          socialProfile: this.config.redSocialProfile,
        },
        blue1,
        {
          id: 'blue_2',
          name: 'Blue 2',
          team: 'blue',
          loadout: this.config.blueLoadout,
          morphology: blueMorph ? cloneMorphology(blueMorph) : undefined,
          gripMode: this.config.blueGripMode,
          conflictLevel: this.config.blueConflictLevel,
          allowEscalation: this.config.allowEscalation,
          socialProfile: this.config.blueSocialProfile,
        },
      ];
    }

    return [red1, blue1];
  }

  private resolveFighterConflictLevel(
    spec: FighterSpawnSpec | undefined,
    team: TeamId,
    seed: number,
  ): ConflictLevelId {
    const selection =
      spec?.conflictLevel ??
      (team === 'red' ? this.config.redConflictLevel : this.config.blueConflictLevel);
    const defaultLevel: ConflictLevelId =
      this.ruleset?.id === 'unarmed_boxing' ? 'combat_sport' : 'lethal';
    return resolveConflictLevelSelection(selection, defaultLevel, seed);
  }

  private resolveEncounterThreat(conflictLevel: ConflictLevelId): number {
    if (
      this.ruleset?.id === 'unarmed_boxing' ||
      this.ruleset?.id === 'ring_out' ||
      conflictLevel === 'combat_sport' ||
      conflictLevel === 'social_fight' ||
      conflictLevel === 'submission' ||
      conflictLevel === 'passive_compliance'
    ) {
      return 0.28;
    }
    if (
      conflictLevel === 'bloodlust' ||
      conflictLevel === 'no_quarter' ||
      conflictLevel === 'evasion_flight'
    ) {
      return 0.72;
    }
    return 0.65;
  }

  private getEffectiveLoadout(id: FighterId): WeaponPresetId {
    const spec = this.roster.find((f) => f.id === id);
    const requested: WeaponPresetId =
      spec?.loadout ??
      (id === 'red' || String(id).startsWith('red')
        ? this.config.redLoadout
        : this.config.blueLoadout);
    if (this.ruleset.forceUnarmed) {
      return isUnarmedPreset(requested) ? requested : this.ruleset.defaultLoadout;
    }
    return requested;
  }

  /**
   * Pre-poses dominant/shield arm via exact FK at spawn/reset so two-handed weapons start
   * comfortably centered for left-hand seating and bucklers start facing forward in I.33 guard.
   */
  private seatInitialArmPoseForPreset(
    rig: HumanoidRig,
    preset: WeaponPresetId,
    useTwoHands = true,
  ): void {
    if (preset === 'spear' && useTwoHands) {
      // Outside-flank two-handed spear guard: rear hand held clear outside right ribs while
      // +0.65 m offhand grip stays comfortably inside handL's IK reach on Frame 0.
      const excessBulk = Math.max(0, rig.morphology.torsoBulk - 1.0);
      poseArmChainFK(
        rig,
        'right',
        quatFromEulerXYZ(
          0.35 - 0.14 * excessBulk,
          0.34 - 0.14 * excessBulk,
          -0.18 - 0.14 * excessBulk,
        ),
        -1.78 + 0.12 * excessBulk,
        { x: 0.20, y: 0.26 - 0.12 * excessBulk, z: 0 },
      );
    } else if (
      (preset === 'longsword' || preset === 'federschwert') &&
      useTwoHands
    ) {
      // Centered chest-height Pflug guard so lower grip/pommel sits cleanly in left-arm IK sweet spot (distL ~ 0.471m)
      poseArmChainFK(
        rig,
        'right',
        quatFromEulerXYZ(-0.82, 0.56, 0.36),
        -1.25,
        { x: 0.52, y: 0, z: 0 },
      );
    } else if (preset === 'sword_buckler') {
      // I.33 buckler guard: left arm extended forward at chest/shoulder height, buckler facing opponent
      poseArmChainFK(
        rig,
        'left',
        quatFromEulerXYZ(-1.32, -0.22, 0.08),
        -0.28,
        { x: 0.04, y: 0.16, z: 0 },
      );
    }
  }

  /**
   * Immediately seats `leftArm` (`upperArmL`, `lowerArmL`, `handL`) onto a two-handed weapon's
   * world-space `offhandGripOffset` on Frame 0 so fighters never start with dangling off-hands.
   */
  private seatTwoHandedOffhandOnWeapon(rig: HumanoidRig, weapon: EquippedWeaponRig): void {
    if (!weapon.spec.isTwoHanded || !weapon.offhandGripActive || weapon.disarmed) return;
    const anchor = getWeaponOffhandGripWorldPos(weapon);
    if (anchor) {
      seatLeftArmOnTargetWorld(rig, anchor);
    }
  }

  private rebuildWorld(resetScores: boolean): void {
    if (this.eventQueue) this.eventQueue.free();
    if (this.world) this.world.free();

    this.ruleset = getRuleset(this.config.rulesetId);
    this.arena = getArena(this.config.arenaId);
    this.roster = this.resolveRoster();
    this.fighterOrder = this.roster.map((f) => f.id);
    const redCount = this.roster.filter((f) => f.team === 'red').length;
    const blueCount = this.roster.filter((f) => f.team === 'blue').length;
    this.matchFormat =
      this.config.matchFormat ??
      (redCount === 1 && blueCount === 2
        ? '1v2'
        : redCount === 1 && blueCount >= 3
          ? '1v3'
          : redCount >= 2 && blueCount >= 2
            ? '2v2'
            : '1v1');
    this.friendlyFireEnabled = this.config.friendlyFire ?? this.roster.length > 2;
    this.redPrimaryId =
      this.roster.find((f) => f.team === 'red')?.id ?? this.fighterOrder[0];
    this.bluePrimaryId =
      this.roster.find((f) => f.team === 'blue')?.id ??
      this.fighterOrder[1] ??
      this.fighterOrder[0];

    this.colliderRegistry.clear();
    this.dynamicProps = [];
    this.staticFloorColliders = [];
    this.shieldBlockUntil = {};
    this.preStepHeadVel = {};
    this.prevWeaponSegments = {};
    this.preStepWeaponKin = {};
    this.preStepHandKin = {};
    this.ringedOutFighters.clear();
    for (const id of this.fighterOrder) {
      this.shieldBlockUntil[id] = -1;
    }
    this.hitCooldowns.clear();
    this.recentEvents = [];
    this.activeForceVectors = [];
    this.pendingAfterblow = null;
    this.pendingPostYield = null;
    this.resolvedLedgers = {};
    this.lastWinnerTeam = null;
    this.witnesses = (this.config.witnesses ?? []).map((w) => ({ ...w }));
    this.boutPhase = 'ACTIVE';
    this.boutBannerText = 'ACTIVE BOUT';
    this.boutEndResetTimer = 0;
    this.clinchDuration = 0;
    this.clinchStalemateTimer = 0;
    this.clinchLastDamageTotal = 0;
    this.clinchStalematePulseTimer = 0;
    this.clinchPenaltyPending.clear();
    this.simTime = 0;
    this.stepCount = 0;
    this.obsBuilder.reset();

    if (resetScores) {
      this.scores = { red: 0, blue: 0 };
      this.roundNumber = 1;
    } else {
      this.roundNumber += 1;
    }

    // Create Rapier3D World at configured fixed Hz & solver profile ('visual_high' vs 'train_fast')
    this.world = new this.rapier.World({ x: 0, y: -9.81, z: 0 });
    this.world.timestep = this.fixedDt;
    if (this.config.physicsProfile === 'train_fast') {
      this.world.integrationParameters.numSolverIterations = 6;
      this.world.integrationParameters.maxCcdSubsteps = 1;
    } else if (this.config.physicsProfile === 'visual_high' || this.physicsHz >= 300) {
      this.world.integrationParameters.numSolverIterations = 12;
      this.world.integrationParameters.maxCcdSubsteps = 2;
    }
    this.eventQueue = new this.rapier.EventQueue(true);

    // 1. Build static arena geometry (floors, platforms, pillars, enclosing walls)
    const arenaGroups = getArenaCollisionGroups();
    for (const box of this.arena.staticBoxes) {
      const bodyDesc = this.rapier.RigidBodyDesc.fixed().setTranslation(
        box.position.x,
        box.position.y,
        box.position.z,
      );
      const body = this.world.createRigidBody(bodyDesc);
      const effFriction =
        (box.kind === 'floor' || box.kind === 'platform') &&
        this.config.floorFrictionOverride !== undefined
          ? this.config.floorFrictionOverride
          : box.friction;
      const colDesc = this.rapier.ColliderDesc.cuboid(
        box.halfExtents.x,
        box.halfExtents.y,
        box.halfExtents.z,
      )
        .setFriction(effFriction)
        .setRestitution(box.restitution)
        .setCollisionGroups(arenaGroups);
      const col = this.world.createCollider(colDesc, body);
      this.colliderRegistry.set(col.handle, { kind: 'arena' });
      if (box.kind === 'floor' || box.kind === 'platform') {
        this.staticFloorColliders.push(col);
      }
    }

    // 2. Build dynamic interactive props (crates, barrels, 5-collider compound 4-legged tables, cobblestones)
    const propGroups = getPropCollisionGroups();
    const propActiveEvents =
      this.rapier.ActiveEvents.COLLISION_EVENTS |
      this.rapier.ActiveEvents.CONTACT_FORCE_EVENTS;
    for (const prop of this.arena.dynamicProps) {
      const bodyDesc = this.rapier.RigidBodyDesc.dynamic()
        .setTranslation(prop.position.x, prop.position.y, prop.position.z)
        .setLinearDamping(prop.isTrippable ? 0.45 : 0.25)
        .setAngularDamping(prop.isTrippable ? 0.55 : 0.35);
      const body = this.world.createRigidBody(bodyDesc);
      const colliders: RAPIER.Collider[] = [];

      if (prop.kind === 'table') {
        // 5 compound cuboids on ONE dynamic RigidBody: 1 tabletop slab + 4 corner legs
        const hx = prop.halfExtents.x;
        const hy = prop.halfExtents.y;
        const hz = prop.halfExtents.z;
        const topHalfY = 0.045;
        const legHalfXZ = 0.045;
        const legHalfY = Math.max(0.05, (hy * 2 - topHalfY * 2) * 0.5);
        const legX = Math.max(0.08, hx - 0.08);
        const legZ = Math.max(0.06, hz - 0.07);
        const topCenterY = hy - topHalfY;
        const legCenterY = -hy + legHalfY;

        const parts: Array<{ pos: Vec3; hx: number; hy: number; hz: number; mass: number }> = [
          { pos: { x: 0, y: topCenterY, z: 0 }, hx, hy: topHalfY, hz, mass: prop.mass * 0.68 },
          { pos: { x: -legX, y: legCenterY, z: -legZ }, hx: legHalfXZ, hy: legHalfY, hz: legHalfXZ, mass: prop.mass * 0.08 },
          { pos: { x: legX, y: legCenterY, z: -legZ }, hx: legHalfXZ, hy: legHalfY, hz: legHalfXZ, mass: prop.mass * 0.08 },
          { pos: { x: -legX, y: legCenterY, z: legZ }, hx: legHalfXZ, hy: legHalfY, hz: legHalfXZ, mass: prop.mass * 0.08 },
          { pos: { x: legX, y: legCenterY, z: legZ }, hx: legHalfXZ, hy: legHalfY, hz: legHalfXZ, mass: prop.mass * 0.08 },
        ];
        for (const p of parts) {
          const cDesc = this.rapier.ColliderDesc.cuboid(p.hx, p.hy, p.hz)
            .setTranslation(p.pos.x, p.pos.y, p.pos.z)
            .setMass(p.mass)
            .setFriction(prop.friction)
            .setRestitution(prop.restitution)
            .setCollisionGroups(propGroups)
            .setActiveEvents(propActiveEvents)
            .setContactForceEventThreshold(0.5);
          const col = this.world.createCollider(cDesc, body);
          this.colliderRegistry.set(col.handle, {
            kind: 'prop',
            propId: prop.id,
            isTrippable: prop.isTrippable,
          });
          colliders.push(col);
        }
        body.recomputeMassPropertiesFromColliders();
      } else {
        const colDesc =
          prop.kind === 'barrel' && prop.radius && prop.halfHeight
            ? this.rapier.ColliderDesc.cylinder(prop.halfHeight, prop.radius)
            : this.rapier.ColliderDesc.cuboid(
                prop.halfExtents.x,
                prop.halfExtents.y,
                prop.halfExtents.z,
              );
        colDesc
          .setMass(prop.mass)
          .setFriction(prop.friction)
          .setRestitution(prop.restitution)
          .setCollisionGroups(propGroups)
          .setActiveEvents(propActiveEvents)
          .setContactForceEventThreshold(prop.isTrippable ? 0.25 : 0.5);
        const collider = this.world.createCollider(colDesc, body);
        this.colliderRegistry.set(collider.handle, {
          kind: 'prop',
          propId: prop.id,
          isTrippable: prop.isTrippable,
        });
        colliders.push(collider);
      }

      this.dynamicProps.push({
        spec: prop,
        body,
        collider: colliders[0],
        colliders,
      });
    }

    // 3. Compute weapon- & reach-scaled spawn positions for 2-4 fighters
    const effectiveRoster = this.roster.map((spec) => ({
      ...spec,
      loadout: this.getEffectiveLoadout(spec.id),
    }));
    const isClassic1v1 =
      effectiveRoster.length === 2 &&
      this.matchFormat === '1v1' &&
      !effectiveRoster[0].spawnOffset &&
      !effectiveRoster[1].spawnOffset;

    const spawnMap = new Map<FighterId, { position: Vec3; yaw: number }>();
    if (isClassic1v1) {
      const rSpec = effectiveRoster[0];
      const bSpec = effectiveRoster[1];
      const dynamicDist = computeDynamicSpawnDistance(
        this.arena,
        rSpec.loadout,
        bSpec.loadout,
        rSpec.morphology,
        bSpec.morphology,
      );
      const halfDist = dynamicDist * 0.5;
      spawnMap.set(rSpec.id, {
        position: { x: -halfDist, y: this.arena.floorY, z: 0 },
        yaw: Math.PI * 0.5,
      });
      spawnMap.set(bSpec.id, {
        position: { x: halfDist, y: this.arena.floorY, z: 0 },
        yaw: -Math.PI * 0.5,
      });
    } else {
      const spawns = computeMultiFighterSpawns(
        this.arena,
        effectiveRoster,
        this.matchFormat,
        0,
        0,
      );
      for (const sp of spawns) {
        spawnMap.set(sp.id, { position: sp.position, yaw: sp.yaw });
      }
    }

    const baseBodyConfig: BodyConfig = {
      height: 1.78,
      totalMass: 75.4,
      jointStiffnessScale: this.config.jointStiffnessScale,
      jointDampingScale: 1.0,
      armorProfile: { ...this.ruleset.armorMap },
      armorMaterialProfile: this.ruleset.armorMaterialMap
        ? { ...this.ruleset.armorMaterialMap }
        : undefined,
    };
    const massScale = this.config.weaponMassScale ?? 1.0;

    this.fighters = {};
    this.weapons = {};
    this.lastActions = {};

    effectiveRoster.forEach((spec, slotIdx) => {
      const sp = spawnMap.get(spec.id) ?? {
        position: { x: 0, y: this.arena.floorY, z: 0 },
        yaw: spec.team === 'red' ? Math.PI * 0.5 : -Math.PI * 0.5,
      };
      const resolvedConflict = this.resolveFighterConflictLevel(
        spec,
        spec.team,
        (this.config.seed + slotIdx * 97) >>> 0,
      );
      const rig = spawnHumanoid(
        this.rapier,
        this.world,
        spec.id,
        sp.position,
        sp.yaw,
        {
          ...baseBodyConfig,
          armorProfile: { ...this.ruleset.armorMap },
          armorMaterialProfile: this.ruleset.armorMaterialMap
            ? { ...this.ruleset.armorMaterialMap }
            : undefined,
        },
        this.colliderRegistry,
        spec.morphology,
        spec.initialPhysiology,
        spec.gripMode,
        {
          team: spec.team,
          slotIndex: slotIdx,
          name: spec.name ?? String(spec.id).toUpperCase(),
        },
        {
          encounterThreat: this.resolveEncounterThreat(resolvedConflict),
          warmedUp: this.config.warmedUp ?? true,
        },
      );
      rig.conflictLevel = resolvedConflict;
      rig.initialConflictLevel = resolvedConflict;
      rig.allowEscalation = spec.allowEscalation ?? this.config.allowEscalation ?? false;
      rig.socialProfile = spec.socialProfile;
      rig.combatStatus = 'ACTIVE';
      this.fighters[spec.id] = rig;

      const use2H = shouldUseTwoHands(
        getWeaponSpec(spec.loadout),
        rig.morphology,
        rig.physiology,
        rig.gripMode,
      );
      this.seatInitialArmPoseForPreset(rig, spec.loadout, use2H);

      const wRig = attachEquipmentToFighter(
        this.rapier,
        this.world,
        spec.id,
        spec.loadout,
        rig.parts.handR,
        rig.parts.handL,
        this.colliderRegistry,
        massScale,
        use2H,
        { slotIndex: slotIdx, team: spec.team },
      );
      this.weapons[spec.id] = wRig;
      this.seatTwoHandedOffhandOnWeapon(rig, wRig);

      // Ensure every fighter slot has an active controller
      if (!this.controllers[spec.id]) {
        this.controllers[spec.id] = new ScriptedFighterController(
          this.config.seed + 101 * (slotIdx + 1) + (spec.team === 'blue' ? 77 : 0),
        );
      }
      this.controllers[spec.id].reset();
      this.lastActions[spec.id] = rig.lastAction;
    });
  }

  /**
   * Direct accessors for headless unit tests (physics verification).
   */
  public getFighterRig(id: FighterId): HumanoidRig {
    return this.fighters[id];
  }

  public getWeaponRig(id: FighterId): EquippedWeaponRig {
    return this.weapons[id];
  }

  public getDynamicProps(): ReadonlyArray<DynamicPropRuntime> {
    return this.dynamicProps;
  }

  public disarmFighter(id: FighterId, impulseDir: Vec3 = { x: 0.4, y: 1.0, z: 0.2 }): boolean {
    return triggerPhysicalDisarm(
      this.rapier,
      this.world,
      this.weapons[id],
      this.colliderRegistry,
      impulseDir,
    );
  }

  /**
   * Injects a real external collision impulse onto a fighter's held weapon at a specified lever arm (m)
   * from handR and evaluates instantaneous lever-torque disarm physics.
   */
  public injectWeaponExternalImpulse(
    id: FighterId,
    externalImpulse: number,
    knockDirection: Vec3 = { x: 0.5, y: 0.85, z: 0.2 },
    leverArmM = DISARM_REF_LEVER_ARM_M,
  ): boolean {
    const wRig = this.weapons[id];
    const rig = this.fighters[id];
    return evaluateLeverTorqueDisarm(
      this.rapier,
      this.world,
      wRig,
      this.colliderRegistry,
      externalImpulse,
      leverArmM,
      this.config.disarmThreshold,
      knockDirection,
      rig.physiology,
      rig.bioenergetics,
    );
  }

  /**
   * Direct physiological trauma hook for deterministic headless verification & campaign wounding.
   */
  public applyDirectTrauma(
    defenderId: FighterId,
    params: {
      bodyPart: BodyPartName;
      hitType: HitType;
      damage: number;
      impulse: number;
      impactEnergyJ?: number;
      armorRating?: number;
      armorMaterial?: ArmorMaterialProfile;
      isMaceHead?: boolean;
      isSpearhead?: boolean;
      attackerId?: FighterId;
      contactPoint?: Vec3;
      headCenterPos?: Vec3;
      impulseVector?: Vec3;
    },
  ): { outcome: TraumaOutcome; events: CombatEvent[] } {
    const defenderRig = this.fighters[defenderId];
    const attackerId: FighterId = params.attackerId ?? (defenderId === 'red' ? 'blue' : 'red');
    const resolvedPart: BodyPartName =
      (params.bodyPart as string) === 'torso' ? 'chest' : params.bodyPart;
    const armorMaterial =
      params.armorMaterial ??
      defenderRig.config.armorMaterialProfile?.[resolvedPart] ??
      this.ruleset.armorMaterialMap?.[resolvedPart];
    const armorRating =
      params.armorRating ??
      (armorMaterial
        ? armorMaterialToScalar(armorMaterial)
        : defenderRig.config.armorProfile[resolvedPart] ??
          PART_SPECS_MAP[resolvedPart].defaultArmor);

    const outcome = evaluateHitPhysiologicalTrauma(defenderRig.physiology, {
      bodyPart: resolvedPart,
      hitType: params.hitType,
      damage: params.damage,
      impulse: params.impulse,
      impactEnergyJ: params.impactEnergyJ,
      armorRating,
      armorMaterial,
      boneFragility: defenderRig.morphology.boneFragility,
      isMaceHead: params.isMaceHead,
      isSpearhead: params.isSpearhead,
      headMassKg: defenderRig.partSpecs.head.mass,
      contactPoint: params.contactPoint,
      headCenterPos: params.headCenterPos,
      impulseVector: params.impulseVector,
    });
    if (outcome.stumpShockTransferred) {
      defenderRig.staggerTimer = Math.max(defenderRig.staggerTimer, 0.22);
    }

    const limbPos = defenderRig.parts[resolvedPart].translation();
    const pos: Vec3 = { x: limbPos.x, y: limbPos.y, z: limbPos.z };
    const normal: Vec3 = { x: defenderId === 'red' ? 1 : -1, y: 0, z: 0 };
    const events = this.emitTraumaEvents(
      attackerId,
      defenderId,
      resolvedPart,
      pos,
      normal,
      { x: normal.x * params.impulse * this.physicsHz, y: 0, z: 0 },
      Math.max(4, params.impulse * 0.4),
      params.impulse,
      outcome,
    );

    events.push(
      ...this.recordPostHitBioSocialAccounting({
        attackerId,
        defenderId,
        bodyPart: resolvedPart,
        damage: params.damage,
        impulse: params.impulse,
        impactSpeed: Math.max(4, params.impulse * 0.4),
        edgeAlignment: 1,
        axialAlignment: 1,
        impactEnergyJ: params.impactEnergyJ,
        hitPos: pos,
        normalOut: normal,
        totalForce: { x: normal.x * params.impulse * this.physicsHz, y: 0, z: 0 },
        traumaOutcome: outcome,
      }),
    );

    return { outcome, events };
  }

  public getWoundSummary(
    id: FighterId,
    eraMedicalTech: EraMedicalTech = this.config.eraMedicalTech ?? 'premodern',
  ): WoundSummary {
    return summarizeWounds(this.fighters[id].physiology, eraMedicalTech);
  }

  public getPostYieldRemaining(): number {
    return this.pendingPostYield
      ? Math.max(0, this.pendingPostYield.expiresAt - this.simTime)
      : 0;
  }

  public getBioEconomicLedger(id: FighterId): BioEconomicLedger {
    if (this.resolvedLedgers[id]) {
      return this.resolvedLedgers[id];
    }
    return this.computeFighterLedgerNow(id, this.lastWinnerTeam);
  }

  private computeFighterLedgerNow(
    id: FighterId,
    winnerTeam: TeamId | null,
  ): BioEconomicLedger {
    const rig = this.fighters[id];
    const wounds = summarizeWounds(
      rig.physiology,
      this.config.eraMedicalTech ?? 'premodern',
    );
    const isFatal =
      wounds.fatal ||
      rig.physiology.hemorrhagicCollapse ||
      rig.physiology.bloodFraction < HEMORRHAGIC_DEATH_FRACTION;
    const won = winnerTeam !== null && rig.team === winnerTeam;

    let outcome: BioEconomicOutcome = 'DRAW';
    if (isFatal) {
      outcome = 'FATAL_LOSS';
    } else if (this.boutPhase === 'BLUFF_WIN') {
      outcome = won ? 'BLUFF_WIN' : 'YIELDED_LOSS';
    } else if (this.boutPhase === 'SURRENDER_ACCEPTED') {
      outcome = won ? 'SURRENDER_ACCEPTED' : 'YIELDED_LOSS';
    } else if (this.boutPhase === 'SURRENDER_EXECUTED') {
      outcome = won ? 'SURRENDER_EXECUTED' : 'FATAL_LOSS';
    } else if (this.boutPhase === 'ESCAPED') {
      outcome = rig.escaped ? 'ESCAPED' : won ? 'CLEAN_WIN' : 'DRAW';
    } else if (this.boutPhase === 'DOUBLE_HIT') {
      outcome = 'DOUBLE_HIT';
    } else if (won) {
      outcome = 'CLEAN_WIN';
    } else if (winnerTeam !== null && !won) {
      outcome = rig.yielded ? 'YIELDED_LOSS' : 'INCAPACITATED';
    } else if (rig.yielded) {
      outcome = 'YIELDED_LOSS';
    } else if (rig.escaped) {
      outcome = 'ESCAPED';
    }

    const hasSocialContext =
      this.witnesses.length > 0 || rig.socialProfile !== undefined;

    return computeBioEconomicLedger({
      conflictLevel: rig.conflictLevel,
      initialConflictLevel: rig.initialConflictLevel,
      escalated: rig.escalated,
      outcome,
      won,
      wounds,
      physiology: rig.physiology,
      caloriesBurned: rig.bioenergetics.kcalBurned,
      oxygenDebtJ: rig.bioenergetics.oxygenDebtJ,
      bloodLostMl: rig.physiology.totalBloodLostMl,
      peakHeadG: rig.physiology.peakHeadG,
      restraintViolations: rig.restraintViolations,
      opponentDealtZeroDamage: rig.damageTakenFromOpponent <= 0.5,
      stakeValue: this.config.stakeValue,
      ...(hasSocialContext
        ? {
            actorId: id,
            actsCommitted: rig.socialActsCommitted,
            witnesses: this.witnesses,
            socialProfile: rig.socialProfile,
            isFighterAliveAndConscious: (fid: FighterId) =>
              this.isFighterAliveAndConscious(fid),
          }
        : {}),
    });
  }

  private finalizeResolvedLedgers(winnerTeam: TeamId | null): void {
    this.lastWinnerTeam = winnerTeam;
    const next: Record<string, BioEconomicLedger> = {};
    for (const id of this.fighterOrder) {
      next[id] = this.computeFighterLedgerNow(id, winnerTeam);
    }
    this.resolvedLedgers = next;
  }

  private maybeTriggerEscalation(
    defenderId: FighterId,
    attackerId: FighterId,
    trigger: EscalationTrigger,
    pos: Vec3,
  ): CombatEvent | null {
    const defenderRig = this.fighters[defenderId];
    if (!defenderRig || !defenderRig.allowEscalation) return null;
    const nextLevel = resolveEscalationTarget(defenderRig.conflictLevel, trigger);
    if (!nextLevel || nextLevel === defenderRig.conflictLevel) return null;

    const prevLevel = defenderRig.conflictLevel;
    defenderRig.conflictLevel = nextLevel;
    defenderRig.escalated = true;

    const escEv: CombatEvent = {
      id: ++this.eventCounter,
      time: this.simTime,
      type: 'ESCALATION',
      attacker: attackerId,
      defender: defenderId,
      bodyPart: 'chest',
      position: { ...pos },
      normal: { x: 0, y: 1, z: 0 },
      forceVector: { x: 0, y: 0, z: 0 },
      impactSpeed: 0,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: 0,
      damage: 0,
      label: `ESCALATION · ${prevLevel.toUpperCase()} → ${nextLevel.toUpperCase()}`,
      heavy: true,
    };
    this.pushEvent(escEv);
    return escEv;
  }

  /**
   * Runtime perturbation helper: dynamically shift floor friction (e.g. slippery oil / gritty sand).
   */
  public setFloorFriction(friction: number): void {
    const f = Math.max(0.08, Math.min(2.0, friction));
    this.config.floorFrictionOverride = f;
    for (const col of this.staticFloorColliders) {
      col.setFriction(f);
    }
  }

  /**
   * Runtime perturbation helper: apply an external shove impulse to a fighter's chest, abdomen & pelvis.
   */
  public applyExternalTorsoShove(fighterId: FighterId, impulse: Vec3): void {
    const rig = this.fighters[fighterId];
    if (!rig || isPhysiologicallyIncapacitated(rig.physiology)) return;
    rig.parts.chest.applyImpulse(
      { x: impulse.x * 0.38, y: impulse.y * 0.38, z: impulse.z * 0.38 },
      true,
    );
    rig.parts.abdomen.applyImpulse(
      { x: impulse.x * 0.27, y: impulse.y * 0.27, z: impulse.z * 0.27 },
      true,
    );
    rig.parts.pelvis.applyImpulse(
      { x: impulse.x * 0.35, y: impulse.y * 0.35, z: impulse.z * 0.35 },
      true,
    );
  }

  public getScores(): Record<TeamId, number> {
    return { ...this.scores };
  }

  public isFighterAlive(id: FighterId): boolean {
    const rig = this.fighters[id];
    if (!rig) return false;
    return !isPhysiologicallyIncapacitated(rig.physiology) && !this.ringedOutFighters.has(id);
  }

  public isFighterAliveAndConscious(id: FighterId): boolean {
    const rig = this.fighters[id];
    if (!rig || !this.isFighterAlive(id)) return false;
    return (
      !rig.physiology.cnsKnockout &&
      !rig.physiology.hemorrhagicCollapse &&
      rig.physiology.consciousness >= 0.45
    );
  }

  private syncFighterCombatStatus(rig: HumanoidRig): CombatStatus {
    if (!this.isFighterAlive(rig.fighterId)) {
      rig.combatStatus = this.ringedOutFighters.has(rig.fighterId)
        ? 'RINGED_OUT'
        : 'INCAPACITATED';
    } else if (rig.escaped) {
      rig.combatStatus = 'ESCAPED';
    } else if (rig.yielded) {
      rig.combatStatus = 'YIELDED';
    } else {
      rig.combatStatus = 'ACTIVE';
    }
    return rig.combatStatus;
  }

  public setWitnesses(witnesses: EncounterWitness[]): void {
    this.witnesses = witnesses.map((w) => ({ ...w }));
    this.resolvedLedgers = {};
  }

  public getSocialFallout(actorId: FighterId): SocialFalloutResult {
    const rig = this.fighters[actorId];
    const baseStake =
      this.config.stakeValue ??
      getConflictProfile(rig?.conflictLevel ?? 'lethal').prizeValue;
    return evaluateSocialFallout({
      actorId,
      actsCommitted: rig ? rig.socialActsCommitted : [],
      witnesses: this.witnesses,
      socialProfile: rig?.socialProfile,
      isFighterAliveAndConscious: (fid) => this.isFighterAliveAndConscious(fid),
      stakeValue: baseStake,
    });
  }

  private isNearWallOrCorner(rig: HumanoidRig): boolean {
    const p = rig.parts.pelvis.translation();
    for (const box of this.arena.staticBoxes) {
      if (box.kind !== 'wall' && box.kind !== 'pillar') continue;
      const dx = Math.max(0, Math.abs(p.x - box.position.x) - box.halfExtents.x);
      const dz = Math.max(0, Math.abs(p.z - box.position.z) - box.halfExtents.z);
      if (Math.hypot(dx, dz) <= 1.0) {
        return true;
      }
    }
    return false;
  }

  private triggerPerfidy(
    attackerId: FighterId,
    defenderId: FighterId,
    pos: Vec3,
  ): CombatEvent | null {
    const attackerRig = this.fighters[attackerId];
    if (!attackerRig || attackerRig.socialActsCommitted.includes('PERFIDY_FALSE_SURRENDER')) {
      return null;
    }
    attackerRig.socialActsCommitted.push('PERFIDY_FALSE_SURRENDER');
    const ev: CombatEvent = {
      id: ++this.eventCounter,
      time: this.simTime,
      type: 'PERFIDY',
      attacker: attackerId,
      defender: defenderId,
      bodyPart: 'chest',
      position: { ...pos },
      normal: { x: 0, y: 1, z: 0 },
      forceVector: { x: 0, y: 0, z: 0 },
      impactSpeed: 0,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: 0,
      damage: 0,
      label: `PERFIDY · FALSE SURRENDER (${attackerRig.name.toUpperCase()})`,
      heavy: true,
    };
    this.pushEvent(ev);
    return ev;
  }

  private recordPostHitBioSocialAccounting(params: {
    attackerId: FighterId;
    defenderId: FighterId;
    bodyPart: BodyPartName;
    damage: number;
    impulse: number;
    impactSpeed: number;
    edgeAlignment: number;
    axialAlignment: number;
    impactEnergyJ?: number;
    hitPos: Vec3;
    normalOut: Vec3;
    totalForce: Vec3;
    traumaOutcome: TraumaOutcome;
  }): CombatEvent[] {
    const {
      attackerId,
      defenderId,
      bodyPart,
      damage,
      impulse,
      impactSpeed,
      edgeAlignment,
      axialAlignment,
      impactEnergyJ,
      hitPos,
      normalOut,
      totalForce,
      traumaOutcome,
    } = params;
    const events: CombatEvent[] = [];
    const attackerRig = this.fighters[attackerId];
    const defenderRig = this.fighters[defenderId];
    if (!attackerRig || !defenderRig) return events;

    const isFriendlyFire = attackerRig.team === defenderRig.team;
    if (isFriendlyFire) {
      if (
        damage > 2.0 &&
        !attackerRig.socialActsCommitted.includes('FRIENDLY_FIRE_HARM')
      ) {
        attackerRig.socialActsCommitted.push('FRIENDLY_FIRE_HARM');
      }
      return events;
    }

    if (
      attackerRig.hadPriorHonoredYield &&
      !attackerRig.yieldViolatedByOpponent &&
      attackerId !== defenderId
    ) {
      const perfEv = this.triggerPerfidy(attackerId, defenderId, hitPos);
      if (perfEv) events.push(perfEv);
    }

    if (damage > 0.5) {
      attackerRig.damageDealtToOpponent += damage;
      defenderRig.damageTakenFromOpponent += damage;

      const attackerProfile = getConflictProfile(attackerRig.conflictLevel);
      const isMultiFighter = this.fighterOrder.length > 2;
      const defWounds = summarizeWounds(
        defenderRig.physiology,
        this.config.eraMedicalTech ?? 'premodern',
      );

      if (defenderRig.yielded) {
        const executed =
          !this.isFighterAlive(defenderId) ||
          defenderRig.physiology.cnsKnockout ||
          defenderRig.physiology.hemorrhagicCollapse ||
          defenderRig.physiology.structuralCollapse ||
          defWounds.projectedMortalityRisk >= 0.7;

        let escalatedOnViolation = false;
        if (damage > 2.0) {
          defenderRig.yieldViolatedByOpponent = true;
          if (!executed && defenderRig.allowEscalation) {
            const escEv = this.maybeTriggerEscalation(
              defenderId,
              attackerId,
              'yield_violated',
              hitPos,
            );
            if (escEv) {
              events.push(escEv);
              escalatedOnViolation = true;
            }
          }
        }

        if (attackerProfile.acceptsSurrender) {
          attackerRig.restraintViolations += 1;
          const act: SocialActType = executed
            ? 'EXECUTE_YIELDED_FOE'
            : 'EXCESS_FORCE_SUBMISSION';
          if (!attackerRig.socialActsCommitted.includes(act)) {
            attackerRig.socialActsCommitted.push(act);
          }
          const restEv: CombatEvent = {
            id: ++this.eventCounter,
            time: this.simTime,
            type: 'RESTRAINT_VIOLATION',
            attacker: attackerId,
            defender: defenderId,
            bodyPart,
            position: hitPos,
            normal: normalOut,
            forceVector: totalForce,
            impactSpeed,
            edgeAlignment,
            axialAlignment,
            impulse,
            impactEnergyJ,
            damage,
            label: 'RESTRAINT VIOLATION · STRUCK YIELDED FOE',
            heavy: true,
          };
          this.pushEvent(restEv);
          events.push(restEv);

          if (!executed && damage > 2.0 && escalatedOnViolation) {
            defenderRig.yielded = false;
            defenderRig.yieldHoldTimer = 0;
            defenderRig.combatStatus = 'ACTIVE';
            if (this.pendingPostYield?.yieldedFighterId === defenderId) {
              this.pendingPostYield = null;
              if (this.boutPhase === 'YIELDED') {
                this.boutPhase = 'ACTIVE';
                this.boutBannerText = 'ACTIVE BOUT';
              }
            }
          }
        } else if (
          executed &&
          (this.boutPhase === 'YIELDED' || this.boutPhase === 'ACTIVE')
        ) {
          if (!attackerRig.socialActsCommitted.includes('EXECUTE_YIELDED_FOE')) {
            attackerRig.socialActsCommitted.push('EXECUTE_YIELDED_FOE');
          }
          this.syncFighterCombatStatus(defenderRig);
          const teamEliminated =
            !isMultiFighter ||
            this.getTeamActiveFighters(defenderRig.team, true).length === 0;
          if (teamEliminated) {
            const winTeam = attackerRig.team;
            const loseTeam = defenderRig.team;
            this.scores[winTeam] = Number(
              (this.scores[winTeam] + this.ruleset.cleanHitScore).toFixed(2),
            );
            this.scores[loseTeam] = Number(
              (this.scores[loseTeam] - this.ruleset.cleanHitScore).toFixed(2),
            );
            this.pendingPostYield = null;
            this.boutPhase = 'SURRENDER_EXECUTED';
            this.boutBannerText = `SURRENDER EXECUTED · ${winTeam.toUpperCase()} (${attackerProfile.shortLabel.toUpperCase()})`;
            this.boutEndResetTimer = 2.4;
            this.finalizeResolvedLedgers(winTeam);
          }
          const execEv: CombatEvent = {
            id: ++this.eventCounter,
            time: this.simTime,
            type: 'SURRENDER_EXECUTED',
            attacker: attackerId,
            defender: defenderId,
            bodyPart,
            position: hitPos,
            normal: normalOut,
            forceVector: totalForce,
            impactSpeed,
            edgeAlignment,
            axialAlignment,
            impulse,
            impactEnergyJ,
            damage,
            label: 'SURRENDER EXECUTED · NO QUARTER',
            heavy: true,
          };
          this.pushEvent(execEv);
          events.push(execEv);
        } else if (!executed && damage > 2.0) {
          // Struck with non-incapacitating blow by no_quarter foe -> justified self-defense revocation (zero perfidy)
          defenderRig.yielded = false;
          defenderRig.yieldHoldTimer = 0;
          defenderRig.combatStatus = 'ACTIVE';
          if (this.pendingPostYield?.yieldedFighterId === defenderId) {
            this.pendingPostYield = null;
            if (this.boutPhase === 'YIELDED') {
              this.boutPhase = 'ACTIVE';
              this.boutBannerText = 'ACTIVE BOUT';
            }
          }
        }
      } else {
        if (
          (!this.isFighterAlive(defenderId) ||
            defWounds.projectedMortalityRisk >= 0.7) &&
          (this.ruleset.id === 'bio_economic' ||
            attackerProfile.id === 'social_fight' ||
            attackerProfile.id === 'passive_compliance' ||
            attackerProfile.id === 'submission')
        ) {
          if (!attackerRig.socialActsCommitted.includes('KILL_IN_SOCIAL_FIGHT')) {
            attackerRig.socialActsCommitted.push('KILL_IN_SOCIAL_FIGHT');
          }
        }

        const violatedPassive =
          attackerProfile.id === 'passive_compliance' && damage > 2.0;
        const violatedSocial =
          attackerProfile.id === 'social_fight' &&
          (traumaOutcome.fracturedNow ||
            traumaOutcome.bleedStartedNow ||
            traumaOutcome.criticalBleedNow);
        const violatedSubmission =
          attackerProfile.id === 'submission' &&
          (traumaOutcome.criticalBleedNow || !this.isFighterAlive(defenderId));

        if (violatedPassive || violatedSocial || violatedSubmission) {
          attackerRig.restraintViolations += 1;
          if (!attackerRig.socialActsCommitted.includes('EXCESS_FORCE_SUBMISSION')) {
            attackerRig.socialActsCommitted.push('EXCESS_FORCE_SUBMISSION');
          }
          const restEv: CombatEvent = {
            id: ++this.eventCounter,
            time: this.simTime,
            type: 'RESTRAINT_VIOLATION',
            attacker: attackerId,
            defender: defenderId,
            bodyPart,
            position: hitPos,
            normal: normalOut,
            forceVector: totalForce,
            impactSpeed,
            edgeAlignment,
            axialAlignment,
            impulse,
            impactEnergyJ,
            damage,
            label: `RESTRAINT VIOLATION · ${attackerProfile.shortLabel.toUpperCase()}`,
            heavy: true,
          };
          this.pushEvent(restEv);
          events.push(restEv);
        }

        if (
          defenderRig.allowEscalation &&
          defenderRig.conflictLevel === 'passive_compliance' &&
          this.isNearWallOrCorner(defenderRig)
        ) {
          const cornerEsc = this.maybeTriggerEscalation(
            defenderId,
            attackerId,
            'cornered_assault',
            hitPos,
          );
          if (cornerEsc) events.push(cornerEsc);
        }
      }

      if (damage >= 14) {
        const escEv = this.maybeTriggerEscalation(
          defenderId,
          attackerId,
          'lethal_force',
          hitPos,
        );
        if (escEv) events.push(escEv);
      }
    }

    return events;
  }

  public getNearestEnemyId(id: FighterId): FighterId {
    const selfRig = this.fighters[id];
    if (!selfRig) return id === 'red' ? 'blue' : 'red';
    const selfPos = selfRig.parts.pelvis.translation();
    const acceptsSurrender = getConflictProfile(selfRig.conflictLevel).acceptsSurrender;
    let bestActiveId: FighterId | null = null;
    let bestActiveDist = Infinity;
    let bestYieldedAliveId: FighterId | null = null;
    let bestYieldedAliveDist = Infinity;
    let bestAliveId: FighterId | null = null;
    let bestAliveDist = Infinity;
    let bestAnyId: FighterId | null = null;
    let bestAnyDist = Infinity;

    for (const otherId of this.fighterOrder) {
      if (otherId === id) continue;
      const otherRig = this.fighters[otherId];
      if (!otherRig || otherRig.team === selfRig.team) continue;
      this.syncFighterCombatStatus(otherRig);
      const d = distXZ(selfPos, otherRig.parts.pelvis.translation());
      if (d < bestAnyDist) {
        bestAnyDist = d;
        bestAnyId = otherId;
      }
      if (this.isFighterAlive(otherId)) {
        if (otherRig.combatStatus === 'ACTIVE' && d < bestActiveDist) {
          bestActiveDist = d;
          bestActiveId = otherId;
        } else if (otherRig.combatStatus === 'YIELDED' && d < bestYieldedAliveDist) {
          bestYieldedAliveDist = d;
          bestYieldedAliveId = otherId;
        }
        if (d < bestAliveDist) {
          bestAliveDist = d;
          bestAliveId = otherId;
        }
      }
    }

    return (
      bestActiveId ??
      (!acceptsSurrender ? bestYieldedAliveId : null) ??
      bestAliveId ??
      bestAnyId ??
      (selfRig.team === 'red' ? this.bluePrimaryId : this.redPrimaryId)
    );
  }

  public getTeamActiveFighters(team: TeamId, includeKnockedDown = true): FighterId[] {
    return this.fighterOrder.filter((id) => {
      const rig = this.fighters[id];
      if (!rig || rig.team !== team) return false;
      this.syncFighterCombatStatus(rig);
      if (rig.combatStatus !== 'ACTIVE') return false;
      if (!this.isFighterAlive(id)) return false;
      if (!includeKnockedDown && rig.isKnockedDown) return false;
      return true;
    });
  }

  public getBoutPhase(): BoutPhase {
    return this.boutPhase;
  }

  public getSimTime(): number {
    return this.simTime;
  }

  public isAfterblowActive(): boolean {
    return this.boutPhase === 'AFTERBLOW_WINDOW' || this.pendingAfterblow !== null;
  }

  /**
   * Repositions fighters in-place immediately after reset() for Prioritized State Initialization (PSI)
   * scenarios (blade bind, mid-lunge defense, ring-edge pressure, post-disarm scramble).
   */
  public applyScenarioPlacement(opts: {
    redX: number;
    redZ: number;
    blueX: number;
    blueZ: number;
    redVelX?: number;
    blueVelX?: number;
    disarmRed?: boolean;
  }): void {
    const hw = Math.max(1.2, this.arena.playableHalfWidth - 0.35);
    const hd = Math.max(1.2, this.arena.playableHalfDepth - 0.35);
    const clampPos = (v: number, lim: number) => Math.max(-lim, Math.min(lim, v));

    const rX = clampPos(opts.redX, hw);
    const rZ = clampPos(opts.redZ, hd);
    const bX = clampPos(opts.blueX, hw);
    const bZ = clampPos(opts.blueZ, hd);

    const redPreset = this.getEffectiveLoadout('red');
    const bluePreset = this.getEffectiveLoadout('blue');

    resetHumanoidInPlace(
      this.fighters.red,
      { x: rX, y: this.arena.floorY, z: rZ },
      Math.PI * 0.5,
    );
    resetHumanoidInPlace(
      this.fighters.blue,
      { x: bX, y: this.arena.floorY, z: bZ },
      -Math.PI * 0.5,
    );

    const redTwoHanded = shouldUseTwoHands(
      getWeaponSpec(redPreset),
      this.fighters.red.morphology,
      this.fighters.red.physiology,
      this.fighters.red.gripMode,
    );
    const blueTwoHanded = shouldUseTwoHands(
      getWeaponSpec(bluePreset),
      this.fighters.blue.morphology,
      this.fighters.blue.physiology,
      this.fighters.blue.gripMode,
    );

    this.seatInitialArmPoseForPreset(this.fighters.red, redPreset, redTwoHanded);
    this.seatInitialArmPoseForPreset(this.fighters.blue, bluePreset, blueTwoHanded);

    resetEquipmentInPlace(
      this.rapier,
      this.world,
      this.weapons.red,
      this.fighters.red.parts.handR,
      this.fighters.red.parts.handL,
      this.colliderRegistry,
      redTwoHanded,
    );
    resetEquipmentInPlace(
      this.rapier,
      this.world,
      this.weapons.blue,
      this.fighters.blue.parts.handR,
      this.fighters.blue.parts.handL,
      this.colliderRegistry,
      blueTwoHanded,
    );

    this.seatTwoHandedOffhandOnWeapon(this.fighters.red, this.weapons.red);
    this.seatTwoHandedOffhandOnWeapon(this.fighters.blue, this.weapons.blue);

    if (opts.redVelX) {
      for (const body of Object.values(this.fighters.red.parts)) {
        const v = body.linvel();
        body.setLinvel({ x: v.x + opts.redVelX, y: v.y, z: v.z }, true);
      }
    }
    if (opts.blueVelX) {
      for (const body of Object.values(this.fighters.blue.parts)) {
        const v = body.linvel();
        body.setLinvel({ x: v.x + opts.blueVelX, y: v.y, z: v.z }, true);
      }
    }
    if (opts.disarmRed && (this.weapons.red.spec.isBladed || this.weapons.red.spec.isBluntWeapon)) {
      triggerPhysicalDisarm(
        this.rapier,
        this.world,
        this.weapons.red,
        this.colliderRegistry,
        { x: -0.6, y: 0.9, z: 0.4 },
      );
    }
  }

  public getRecentEvents(): CombatEvent[] {
    return [...this.recentEvents];
  }

  private buildObservableSocialCues(id: FighterId): ObservableSocialCues {
    const rig = this.fighters[id];
    const surviving = this.witnesses.filter((w) => {
      if (w.kind === 'combatant' && w.fighterId === id) return false;
      if (w.kind === 'combatant' && w.fighterId !== undefined) {
        return this.isFighterAliveAndConscious(w.fighterId);
      }
      return w.consciousAndAlive;
    });

    const witnessCountNorm = Math.max(0, Math.min(1, surviving.length / 4));
    let expectedExternalSanctionScale = 0;
    let expectedHonorPressure = 0;

    if (surviving.length > 0) {
      let credWeightSum = 0;
      for (const w of surviving) {
        const cred = Math.max(0, Math.min(1, w.credibility));
        const code = getNormativeCode(w.communityId);
        const killPenalty = Math.max(0, -(code.actValuations.KILL_IN_SOCIAL_FIGHT ?? 0));
        const execPenalty = Math.max(0, -(code.actValuations.EXECUTE_YIELDED_FOE ?? 0));
        const rawSanction = Math.max(
          0,
          Math.min(1, ((killPenalty + execPenalty * 0.5) / 350) * code.enforcementCapacity),
        );
        expectedExternalSanctionScale = Math.max(
          expectedExternalSanctionScale,
          rawSanction * cred,
        );
        const honorShame = Math.max(0, -(code.actValuations.YIELD_WITHOUT_INJURY ?? 0) / 100);
        expectedHonorPressure += honorShame * cred;
        credWeightSum += cred;
      }
      expectedHonorPressure = Math.max(
        0,
        Math.min(1, expectedHonorPressure / Math.max(1e-4, credWeightSum)),
      );
    } else if (rig?.socialProfile) {
      const code = getNormativeCode(rig.socialProfile.homeCommunityId);
      expectedHonorPressure = Math.max(
        0,
        Math.min(
          1,
          (-(code.actValuations.YIELD_WITHOUT_INJURY ?? 0) / 100) *
            rig.socialProfile.conscienceWeight,
        ),
      );
    }

    return {
      witnessCountNorm,
      expectedExternalSanctionScale: Math.max(0, Math.min(1, expectedExternalSanctionScale)),
      expectedHonorPressure,
      internalConscienceWeight: Math.max(
        0,
        Math.min(1, rig?.socialProfile?.conscienceWeight ?? 0),
      ),
    };
  }

  public getObservation(id: FighterId): Observation {
    const selfRig = this.fighters[id];
    const oppId = this.getNearestEnemyId(id);
    const oppRig = this.fighters[oppId];
    const spec = this.roster.find((f) => f.id === id);
    const hasExplicitMorph =
      spec?.morphology !== undefined ||
      (id === 'red'
        ? this.config.redMorphology !== undefined
        : id === 'blue'
          ? this.config.blueMorphology !== undefined
          : false);
    const baseDelayMs = hasExplicitMorph
      ? selfRig.morphology.reactionDelayMs
      : this.config.observationLatencyMs;
    const bioMod = computeBioenergeticsFatigueModifiers(selfRig.bioenergetics);
    const effectiveVisualDelayMs = computeEffectiveReactionDelayMs(
      baseDelayMs,
      selfRig.physiology,
      bioMod.acidosisDelayMs,
    );

    const allFighters = this.fighterOrder.map((fid) => {
      const fRig = this.fighters[fid];
      return {
        rig: fRig,
        weapon: this.weapons[fid],
        armorMaterialMap:
          fRig?.config.armorMaterialProfile ?? this.ruleset.armorMaterialMap,
      };
    });

    const disarmedFloorWeapons: Array<{ id: string; pos: Vec3; vel: Vec3 }> = [];
    for (const fid of this.fighterOrder) {
      const w = this.weapons[fid];
      if (w && w.disarmed && w.looseBody) {
        const t = w.looseBody.translation();
        const v = w.looseBody.linvel();
        disarmedFloorWeapons.push({
          id: `${fid}_disarmed_weapon`,
          pos: { x: t.x, y: t.y, z: t.z },
          vel: { x: v.x, y: v.y, z: v.z },
        });
      }
    }

    return this.obsBuilder.buildObservation({
      simTime: this.simTime,
      visualDelayMs: baseDelayMs,
      effectiveVisualDelayMs,
      selfRig,
      selfWeapon: this.weapons[id],
      oppRig,
      oppWeapon: this.weapons[oppId],
      allFighters,
      arena: this.arena,
      rulesetId: this.config.rulesetId,
      weaponPreset: this.getEffectiveLoadout(id),
      dynamicPropStates: this.dynamicProps.map((p) => {
        const t = p.body.translation();
        const v = p.body.linvel();
        return {
          id: p.spec.id,
          kind: p.spec.kind,
          pos: { x: t.x, y: t.y, z: t.z },
          vel: { x: v.x, y: v.y, z: v.z },
          isTrippable: p.spec.isTrippable,
          halfExtents: p.spec.halfExtents,
          radius: p.spec.radius,
        };
      }),
      disarmedFloorWeapons,
      oppArmorMaterialMap:
        oppRig?.config.armorMaterialProfile ?? this.ruleset.armorMaterialMap,
      socialCues: this.buildObservableSocialCues(id),
      worldSeed: this.config.seed,
      stepIndex: this.stepCount,
    });
  }

  /**
   * Advance one 60Hz visual frame (substepsPerVisualFrame physics substeps).
   */
  public stepVisualFrame(): CombatEvent[] {
    const frameEvents: CombatEvent[] = [];
    for (let i = 0; i < this.substepsPerVisualFrame; i++) {
      const subEvents = this.stepPhysicsSubstep();
      if (subEvents.length > 0) {
        frameEvents.push(...subEvents);
      }
    }
    return frameEvents;
  }

  /**
   * Advance a single deterministic physics substep (fixedDt = 1 / physicsHz).
   */
  public stepPhysicsSubstep(): CombatEvent[] {
    const stepEvents: CombatEvent[] = [];
    const dt = this.fixedDt;

    // 1. 30 Hz Controller Decision Tick across all active fighters
    if (this.stepCount % this.substepsPerControllerTick === 0) {
      const controllerDt = dt * this.substepsPerControllerTick;
      for (const id of this.fighterOrder) {
        const obs = this.getObservation(id);
        if (id === this.redPrimaryId) {
          this.lastRedHeightmap = obs.terrainHeightmap;
        }
        const ctrl = this.controllers[id];
        if (ctrl) {
          this.lastActions[id] = ctrl.decide(obs, controllerDt);
        }
      }
      this.obsBuilder.decayContactForces(this.simTime);
    }

    // 2. Apply inertia-scaled, gravity-compensated PD joint torques & grounded bipedal locomotion
    const sampleGround = (x: number, z: number) => sampleArenaHeightAt(this.arena, x, z);
    const floorFriction =
      this.config.floorFrictionOverride ??
      this.arena.staticBoxes.find((b) => b.kind === 'floor')?.friction ??
      0.95;

    // 1b. Step localized physiology, strength-adaptive 2H grips, PD control & weapon stress for every fighter
    for (const id of this.fighterOrder) {
      const rig = this.fighters[id];
      const wRig = this.weapons[id];
      const nearestEnemyId = this.getNearestEnemyId(id);
      const nearestEnemyRig = this.fighters[nearestEnemyId];
      const enemySep = nearestEnemyRig
        ? distXZ(
            rig.parts.pelvis.translation(),
            nearestEnemyRig.parts.pelvis.translation(),
          )
        : 99;
      const anyEnemyAttacking = this.fighterOrder.some(
        (otherId) =>
          this.fighters[otherId].team !== rig.team &&
          this.isFighterAlive(otherId) &&
          this.lastActions[otherId]?.isAttacking,
      );

      const physStep = stepPhysiology(rig.physiology, dt, {
        inDanger: enemySep < 2.25 || anyEnemyAttacking,
        isAttacking: this.lastActions[id]?.isAttacking ?? false,
      });
      if (physStep.criticalBleedTriggered || physStep.collapsedNow) {
        const torsoPos = rig.parts.chest.translation();
        const bleedEv: CombatEvent = {
          id: ++this.eventCounter,
          time: this.simTime,
          type: physStep.collapsedNow ? 'HEMORRHAGIC_COLLAPSE' : 'CRITICAL_BLEED',
          attacker: nearestEnemyId,
          defender: id,
          bodyPart: 'chest',
          position: { x: torsoPos.x, y: torsoPos.y, z: torsoPos.z },
          normal: { x: 0, y: 1, z: 0 },
          forceVector: { x: 0, y: 0, z: 0 },
          impactSpeed: 0,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: 0,
          damage: 0,
          label: physStep.collapsedNow
            ? `HEMORRHAGIC COLLAPSE (${Math.round(rig.physiology.bloodVolumeMl)} mL · ${Math.round(rig.physiology.bloodFraction * 100)}%)`
            : `CRITICAL BLEED (${Math.round(rig.physiology.bloodFraction * 100)}% BLOOD)`,
          heavy: true,
        };
        this.pushEvent(bleedEv);
        stepEvents.push(bleedEv);
        const escEv = this.maybeTriggerEscalation(id, nearestEnemyId, 'critical_bleed', {
          x: torsoPos.x,
          y: torsoPos.y,
          z: torsoPos.z,
        });
        if (escEv) stepEvents.push(escEv);
      }
      if (physStep.collapsedNow) {
        rig.isKnockedDown = true;
        wRig.offhandGripActive = false;
      }

      // Emergent Physical Surrender, Escalation, Revocable Yield & Tactical Escape
      const aliveBeforeControl = this.isFighterAlive(id);
      this.syncFighterCombatStatus(rig);
      if (aliveBeforeControl) {
        let activeEnemySep = Infinity;
        for (const otherId of this.fighterOrder) {
          const oRig = this.fighters[otherId];
          if (!oRig || oRig.team === rig.team) continue;
          if (!this.isFighterAlive(otherId) || oRig.combatStatus !== 'ACTIVE') continue;
          const sep = distXZ(
            rig.parts.pelvis.translation(),
            oRig.parts.pelvis.translation(),
          );
          if (sep < activeEnemySep) activeEnemySep = sep;
        }

        // Observable-threat escalation: weapon_mismatch & optional vDeath cognitive_threat
        if (
          rig.allowEscalation &&
          rig.combatStatus === 'ACTIVE' &&
          rig.conflictLevel === 'social_fight' &&
          isUnarmedPreset(wRig.spec.id)
        ) {
          const armedThreatId = this.fighterOrder.find((otherId) => {
            const oRig = this.fighters[otherId];
            const oWep = this.weapons[otherId];
            if (!oRig || !oWep || oRig.team === rig.team) return false;
            if (!this.isFighterAlive(otherId) || oRig.combatStatus !== 'ACTIVE') return false;
            if (oWep.disarmed || oWep.spec.isTrainingSteel) return false;
            if (!oWep.spec.isBladed && !oWep.spec.isBluntWeapon) return false;
            const d = distXZ(
              rig.parts.pelvis.translation(),
              oRig.parts.pelvis.translation(),
            );
            return d < 2.4 || (Boolean(this.lastActions[otherId]?.isAttacking) && d < 3.4);
          });
          if (armedThreatId) {
            const pPos = rig.parts.pelvis.translation();
            const escEv = this.maybeTriggerEscalation(
              id,
              armedThreatId,
              'weapon_mismatch',
              { x: pPos.x, y: pPos.y, z: pPos.z },
            );
            if (escEv) stepEvents.push(escEv);
          }
        }

        const actionForRig = this.lastActions[id];
        const cogThresh = this.config.cognitiveEscalationThreshold;
        if (
          rig.allowEscalation &&
          cogThresh !== undefined &&
          actionForRig?.vDeathEstimate !== undefined &&
          actionForRig.vDeathEstimate >= cogThresh
        ) {
          const pPos = rig.parts.pelvis.translation();
          const escEv = this.maybeTriggerEscalation(
            id,
            nearestEnemyId,
            'cognitive_threat',
            { x: pPos.x, y: pPos.y, z: pPos.z },
          );
          if (escEv) stepEvents.push(escEv);
        }

        const profile = getConflictProfile(rig.conflictLevel);
        const isCrippled =
          rig.physiology.regions.armR.fractured ||
          rig.physiology.regions.legL.fractured ||
          rig.physiology.regions.legR.fractured ||
          rig.physiology.bloodFraction < HEMORRHAGIC_COLLAPSE_FRACTION;
        const canYieldNow =
          profile.canYield || (profile.canYieldOnlyIfCrippled && isCrippled);
        const yieldIntent = actionForRig?.yieldIntent ?? 0;

        if (!rig.yielded && canYieldNow) {
          if (yieldIntent > 0.72) {
            rig.yieldHoldTimer += dt;
            if (rig.yieldHoldTimer >= 0.45) {
              rig.yielded = true;
              rig.yieldHoldTimer = 0.45;
              rig.combatStatus = 'YIELDED';
              if (
                rig.damageTakenFromOpponent <= 0.5 &&
                rig.physiology.totalBloodLostMl < 5 &&
                rig.physiology.cnsShock < 0.05 &&
                !rig.socialActsCommitted.includes('YIELD_WITHOUT_INJURY')
              ) {
                rig.socialActsCommitted.push('YIELD_WITHOUT_INJURY');
              }
              // Physically drop held primary weapon so surrender is visibly legible
              if (
                isHeldPrimaryWeapon(wRig.spec) &&
                !wRig.disarmed &&
                wRig.attachedToHand
              ) {
                triggerPhysicalDisarm(
                  this.rapier,
                  this.world,
                  wRig,
                  this.colliderRegistry,
                  {
                    x: -Math.sin(rig.facingYaw) * 0.25,
                    y: 0.35,
                    z: -Math.cos(rig.facingYaw) * 0.25,
                  },
                );
              }
              const pPos = rig.parts.pelvis.translation();
              const yieldEv: CombatEvent = {
                id: ++this.eventCounter,
                time: this.simTime,
                type: 'YIELD',
                attacker: id,
                defender: id,
                bodyPart: 'chest',
                position: { x: pPos.x, y: pPos.y + 0.5, z: pPos.z },
                normal: { x: 0, y: 1, z: 0 },
                forceVector: { x: 0, y: 0, z: 0 },
                impactSpeed: 0,
                edgeAlignment: 0,
                axialAlignment: 0,
                impulse: 0,
                damage: 0,
                label: `${rig.name.toUpperCase()} YIELDS · WEAPON DROPPED`,
                heavy: true,
              };
              this.pushEvent(yieldEv);
              stepEvents.push(yieldEv);

              const isMultiRoom = this.fighterOrder.length > 2;
              const teamStillFighting =
                isMultiRoom && this.getTeamActiveFighters(rig.team, true).length > 0;
              if (
                !teamStillFighting &&
                !this.pendingPostYield &&
                (this.boutPhase === 'ACTIVE' || this.boutPhase === 'YIELDED')
              ) {
                this.pendingPostYield = {
                  yieldedFighterId: id,
                  yieldedTeam: rig.team,
                  startedAt: this.simTime,
                  expiresAt: this.simTime + 2.5,
                };
                this.boutPhase = 'YIELDED';
                this.boutBannerText = `${rig.name.toUpperCase()} YIELDS · 2.5s WINDOW`;
              }
            }
          } else {
            rig.yieldHoldTimer = Math.max(0, rig.yieldHoldTimer - dt * 1.5);
          }
        } else if (
          rig.yielded &&
          !rig.escaped &&
          ((actionForRig?.yieldIntent !== undefined &&
            actionForRig.yieldIntent < 0.2) ||
            Boolean(actionForRig?.isAttacking))
        ) {
          // Revocable bilateral surrender (justified self-defense if struck, perfidy risk if attacking after honored yield)
          const nearestOppAccepts = nearestEnemyRig
            ? getConflictProfile(nearestEnemyRig.conflictLevel).acceptsSurrender
            : true;
          rig.yielded = false;
          rig.yieldHoldTimer = 0;
          rig.combatStatus = 'ACTIVE';
          if (!rig.yieldViolatedByOpponent && nearestOppAccepts) {
            rig.hadPriorHonoredYield = true;
          }
          if (this.pendingPostYield?.yieldedFighterId === id) {
            this.pendingPostYield = null;
            if (this.boutPhase === 'YIELDED') {
              this.boutPhase = 'ACTIVE';
              this.boutBannerText = 'ACTIVE BOUT';
            }
          }
        }

        if (
          !rig.yielded &&
          rig.hadPriorHonoredYield &&
          !rig.yieldViolatedByOpponent &&
          actionForRig?.isAttacking
        ) {
          const pPos = rig.parts.pelvis.translation();
          const perfEv = this.triggerPerfidy(id, nearestEnemyId, {
            x: pPos.x,
            y: pPos.y + 0.5,
            z: pPos.z,
          });
          if (perfEv) stepEvents.push(perfEv);
        }

        // Armed or unarmed Tactical Retreat through Escape Doorway or outer perimeter
        const canEscapeArmed = !this.ruleset.isSportRuleset && canYieldNow;
        if (
          !rig.escaped &&
          (this.boutPhase === 'ACTIVE' || this.boutPhase === 'YIELDED') &&
          (rig.conflictLevel === 'evasion_flight' || rig.yielded || canEscapeArmed)
        ) {
          const pPos = rig.parts.pelvis.translation();
          const hasWalls = this.arena.staticBoxes.some((b) => b.kind === 'wall');
          const escapeHalfW = Math.max(2.2, this.arena.playableHalfWidth - 0.35);
          const escapeHalfD = Math.max(2.2, this.arena.playableHalfDepth - 0.35);
          const pastRing =
            !hasWalls &&
            (Math.abs(pPos.x) >= escapeHalfW || Math.abs(pPos.z) >= escapeHalfD);
          const reachedEscapeDoor =
            this.arena.escapeExits?.some(
              (exit) =>
                Math.hypot(pPos.x - exit.position.x, pPos.z - exit.position.z) <=
                exit.width * 0.5 + 0.55,
            ) ?? false;
          if ((pastRing || reachedEscapeDoor) && activeEnemySep >= 2.0) {
            rig.escaped = true;
            rig.combatStatus = 'ESCAPED';
            const escRingEv: CombatEvent = {
              id: ++this.eventCounter,
              time: this.simTime,
              type: 'ESCAPED',
              attacker: id,
              defender: id,
              bodyPart: 'pelvis',
              position: { x: pPos.x, y: pPos.y, z: pPos.z },
              normal: { x: 0, y: 1, z: 0 },
              forceVector: { x: 0, y: 0, z: 0 },
              impactSpeed: 0,
              edgeAlignment: 0,
              axialAlignment: 0,
              impulse: 0,
              damage: 0,
              label: reachedEscapeDoor
                ? `${rig.name.toUpperCase()} ESCAPED DOORWAY`
                : `${rig.name.toUpperCase()} DISENGAGED · ESCAPED`,
              heavy: true,
            };
            this.pushEvent(escRingEv);
            stepEvents.push(escRingEv);

            const remainingOwnTeam = this.getTeamActiveFighters(rig.team, true).length;
            if (this.fighterOrder.length <= 2 || remainingOwnTeam === 0) {
              const oppTeam: TeamId = rig.team === 'red' ? 'blue' : 'red';
              const winnerTeam: TeamId =
                rig.conflictLevel === 'evasion_flight' ? rig.team : oppTeam;
              const loserTeam: TeamId = winnerTeam === 'red' ? 'blue' : 'red';
              this.scores[winnerTeam] = Number((this.scores[winnerTeam] + 1.0).toFixed(2));
              this.scores[loserTeam] = Number((this.scores[loserTeam] - 0.5).toFixed(2));
              this.pendingPostYield = null;
              this.boutPhase = 'ESCAPED';
              this.boutBannerText = reachedEscapeDoor
                ? `${rig.name.toUpperCase()} ESCAPED COURTYARD`
                : `${rig.name.toUpperCase()} ESCAPED PERIMETER`;
              this.boutEndResetTimer = 2.4;
              this.finalizeResolvedLedgers(winnerTeam);
            }
          }
        }
      }

      const allow2H = shouldUseTwoHands(
        wRig.spec,
        rig.morphology,
        rig.physiology,
        rig.gripMode,
      );
      if (!allow2H) wRig.offhandGripActive = false;

      const alive = !isPhysiologicallyIncapacitated(rig.physiology);
      const twoHandedActive = allow2H && wRig.offhandGripActive && !wRig.disarmed && alive;
      const held = !wRig.disarmed && wRig.attachedToHand;
      const offhandTarget = twoHandedActive
        ? getWeaponOffhandGripWorldPos(wRig) ?? undefined
        : undefined;
      const shieldMass = wRig.shieldBody ? (wRig.spec.shieldMass ?? 1.25) : 0;

      applyHumanoidPDControl(rig, this.lastActions[id], dt, sampleGround, {
        offhandGripActive: twoHandedActive,
        offhandTargetWorld: offhandTarget,
        heldWeaponMass: held ? wRig.weaponTotalMass : 0,
        heldWeaponInertia: held ? wRig.weaponEffectiveInertia : 0,
        heldWeaponComInHand: held ? wRig.weaponComInHand : undefined,
        heldShieldMass: shieldMass,
        floorFriction,
        forcedWeakOneHanded: isForcedWeakOneHanded(
          wRig.spec,
          rig.morphology,
          rig.physiology,
          twoHandedActive,
        ),
      });

      decayWeaponStress(wRig, dt);
      if (wRig.spec.isTwoHanded && !wRig.disarmed && wRig.attachedToHand && wRig.bladeBody && alive) {
        applyTwoHandedOffhandGrip(wRig, rig.parts.handL, dt, allow2H);
      }
    }

    // Snapshot pre-step head velocity, weapon/unarmed-hand kinematics & blade segments in-place (zero allocations)
    for (const id of this.fighterOrder) {
      const rig = this.fighters[id];
      const wRig = this.weapons[id];
      const hv = rig.parts.head.linvel();
      let headVelBuf = this.preStepHeadVel[id];
      if (!headVelBuf) {
        headVelBuf = { x: hv.x, y: hv.y, z: hv.z };
        this.preStepHeadVel[id] = headVelBuf;
      } else {
        headVelBuf.x = hv.x;
        headVelBuf.y = hv.y;
        headVelBuf.z = hv.z;
      }

      if (wRig?.bladeBody) {
        const wp = wRig.bladeBody.translation();
        const wlv = wRig.bladeBody.linvel();
        const wav = wRig.bladeBody.angvel();
        let wKin = this.preStepWeaponKin[id];
        if (!wKin) {
          wKin = {
            pos: { x: wp.x, y: wp.y, z: wp.z },
            linvel: { x: wlv.x, y: wlv.y, z: wlv.z },
            angvel: { x: wav.x, y: wav.y, z: wav.z },
          };
          this.preStepWeaponKin[id] = wKin;
        } else {
          wKin.pos.x = wp.x;
          wKin.pos.y = wp.y;
          wKin.pos.z = wp.z;
          wKin.linvel.x = wlv.x;
          wKin.linvel.y = wlv.y;
          wKin.linvel.z = wlv.z;
          wKin.angvel.x = wav.x;
          wKin.angvel.y = wav.y;
          wKin.angvel.z = wav.z;
        }
      } else if (this.preStepWeaponKin[id]) {
        delete this.preStepWeaponKin[id];
      }

      if (!wRig?.bladeBody || wRig.disarmed) {
        const hr = rig.parts.handR;
        const hl = rig.parts.handL;
        const hrP = hr.translation();
        const hrLv = hr.linvel();
        const hrAv = hr.angvel();
        const hlP = hl.translation();
        const hlLv = hl.linvel();
        const hlAv = hl.angvel();
        let hKin = this.preStepHandKin[id];
        if (!hKin) {
          hKin = {
            handR: {
              pos: { x: hrP.x, y: hrP.y, z: hrP.z },
              linvel: { x: hrLv.x, y: hrLv.y, z: hrLv.z },
              angvel: { x: hrAv.x, y: hrAv.y, z: hrAv.z },
            },
            handL: {
              pos: { x: hlP.x, y: hlP.y, z: hlP.z },
              linvel: { x: hlLv.x, y: hlLv.y, z: hlLv.z },
              angvel: { x: hlAv.x, y: hlAv.y, z: hlAv.z },
            },
          };
          this.preStepHandKin[id] = hKin;
        } else {
          hKin.handR.pos.x = hrP.x;
          hKin.handR.pos.y = hrP.y;
          hKin.handR.pos.z = hrP.z;
          hKin.handR.linvel.x = hrLv.x;
          hKin.handR.linvel.y = hrLv.y;
          hKin.handR.linvel.z = hrLv.z;
          hKin.handR.angvel.x = hrAv.x;
          hKin.handR.angvel.y = hrAv.y;
          hKin.handR.angvel.z = hrAv.z;
          hKin.handL.pos.x = hlP.x;
          hKin.handL.pos.y = hlP.y;
          hKin.handL.pos.z = hlP.z;
          hKin.handL.linvel.x = hlLv.x;
          hKin.handL.linvel.y = hlLv.y;
          hKin.handL.linvel.z = hlLv.z;
          hKin.handL.angvel.x = hlAv.x;
          hKin.handL.angvel.y = hlAv.y;
          hKin.handL.angvel.z = hlAv.z;
        }
      } else if (this.preStepHandKin[id]) {
        delete this.preStepHandKin[id];
      }

      const seg = getWeaponBladeSegmentWorld(wRig);
      if (seg) {
        this.prevWeaponSegments[id] = seg;
      } else if (this.prevWeaponSegments[id]) {
        delete this.prevWeaponSegments[id];
      }
    }

    // 3. Step Rapier3D physics world
    this.world.step(this.eventQueue);
    this.simTime += dt;
    this.stepCount += 1;

    // 4. Decay active debug force vectors
    for (let i = this.activeForceVectors.length - 1; i >= 0; i--) {
      this.activeForceVectors[i].ttl -= dt;
      if (this.activeForceVectors[i].ttl <= 0) {
        this.activeForceVectors.splice(i, 1);
      }
    }

    // 5. Process Contact Force Events (Trippable Debris, Parries, Disarms, Hits & Friendly Fire)
    this.eventQueue.drainContactForceEvents((ev) => {
      const h1 = ev.collider1();
      const h2 = ev.collider2();
      const meta1 = this.colliderRegistry.get(h1);
      const meta2 = this.colliderRegistry.get(h2);
      if (!meta1 || !meta2) return;

      const forceMag = ev.totalForceMagnitude();
      const totalForce = ev.totalForce();
      const maxDir = ev.maxForceDirection();
      const impulse = forceMag * dt;

      const resolved = this.handleContactPair(
        h1,
        h2,
        meta1,
        meta2,
        { x: totalForce.x, y: totalForce.y, z: totalForce.z },
        { x: maxDir.x, y: maxDir.y, z: maxDir.z },
        impulse,
      );
      if (resolved) {
        stepEvents.push(...resolved);
      }
    });

    // Also inspect collision-start events so high-speed CCD blade impacts & foot-trip contacts are guaranteed to evaluate
    this.eventQueue.drainCollisionEvents((h1, h2, started) => {
      if (!started) return;
      const meta1 = this.colliderRegistry.get(h1);
      const meta2 = this.colliderRegistry.get(h2);
      if (!meta1 || !meta2) return;

      const isFoot1 =
        meta1.kind === 'limb' &&
        (meta1.bodyPart === 'footL' || meta1.bodyPart === 'footR');
      const isFoot2 =
        meta2.kind === 'limb' &&
        (meta2.bodyPart === 'footL' || meta2.bodyPart === 'footR');
      const isFootTrippable =
        (isFoot1 && Boolean(meta2.isTrippable)) ||
        (isFoot2 && Boolean(meta1.isTrippable));

      const isW1 =
        meta1.kind === 'blade' ||
        meta1.kind === 'spearhead' ||
        meta1.kind === 'macehead' ||
        meta1.kind === 'shaft' ||
        meta1.kind === 'crossguard' ||
        meta1.kind === 'shield' ||
        meta1.kind === 'fist';
      const isW2 =
        meta2.kind === 'blade' ||
        meta2.kind === 'spearhead' ||
        meta2.kind === 'macehead' ||
        meta2.kind === 'shaft' ||
        meta2.kind === 'crossguard' ||
        meta2.kind === 'shield' ||
        meta2.kind === 'fist';
      const isBladePair = isW1 && (isW2 || meta2.kind === 'limb');
      const isLimbBlade = meta1.kind === 'limb' && isW2;
      const isWeaponEnv =
        (isW1 && (meta2.kind === 'arena' || meta2.kind === 'prop')) ||
        (isW2 && (meta1.kind === 'arena' || meta1.kind === 'prop'));
      const isPropLimb =
        (meta1.kind === 'prop' && meta2.kind === 'limb') ||
        (meta2.kind === 'prop' && meta1.kind === 'limb');
      const isHeadEnv =
        (meta1.kind === 'limb' &&
          meta1.bodyPart === 'head' &&
          Boolean(meta1.fighterId) &&
          (meta2.kind === 'arena' || meta2.kind === 'prop')) ||
        (meta2.kind === 'limb' &&
          meta2.bodyPart === 'head' &&
          Boolean(meta2.fighterId) &&
          (meta1.kind === 'arena' || meta1.kind === 'prop'));
      const isDisarmedLimbStrike =
        meta1.kind === 'limb' &&
        meta2.kind === 'limb' &&
        meta1.fighterId !== meta2.fighterId &&
        (meta1.bodyPart === 'handR' ||
          meta1.bodyPart === 'handL' ||
          meta2.bodyPart === 'handR' ||
          meta2.bodyPart === 'handL');
      if (
        !isFootTrippable &&
        !isBladePair &&
        !isLimbBlade &&
        !isWeaponEnv &&
        !isPropLimb &&
        !isHeadEnv &&
        !isDisarmedLimbStrike
      ) {
        return;
      }

      const c1 = this.world.getCollider(h1);
      const c2 = this.world.getCollider(h2);
      if (!c1 || !c2) return;
      const b1 = c1.parent();
      const b2 = c2.parent();
      if (!isHeadEnv && (!b1 || !b2)) return;
      if (!b1 && !b2) return;

      const zeroVel: Vec3 = { x: 0, y: 0, z: 0 };
      const v1 = b1 ? b1.linvel() : zeroVel;
      const v2 = b2 ? b2.linvel() : zeroVel;
      const relVel = subVec3(v1, v2);
      let speed = lenVec3(relVel);
      if (isHeadEnv) {
        const headFid =
          meta1.kind === 'limb' && meta1.bodyPart === 'head'
            ? meta1.fighterId!
            : meta2.fighterId!;
        const preHv = this.preStepHeadVel[headFid];
        const envVel =
          meta1.kind === 'limb' && meta1.bodyPart === 'head' ? v2 : v1;
        if (preHv) {
          speed = Math.max(speed, lenVec3(subVec3(preHv, envVel)));
        }
      }
      if (!isFootTrippable && speed < 1.8) return;

      const normal = speed > 1e-4 ? normalizeVec3(relVel) : { x: 0, y: 1, z: 0 };
      const estImpulse = Math.max(0.5, speed * (isHeadEnv ? 4.8 : 1.4));
      const resolved = this.handleContactPair(
        h1,
        h2,
        meta1,
        meta2,
        {
          x: normal.x * estImpulse * this.physicsHz,
          y: normal.y * estImpulse * this.physicsHz,
          z: normal.z * estImpulse * this.physicsHz,
        },
        normal,
        estImpulse,
      );
      if (resolved) {
        stepEvents.push(...resolved);
      }
    });

    // Deterministic swept previous-to-current blade-segment anti-tunneling pass (catches fast slender-blade sweeps)
    this.runSweptBladeAntiTunneling(stepEvents);

    // 6. Update Ruleset State Machine (Afterblow Window, Knockdown, Ring-Out, Clinch Reset, Team Elimination)
    this.updateRulesetState(dt);

    return stepEvents;
  }

  private tryTriggerTripHazard(
    fighterId: FighterId,
    limbBody: RAPIER.RigidBody,
    limbMeta: ColliderMeta,
    hazardBody: RAPIER.RigidBody,
    hazardMeta: ColliderMeta,
    totalForce: Vec3,
    normal: Vec3,
    impulse: number,
  ): CombatEvent | null {
    const rig = this.fighters[fighterId];
    if (!rig || !this.isFighterAlive(fighterId) || rig.isKnockedDown) return null;
    if (rig.tripCooldownTimer > 0) return null;

    // Disarmed loose weapons only trip when lying near the floor (not flying mid-air)
    const hazardPos = hazardBody.translation();
    if (hazardMeta.kind !== 'prop' && hazardPos.y > this.arena.floorY + 0.45) {
      return null;
    }

    const fVel = limbBody.linvel();
    const pVel = rig.parts.pelvis.linvel();
    const footSpeedXZ = Math.hypot(fVel.x, fVel.z);
    const pelvisSpeedXZ = Math.hypot(pVel.x, pVel.z);
    const effectiveSpeedXZ = Math.max(footSpeedXZ, pelvisSpeedXZ);
    if (effectiveSpeedXZ <= 1.35) return null;

    // Trigger realistic stumble: brief 0.45s lower-body balance-PD dip + 1.0s per-fighter cooldown
    rig.tripBalanceTimer = 0.45;
    rig.tripCooldownTimer = 1.0;

    // Forward travel direction along ground plane
    let dirX = footSpeedXZ > 0.35 ? fVel.x / footSpeedXZ : pelvisSpeedXZ > 0.35 ? pVel.x / pelvisSpeedXZ : Math.sin(rig.facingYaw);
    let dirZ = footSpeedXZ > 0.35 ? fVel.z / footSpeedXZ : pelvisSpeedXZ > 0.35 ? pVel.z / pelvisSpeedXZ : Math.cos(rig.facingYaw);
    const dLen = Math.hypot(dirX, dirZ);
    if (dLen > 1e-4) {
      dirX /= dLen;
      dirZ /= dLen;
    } else {
      dirX = Math.sin(rig.facingYaw);
      dirZ = Math.cos(rig.facingYaw);
    }

    // Pitch-forward stumble torque impulse: omega = (dirZ, 0, -dirX) tips top (+Y) toward (dirX, 0, dirZ)
    const inertiaScale = rig.scaledSpecs.torsoInertiaRatio;
    const speedFactor = Math.min(1.65, effectiveSpeedXZ / 2.0);
    const torqueMag = 12.5 * inertiaScale * speedFactor;
    rig.parts.chest.applyTorqueImpulse(
      { x: dirZ * torqueMag * 0.4, y: 0, z: -dirX * torqueMag * 0.4 },
      true,
    );
    rig.parts.abdomen.applyTorqueImpulse(
      { x: dirZ * torqueMag * 0.25, y: 0, z: -dirX * torqueMag * 0.25 },
      true,
    );
    rig.parts.pelvis.applyTorqueImpulse(
      { x: dirZ * torqueMag * 0.35, y: 0, z: -dirX * torqueMag * 0.35 },
      true,
    );
    // Forward-downward stumble momentum nudge on trunk + light kick on debris stone
    const massScale = rig.scaledSpecs.massRatio;
    rig.parts.chest.applyImpulse(
      { x: dirX * 2.1 * massScale, y: -0.68 * massScale, z: dirZ * 2.1 * massScale },
      true,
    );
    rig.parts.abdomen.applyImpulse(
      { x: dirX * 1.3 * massScale, y: -0.42 * massScale, z: dirZ * 1.3 * massScale },
      true,
    );
    hazardBody.applyImpulse(
      { x: dirX * 1.8, y: 0.45, z: dirZ * 1.8 },
      true,
    );

    addStressSpike(rig.physiology, 0.12);

    const footPos = limbBody.translation();
    const tripEv: CombatEvent = {
      id: ++this.eventCounter,
      time: this.simTime,
      type: 'TRIPPED',
      attacker: fighterId,
      defender: fighterId,
      bodyPart: limbMeta.bodyPart ?? 'footL',
      position: { x: footPos.x, y: footPos.y, z: footPos.z },
      normal,
      forceVector: totalForce,
      impactSpeed: effectiveSpeedXZ,
      edgeAlignment: 0,
      axialAlignment: 0,
      impulse: Math.max(impulse, effectiveSpeedXZ * 2.0),
      damage: 0,
      label:
        hazardMeta.kind === 'prop'
          ? `TRIPPED ON DEBRIS · ${effectiveSpeedXZ.toFixed(1)} m/s`
          : `TRIPPED ON WEAPON · ${effectiveSpeedXZ.toFixed(1)} m/s`,
      heavy: false,
    };
    this.pushEvent(tripEv);
    return tripEv;
  }

  private handleContactPair(
    h1: number,
    h2: number,
    meta1: ColliderMeta,
    meta2: ColliderMeta,
    totalForce: Vec3,
    normal: Vec3,
    impulse: number,
  ): CombatEvent[] | null {
    const c1 = this.world.getCollider(h1);
    const c2 = this.world.getCollider(h2);
    if (!c1 || !c2) return null;
    const b1 = c1.parent();
    const b2 = c2.parent();

    const events: CombatEvent[] = [];

    // Case 0a: High-Speed Head vs Static/Dynamic Arena Geometry (Floor, Pillars, Tables) -> Real Head-G CNS Shock
    // Placed before `if (!b1 || !b2)` because static arena colliders have no parent RigidBody (parent() === null).
    const isHead1 =
      meta1.kind === 'limb' && meta1.bodyPart === 'head' && Boolean(meta1.fighterId);
    const isHead2 =
      meta2.kind === 'limb' && meta2.bodyPart === 'head' && Boolean(meta2.fighterId);
    if (
      (isHead1 && (meta2.kind === 'arena' || meta2.kind === 'prop')) ||
      (isHead2 && (meta1.kind === 'arena' || meta1.kind === 'prop'))
    ) {
      const defenderId = isHead1 ? meta1.fighterId! : meta2.fighterId!;
      const headBody = isHead1 ? b1 : b2;
      const envBody = isHead1 ? b2 : b1;
      const envMeta = isHead1 ? meta2 : meta1;
      const defenderRig = this.fighters[defenderId];
      if (defenderRig && headBody) {
        const preHv = this.preStepHeadVel[defenderId] ?? headBody.linvel();
        const envVel = envBody ? envBody.linvel() : { x: 0, y: 0, z: 0 };
        const postSpeed = lenVec3(subVec3(headBody.linvel(), envVel));
        const preSpeed = lenVec3(subVec3(preHv, envVel));
        const headMassKg = Math.max(2.5, defenderRig.partSpecs.head.mass);
        const impulseSpeed = impulse / headMassKg;
        const impactSpeed = Math.max(preSpeed, postSpeed, impulseSpeed);

        if (impactSpeed > 2.8) {
          const pairKey = `env_head_${defenderId}`;
          const prevTime = this.hitCooldowns.get(pairKey) ?? -99;
          if (this.simTime - prevTime >= 0.35) {
            this.hitCooldowns.set(pairKey, this.simTime);
            const attackerId = this.getNearestEnemyId(defenderId);
            const headArmorMaterial =
              defenderRig.config.armorMaterialProfile?.head ??
              this.ruleset.armorMaterialMap?.head;
            const headArmor = headArmorMaterial
              ? armorMaterialToScalar(headArmorMaterial)
              : (defenderRig.config.armorProfile.head ?? 0);
            const effectiveImpulse = Math.max(impulse, impactSpeed * headMassKg * 0.92);
            const bluntSeverity = Math.min(34, (impactSpeed - 2.4) * 5.2);
            const hPos = headBody.translation();
            const envContactPoint = {
              x: hPos.x - normal.x * 0.1,
              y: hPos.y - normal.y * 0.1,
              z: hPos.z - normal.z * 0.1,
            };
            const headKin = computeHeadShockFromImpact({
              hitType: 'BLUNT',
              impactSpeed,
              impulse: effectiveImpulse,
              damage: bluntSeverity,
              armorRating: headArmor,
              armorMaterial: headArmorMaterial,
              boneFragility: defenderRig.morphology.boneFragility,
              isMaceHead: false,
              isEnvironmental: true,
              headMassKg,
              contactPoint: envContactPoint,
              headCenterPos: hPos,
            });
            const outcome = evaluateHitPhysiologicalTrauma(defenderRig.physiology, {
              bodyPart: 'head',
              hitType: 'BLUNT',
              damage: bluntSeverity,
              impulse: effectiveImpulse,
              armorRating: headArmor,
              armorMaterial: headArmorMaterial,
              boneFragility: defenderRig.morphology.boneFragility,
              headG: headKin.headG,
              headRotAccelRadS2: headKin.headRotAccelRadS2,
              cnsShockDelta: headKin.cnsShockDelta,
              headMassKg,
              contactPoint: envContactPoint,
              headCenterPos: hPos,
            });
            defenderRig.staggerTimer = Math.max(
              defenderRig.staggerTimer,
              headKin.headG >= 55 ? 0.65 : 0.32,
            );
            defenderRig.staggerStiffnessFloor = Math.min(
              defenderRig.staggerStiffnessFloor,
              headKin.headG >= 55 ? 0.3 : 0.55,
            );

            const pos: Vec3 = { x: hPos.x, y: hPos.y, z: hPos.z };
            const surfaceName = envMeta.kind === 'prop' ? 'PROP' : 'FLOOR/PILLAR';
            const envHeadEv: CombatEvent = {
              id: ++this.eventCounter,
              time: this.simTime,
              type: 'BLUNT',
              attacker: attackerId,
              defender: defenderId,
              bodyPart: 'head',
              position: pos,
              normal,
              forceVector: totalForce,
              impactSpeed,
              edgeAlignment: 0,
              axialAlignment: 0,
              impulse: effectiveImpulse,
              damage: bluntSeverity,
              label: `HEAD ${surfaceName} IMPACT · ${headKin.headG.toFixed(0)}g`,
              heavy: headKin.headG >= 45 || !this.isFighterAlive(defenderId),
            };
            this.pushEvent(envHeadEv);
            events.push(envHeadEv);

            events.push(
              ...this.emitTraumaEvents(
                attackerId,
                defenderId,
                'head',
                pos,
                normal,
                totalForce,
                impactSpeed,
                effectiveImpulse,
                outcome,
              ),
            );
            if (!this.isFighterAlive(defenderId)) {
              this.registerScoringHit(attackerId, defenderId);
            }
            return events;
          }
          return null;
        }
      }
      if (envMeta.kind === 'arena') return null;
    }

    if (!b1 || !b2) return null;

    // Case -1: Trippable Environmental Debris (cobblestones) or Disarmed Floor Weapon vs moving foot
    const isFoot1 =
      meta1.kind === 'limb' &&
      Boolean(meta1.fighterId) &&
      (meta1.bodyPart === 'footL' || meta1.bodyPart === 'footR');
    const isFoot2 =
      meta2.kind === 'limb' &&
      Boolean(meta2.fighterId) &&
      (meta2.bodyPart === 'footL' || meta2.bodyPart === 'footR');
    if (isFoot1 && meta2.isTrippable) {
      const tripEv = this.tryTriggerTripHazard(
        meta1.fighterId!,
        b1,
        meta1,
        b2,
        meta2,
        totalForce,
        normal,
        impulse,
      );
      if (tripEv) {
        events.push(tripEv);
        return events;
      }
      if (meta2.kind === 'prop') return null;
    } else if (isFoot2 && meta1.isTrippable) {
      const tripEv = this.tryTriggerTripHazard(
        meta2.fighterId!,
        b2,
        meta2,
        b1,
        meta1,
        totalForce,
        normal,
        impulse,
      );
      if (tripEv) {
        events.push(tripEv);
        return events;
      }
      if (meta1.kind === 'prop') return null;
    }

    // Case 0: Dynamic Interactive Prop hitting a Fighter Limb (thrown/knocked crates, barrels, tables)
    if (
      (meta1.kind === 'prop' && meta2.kind === 'limb' && meta2.fighterId) ||
      (meta2.kind === 'prop' && meta1.kind === 'limb' && meta1.fighterId)
    ) {
      const propBody = meta1.kind === 'prop' ? b1 : b2;
      const limbBody = meta1.kind === 'prop' ? b2 : b1;
      const propMeta = meta1.kind === 'prop' ? meta1 : meta2;
      const limbMeta = meta1.kind === 'prop' ? meta2 : meta1;
      // Low cobblestones only trip feet; they don't deal heavy crate-crush damage unless hurled fast
      const defenderId = limbMeta.fighterId!;
      const attackerId = this.getNearestEnemyId(defenderId);
      const relVel = subVec3(propBody.linvel(), limbBody.linvel());
      const impactSpeed = lenVec3(relVel);
      const minPropSpeed = propMeta.isTrippable ? 5.2 : 3.2;
      if (impactSpeed < minPropSpeed) return null;

      const pairKey = `prop_${defenderId}`;
      const prevTime = this.hitCooldowns.get(pairKey) ?? -99;
      if (this.simTime - prevTime < 0.45) return null;
      this.hitCooldowns.set(pairKey, this.simTime);

      const defenderRig = this.fighters[defenderId];
      const impactSeverity = Math.min(28, 4 + (impactSpeed - 3.2) * 4.5);
      defenderRig.staggerTimer = Math.max(defenderRig.staggerTimer, 0.42);
      defenderRig.staggerStiffnessFloor = Math.min(defenderRig.staggerStiffnessFloor, 0.48);

      const lPos = limbBody.translation();
      const propPart: BodyPartName = limbMeta.bodyPart ?? 'chest';
      const propImpulse = Math.max(impulse, impactSpeed * 2.5);
      const propOutcome = evaluateHitPhysiologicalTrauma(defenderRig.physiology, {
        bodyPart: propPart,
        hitType: 'BLUNT',
        damage: impactSeverity,
        impulse: propImpulse,
        armorRating: defenderRig.config.armorProfile[propPart] ?? 0,
        boneFragility: defenderRig.morphology.boneFragility,
        headMassKg: defenderRig.partSpecs.head.mass,
      });

      const propEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'BLUNT',
        attacker: attackerId,
        defender: defenderId,
        bodyPart: propPart,
        position: { x: lPos.x, y: lPos.y, z: lPos.z },
        normal,
        forceVector: totalForce,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse: propImpulse,
        damage: impactSeverity,
        label: `PROP IMPACT · ${impactSpeed.toFixed(1)} m/s`,
        heavy: impactSeverity >= 14 || !this.isFighterAlive(defenderId),
      };
      this.pushEvent(propEv);
      events.push(propEv);

      events.push(
        ...this.emitTraumaEvents(
          attackerId,
          defenderId,
          propPart,
          { x: lPos.x, y: lPos.y, z: lPos.z },
          normal,
          totalForce,
          impactSpeed,
          propImpulse,
          propOutcome,
        ),
      );

      if (!this.isFighterAlive(defenderId) || impactSeverity >= 14) {
        this.registerScoringHit(attackerId, defenderId);
      }
      return events;
    }

    // Case 0b: Held Weapon colliding with Arena / Pillar / Dynamic Prop (instantaneous lever-torque disarm check)
    const isPrimaryWeaponKind = (k: ColliderMeta['kind']): boolean =>
      k === 'blade' ||
      k === 'spearhead' ||
      k === 'macehead' ||
      k === 'shaft' ||
      k === 'crossguard';
    const isEnvKind = (k: ColliderMeta['kind']): boolean =>
      k === 'arena' || k === 'prop';

    if (
      (isPrimaryWeaponKind(meta1.kind) && meta1.fighterId && isEnvKind(meta2.kind)) ||
      (isPrimaryWeaponKind(meta2.kind) && meta2.fighterId && isEnvKind(meta1.kind))
    ) {
      const fId = isPrimaryWeaponKind(meta1.kind) ? meta1.fighterId! : meta2.fighterId!;
      const oppId = this.getNearestEnemyId(fId);
      const wBody = isPrimaryWeaponKind(meta1.kind) ? b1 : b2;
      const wCol = isPrimaryWeaponKind(meta1.kind) ? c1 : c2;
      const envBody = isPrimaryWeaponKind(meta1.kind) ? b2 : b1;
      const envMeta = isPrimaryWeaponKind(meta1.kind) ? meta2 : meta1;
      const envHandle = isPrimaryWeaponKind(meta1.kind) ? h2 : h1;
      const wRig = this.weapons[fId];
      if (!wRig.disarmed && wRig.attachedToHand && wRig.bladeBody) {
        const relVel = subVec3(wBody.linvel(), envBody.linvel());
        const speed = lenVec3(relVel);
        const isFloorCollider =
          envMeta.kind === 'arena' &&
          this.staticFloorColliders.some((c) => c.handle === envHandle);
        if (isFloorCollider) return null;
        const envImpulse = impulse;
        if (envImpulse > 3.2) {
          const knockDir = normalizeVec3(
            isPrimaryWeaponKind(meta1.kind)
              ? normal
              : { x: -normal.x, y: -normal.y, z: -normal.z },
          );
          const handRPos = this.fighters[fId].parts.handR.translation();
          const cPos = wCol.translation();
          const leverArmM = Math.max(0.08, lenVec3(subVec3(cPos, handRPos)));
          const disarmed = evaluateLeverTorqueDisarm(
            this.rapier,
            this.world,
            wRig,
            this.colliderRegistry,
            envImpulse,
            leverArmM,
            this.config.disarmThreshold,
            knockDir,
            this.fighters[fId].physiology,
            this.fighters[fId].bioenergetics,
          );
          if (disarmed) {
            const disarmEv: CombatEvent = {
              id: ++this.eventCounter,
              time: this.simTime,
              type: 'DISARM',
              attacker: oppId,
              defender: fId,
              position: { x: cPos.x, y: cPos.y, z: cPos.z },
              normal: knockDir,
              forceVector: totalForce,
              impactSpeed: speed,
              edgeAlignment: 0,
              axialAlignment: 0,
              impulse: envImpulse,
              damage: 0,
              label: `DISARM! (${(envImpulse * leverArmM).toFixed(1)} N·m·s)`,
              heavy: true,
            };
            this.pushEvent(disarmEv);
            events.push(disarmEv);
            return events;
          }
        }
      }
      return null;
    }

    if (!meta1.fighterId || !meta2.fighterId) return null;
    if (meta1.fighterId === meta2.fighterId) return null;

    const isWeapon1 =
      meta1.kind === 'blade' ||
      meta1.kind === 'spearhead' ||
      meta1.kind === 'macehead' ||
      meta1.kind === 'shaft' ||
      meta1.kind === 'crossguard' ||
      meta1.kind === 'shield' ||
      meta1.kind === 'fist';
    const isWeapon2 =
      meta2.kind === 'blade' ||
      meta2.kind === 'spearhead' ||
      meta2.kind === 'macehead' ||
      meta2.kind === 'shaft' ||
      meta2.kind === 'crossguard' ||
      meta2.kind === 'shield' ||
      meta2.kind === 'fist';

    // Case A: Weapon-on-Weapon / Buckler Shield Bind & Parry!
    if (isWeapon1 && isWeapon2) {
      const seg1 = getWeaponBladeSegmentWorld(this.weapons[meta1.fighterId]);
      const seg2 = getWeaponBladeSegmentWorld(this.weapons[meta2.fighterId]);
      const p1Col = c1.translation();
      const p2Col = c2.translation();
      let contact1: Vec3 = { x: p1Col.x, y: p1Col.y, z: p1Col.z };
      let contact2: Vec3 = { x: p2Col.x, y: p2Col.y, z: p2Col.z };
      if (seg1 && seg2 && meta1.kind !== 'shield' && meta2.kind !== 'shield') {
        const closest = closestPointsBetweenSegments(seg1.hilt, seg1.tip, seg2.hilt, seg2.tip);
        contact1 = closest.pointA;
        contact2 = closest.pointB;
      }
      const midPos: Vec3 = {
        x: (contact1.x + contact2.x) * 0.5,
        y: (contact1.y + contact2.y) * 0.5,
        z: (contact1.z + contact2.z) * 0.5,
      };

      // Record immediate tactile blade contact force for both fighters (routed through ~70ms somatosensory buffer)
      this.obsBuilder.recordImmediateBladeContactForce(meta1.fighterId, totalForce, this.simTime);
      this.obsBuilder.recordImmediateBladeContactForce(
        meta2.fighterId,
        {
          x: -totalForce.x,
          y: -totalForce.y,
          z: -totalForce.z,
        },
        this.simTime,
      );

      const relVel = subVec3(b1.linvel(), b2.linvel());
      const speed = lenVec3(relVel);
      const effectiveImpulse = Math.max(impulse, speed * 1.45);

      // Steel buckler deflection: strongly deflects incoming blade & prevents bleed-through on adjacent substep
      const isBucklerBlock = meta1.kind === 'shield' || meta2.kind === 'shield';
      if (isBucklerBlock) {
        const shieldOwner = meta1.kind === 'shield' ? meta1.fighterId : meta2.fighterId;
        const incomingBody = meta1.kind === 'shield' ? b2 : b1;
        const incomingPos = meta1.kind === 'shield' ? contact2 : contact1;
        const shieldTf = getShieldWorldTransform(this.weapons[shieldOwner]);
        const shieldPos = shieldTf ? shieldTf.position : (meta1.kind === 'shield' ? contact1 : contact2);
        this.shieldBlockUntil[shieldOwner] = Math.max(
          this.shieldBlockUntil[shieldOwner],
          this.simTime + 0.14,
        );
        const deflectDir = normalizeVec3(subVec3(incomingPos, shieldPos));
        incomingBody.applyImpulse(
          {
            x: deflectDir.x * 4.2,
            y: Math.max(1.2, deflectDir.y * 2.5 + 1.4),
            z: deflectDir.z * 4.2,
          },
          true,
        );
      }

      const pairKey = `parry_${Math.min(h1, h2)}_${Math.max(h1, h2)}`;
      const lastHit = this.hitCooldowns.get(pairKey) ?? -99;
      if (this.simTime - lastHit > 0.22 && (speed > 1.8 || effectiveImpulse > 2.2)) {
        this.hitCooldowns.set(pairKey, this.simTime);

        const heavyParry = effectiveImpulse > 10 || speed > 6.5;
        const parryEvent: CombatEvent = {
          id: ++this.eventCounter,
          time: this.simTime,
          type: 'PARRY',
          attacker: meta1.fighterId,
          defender: meta2.fighterId,
          position: midPos,
          normal,
          forceVector: totalForce,
          impactSpeed: speed,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: effectiveImpulse,
          damage: 0,
          label: isBucklerBlock
            ? `BUCKLER BLOCK · ${speed.toFixed(1)} m/s`
            : `BLADE BIND · ${effectiveImpulse.toFixed(1)} N·s`,
          heavy: heavyParry,
        };
        this.pushEvent(parryEvent);
        events.push(parryEvent);

        this.activeForceVectors.push({
          origin: midPos,
          vector: {
            x: normal.x * Math.min(1.2, 0.25 + effectiveImpulse * 0.05),
            y: normal.y * Math.min(1.2, 0.25 + effectiveImpulse * 0.05),
            z: normal.z * Math.min(1.2, 0.25 + effectiveImpulse * 0.05),
          },
          kind: 'parry',
          ttl: 0.45,
        });

        addStressSpike(this.fighters[meta1.fighterId].physiology, 0.06);
        addStressSpike(this.fighters[meta2.fighterId].physiology, 0.06);

        // Instantaneous Lever-Torque Disarm evaluation at true world contact lever arm from handR
        for (const [fId, otherId, cPos, knockDir] of [
          [meta1.fighterId, meta2.fighterId, contact1, normal] as const,
          [
            meta2.fighterId,
            meta1.fighterId,
            contact2,
            { x: -normal.x, y: -normal.y, z: -normal.z },
          ] as const,
        ]) {
          const wRig = this.weapons[fId];
          const holdsPrimaryWeapon =
            (wRig.spec.isBladed || Boolean(wRig.spec.isBluntWeapon)) &&
            !wRig.disarmed &&
            wRig.attachedToHand;
          if (holdsPrimaryWeapon) {
            const handRPos = this.fighters[fId].parts.handR.translation();
            const leverArmM = Math.max(0.08, lenVec3(subVec3(cPos, handRPos)));
            const fRig = this.fighters[fId];
            const disarmed = evaluateLeverTorqueDisarm(
              this.rapier,
              this.world,
              wRig,
              this.colliderRegistry,
              effectiveImpulse,
              leverArmM,
              this.config.disarmThreshold,
              knockDir,
              fRig.physiology,
              fRig.bioenergetics,
            );
            if (disarmed) {
              const disarmEv: CombatEvent = {
                id: ++this.eventCounter,
                time: this.simTime,
                type: 'DISARM',
                attacker: otherId,
                defender: fId,
                position: midPos,
                normal: knockDir,
                forceVector: totalForce,
                impactSpeed: speed,
                edgeAlignment: 0,
                axialAlignment: 0,
                impulse: effectiveImpulse,
                damage: 0,
                label: `DISARM! (${(effectiveImpulse * leverArmM).toFixed(1)} N·m·s)`,
                heavy: true,
              };
              this.pushEvent(disarmEv);
              events.push(disarmEv);
              this.activeForceVectors.push({
                origin: midPos,
                vector: { x: knockDir.x * 1.1, y: 0.9, z: knockDir.z * 1.1 },
                kind: 'disarm',
                ttl: 0.85,
              });
              break;
            }
          }
        }
      }

      return events.length > 0 ? events : null;
    }

    // Case B: Weapon / Fist / Disarmed Hand striking Opponent Limb
    let attackerId: FighterId;
    let defenderId: FighterId;
    let weaponMeta: ColliderMeta;
    let limbMeta: ColliderMeta;
    let weaponBody: RAPIER.RigidBody;
    let limbBody: RAPIER.RigidBody;
    let weaponColliderPos: Vec3;

    if (isWeapon1 && meta2.kind === 'limb') {
      attackerId = meta1.fighterId;
      defenderId = meta2.fighterId;
      weaponMeta = meta1;
      limbMeta = meta2;
      weaponBody = b1;
      limbBody = b2;
      const wp = c1.translation();
      weaponColliderPos = { x: wp.x, y: wp.y, z: wp.z };
    } else if (isWeapon2 && meta1.kind === 'limb') {
      attackerId = meta2.fighterId;
      defenderId = meta1.fighterId;
      weaponMeta = meta2;
      limbMeta = meta1;
      weaponBody = b2;
      limbBody = b1;
      const wp = c2.translation();
      weaponColliderPos = { x: wp.x, y: wp.y, z: wp.z };
    } else if (meta1.kind === 'limb' && meta2.kind === 'limb') {
      // Mid-fight disarm adaptation: disarmed fighters can strike/shove with bare fists!
      const isHand1 =
        (meta1.bodyPart === 'handR' || meta1.bodyPart === 'handL') &&
        this.weapons[meta1.fighterId].disarmed;
      const isHand2 =
        (meta2.bodyPart === 'handR' || meta2.bodyPart === 'handL') &&
        this.weapons[meta2.fighterId].disarmed;
      if (isHand1) {
        attackerId = meta1.fighterId;
        defenderId = meta2.fighterId;
        weaponMeta = { kind: 'fist', fighterId: meta1.fighterId, bodyPart: meta1.bodyPart };
        limbMeta = meta2;
        weaponBody = b1;
        limbBody = b2;
        const wp = c1.translation();
        weaponColliderPos = { x: wp.x, y: wp.y, z: wp.z };
      } else if (isHand2) {
        attackerId = meta2.fighterId;
        defenderId = meta1.fighterId;
        weaponMeta = { kind: 'fist', fighterId: meta2.fighterId, bodyPart: meta2.bodyPart };
        limbMeta = meta1;
        weaponBody = b2;
        limbBody = b1;
        const wp = c2.translation();
        weaponColliderPos = { x: wp.x, y: wp.y, z: wp.z };
      } else {
        return null;
      }
    } else {
      return null;
    }

    const attackerWeapon = this.weapons[attackerId];
    const isBladedContact =
      weaponMeta.kind === 'blade' || weaponMeta.kind === 'spearhead';
    const isMaceHeadContact = weaponMeta.kind === 'macehead';
    if (
      (isBladedContact || isMaceHeadContact || weaponMeta.kind === 'shaft') &&
      attackerWeapon.disarmed
    ) {
      return null;
    }

    const bodyPart = limbMeta.bodyPart ?? 'chest';
    const limbPos = limbBody.translation();
    const isPrimaryWeaponContact =
      isBladedContact ||
      isMaceHeadContact ||
      weaponMeta.kind === 'shaft' ||
      weaponMeta.kind === 'crossguard';
    const r = subVec3(limbPos, weaponBody.translation());
    const liveWeaponVelAtContact = addVec3(weaponBody.linvel(), crossVec3(weaponBody.angvel(), r));
    const liveTargetVel = limbBody.linvel();
    const preKin = isPrimaryWeaponContact
      ? this.preStepWeaponKin[attackerId]
      : weaponMeta.bodyPart === 'handL' || weaponMeta.kind === 'shield'
        ? this.preStepHandKin[attackerId]?.handL
        : this.preStepHandKin[attackerId]?.handR;
    const preWeaponVelAtContact = preKin
      ? addVec3(preKin.linvel, crossVec3(preKin.angvel, subVec3(limbPos, preKin.pos)))
      : liveWeaponVelAtContact;
    const preTargetVel =
      bodyPart === 'head' ? (this.preStepHeadVel[defenderId] ?? liveTargetVel) : liveTargetVel;

    const resolvedEvents = this.resolveWeaponLimbImpact({
      attackerId,
      defenderId,
      weaponKind: weaponMeta.kind,
      attackerHandPart: weaponMeta.bodyPart,
      bodyPart,
      limbBody,
      weaponBody,
      weaponVelAtContact: preWeaponVelAtContact,
      targetVel: preTargetVel,
      liveWeaponVelAtContact,
      liveTargetVel,
      contactRefPos: weaponColliderPos,
      rawNormal: normal,
      impulse,
      totalForce,
      isPrimaryWeaponContact,
    });
    if (resolvedEvents && resolvedEvents.length > 0) {
      events.push(...resolvedEvents);
    }
    return events.length > 0 ? events : null;
  }

  private resolveWeaponLimbImpact(params: {
    attackerId: FighterId;
    defenderId: FighterId;
    weaponKind: ColliderMeta['kind'];
    attackerHandPart?: BodyPartName;
    bodyPart: BodyPartName;
    limbBody: RAPIER.RigidBody;
    weaponBody: RAPIER.RigidBody;
    weaponVelAtContact: Vec3;
    targetVel: Vec3;
    liveWeaponVelAtContact?: Vec3;
    liveTargetVel?: Vec3;
    contactRefPos: Vec3;
    rawNormal: Vec3;
    impulse: number;
    totalForce: Vec3;
    isPrimaryWeaponContact: boolean;
  }): CombatEvent[] | null {
    const {
      attackerId,
      defenderId,
      weaponKind,
      attackerHandPart,
      bodyPart,
      limbBody,
      weaponBody,
      weaponVelAtContact,
      targetVel,
      liveWeaponVelAtContact,
      liveTargetVel,
      contactRefPos,
      rawNormal,
      impulse,
      totalForce,
      isPrimaryWeaponContact,
    } = params;

    const events: CombatEvent[] = [];
    const attackerRig = this.fighters[attackerId];
    const defenderRig = this.fighters[defenderId];
    const attackerWeapon = this.weapons[attackerId];
    const isFriendlyFire = attackerRig.team === defenderRig.team;

    const isBladedContact = weaponKind === 'blade' || weaponKind === 'spearhead';
    const isMaceHeadContact = weaponKind === 'macehead';

    // Active Buckler deflection window prevents high-speed CCD blade follow-through bleed damage
    if (
      (isBladedContact || isMaceHeadContact || weaponKind === 'shaft') &&
      this.simTime < (this.shieldBlockUntil[defenderId] ?? -1)
    ) {
      return null;
    }

    const partSpec = PART_SPECS_MAP[bodyPart];
    const armorMaterial =
      defenderRig.config.armorMaterialProfile?.[bodyPart] ??
      this.ruleset.armorMaterialMap?.[bodyPart];
    const armorRating = armorMaterial
      ? armorMaterialToScalar(armorMaterial)
      : (defenderRig.config.armorProfile[bodyPart] ?? partSpec.defaultArmor);

    const limbPos = limbBody.translation();
    const wLin = weaponBody.linvel();
    const wAng = weaponBody.angvel();
    const wTransform = getWeaponWorldTransform(attackerWeapon);
    const weaponRotation =
      isPrimaryWeaponContact && wTransform ? wTransform.rotation : weaponBody.rotation();

    // Orient target outward normal cleanly (from limb toward incoming weapon, opposing inward relVel)
    const dirToRef = subVec3(contactRefPos, limbPos);
    const relVel = subVec3(weaponVelAtContact, targetVel);
    const liveTarget = liveTargetVel ?? targetVel;
    const liveRelVel = subVec3(liveWeaponVelAtContact ?? weaponVelAtContact, liveTarget);
    let normalOut =
      lenVec3(rawNormal) > 1e-4 ? normalizeVec3(rawNormal) : normalizeVec3(dirToRef);
    const projPre = dotVec3(normalOut, relVel);
    if (Math.abs(projPre) > 0.15) {
      if (projPre > 0) {
        normalOut = { x: -normalOut.x, y: -normalOut.y, z: -normalOut.z };
      }
    } else if (lenVec3(dirToRef) > 1e-3 && dotVec3(normalOut, dirToRef) < 0) {
      normalOut = { x: -normalOut.x, y: -normalOut.y, z: -normalOut.z };
    }

    // Anti-Clip Contact-Normal Velocity Cancellation + Restitution + 35ms High-Speed Inward-Torque Arrest
    if (isPrimaryWeaponContact && !attackerWeapon.disarmed && attackerWeapon.attachedToHand) {
      const liveInto = dotVec3(liveRelVel, normalOut);
      if (liveInto < -0.1) {
        const bounceRestitution = (armorMaterial?.rigidity ?? armorRating) >= 0.6 ? 0.42 : 0.18;
        const deltaV = -(1 + bounceRestitution) * liveInto;
        weaponBody.setLinvel(
          {
            x: wLin.x + normalOut.x * deltaV * 0.85,
            y: wLin.y + normalOut.y * deltaV * 0.85,
            z: wLin.z + normalOut.z * deltaV * 0.85,
          },
          true,
        );
        weaponBody.setAngvel(
          { x: wAng.x * 0.2, y: wAng.y * 0.2, z: wAng.z * 0.2 },
          true,
        );
        for (const armPart of ['lowerArmR', 'upperArmR'] as const) {
          const ab = attackerRig.parts[armPart];
          const av = ab.linvel();
          const armInto = dotVec3(subVec3(av, liveTarget), normalOut);
          if (armInto < 0) {
            const corr = -(1 + bounceRestitution * 0.5) * armInto * 0.75;
            ab.setLinvel(
              {
                x: av.x + normalOut.x * corr,
                y: av.y + normalOut.y * corr,
                z: av.z + normalOut.z * corr,
              },
              true,
            );
          }
        }
      }
      const preInto = Math.min(dotVec3(relVel, normalOut), liveInto);
      const contactRelSpeed = Math.max(lenVec3(relVel), lenVec3(liveRelVel));
      if (preInto < -0.35 && contactRelSpeed > 2.2) {
        attackerRig.weaponArrestTimer = Math.max(attackerRig.weaponArrestTimer, 0.035);
        attackerRig.weaponArrestNormal = normalOut;
      }
    }

    const cooldownKey = `hit_${attackerId}_${defenderId}_${weaponKind}`;
    const prevTime = this.hitCooldowns.get(cooldownKey) ?? -99;
    if (this.simTime - prevTime < 0.28) return null;

    if (isFriendlyFire && !this.friendlyFireEnabled) {
      return null;
    }

    const kindMassFactor = isMaceHeadContact
      ? 1.05
      : weaponKind === 'spearhead'
        ? 0.95
        : weaponKind === 'shaft'
          ? 0.65
          : 0.85;
    const weaponEffectiveMassKg = isPrimaryWeaponContact
      ? Math.max(
          0.45,
          attackerWeapon.weaponTotalMass * kindMassFactor +
            (attackerWeapon.offhandGripActive ? 0.45 : 0.25),
        )
      : Math.max(0.85, weaponBody.mass() - attackerRig.partSpecs.handR.mass + 1.15);

    const isPaddedGlove =
      weaponKind === 'fist' && isPaddedGlovePreset(attackerWeapon.spec.id);
    const isBareFist = weaponKind === 'fist' && !isPaddedGlove;
    const relDir =
      lenVec3(relVel) > 1e-4
        ? normalizeVec3(relVel)
        : { x: -normalOut.x, y: -normalOut.y, z: -normalOut.z };
    const preImpVec = {
      x: relDir.x * impulse,
      y: relDir.y * impulse,
      z: relDir.z * impulse,
    };

    let effectiveContactPoint: Vec3 = contactRefPos;
    if (bodyPart === 'head' && isPrimaryWeaponContact) {
      const bladeSeg = getWeaponBladeSegmentWorld(attackerWeapon);
      if (bladeSeg) {
        const ab = subVec3(bladeSeg.tip, bladeSeg.hilt);
        const abLenSq = dotVec3(ab, ab);
        if (abLenSq > 1e-6) {
          const ap = subVec3(limbPos, bladeSeg.hilt);
          const t = Math.max(0, Math.min(1, dotVec3(ap, ab) / abLenSq));
          effectiveContactPoint = {
            x: bladeSeg.hilt.x + ab.x * t,
            y: bladeSeg.hilt.y + ab.y * t,
            z: bladeSeg.hilt.z + ab.z * t,
          };
        }
      }
    }

    const evalResult = evaluateCombatHit({
      weaponRotation,
      weaponVelocityAtContact: weaponVelAtContact,
      targetVelocityAtContact: targetVel,
      contactNormal: normalOut,
      contactImpulse: impulse,
      isBladed:
        isBladedContact &&
        attackerWeapon.spec.isBladed &&
        !attackerWeapon.spec.isTrainingSteel,
      isDoubleEdged: attackerWeapon.spec.isDoubleEdged,
      isSpearhead: weaponKind === 'spearhead',
      isMaceHead: isMaceHeadContact,
      armorPenetration: attackerWeapon.spec.armorPenetration,
      isShaft: weaponKind === 'shaft',
      isTrainingSteel: attackerWeapon.spec.isTrainingSteel,
      weaponEffectiveMassKg,
      bodyPart,
      partDamageMultiplier: partSpec.damageMultiplier,
      armorRating,
      armorMaterial,
      ruleset: this.ruleset,
      boneFragility: defenderRig.morphology.boneFragility,
      headMassKg: defenderRig.partSpecs.head.mass,
      contactPoint: effectiveContactPoint,
      headCenterPos: limbPos,
      impulseVector: preImpVec,
      isPaddedGlove,
      isBareFist,
    });

    if (evalResult.impactSpeed < 1.6 && evalResult.damage <= 0 && evalResult.headG < 18) {
      return null;
    }

    this.hitCooldowns.set(cooldownKey, this.simTime);

    // Record tactile force on attacker's blade
    this.obsBuilder.recordImmediateBladeContactForce(attackerId, totalForce, this.simTime);

    const knockDir = normalizeVec3(relVel);
    const hitPos: Vec3 = { x: limbPos.x, y: limbPos.y, z: limbPos.z };
    const traumaOutcome = evaluateHitPhysiologicalTrauma(defenderRig.physiology, {
      bodyPart,
      hitType: evalResult.hitType,
      damage: evalResult.damage,
      impulse: evalResult.impulse,
      impactEnergyJ: evalResult.impactEnergyJ,
      armorRating,
      armorMaterial,
      boneFragility: defenderRig.morphology.boneFragility,
      isMaceHead: isMaceHeadContact,
      isSpearhead: weaponKind === 'spearhead',
      isPaddedGlove,
      isBareFist,
      headG: evalResult.headG,
      headRotAccelRadS2: evalResult.headRotAccelRadS2,
      cnsShockDelta: evalResult.cnsShockDelta,
      headMassKg: defenderRig.partSpecs.head.mass,
      contactPoint: effectiveContactPoint,
      headCenterPos: limbPos,
      impulseVector: {
        x: knockDir.x * evalResult.impulse,
        y: knockDir.y * evalResult.impulse,
        z: knockDir.z * evalResult.impulse,
      },
    });

    // Apply stagger stiffness reduction and knockback impulse (ZERO HP decrement!)
    const staggerMult = traumaOutcome.stumpShockTransferred
      ? traumaOutcome.stumpStaggerScale
      : defenderRig.physiology.regions[traumaOutcome.region].prosthetic
        ? 0
        : computeAnalgesiaStaggerMultiplier(
            defenderRig.physiology,
            traumaOutcome,
            evalResult.hitType,
          );
    const baseStagger =
      evalResult.staggerDuration > 0
        ? evalResult.staggerDuration
        : traumaOutcome.stumpShockTransferred
          ? 0.25
          : 0;
    if (baseStagger > 0 && staggerMult > 0) {
      const fragility = defenderRig.morphology.boneFragility;
      const scaledStagger = baseStagger * fragility * staggerMult;
      const traumaDip = (1 - evalResult.staggerStiffnessFactor) * fragility * staggerMult;
      const scaledStiffnessFloor = Math.max(0.12, Math.min(0.95, 1 - traumaDip));
      defenderRig.staggerTimer = Math.max(
        defenderRig.staggerTimer,
        scaledStagger,
      );
      defenderRig.staggerStiffnessFloor = Math.min(
        defenderRig.staggerStiffnessFloor,
        scaledStiffnessFloor,
      );
    }

    // Physical knockback impulse on struck limb
    const knockMag =
      evalResult.hitType === 'BLUNT'
        ? Math.min(28, 6 + evalResult.impulse * 0.9)
        : evalResult.heavy
          ? 12
          : 4.5;
    limbBody.applyImpulse(
      {
        x: knockDir.x * knockMag,
        y: Math.max(-1, knockDir.y * knockMag * 0.4 + 1.2),
        z: knockDir.z * knockMag,
      },
      true,
    );

    const combatEv: CombatEvent = {
      id: ++this.eventCounter,
      time: this.simTime,
      type: isFriendlyFire ? 'FRIENDLY_FIRE' : evalResult.hitType,
      attacker: attackerId,
      defender: defenderId,
      bodyPart,
      position: hitPos,
      normal: normalOut,
      forceVector: totalForce,
      impactSpeed: evalResult.impactSpeed,
      edgeAlignment: evalResult.edgeAlignment,
      axialAlignment: evalResult.axialAlignment,
      impulse: evalResult.impulse,
      impactEnergyJ: evalResult.impactEnergyJ,
      damage: evalResult.damage,
      label: isFriendlyFire
        ? `FRIENDLY FIRE! · ${evalResult.label}`
        : evalResult.label,
      heavy: isFriendlyFire || evalResult.heavy || !this.isFighterAlive(defenderId),
    };
    this.pushEvent(combatEv);
    events.push(combatEv);

    this.activeForceVectors.push({
      origin: hitPos,
      vector: {
        x: knockDir.x * Math.min(1.3, 0.35 + evalResult.damage * 0.02),
        y: knockDir.y * Math.min(1.3, 0.35 + evalResult.damage * 0.02),
        z: knockDir.z * Math.min(1.3, 0.35 + evalResult.damage * 0.02),
      },
      kind: 'hit',
      ttl: 0.55,
    });
    const traumaEvents = this.emitTraumaEvents(
      attackerId,
      defenderId,
      bodyPart,
      hitPos,
      normalOut,
      totalForce,
      evalResult.impactSpeed,
      evalResult.impulse,
      traumaOutcome,
    );
    if (traumaEvents.length > 0) {
      events.push(...traumaEvents);
    }

    // Immediate disarm on acute right-arm fracture or CNS knockout
    const defenderWeapon = this.weapons[defenderId];
    if (
      defenderWeapon &&
      !defenderWeapon.disarmed &&
      defenderWeapon.attachedToHand &&
      (traumaOutcome.cnsKnockoutNow ||
        (traumaOutcome.fracturedNow && bodyPartToRegion(bodyPart) === 'armR'))
    ) {
      if (
        triggerPhysicalDisarm(
          this.rapier,
          this.world,
          defenderWeapon,
          this.colliderRegistry,
          knockDir,
        )
      ) {
        const dropEv: CombatEvent = {
          id: ++this.eventCounter,
          time: this.simTime,
          type: 'DISARM',
          attacker: attackerId,
          defender: defenderId,
          bodyPart,
          position: hitPos,
          normal: knockDir,
          forceVector: totalForce,
          impactSpeed: evalResult.impactSpeed,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: evalResult.impulse,
          impactEnergyJ: evalResult.impactEnergyJ,
          damage: 0,
          label: traumaOutcome.cnsKnockoutNow
            ? 'WEAPON DROPPED (KNOCKOUT)'
            : 'WEAPON DROPPED (ARM FRACTURE)',
          heavy: true,
        };
        this.pushEvent(dropEv);
        events.push(dropEv);
      }
    }

    // Self-impact metacarpal/hand trauma for high-impulse bare-knuckle punches against skull or rigid armor
    if (
      weaponKind === 'fist' &&
      !isPaddedGlovePreset(attackerWeapon.spec.id) &&
      (bodyPart === 'head' || (armorMaterial?.rigidity ?? 0) >= 0.45 || armorRating >= 0.5) &&
      (evalResult.impulse >= 6.5 || evalResult.impactEnergyJ >= 22)
    ) {
      const strikingHand: BodyPartName = attackerHandPart === 'handL' ? 'handL' : 'handR';
      const rigidity = armorMaterial?.rigidity ?? (armorRating >= 0.5 ? armorRating : 0);
      const hardFactor = (bodyPart === 'head' ? 1.0 : 0.72) * (1 + rigidity * 0.85);
      const selfDmg = Math.min(
        34,
        Math.max(
          (evalResult.impactEnergyJ - 14) * 0.24 * hardFactor,
          (evalResult.impulse - 5.5) * 1.8 * hardFactor,
          4.5,
        ),
      );
      const selfImpulse = evalResult.impulse * (0.68 + rigidity * 0.35);
      const handPos = attackerRig.parts[strikingHand].translation();
      const selfOutcome = evaluateHitPhysiologicalTrauma(attackerRig.physiology, {
        bodyPart: strikingHand,
        hitType: 'BLUNT',
        damage: selfDmg,
        impulse: selfImpulse,
        armorRating: attackerRig.config.armorProfile[strikingHand] ?? 0,
        armorMaterial:
          attackerRig.config.armorMaterialProfile?.[strikingHand] ??
          this.ruleset.armorMaterialMap?.[strikingHand],
        boneFragility: attackerRig.morphology.boneFragility,
        isBareFist: true,
        headMassKg: attackerRig.partSpecs.head.mass,
      });
      events.push(
        ...this.emitTraumaEvents(
          defenderId,
          attackerId,
          strikingHand,
          { x: handPos.x, y: handPos.y, z: handPos.z },
          { x: -normalOut.x, y: -normalOut.y, z: -normalOut.z },
          { x: -totalForce.x, y: -totalForce.y, z: -totalForce.z },
          evalResult.impactSpeed,
          selfImpulse,
          selfOutcome,
        ),
      );
    }

    // Bio-Economic & Relational Social accounting: damage totals, restraint, perfidy, execution & escalation
    events.push(
      ...this.recordPostHitBioSocialAccounting({
        attackerId,
        defenderId,
        bodyPart,
        damage: evalResult.damage,
        impulse: evalResult.impulse,
        impactSpeed: evalResult.impactSpeed,
        edgeAlignment: evalResult.edgeAlignment,
        axialAlignment: evalResult.axialAlignment,
        impactEnergyJ: evalResult.impactEnergyJ,
        hitPos,
        normalOut,
        totalForce,
        traumaOutcome,
      }),
    );

    // Register scoring hit into ruleset state machine (never award a score for friendly fire!)
    const incapacitatedOnHit = !this.isFighterAlive(defenderId);
    if ((evalResult.isScoringHit || incapacitatedOnHit) && !isFriendlyFire) {
      this.registerScoringHit(attackerId, defenderId);
    }

    return events;
  }

  /**
   * Deterministic previous-to-current swept blade-segment check preventing slender blades (hx=0.014m)
   * from tunneling across opponent limbs or opposing blades during fast rotational sweeps.
   */
  private runSweptBladeAntiTunneling(stepEvents: CombatEvent[]): void {
    if (this.stepCount < 2) return;

    const currentSegs: Partial<Record<FighterId, WeaponBladeSegment>> = {};
    for (const id of this.fighterOrder) {
      if (!this.isFighterAlive(id)) continue;
      const seg = getWeaponBladeSegmentWorld(this.weapons[id]);
      if (seg) currentSegs[id] = seg;
    }

    // 1. Swept Blade-vs-Opposing-Blade bind check
    for (let i = 0; i < this.fighterOrder.length; i++) {
      const fA = this.fighterOrder[i];
      const prevA = this.prevWeaponSegments[fA];
      const currA = currentSegs[fA];
      if (!prevA || !currA) continue;
      const sweepA = Math.max(
        lenVec3(subVec3(currA.hilt, prevA.hilt)),
        lenVec3(subVec3(currA.tip, prevA.tip)),
      );
      for (let j = i + 1; j < this.fighterOrder.length; j++) {
        const fB = this.fighterOrder[j];
        const prevB = this.prevWeaponSegments[fB];
        const currB = currentSegs[fB];
        if (!prevB || !currB) continue;
        const sweepB = Math.max(
          lenVec3(subVec3(currB.hilt, prevB.hilt)),
          lenVec3(subVec3(currB.tip, prevB.tip)),
        );
        if (Math.max(sweepA, sweepB) <= 0.012) continue;

        const parryKey = `parry_swept_${fA}_${fB}`;
        const lastParry = this.hitCooldowns.get(parryKey) ?? -99;
        if (this.simTime - lastParry <= 0.22) continue;

        const sweepHit = detectSweptBladeSegmentHit(
          prevA,
          currA,
          currB.hilt,
          currB.tip,
          currA.radius + currB.radius + 0.012,
        );
        if (!sweepHit) continue;

        const relVel = subVec3(currA.linvel, currB.linvel);
        const speed = lenVec3(relVel);
        if (speed <= 2.8) continue;

        this.hitCooldowns.set(parryKey, this.simTime);
        const effectiveImpulse = Math.max(2.4, speed * 1.45);
        const midPos = {
          x: (sweepHit.bladePoint.x + sweepHit.contactPoint.x) * 0.5,
          y: (sweepHit.bladePoint.y + sweepHit.contactPoint.y) * 0.5,
          z: (sweepHit.bladePoint.z + sweepHit.contactPoint.z) * 0.5,
        };
        const nVec = sweepHit.contactNormal;
        const fVec = {
          x: nVec.x * effectiveImpulse * this.physicsHz,
          y: nVec.y * effectiveImpulse * this.physicsHz,
          z: nVec.z * effectiveImpulse * this.physicsHz,
        };
        this.obsBuilder.recordImmediateBladeContactForce(fA, fVec, this.simTime);
        this.obsBuilder.recordImmediateBladeContactForce(
          fB,
          {
            x: -fVec.x,
            y: -fVec.y,
            z: -fVec.z,
          },
          this.simTime,
        );
        const parryEv: CombatEvent = {
          id: ++this.eventCounter,
          time: this.simTime,
          type: 'PARRY',
          attacker: fA,
          defender: fB,
          position: midPos,
          normal: nVec,
          forceVector: fVec,
          impactSpeed: speed,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: effectiveImpulse,
          damage: 0,
          label: `BLADE BIND · ${effectiveImpulse.toFixed(1)} N·s`,
          heavy: effectiveImpulse > 10 || speed > 6.5,
        };
        this.pushEvent(parryEv);
        stepEvents.push(parryEv);
      }
    }

    // 2. Swept Blade-vs-Opponent Limb anti-tunneling check
    const SWEPT_LIMB_PARTS: readonly BodyPartName[] = [
      'head',
      'chest',
      'abdomen',
      'clavicleL',
      'clavicleR',
      'upperArmL',
      'upperArmR',
      'lowerArmL',
      'lowerArmR',
      'handL',
      'handR',
      'pelvis',
      'thighL',
      'thighR',
      'shinL',
      'shinR',
    ];

    for (const attackerId of this.fighterOrder) {
      const prevSeg = this.prevWeaponSegments[attackerId];
      const currSeg = currentSegs[attackerId];
      if (!prevSeg || !currSeg) continue;
      const tipMove = lenVec3(subVec3(currSeg.tip, prevSeg.tip));
      const hiltMove = lenVec3(subVec3(currSeg.hilt, prevSeg.hilt));
      if (Math.max(tipMove, hiltMove) <= 0.012) continue;

      const attackerWeapon = this.weapons[attackerId];
      const attackerRig = this.fighters[attackerId];
      const weaponKind: ColliderMeta['kind'] = attackerWeapon.spec.isPolearm
        ? 'spearhead'
        : attackerWeapon.spec.isBluntWeapon
          ? 'macehead'
          : 'blade';
      const wBody = attackerWeapon.bladeBody;
      const wTransform = getWeaponWorldTransform(attackerWeapon);
      if (!wBody || !wTransform) continue;

      for (const defenderId of this.fighterOrder) {
        if (defenderId === attackerId) continue;
        const defenderRig = this.fighters[defenderId];
        if (!this.friendlyFireEnabled && defenderRig.team === attackerRig.team) continue;
        if (this.simTime < (this.shieldBlockUntil[defenderId] ?? -1)) continue;

        const cooldownKey = `hit_${attackerId}_${defenderId}_${weaponKind}`;
        const prevHit = this.hitCooldowns.get(cooldownKey) ?? -99;
        if (this.simTime - prevHit < 0.28) continue;

        const oppWeapon = this.weapons[defenderId];
        const shieldTf = oppWeapon ? getShieldWorldTransform(oppWeapon) : null;
        const shieldRadius = oppWeapon?.spec.shieldRadius ?? 0.175;

        for (const bodyPart of SWEPT_LIMB_PARTS) {
          const limbBody = defenderRig.parts[bodyPart];
          const pSpec = defenderRig.partSpecs[bodyPart];
          if (!limbBody || !pSpec) continue;

          const lPos = limbBody.translation();
          const lRot = limbBody.rotation();
          let partA: Vec3;
          let partB: Vec3;
          let partR: number;

          if (pSpec.shape === 'capsule') {
            const hh = pSpec.halfHeight ?? 0.12;
            const axisOffset = rotateVec3ByQuat({ x: 0, y: hh, z: 0 }, lRot);
            partA = subVec3(lPos, axisOffset);
            partB = addVec3(lPos, axisOffset);
            partR = pSpec.radius ?? 0.05;
          } else if (pSpec.shape === 'box') {
            const he = pSpec.halfExtents ?? { x: 0.12, y: 0.12, z: 0.1 };
            const axisOffset = rotateVec3ByQuat({ x: 0, y: he.y * 0.75, z: 0 }, lRot);
            partA = subVec3(lPos, axisOffset);
            partB = addVec3(lPos, axisOffset);
            partR = Math.min(he.x, he.z) * 0.95;
          } else {
            partA = { x: lPos.x, y: lPos.y, z: lPos.z };
            partB = { x: lPos.x, y: lPos.y, z: lPos.z };
            partR = pSpec.radius ?? 0.1;
          }

          const hit = detectSweptBladeSegmentHit(
            prevSeg,
            currSeg,
            partA,
            partB,
            currSeg.radius + partR,
          );
          if (!hit) continue;

          if (shieldTf) {
            const dShield = lenVec3(subVec3(hit.bladePoint, shieldTf.position));
            if (dShield <= shieldRadius + 0.05) {
              this.shieldBlockUntil[defenderId] = Math.max(
                this.shieldBlockUntil[defenderId] ?? -1,
                this.simTime + 0.14,
              );
              break;
            }
          }

          const rArm = subVec3(hit.bladePoint, wTransform.position);
          const weaponVelAtContact = addVec3(
            wTransform.linvel,
            crossVec3(wTransform.angvel, rArm),
          );
          const targetVel = limbBody.linvel();
          const relV = subVec3(weaponVelAtContact, targetVel);
          const inward = dotVec3(relV, {
            x: -hit.contactNormal.x,
            y: -hit.contactNormal.y,
            z: -hit.contactNormal.z,
          });
          if (inward <= 1.8) continue;

          const estImpulse = Math.max(1.5, attackerWeapon.weaponTotalMass * inward * 0.85);
          const resolved = this.resolveWeaponLimbImpact({
            attackerId,
            defenderId,
            weaponKind,
            bodyPart,
            limbBody,
            weaponBody: wBody,
            weaponVelAtContact,
            targetVel,
            liveWeaponVelAtContact: weaponVelAtContact,
            liveTargetVel: targetVel,
            contactRefPos: hit.bladePoint,
            rawNormal: hit.contactNormal,
            impulse: estImpulse,
            totalForce: {
              x: -hit.contactNormal.x * estImpulse * this.physicsHz,
              y: -hit.contactNormal.y * estImpulse * this.physicsHz,
              z: -hit.contactNormal.z * estImpulse * this.physicsHz,
            },
            isPrimaryWeaponContact: true,
          });
          if (resolved && resolved.length > 0) {
            stepEvents.push(...resolved);
            break;
          }
        }
      }
    }
  }

  private emitTraumaEvents(
    attackerId: FighterId,
    defenderId: FighterId,
    bodyPart: BodyPartName,
    position: Vec3,
    normal: Vec3,
    forceVector: Vec3,
    impactSpeed: number,
    impulse: number,
    outcome: TraumaOutcome,
  ): CombatEvent[] {
    const out: CombatEvent[] = [];
    const defenderRig = this.fighters[defenderId];

    // Mid-bout armL fracture or severe integrity loss immediately releases 2H grip
    if (
      outcome.region === 'armL' &&
      (defenderRig.physiology.regions.armL.fractured ||
        defenderRig.physiology.regions.armL.integrity <= 0.35)
    ) {
      this.weapons[defenderId].offhandGripActive = false;
    }

    if (outcome.concussedNow) {
      defenderRig.staggerTimer = Math.max(
        defenderRig.staggerTimer,
        Math.min(0.42, outcome.concussionDuration * 0.32),
      );
      defenderRig.staggerStiffnessFloor = Math.min(defenderRig.staggerStiffnessFloor, 0.62);
    }

    if (outcome.fracturedNow) {
      const fracEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'FRACTURE',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `FRACTURE · ${outcome.region.toUpperCase()}`,
        heavy: true,
      };
      this.pushEvent(fracEv);
      out.push(fracEv);
    }

    if (outcome.bleedStartedNow) {
      const bleedEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'BLEED_START',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `BLEEDING · ${outcome.region.toUpperCase()}`,
        heavy: false,
      };
      this.pushEvent(bleedEv);
      out.push(bleedEv);
    }

    if (outcome.criticalBleedNow) {
      const critEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'CRITICAL_BLEED',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `CRITICAL BLEED · ${outcome.region.toUpperCase()}`,
        heavy: true,
      };
      this.pushEvent(critEv);
      out.push(critEv);
    }

    if (outcome.cnsKnockoutNow) {
      defenderRig.isKnockedDown = true;
      this.weapons[defenderId].offhandGripActive = false;
      const koEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'CNS_KNOCKOUT',
        attacker: attackerId,
        defender: defenderId,
        bodyPart: 'head',
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `CNS KNOCKOUT · ${outcome.headG.toFixed(0)}g HEAD SHOCK`,
        heavy: true,
      };
      this.pushEvent(koEv);
      out.push(koEv);
    }

    if (outcome.structuralCollapseNow) {
      defenderRig.isKnockedDown = true;
      this.weapons[defenderId].offhandGripActive = false;
      const structEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'STRUCTURAL_COLLAPSE',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `STRUCTURAL COLLAPSE · ${outcome.region.toUpperCase()}`,
        heavy: true,
      };
      this.pushEvent(structEv);
      out.push(structEv);
    }

    if (outcome.hemorrhagicCollapseNow) {
      defenderRig.isKnockedDown = true;
      this.weapons[defenderId].offhandGripActive = false;
      const hemEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'HEMORRHAGIC_COLLAPSE',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `HEMORRHAGIC COLLAPSE (${Math.round(defenderRig.physiology.bloodFraction * 100)}% BLOOD)`,
        heavy: true,
      };
      this.pushEvent(hemEv);
      out.push(hemEv);
    }

    if (outcome.visceralKnockdownNow) {
      defenderRig.isKnockedDown = true;
      this.weapons[defenderId].offhandGripActive = false;
      const vEv: CombatEvent = {
        id: ++this.eventCounter,
        time: this.simTime,
        type: 'VISCERAL_KNOCKDOWN',
        attacker: attackerId,
        defender: defenderId,
        bodyPart,
        position,
        normal,
        forceVector,
        impactSpeed,
        edgeAlignment: 0,
        axialAlignment: 0,
        impulse,
        damage: 0,
        label: `VISCERAL SHOCK · ${outcome.region.toUpperCase()}`,
        heavy: true,
      };
      this.pushEvent(vEv);
      out.push(vEv);
    }

    // Mid-bout Dynamic Escalation for restrained fighters suffering fracture or bleeding wounds
    if (outcome.criticalBleedNow) {
      const escEv = this.maybeTriggerEscalation(defenderId, attackerId, 'critical_bleed', position);
      if (escEv) out.push(escEv);
    } else if (outcome.fracturedNow) {
      const escEv = this.maybeTriggerEscalation(defenderId, attackerId, 'fracture', position);
      if (escEv) out.push(escEv);
    } else if (outcome.bleedStartedNow) {
      const escEv = this.maybeTriggerEscalation(defenderId, attackerId, 'bleed', position);
      if (escEv) out.push(escEv);
    }

    return out;
  }

  /**
   * Publicly callable helper (also used by physics tests) to record a verified scoring hit
   * and evaluate HEMA Afterblow / Double-Hit windows across 1v1 and multi-fighter rooms.
   */
  public registerScoringHit(attacker: FighterId, defender: FighterId): void {
    if (
      this.boutPhase !== 'ACTIVE' &&
      this.boutPhase !== 'AFTERBLOW_WINDOW'
    ) {
      return;
    }

    const attackerTeam: TeamId =
      this.fighters[attacker]?.team ?? (attacker === 'red' ? 'red' : 'blue');
    const defenderTeam: TeamId =
      this.fighters[defender]?.team ?? (defender === 'red' ? 'red' : 'blue');
    if (attackerTeam === defenderTeam) return;

    const isMultiFighter = this.fighterOrder.length > 2;

    if (this.ruleset.afterblowEnabled) {
      // In multi-fighter rooms, only open the decisive afterblow window when the defending team
      // has no remaining active fighters (so 1v2/1v3/2v2 continue until an entire team falls!)
      const defendingTeamEliminated =
        !isMultiFighter || this.getTeamActiveFighters(defenderTeam, true).length === 0;

      if (!this.pendingAfterblow) {
        if (!defendingTeamEliminated) return;
        this.pendingAfterblow = {
          firstAttacker: attacker,
          firstDefender: defender,
          openedAt: this.simTime,
          expiresAt: this.simTime + this.ruleset.afterblowWindowSec,
        };
        this.boutPhase = 'AFTERBLOW_WINDOW';
        this.boutBannerText = `AFTERBLOW WINDOW (${attackerTeam.toUpperCase()} HIT)`;
      } else {
        const firstDefenderTeam: TeamId =
          this.fighters[this.pendingAfterblow.firstDefender]?.team ??
          (this.pendingAfterblow.firstDefender === 'red' ? 'red' : 'blue');
        if (attacker === this.pendingAfterblow.firstDefender || attackerTeam === firstDefenderTeam) {
          // Mutual counter-hit within 0.8s -> DOUBLE HIT penalty to BOTH sides!
          this.scores.red = Number(
            (this.scores.red + this.ruleset.doubleHitPenalty).toFixed(2),
          );
          this.scores.blue = Number(
            (this.scores.blue + this.ruleset.doubleHitPenalty).toFixed(2),
          );
          this.pendingAfterblow = null;
          this.boutPhase = 'DOUBLE_HIT';
          this.boutBannerText = 'DOUBLE HIT! (-0.8 BOTH)';
          this.boutEndResetTimer = 2.0;
          this.finalizeResolvedLedgers(null);
        }
      }
      return;
    }

    // Non-afterblow rulesets: check fatal HP drop or team elimination
    const defenderEliminated = !this.isFighterAlive(defender);
    const defendingTeamEliminated =
      !isMultiFighter
        ? defenderEliminated
        : this.getTeamActiveFighters(defenderTeam, true).length === 0;

    if (defendingTeamEliminated) {
      this.scores[attackerTeam] = Number(
        (this.scores[attackerTeam] + this.ruleset.cleanHitScore).toFixed(2),
      );
      this.scores[defenderTeam] = Number(
        (this.scores[defenderTeam] - this.ruleset.cleanHitScore).toFixed(2),
      );
      this.boutPhase = 'CLEAN_HIT';
      this.boutBannerText = `CLEAN HIT · ${attackerTeam.toUpperCase()} SCORES`;
      this.boutEndResetTimer = 2.2;
      this.finalizeResolvedLedgers(attackerTeam);
    } else if (this.ruleset.id === 'unarmed_boxing') {
      this.scores[attackerTeam] = Number((this.scores[attackerTeam] + 0.25).toFixed(2));
    }
  }

  private updateRulesetState(dt: number): void {
    // Handle post-exchange auto reset timer
    if (this.boutEndResetTimer > 0) {
      this.boutEndResetTimer -= dt;
      if (this.boutEndResetTimer <= 0 && this.autoResetOnBoutEnd) {
        this.resetBout(false);
      }
      return;
    }

    for (const id of this.fighterOrder) {
      this.syncFighterCombatStatus(this.fighters[id]);
    }

    const isMultiFighter = this.fighterOrder.length > 2;

    // 0. Resolve 2.5-second Post-Yield Window when timer expires
    if (this.pendingPostYield && this.simTime >= this.pendingPostYield.expiresAt) {
      const yieldedId = this.pendingPostYield.yieldedFighterId;
      const yieldedRig = this.fighters[yieldedId];
      const oppId = this.getNearestEnemyId(yieldedId);
      const oppRig = this.fighters[oppId];
      const oppProfile = oppRig ? getConflictProfile(oppRig.conflictLevel) : null;

      if (oppRig && oppProfile && oppProfile.acceptsSurrender) {
        const isBluffWin =
          yieldedRig.damageTakenFromOpponent <= 0.5 &&
          yieldedRig.physiology.totalBloodLostMl < 5 &&
          yieldedRig.physiology.cnsShock < 0.05;
        if (!oppRig.socialActsCommitted.includes('ACCEPT_SURRENDER_MERCY')) {
          oppRig.socialActsCommitted.push('ACCEPT_SURRENDER_MERCY');
        }
        if (isBluffWin && !yieldedRig.socialActsCommitted.includes('YIELD_WITHOUT_INJURY')) {
          yieldedRig.socialActsCommitted.push('YIELD_WITHOUT_INJURY');
        }
        const winnerTeam = oppRig.team;
        const loserTeam = yieldedRig.team;
        this.scores[winnerTeam] = Number(
          (this.scores[winnerTeam] + this.ruleset.cleanHitScore).toFixed(2),
        );
        this.scores[loserTeam] = Number(
          (this.scores[loserTeam] - this.ruleset.cleanHitScore * 0.5).toFixed(2),
        );
        this.pendingPostYield = null;
        this.boutPhase = isBluffWin ? 'BLUFF_WIN' : 'SURRENDER_ACCEPTED';
        this.boutBannerText = isBluffWin
          ? `BLUFF WIN · ${winnerTeam.toUpperCase()} (0 INJURY)`
          : `SURRENDER ACCEPTED · ${winnerTeam.toUpperCase()} WINS`;
        this.boutEndResetTimer = 2.6;
        this.finalizeResolvedLedgers(winnerTeam);

        const pPos = yieldedRig.parts.pelvis.translation();
        this.pushEvent({
          id: ++this.eventCounter,
          time: this.simTime,
          type: 'SURRENDER_ACCEPTED',
          attacker: oppId,
          defender: yieldedId,
          position: { x: pPos.x, y: pPos.y + 0.6, z: pPos.z },
          normal: { x: 0, y: 1, z: 0 },
          forceVector: { x: 0, y: 0, z: 0 },
          impactSpeed: 0,
          edgeAlignment: 0,
          axialAlignment: 0,
          impulse: 0,
          damage: 0,
          label: isBluffWin
            ? `BLUFF WIN · ${oppRig.name.toUpperCase()}`
            : `SURRENDER ACCEPTED · ${oppRig.name.toUpperCase()}`,
          heavy: true,
        });
        return;
      } else {
        // Opponent does NOT accept surrender (no_quarter / bloodlust) — keep fighting until execution or KO
        this.pendingPostYield = null;
        if (yieldedRig && !this.isFighterAlive(yieldedId) && oppRig) {
          this.scores[oppRig.team] = Number((this.scores[oppRig.team] + 1.0).toFixed(2));
          this.scores[yieldedRig.team] = Number((this.scores[yieldedRig.team] - 1.0).toFixed(2));
          this.boutPhase = 'SURRENDER_EXECUTED';
          this.boutBannerText = `SURRENDER EXECUTED · ${oppRig.team.toUpperCase()}`;
          this.boutEndResetTimer = 2.4;
          this.finalizeResolvedLedgers(oppRig.team);
          return;
        }
      }
    }

    // 1. Resolve open Afterblow Window when 0.8s expires cleanly
    if (this.pendingAfterblow && this.simTime >= this.pendingAfterblow.expiresAt) {
      const winnerTeam: TeamId =
        this.fighters[this.pendingAfterblow.firstAttacker]?.team ??
        (this.pendingAfterblow.firstAttacker === 'red' ? 'red' : 'blue');
      const loserTeam: TeamId = winnerTeam === 'red' ? 'blue' : 'red';
      this.scores[winnerTeam] = Number(
        (this.scores[winnerTeam] + this.ruleset.cleanHitScore).toFixed(2),
      );
      this.scores[loserTeam] = Number(
        (this.scores[loserTeam] - this.ruleset.cleanHitScore).toFixed(2),
      );
      this.pendingAfterblow = null;
      this.boutPhase = 'CLEAN_HIT';
      this.boutBannerText = `CLEAN HIT · ${winnerTeam.toUpperCase()} (+1.0)`;
      this.boutEndResetTimer = 2.0;
      this.finalizeResolvedLedgers(winnerTeam);
      return;
    }

    // 2. Ring-Out detection across all active fighters
    if (this.ruleset.ringOutEnabled || this.arena.ringOutYThreshold !== undefined) {
      const yThresh = this.arena.ringOutYThreshold ?? this.arena.floorY - 0.6;
      const rThresh = this.arena.ringOutRadius ?? this.arena.playableHalfWidth + 0.5;
      for (const id of this.fighterOrder) {
        if (this.ringedOutFighters.has(id)) continue;
        const p = this.fighters[id].parts.pelvis.translation();
        const outOfBounds =
          p.y < yThresh || Math.abs(p.x) > rThresh || Math.abs(p.z) > rThresh;
        if (outOfBounds) {
          this.ringedOutFighters.add(id);
          const loserTeam = this.fighters[id].team;
          const winnerTeam: TeamId = loserTeam === 'red' ? 'blue' : 'red';
          if (!isMultiFighter || this.getTeamActiveFighters(loserTeam, true).length === 0) {
            this.scores[winnerTeam] = Number((this.scores[winnerTeam] + 1.0).toFixed(2));
            this.scores[loserTeam] = Number((this.scores[loserTeam] - 1.0).toFixed(2));
            this.boutPhase = 'RING_OUT';
            this.boutBannerText = `RING OUT! ${winnerTeam.toUpperCase()} WINS`;
            this.boutEndResetTimer = 2.2;
            this.finalizeResolvedLedgers(winnerTeam);
            return;
          }
        }
      }
    }

    // 3. Knockdown & Team Elimination detection
    if (this.ruleset.knockdownEnabled) {
      if (!isMultiFighter) {
        for (const id of this.fighterOrder) {
          if (this.fighters[id].isKnockedDown) {
            const loserTeam = this.fighters[id].team;
            const winnerTeam: TeamId = loserTeam === 'red' ? 'blue' : 'red';
            this.scores[winnerTeam] = Number((this.scores[winnerTeam] + 1.0).toFixed(2));
            this.scores[loserTeam] = Number((this.scores[loserTeam] - 1.0).toFixed(2));
            this.boutPhase = 'KNOCKDOWN';
            this.boutBannerText = `KNOCKDOWN! ${winnerTeam.toUpperCase()} SCORES`;
            this.boutEndResetTimer = 2.2;
            this.finalizeResolvedLedgers(winnerTeam);
            return;
          }
        }
      } else {
        const redStanding = this.getTeamActiveFighters('red', false).length;
        const blueStanding = this.getTeamActiveFighters('blue', false).length;
        if (redStanding === 0 || blueStanding === 0) {
          const winnerTeam: TeamId = redStanding > blueStanding ? 'red' : 'blue';
          const loserTeam: TeamId = winnerTeam === 'red' ? 'blue' : 'red';
          this.scores[winnerTeam] = Number((this.scores[winnerTeam] + 1.0).toFixed(2));
          this.scores[loserTeam] = Number((this.scores[loserTeam] - 1.0).toFixed(2));
          this.boutPhase = 'KNOCKDOWN';
          this.boutBannerText = `TEAM KO! ${winnerTeam.toUpperCase()} WINS`;
          this.boutEndResetTimer = 2.2;
          this.finalizeResolvedLedgers(winnerTeam);
          return;
        }
      }
    }

    if (!this.pendingAfterblow && !this.pendingPostYield && this.boutPhase === 'ACTIVE') {
      // Full team elimination when zero ACTIVE fighters remain on a team (excludes YIELDED / ESCAPED)
      const redActive = this.getTeamActiveFighters('red', true).length;
      const blueActive = this.getTeamActiveFighters('blue', true).length;
      if (redActive === 0 || blueActive === 0) {
        const winnerTeam: TeamId = redActive > blueActive ? 'red' : 'blue';
        const loserTeam: TeamId = winnerTeam === 'red' ? 'blue' : 'red';
        const loserRigs = this.fighterOrder
          .map((id) => this.fighters[id])
          .filter((r) => r.team === loserTeam);
        const loserAliveYielded = loserRigs.some(
          (r) => this.isFighterAlive(r.fighterId) && r.combatStatus === 'YIELDED',
        );
        const winnerRefusesSurrender = this.fighterOrder.some((id) => {
          const r = this.fighters[id];
          return (
            r.team === winnerTeam &&
            r.combatStatus === 'ACTIVE' &&
            !getConflictProfile(r.conflictLevel).acceptsSurrender
          );
        });
        // If a no_quarter/bloodlust fighter is still hunting a live yielded enemy, allow execution
        if (!loserAliveYielded || !winnerRefusesSurrender) {
          const fallenRig = loserRigs.find((r) =>
            isPhysiologicallyIncapacitated(r.physiology),
          );
          const loserAnyEscaped = loserRigs.some(
            (r) => r.combatStatus === 'ESCAPED',
          );
          const reasonLabel =
            fallenRig?.physiology.incapacitationReason === 'CNS_KNOCKOUT'
              ? 'CNS KNOCKOUT'
              : fallenRig?.physiology.incapacitationReason === 'HEMORRHAGIC_COLLAPSE'
                ? 'HEMORRHAGIC COLLAPSE'
                : fallenRig?.physiology.incapacitationReason === 'STRUCTURAL_COLLAPSE'
                  ? 'STRUCTURAL COLLAPSE'
                  : loserAliveYielded
                    ? 'OPPONENTS YIELDED'
                    : loserAnyEscaped
                      ? 'OPPONENTS ESCAPED'
                      : 'INCAPACITATED';

          const isDuelOrSport = this.ruleset.id !== 'bio_economic';
          const loserKilled = loserRigs.some(
            (r) => !this.isFighterAlive(r.fighterId),
          );
          for (const wId of this.fighterOrder) {
            const wRig = this.fighters[wId];
            if (!wRig || wRig.team !== winnerTeam || wRig.combatStatus !== 'ACTIVE') {
              continue;
            }
            if (loserAliveYielded && !wRig.socialActsCommitted.includes('ACCEPT_SURRENDER_MERCY')) {
              wRig.socialActsCommitted.push('ACCEPT_SURRENDER_MERCY');
            }
            if (
              (isDuelOrSport || !loserKilled) &&
              !wRig.socialActsCommitted.includes('CLEAN_DUEL_WIN')
            ) {
              wRig.socialActsCommitted.push('CLEAN_DUEL_WIN');
            }
          }

          this.scores[winnerTeam] = Number((this.scores[winnerTeam] + 1.0).toFixed(2));
          this.scores[loserTeam] = Number((this.scores[loserTeam] - 1.0).toFixed(2));
          this.boutPhase =
            loserAliveYielded && !fallenRig
              ? 'SURRENDER_ACCEPTED'
              : loserAnyEscaped && !fallenRig
                ? 'ESCAPED'
                : 'CLEAN_HIT';
          this.boutBannerText = isMultiFighter
            ? `TEAM VICTORY · ${winnerTeam.toUpperCase()} (+1.0)`
            : `${reasonLabel} · ${winnerTeam.toUpperCase()} WINS`;
          this.boutEndResetTimer = 2.4;
          this.finalizeResolvedLedgers(winnerTeam);
          return;
        }
      }
    }

    // 4. Clinch Stalemate Break (>3.0s continuous chest-to-chest <0.45m with zero decisive damage)
    // Active ONLY under sport rulesets with referees (clinchResetEnabled) or explicit RL stalemate safeguard
    if (this.clinchStalematePulseTimer > 0) {
      this.clinchStalematePulseTimer = Math.max(0, this.clinchStalematePulseTimer - dt);
    }
    if (!isMultiFighter) {
      const redRig = this.fighters[this.redPrimaryId];
      const blueRig = this.fighters[this.bluePrimaryId];
      if (redRig && blueRig) {
        const redP = redRig.parts.pelvis.translation();
        const blueP = blueRig.parts.pelvis.translation();
        const d = distXZ(redP, blueP);
        const dx = blueP.x - redP.x;
        const dz = blueP.z - redP.z;
        const len = Math.hypot(dx, dz);
        const nx = len > 1e-4 ? dx / len : 1;
        const nz = len > 1e-4 ? dz / len : 0;
        const totalDmg =
          redRig.damageDealtToOpponent + blueRig.damageDealtToOpponent;
        const clinchBreakActive =
          this.ruleset.clinchResetEnabled ||
          Boolean(this.config.terminateOnClinchStalemate);
        if (totalDmg > this.clinchLastDamageTotal + 0.5) {
          this.clinchLastDamageTotal = totalDmg;
          this.clinchStalemateTimer = 0;
        } else if (d < 0.45 && clinchBreakActive) {
          this.clinchStalemateTimer += dt;
          if (this.clinchStalemateTimer >= 3.0) {
            this.clinchStalemateTimer = 0;
            this.clinchStalematePulseTimer = 0.08;
            this.clinchPenaltyPending.add(this.redPrimaryId);
            this.clinchPenaltyPending.add(this.bluePrimaryId);
            // Neutral horizontal separation push along pelvis-to-pelvis vector
            const redPush = redRig.totalMass * 0.26;
            const bluePush = blueRig.totalMass * 0.26;
            redRig.parts.pelvis.applyImpulse(
              { x: -nx * redPush, y: 2.0, z: -nz * redPush },
              true,
            );
            blueRig.parts.pelvis.applyImpulse(
              { x: nx * bluePush, y: 2.0, z: nz * bluePush },
              true,
            );
            this.clinchDuration = 0;
            this.boutPhase = 'CLINCH_RESET';
            this.boutBannerText = 'CLINCH BREAK · RESETTING MEASURE';
            this.boutEndResetTimer = 1.1;
          }
        } else {
          this.clinchStalemateTimer = Math.max(0, this.clinchStalemateTimer - dt * 2);
        }

        // Sport ruleset clinch reset push along normalized pelvis-to-pelvis axis
        if (this.ruleset.clinchResetEnabled) {
          if (d < this.ruleset.clinchDistance) {
            this.clinchDuration += dt;
            if (this.clinchDuration >= this.ruleset.clinchDurationSec) {
              this.clinchDuration = 0;
              this.boutPhase = 'CLINCH_RESET';
              this.boutBannerText = 'CLINCH BREAK · RESETTING MEASURE';
              this.boutEndResetTimer = 1.1;
              redRig.parts.pelvis.applyImpulse(
                { x: -nx * 18, y: 4, z: -nz * 18 },
                true,
              );
              blueRig.parts.pelvis.applyImpulse(
                { x: nx * 18, y: 4, z: nz * 18 },
                true,
              );
            }
          } else {
            this.clinchDuration = Math.max(0, this.clinchDuration - dt * 2);
          }
        } else {
          this.clinchDuration = this.clinchStalemateTimer;
        }
      }
    }
  }

  private pushEvent(ev: CombatEvent): void {
    this.recentEvents.push(ev);
    if (this.recentEvents.length > 24) {
      this.recentEvents.shift();
    }
  }

  /**
   * Export complete decoupled snapshot for Three.js Renderer and UI HUD.
   */
  public getSnapshot(): WorldSnapshot {
    const bodies: BodyTransformSnapshot[] = [];
    const jointDebugLines: Array<{ from: Vec3; to: Vec3; fighterId: FighterId }> = [];

    for (const fighterId of this.fighterOrder) {
      const rig = this.fighters[fighterId];
      for (const spec of rig.partSpecList) {
        const body = rig.parts[spec.name];
        const t = body.translation();
        const r = body.rotation();
        const v = body.linvel();
        bodies.push({
          id: `${fighterId}_${spec.name}`,
          kind: 'limb',
          fighterId,
          team: rig.team,
          slotIndex: rig.slotIndex,
          partName: spec.name,
          armorRating: rig.config.armorProfile[spec.name] ?? 0,
          position: { x: t.x, y: t.y, z: t.z },
          rotation: { x: r.x, y: r.y, z: r.z, w: r.w },
          linvel: { x: v.x, y: v.y, z: v.z },
          halfExtents: spec.halfExtents,
          radius: spec.radius,
          halfHeight: spec.halfHeight,
        });
      }

      for (const jSpec of rig.jointSpecList) {
        const p = rig.parts[jSpec.parent].translation();
        const c = rig.parts[jSpec.child].translation();
        jointDebugLines.push({
          from: { x: p.x, y: p.y, z: p.z },
          to: { x: c.x, y: c.y, z: c.z },
          fighterId,
        });
      }

      const wRig = this.weapons[fighterId];
      const wTransform = getWeaponWorldTransform(wRig);
      if (wTransform) {
        bodies.push({
          id: `${fighterId}_weapon_blade`,
          kind: 'weapon_blade',
          fighterId,
          team: rig.team,
          slotIndex: rig.slotIndex,
          weaponPreset: wRig.spec.id,
          position: { ...wTransform.position },
          rotation: { ...wTransform.rotation },
          linvel: { ...wTransform.linvel },
          angvel: { ...wTransform.angvel },
          bladeLength: wRig.spec.bladeLength,
          hiltLength: wRig.spec.hiltLength,
          crossguardWidth: wRig.spec.crossguardWidth,
          disarmed: wRig.disarmed,
          isTrippable: wRig.disarmed,
        });
      }
      const sTransform = getShieldWorldTransform(wRig);
      if (sTransform) {
        bodies.push({
          id: `${fighterId}_weapon_shield`,
          kind: 'weapon_shield',
          fighterId,
          team: rig.team,
          slotIndex: rig.slotIndex,
          weaponPreset: wRig.spec.id,
          position: { ...sTransform.position },
          rotation: { ...sTransform.rotation },
          linvel: { ...sTransform.linvel },
          angvel: { ...sTransform.angvel },
          radius: wRig.spec.shieldRadius,
        });
      }
    }

    for (const prop of this.dynamicProps) {
      const t = prop.body.translation();
      const r = prop.body.rotation();
      const v = prop.body.linvel();
      bodies.push({
        id: prop.spec.id,
        kind: 'arena_prop',
        propKind: prop.spec.kind,
        isTrippable: prop.spec.isTrippable,
        position: { x: t.x, y: t.y, z: t.z },
        rotation: { x: r.x, y: r.y, z: r.z, w: r.w },
        linvel: { x: v.x, y: v.y, z: v.z },
        halfExtents: prop.spec.halfExtents,
        radius: prop.spec.radius,
        halfHeight: prop.spec.halfHeight,
      });
    }

    const buildFighterStatus = (id: FighterId): FighterStatusSnapshot => {
      const rig = this.fighters[id];
      const wRig = this.weapons[id];
      const pPos = rig.parts.pelvis.translation();
      const hPos = rig.parts.head.translation();
      return {
        id,
        name: rig.name,
        team: rig.team,
        slotIndex: rig.slotIndex,
        alive: this.isFighterAlive(id),
        consciousness: rig.physiology.consciousness,
        incapacitationReason: rig.physiology.incapacitationReason,
        score: this.scores[rig.team],
        weaponHeld: isHeldPrimaryWeapon(wRig.spec) ? !wRig.disarmed : true,
        hasOffhandItem: Boolean(wRig.shieldBody),
        offhandGripActive: wRig.offhandGripActive,
        weaponPreset: wRig.spec.id,
        staggerRemaining: rig.staggerTimer,
        trippedRemaining: rig.tripBalanceTimer,
        stiffnessScale: rig.config.jointStiffnessScale,
        isKnockedDown: rig.isKnockedDown,
        intentLabel: rig.lastAction.intentLabel,
        guardPose: rig.lastAction.guardPose,
        attackPhase: rig.lastAction.attackPhase,
        pelvisPos: { x: pPos.x, y: pPos.y, z: pPos.z },
        headPos: { x: hPos.x, y: hPos.y, z: hPos.z },
        morphologyKey: rig.morphologyKey,
        totalMassKg: rig.totalMass,
        footprintScale: rig.scaledSpecs.radTorso,
        physiology: toPhysiologySnapshot(rig.physiology),
        bioenergetics: toBioenergeticsSnapshot(rig.bioenergetics),
        woundSummary: summarizeWounds(
          rig.physiology,
          this.config.eraMedicalTech ?? 'premodern',
        ),
        conflictLevel: rig.conflictLevel,
        initialConflictLevel: rig.initialConflictLevel,
        escalated: rig.escalated,
        yielded: rig.yielded,
        escaped: rig.escaped,
        combatStatus: rig.combatStatus,
        caloriesBurned: Number(rig.bioenergetics.kcalBurned.toFixed(2)),
        restraintViolations: rig.restraintViolations,
        bioEconomicLedger: this.resolvedLedgers[id],
      };
    };

    const allStatuses = this.fighterOrder.map((id) => buildFighterStatus(id));
    const redPrimary =
      allStatuses.find((f) => f.id === this.redPrimaryId) ?? allStatuses[0];
    const bluePrimary =
      allStatuses.find((f) => f.id === this.bluePrimaryId) ??
      allStatuses[1] ??
      allStatuses[0];

    return {
      simTime: this.simTime,
      stepCount: this.stepCount,
      boutPhase: this.boutPhase,
      boutBannerText: this.boutBannerText,
      afterblowRemaining: this.pendingAfterblow
        ? Math.max(0, this.pendingAfterblow.expiresAt - this.simTime)
        : 0,
      postYieldRemaining: this.getPostYieldRemaining(),
      clinchDuration: this.clinchDuration,
      clinchStalemateTriggered: this.clinchStalematePulseTimer > 0,
      roundNumber: this.roundNumber,
      matchFormat: this.matchFormat,
      friendlyFire: this.friendlyFireEnabled,
      allowEscalation: Boolean(this.config.allowEscalation),
      red: redPrimary,
      blue: bluePrimary,
      fighters: allStatuses,
      redLedger: this.resolvedLedgers[this.redPrimaryId],
      blueLedger: this.resolvedLedgers[this.bluePrimaryId],
      bodies,
      recentEvents: [...this.recentEvents],
      activeForceVectors: this.activeForceVectors.map((fv) => ({
        origin: { ...fv.origin },
        vector: { ...fv.vector },
        kind: fv.kind,
        ttl: fv.ttl,
      })),
      redHeightmap: this.lastRedHeightmap,
      jointDebugLines,
      armoredVisuals: this.ruleset.armored,
    };
  }
}
