// Strict headless simulation interfaces (zero Three.js or DOM imports)

import type {
  BioEconomicLedger,
  BioEconomicOutcome,
  ConflictLevelId,
  ConflictLevelSelection,
  ConflictProfile,
} from './bioEconomics';
import type {
  BioenergeticsObservation,
  BioenergeticsSnapshot,
} from './bioenergetics';
import type { MorphologyProfile } from './morphology';
import type {
  EraMedicalTech,
  GripMode,
  IncapacitationReason,
  InitialPhysiologyConfig,
  PhysiologyObservation,
  PhysiologySnapshot,
  WoundSummary,
} from './physiology';
import type {
  CommunityId,
  EncounterWitness,
  FighterSocialProfile,
  NormativeCode,
  SocialActType,
  SocialFalloutResult,
  TestimonyPacket,
} from './socialModel';
export type {
  BioEconomicLedger,
  BioEconomicOutcome,
  ConflictChannelWeights,
  ConflictLevelId,
  ConflictLevelSelection,
  ConflictProfile,
} from './bioEconomics';
export type {
  BioenergeticsFatigueModifiers,
  BioenergeticsObservation,
  BioenergeticsSnapshot,
  BioenergeticsState,
} from './bioenergetics';
export type { MorphologyMetrics, MorphologyPresetId, MorphologyProfile } from './morphology';
export type {
  AnatomicalCondition,
  AnatomicalRegion,
  EraMedicalTech,
  GripMode,
  IncapacitationReason,
  InitialPhysiologyConfig,
  PhysiologyObservation,
  PhysiologySnapshot,
  WoundSummary,
} from './physiology';
export type {
  CommunityId,
  EncounterWitness,
  FighterSocialProfile,
  NormativeCode,
  SocialActType,
  SocialFalloutResult,
  TestimonyPacket,
};

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

export type TeamId = 'red' | 'blue';
export type FighterId = 'red' | 'blue' | 'red_2' | 'blue_2' | 'blue_3' | (string & {});
export type MatchFormat = '1v1' | '1v2' | '1v3' | '2v2';
export type CombatStatus =
  | 'ACTIVE'
  | 'YIELDED'
  | 'ESCAPED'
  | 'INCAPACITATED'
  | 'RINGED_OUT';

export interface FighterSpawnSpec {
  id: FighterId;
  name?: string;
  team: TeamId;
  loadout: WeaponPresetId;
  morphology?: MorphologyProfile;
  initialPhysiology?: InitialPhysiologyConfig;
  gripMode?: GripMode;
  spawnOffset?: Vec3;
  /** Per-fighter Bio-Economic conflict level (or 'hidden_random' sampled per bout) */
  conflictLevel?: ConflictLevelSelection;
  /** Optional per-fighter override for mid-bout dynamic escalation on fracture/bleed */
  allowEscalation?: boolean;
  /** Optional relational community & internalized normative code profile */
  socialProfile?: FighterSocialProfile;
}

export type BodyPartName =
  | 'pelvis'
  | 'abdomen'
  | 'chest'
  | 'clavicleL'
  | 'clavicleR'
  | 'head'
  | 'upperArmL'
  | 'lowerArmL'
  | 'handL'
  | 'upperArmR'
  | 'lowerArmR'
  | 'handR'
  | 'thighL'
  | 'shinL'
  | 'footL'
  | 'thighR'
  | 'shinR'
  | 'footR';

export type JointName =
  | 'spine'
  | 'thoracicSpine'
  | 'clavicleL'
  | 'clavicleR'
  | 'neck'
  | 'shoulderL'
  | 'elbowL'
  | 'wristL'
  | 'shoulderR'
  | 'elbowR'
  | 'wristR'
  | 'hipL'
  | 'kneeL'
  | 'ankleL'
  | 'hipR'
  | 'kneeR'
  | 'ankleR';

export type WeaponPresetId =
  | 'arming_sword'
  | 'longsword'
  | 'federschwert'
  | 'spear'
  | 'sword_buckler'
  | 'mace'
  | 'unarmed'
  | 'unarmed_bare'
  | 'boxing_gloves';

export type ArmorPresetId =
  | 'unarmored'
  | 'gambeson'
  | 'mail'
  | 'half_plate'
  | 'full_plate';

export interface ArmorMaterialProfile {
  cutResist: number;
  thrustResist: number;
  bluntResist: number;
  paddingFactor: number;
  rigidity: number;
}

export type ArmorMaterialMap = Record<BodyPartName, ArmorMaterialProfile>;

export type RulesetId =
  | 'hema_blossfechten'
  | 'hema_tournament'
  | 'earnest_duel'
  | 'hema_harnischfechten'
  | 'unarmed_boxing'
  | 'ring_out'
  | 'bio_economic';

export type ArenaId =
  | 'flat_duel'
  | 'pillars_obstacles'
  | 'elevated_ring'
  | 'interactive_props'
  | 'courtyard_ambush';

export type GuardPoseId =
  | 'vom_tag'
  | 'pflug'
  | 'alber'
  | 'ochs'
  | 'boxing_high'
  | 'parry_high';

export type ManualManeuverId =
  | 'overhead_cut'
  | 'thrust'
  | 'flat_slap'
  | 'high_force_shove'
  | 'parry_bind';

export interface BodyPartSpec {
  name: BodyPartName;
  mass: number;
  shape: 'capsule' | 'box' | 'sphere';
  halfHeight?: number;
  radius?: number;
  halfExtents?: Vec3;
  offsetFromPelvis: Vec3;
  damageMultiplier: number;
  defaultArmor: number;
}

export interface BodyConfig {
  height: number;
  totalMass: number;
  jointStiffnessScale: number;
  jointDampingScale: number;
  armorProfile: Partial<Record<BodyPartName, number>>;
  armorMaterialProfile?: Partial<Record<BodyPartName, ArmorMaterialProfile>>;
}

export interface WeaponSpec {
  id: WeaponPresetId;
  label: string;
  mass: number;
  bladeLength: number;
  bladeWidth: number;
  bladeThickness: number;
  hiltLength: number;
  crossguardWidth: number;
  centerOfMassY: number;
  isBladed: boolean;
  isDoubleEdged?: boolean;
  isTrainingSteel?: boolean;
  isPaddedGlove?: boolean;
  isBluntWeapon?: boolean;
  armorPenetration?: number;
  isTwoHanded: boolean;
  isPolearm?: boolean;
  shaftLength?: number;
  spearheadLength?: number;
  offhandAnchorY?: number;
  /** Explicit local off-hand grip point in weapon frame for 2-bone analytical left-arm IK */
  offhandGripOffset?: Vec3;
  hasShield: boolean;
  shieldRadius?: number;
  shieldMass?: number;
  shieldArmorRating?: number;
  optimalRange: number;
}

export interface EquipmentConfig {
  preset: WeaponPresetId;
  disarmThreshold: number;
}

export interface ArenaStaticBox {
  id: string;
  kind: 'floor' | 'pillar' | 'step' | 'platform' | 'platform_base' | 'wall';
  position: Vec3;
  halfExtents: Vec3;
  friction: number;
  restitution: number;
}

export interface ArenaDynamicProp {
  id: string;
  kind: 'crate' | 'barrel' | 'table' | 'cobblestone';
  position: Vec3;
  halfExtents: Vec3;
  radius?: number;
  halfHeight?: number;
  mass: number;
  friction: number;
  restitution: number;
  /** Low ankle-height obstacles that trigger physical stumbles when struck by a fast-moving foot */
  isTrippable?: boolean;
}

export interface ArenaConfig {
  id: ArenaId;
  name: string;
  description: string;
  floorY: number;
  playableHalfWidth: number;
  playableHalfDepth: number;
  ringOutYThreshold?: number;
  ringOutRadius?: number;
  spawnDistance: number;
  staticBoxes: ArenaStaticBox[];
  dynamicProps: ArenaDynamicProp[];
  escapeExits?: Array<{ id: string; position: Vec3; width: number }>;
}

export type BoutPhase =
  | 'ACTIVE'
  | 'AFTERBLOW_WINDOW'
  | 'CLEAN_HIT'
  | 'DOUBLE_HIT'
  | 'KNOCKDOWN'
  | 'RING_OUT'
  | 'CLINCH_RESET'
  | 'YIELDED'
  | 'SURRENDER_ACCEPTED'
  | 'BLUFF_WIN'
  | 'SURRENDER_EXECUTED'
  | 'ESCAPED';

export interface Ruleset {
  id: RulesetId;
  name: string;
  shortName: string;
  description: string;
  defaultArena: ArenaId;
  defaultLoadout: WeaponPresetId;
  forceUnarmed: boolean;
  armored: boolean;
  armorPreset?: ArmorPresetId;
  armorMaterialMap?: ArmorMaterialMap;
  armorMap: Partial<Record<BodyPartName, number>>;
  isSportRuleset: boolean;
  afterblowEnabled: boolean;
  afterblowWindowSec: number;
  cleanHitScore: number;
  doubleHitPenalty: number;
  knockdownEnabled: boolean;
  ringOutEnabled: boolean;
  clinchResetEnabled: boolean;
  clinchDistance: number;
  clinchDurationSec: number;
  upperBodyOnly: boolean;
}

export type HitType =
  | 'CUT'
  | 'THRUST'
  | 'BLUNT'
  | 'FLAT_SLAP'
  | 'ARMOR_DEFLECT'
  | 'PARRY'
  | 'DISARM'
  | 'FRACTURE'
  | 'BLEED_START'
  | 'CRITICAL_BLEED'
  | 'HEMORRHAGIC_COLLAPSE'
  | 'CNS_KNOCKOUT'
  | 'STRUCTURAL_COLLAPSE'
  | 'VISCERAL_KNOCKDOWN'
  | 'FRIENDLY_FIRE'
  | 'TRIPPED'
  | 'ESCALATION'
  | 'YIELD'
  | 'SURRENDER_ACCEPTED'
  | 'SURRENDER_EXECUTED'
  | 'RESTRAINT_VIOLATION'
  | 'PERFIDY'
  | 'ESCAPED';

export interface CombatEvent {
  id: number;
  time: number;
  type: HitType;
  attacker: FighterId;
  defender: FighterId;
  bodyPart?: BodyPartName;
  position: Vec3;
  normal: Vec3;
  forceVector: Vec3;
  impactSpeed: number;
  edgeAlignment: number;
  axialAlignment: number;
  impulse: number;
  /** Physical effective impact energy in Joules (E_k) */
  impactEnergyJ?: number;
  /** Physical impact trauma severity (NEVER subtracted from an HP pool!) */
  damage: number;
  label: string;
  heavy: boolean;
}

export interface JointTarget {
  eulerXYZ: Vec3;
  stiffness?: number;
  damping?: number;
}

export interface Action {
  moveVelocityXZ: Vec3;
  facingYaw: number;
  pelvisHeightOffset: number;
  torsoLeanPitch: number;
  torsoTwistYaw: number;
  torsoLateralBend?: number;
  jointTargets: Partial<Record<JointName, JointTarget>>;
  wristPitch?: number;
  wristRoll?: number;
  /** 22nd RL action output (YIELD_ACTION_INDEX = 21): ReLU(tanh(raw)) in [0, 1] — sustained > 0.72 for 0.45s triggers physical YIELD */
  yieldIntent?: number;
  /** Optional internal death-risk estimate [0, 1] for cognitive escalation */
  vDeathEstimate?: number;
  intentLabel: string;
  isAttacking: boolean;
  attackPhase: 'idle' | 'windup' | 'active' | 'recovery';
  guardPose: GuardPoseId;
}

export interface AudioPresenceCue {
  /** Normalized bearing sin/cos in heading-local XZ plane toward loudest unseen sound */
  bearingSin: number;
  bearingCos: number;
  /** Normalized distance in [0, 1] (0 = adjacent, 1 = >= 10m / silent) */
  distNorm: number;
  /** Auditory intensity in [0, 1] (0 = silent / clearly visible, >0 = brisk motion or clash behind/occluded) */
  intensity: number;
}

export interface OpponentArmorSummary {
  headPlate: number;
  chestPlate: number;
  abdomenPlate: number;
  limbPlate: number;
  hasShield: boolean;
}

export interface ObservableSocialCues {
  witnessCountNorm: number;
  expectedExternalSanctionScale: number;
  expectedHonorPressure: number;
  internalConscienceWeight: number;
}

export interface ProprioObservation {
  pelvisPos: Vec3;
  pelvisVel: Vec3;
  pelvisQuat: Quat;
  torsoUpY: number;
  facingYaw: number;
  /** Read-only derived consciousness in [0, 1] from bloodFraction & cnsShock (ZERO HP!) */
  consciousness: number;
  staggerRemaining: number;
  stiffnessScale: number;
  weaponHeld: boolean;
  hasPrimaryWeapon: boolean;
  hasOffhandItem: boolean;
  weaponPos: Vec3 | null;
  weaponVel: Vec3 | null;
  weaponAxisWorld?: Vec3 | null;
  weaponEdgeNormalWorld?: Vec3 | null;
  bladeContactForce: Vec3;
  bladeContactMagnitude: number;
  jointAngles: Partial<Record<JointName, Vec3>>;
  groundedFeet: number;
  /** Normalized self morphology cues for RL 2.0 proprioceptive awareness */
  morphology?: {
    heightScale: number;
    armLengthScale: number;
    legLengthScale: number;
    torsoBulk: number;
    massRatio: number;
    vo2Max: number;
    reactionDelayMs: number;
    metabolicCostRate: number;
  };
  /** Live zero-delay localized physiology cues (limb integrity, bloodFraction, bleed, CNS shock, stress) */
  physiology?: PhysiologyObservation;
  /** Live zero-delay thermodynamic bioenergetics cues (ATP-PCr, acidosis, METs, effective VO2) */
  bioenergetics?: BioenergeticsObservation;
}

export interface CoPlayerObservation {
  id: FighterId;
  team: TeamId;
  isAlly: boolean;
  alive: boolean;
  staggered: boolean;
  /** Head-gaze visual visibility & occlusion flags (false when outside +/-100 deg cone or behind wall/pillar) */
  isVisible: boolean;
  visibility: number;
  gazeAngleRad: number;
  /** Heading-local relative pelvis position (m) */
  relPos: Vec3;
  /** Heading-local relative horizontal velocity [vx, vz] (m/s) */
  relVelXZ: [number, number];
  /** Alignment dot between co-player facing forward vector and vector toward self */
  facingDot: number;
  /** Heading-local relative weapon tip position (m) */
  weaponTipRel: Vec3;
  /** Minimum anatomical integrity across co-player's 9 body regions (0..1) */
  integrityMin: number;
  /** Co-player reach scale (heightScale * armLengthScale) */
  reachRatio: number;
  /** World-space pelvis pos for scripted tactical flanking */
  worldPelvisPos: Vec3;
  /** Normalized 14D attention token: [relX, relY, relZ, relVx, relVz, facingDot, tipX, tipY, tipZ, isAlly, alive, staggered, integrityMin, reachRatio] */
  token14: number[];
}

export interface EntityObservation {
  opponentPelvisPos: Vec3;
  opponentPelvisVel: Vec3;
  opponentTorsoPos: Vec3;
  opponentHeadPos: Vec3;
  opponentWeaponPos: Vec3 | null;
  opponentWeaponVel: Vec3 | null;
  opponentWeaponTipPos: Vec3 | null;
  opponentWeaponTipVel: Vec3 | null;
  opponentVisible: boolean;
  opponentVisibility: number;
  opponentGazeAngleRad: number;
  opponentAlive: boolean;
  opponentYielded: boolean;
  opponentHasWeapon: boolean;
  opponentArmorSummary?: OpponentArmorSummary;
  audioPresence?: AudioPresenceCue;
  /** Relative opponent biomechanical scale cues (delayed visual perception) */
  opponentMorphology?: {
    heightScale: number;
    armLengthScale: number;
    massRatio: number;
  };
  nearbyProps: Array<{ id: string; kind: string; pos: Vec3; vel: Vec3; isTrippable?: boolean }>;
  /** Up to 3 other active fighters (allies and enemies) for order-invariant multi-entity attention */
  coPlayers?: CoPlayerObservation[];
  /** Heading-local [relX, relZ, dist] to nearest trippable debris or disarmed weapon on the floor */
  nearestTrippable?: [number, number, number];
}

export interface HeightmapObservation {
  origin: Vec3;
  yaw: number;
  gridSize: number;
  cellSpacing: number;
  heights: number[];
}

export interface Observation {
  fighterId: FighterId;
  team?: TeamId;
  timestamp: number;
  visualDelayMs: number;
  proprio: ProprioObservation;
  terrainHeightmap: HeightmapObservation;
  entities: EntityObservation;
  /** Delayed visual multi-entity tokens (mirrors entities.coPlayers) */
  coPlayers?: CoPlayerObservation[];
  /** Heading-local [relX, relZ, dist] to nearest trippable hazard (mirrors entities.nearestTrippable) */
  nearestTrippable?: [number, number, number];
  /** 8 egocentric normalized obstacle clearance rays every 45 deg around heading [0..1] */
  obstacleRays8?: number[];
  /** Heading-local [dirX, dirZ, distNorm] bearing to nearest escape exit or perimeter edge */
  escapeExitBearing?: [number, number, number];
  /** Strictly observable social/witness framing cues (never opponent hidden conflict level) */
  socialCues?: ObservableSocialCues;
  weaponPreset: WeaponPresetId;
  rulesetId: RulesetId;
  arenaBounds: { halfWidth: number; halfDepth: number; floorY: number };
  /** Own active 5-channel bio-economic conflict weights [wPrize, wInjury, wDeath, wEnergy, wRestraint] (opponent's conflict level is strictly hidden!) */
  ownConflictWeights?: [number, number, number, number, number];
  /** Own physical yield status (true once weapon dropped & submissive posture entered) */
  selfYielded?: boolean;
  /** Visually delayed observable opponent yield status (matches entities.opponentYielded) */
  oppYielded?: boolean;
}

export interface AgentController {
  readonly name: string;
  reset(): void;
  decide(obs: Observation, dt: number): Action;
}

export type PhysicsProfileId = 'visual_high' | 'train_fast';

export interface SimConfig {
  rulesetId: RulesetId;
  arenaId: ArenaId;
  redLoadout: WeaponPresetId;
  blueLoadout: WeaponPresetId;
  /** Optional per-fighter biomechanical morphology profiles (defaults to standard_human) */
  redMorphology?: MorphologyProfile;
  blueMorphology?: MorphologyProfile;
  /** Optional grip overrides ('auto' = strength-adaptive 2H vs 1H) */
  redGripMode?: GripMode;
  blueGripMode?: GripMode;
  /** Optional pre-existing campaign wounds / pathologies applied on spawn & reset */
  redInitialPhysiology?: InitialPhysiologyConfig;
  blueInitialPhysiology?: InitialPhysiologyConfig;
  /** Optional explicit 2–4 fighter roster (overrides redLoadout/blueLoadout defaults when provided) */
  fighters?: FighterSpawnSpec[];
  /** Multi-fighter formation preset (default '1v1') */
  matchFormat?: MatchFormat;
  /** Enable full physical friendly-fire damage/trauma/disarms between teammates (default true in multi-fighter rooms) */
  friendlyFire?: boolean;
  /** Per-side Bio-Economic conflict level (or 'hidden_random') */
  redConflictLevel?: ConflictLevelSelection;
  blueConflictLevel?: ConflictLevelSelection;
  /** Allow restrained fighters (social_fight, submission, passive_compliance) to escalate mid-bout on fracture/bleed/lethal hit */
  allowEscalation?: boolean;
  jointStiffnessScale: number;
  disarmThreshold: number;
  observationLatencyMs: number;
  seed: number;
  /** Optional physics substep rate in Hz (default 240 for headless RL/tests; 360 for live interactive rendering) */
  physicsHz?: number;
  /** Physics fidelity profile: 'visual_high' (360Hz, 12 solver iters) vs 'train_fast' (240Hz, 6 solver iters) */
  physicsProfile?: PhysicsProfileId;
  /** Optional fast-training flag: terminate bout on >3s zero-damage clinch stalemate */
  terminateOnClinchStalemate?: boolean;
  floorFrictionOverride?: number;
  weaponMassScale?: number;
  /** Whether fighters begin warmed up (~35% VO2 kinetics) vs cold ambush (1 MET); defaults true */
  warmedUp?: boolean;
  /** Medical care era for post-bout sepsis & mortality estimation; defaults 'premodern' */
  eraMedicalTech?: EraMedicalTech;
  /** Optional witness list for relational testimony & social norm enforcement */
  witnesses?: EncounterWitness[];
  /** Decoupled explicit economic/dominance stake value overriding conflict profile default */
  stakeValue?: number;
  /** Optional relational social profiles for Red & Blue fighters */
  redSocialProfile?: FighterSocialProfile;
  blueSocialProfile?: FighterSocialProfile;
  /** Optional cognitive vDeath risk threshold in [0, 1] enabling subjective threat escalation */
  cognitiveEscalationThreshold?: number;
}

export interface BodyTransformSnapshot {
  id: string;
  kind:
    | 'limb'
    | 'weapon_blade'
    | 'weapon_shield'
    | 'arena_static'
    | 'arena_prop';
  fighterId?: FighterId;
  team?: TeamId;
  slotIndex?: number;
  partName?: BodyPartName;
  weaponPreset?: WeaponPresetId;
  propKind?: 'crate' | 'barrel' | 'table' | 'cobblestone';
  isTrippable?: boolean;
  armorRating?: number;
  position: Vec3;
  rotation: Quat;
  linvel: Vec3;
  angvel?: Vec3;
  halfExtents?: Vec3;
  radius?: number;
  halfHeight?: number;
  bladeLength?: number;
  hiltLength?: number;
  crossguardWidth?: number;
  disarmed?: boolean;
}

export interface FighterStatusSnapshot {
  id: FighterId;
  name?: string;
  team?: TeamId;
  slotIndex?: number;
  alive?: boolean;
  /** Read-only derived fighting consciousness in [0, 1] from bloodFraction & cnsShock (ZERO HP!) */
  consciousness: number;
  /** Active physiological incapacitation pillar ('NONE' | 'HEMORRHAGIC_COLLAPSE' | 'CNS_KNOCKOUT' | 'STRUCTURAL_COLLAPSE') */
  incapacitationReason?: IncapacitationReason;
  score: number;
  weaponHeld: boolean;
  hasOffhandItem?: boolean;
  offhandGripActive?: boolean;
  weaponPreset: WeaponPresetId;
  staggerRemaining: number;
  trippedRemaining?: number;
  stiffnessScale: number;
  isKnockedDown: boolean;
  intentLabel: string;
  guardPose: GuardPoseId;
  attackPhase: 'idle' | 'windup' | 'active' | 'recovery';
  pelvisPos: Vec3;
  headPos: Vec3;
  /** Geometry signature of fighter morphology so 3D renderer rebuilds meshes 1:1 on change */
  morphologyKey?: string;
  /** Total scaled mass (kg) for HUD/telemetry */
  totalMassKg?: number;
  /** Scale factor for shadow & proportion cues */
  footprintScale?: number;
  /** Live localized anatomy, blood volume (mL), bleed, CNS G-force & adrenaline snapshot for UI & RL */
  physiology?: PhysiologySnapshot;
  /** Live thermodynamic bioenergetics snapshot (Watts, METs, VO2 max, ATP-PCr, EPOC oxygen debt, kcal) */
  bioenergetics?: BioenergeticsSnapshot;
  /** Post-bout structured wound summary for persistent campaign days */
  woundSummary?: WoundSummary;
  /** Active Bio-Economic conflict level for this fighter */
  conflictLevel?: ConflictLevelId;
  /** Initial Bio-Economic conflict level before any mid-bout escalation */
  initialConflictLevel?: ConflictLevelId;
  /** True if fighter escalated conflict level mid-bout */
  escalated?: boolean;
  /** Explicit lifecycle status of the fighter ('ACTIVE' | 'YIELDED' | 'ESCAPED' | 'INCAPACITATED' | 'RINGED_OUT') */
  combatStatus?: CombatStatus;
  /** True once fighter physically yielded (dropped weapon & entered defensive cover) */
  yielded?: boolean;
  /** True if fighter crossed disengagement perimeter cleanly */
  escaped?: boolean;
  /** Cumulative metabolic calories burned this bout (kcal) */
  caloriesBurned?: number;
  /** Count of restraint violations (e.g., striking a yielded foe under lethal/social_fight) */
  restraintViolations?: number;
  /** End-of-bout (or live projected) Bio-Economic Accounting Ledger */
  bioEconomicLedger?: BioEconomicLedger;
}

export interface WorldSnapshot {
  simTime: number;
  stepCount: number;
  boutPhase: BoutPhase;
  boutBannerText: string;
  afterblowRemaining: number;
  /** Remaining seconds in the 2.5s post-yield surrender resolution window */
  postYieldRemaining?: number;
  clinchDuration: number;
  clinchStalemateTriggered?: boolean;
  roundNumber: number;
  matchFormat?: MatchFormat;
  friendlyFire?: boolean;
  allowEscalation?: boolean;
  red: FighterStatusSnapshot;
  blue: FighterStatusSnapshot;
  /** Complete ordered list of all active fighters (2–4) */
  fighters?: FighterStatusSnapshot[];
  /** Post-bout Bio-Economic ledgers for primary Red & Blue fighters when bout resolves */
  redLedger?: BioEconomicLedger;
  blueLedger?: BioEconomicLedger;
  bodies: BodyTransformSnapshot[];
  recentEvents: CombatEvent[];
  activeForceVectors: Array<{
    origin: Vec3;
    vector: Vec3;
    kind: 'parry' | 'hit' | 'disarm';
    ttl: number;
  }>;
  redHeightmap: HeightmapObservation | null;
  jointDebugLines: Array<{ from: Vec3; to: Vec3; fighterId: FighterId }>;
  armoredVisuals: boolean;
}
