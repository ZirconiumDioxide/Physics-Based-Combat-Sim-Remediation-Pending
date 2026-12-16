// Milestone 4.6: 4 Serializable Time-Loop Encounter Blueprints
// Supports optional CharacterProfile overrides loaded from CombatStorage or public/brains/
// 100% headless TypeScript (zero React/DOM/Three.js imports)

import { cloneMorphology, MORPHOLOGY_PRESETS } from '../sim/morphology';
import type { FighterId, FighterSpawnSpec, SimConfig } from '../sim/types';
import type {
  EncounterCharacterOverrides,
  EncounterConfig,
  EncounterFighterBlueprint,
  EncounterId,
  ResolvedEncounterSim,
  TimelinePlan,
} from './types';

function buildMorphology(bp: EncounterFighterBlueprint) {
  const base = cloneMorphology(
    MORPHOLOGY_PRESETS[bp.morphologyPreset]?.profile ??
      MORPHOLOGY_PRESETS.standard_human.profile,
  );
  if (!bp.morphologyOverrides) return base;
  return {
    ...base,
    ...bp.morphologyOverrides,
  };
}

export const ENCOUNTERS: Record<EncounterId, EncounterConfig> = {
  tavern_misunderstanding: {
    id: 'tavern_misunderstanding',
    title: 'Tavern Misunderstanding',
    subtitle: '1v2 · Courtyard Ambush · Friendly Fire ON',
    description:
      'Outnumbered in a cobblestone courtyard: a heavy brawler wants to rough you up while a long-limbed enforcer refuses surrender. Bait friendly fire or force a trip.',
    matchFormat: '1v2',
    arenaId: 'courtyard_ambush',
    rulesetId: 'bio_economic',
    friendlyFire: true,
    allowEscalation: true,
    maxDuration: 7.5,
    defaultSeed: 42,
    defaultPhysicsProfile: 'train_fast',
    protagonistId: 'red',
    fighters: [
      {
        id: 'red',
        name: 'Protagonist',
        team: 'red',
        role: 'protagonist',
        loadout: 'arming_sword',
        morphologyPreset: 'standard_human',
        morphologyOverrides: {
          reactionDelayMs: 175,
          vo2Max: 53,
        },
        conflictLevel: 'lethal',
        allowEscalation: true,
        scriptedSeedOffset: 101,
      },
      {
        id: 'blue',
        name: 'Bran the Brawler',
        team: 'blue',
        role: 'enemy',
        loadout: 'mace',
        morphologyPreset: 'stocky_brawler',
        conflictLevel: 'social_fight',
        allowEscalation: true,
        scriptedSeedOffset: 202,
      },
      {
        id: 'blue_2',
        name: 'Vane the Enforcer',
        team: 'blue',
        role: 'enemy',
        loadout: 'longsword',
        morphologyPreset: 'tall_outfighter',
        conflictLevel: 'no_quarter',
        allowEscalation: true,
        scriptedSeedOffset: 303,
      },
    ],
  },

  protect_the_witness: {
    id: 'protect_the_witness',
    title: 'Protect the Witness',
    subtitle: '2v2 · Stone Pillars · Friendly Fire ON',
    description:
      'Keep a fragile unarmed witness alive among stone pillars while a spearman tries to force submission and an assassin closes for a lethal kill.',
    matchFormat: '2v2',
    arenaId: 'pillars_obstacles',
    rulesetId: 'bio_economic',
    friendlyFire: true,
    allowEscalation: true,
    maxDuration: 8.5,
    defaultSeed: 108,
    defaultPhysicsProfile: 'train_fast',
    protagonistId: 'red',
    fighters: [
      {
        id: 'red',
        name: 'Protagonist',
        team: 'red',
        role: 'protagonist',
        loadout: 'arming_sword',
        morphologyPreset: 'standard_human',
        morphologyOverrides: {
          reactionDelayMs: 175,
        },
        conflictLevel: 'lethal',
        allowEscalation: true,
        scriptedSeedOffset: 111,
      },
      {
        id: 'red_2',
        name: 'The Witness',
        team: 'red',
        role: 'ally',
        loadout: 'unarmed',
        morphologyPreset: 'standard_human',
        morphologyOverrides: {
          heightScale: 0.94,
          torsoBulk: 0.82,
          muscleStrengthScale: 0.72,
          boneFragility: 1.55,
          reactionDelayMs: 210,
        },
        conflictLevel: 'passive_compliance',
        allowEscalation: false,
        scriptedSeedOffset: 155,
      },
      {
        id: 'blue',
        name: 'Warden Pike',
        team: 'blue',
        role: 'enemy',
        loadout: 'spear',
        morphologyPreset: 'tall_outfighter',
        conflictLevel: 'submission',
        allowEscalation: true,
        scriptedSeedOffset: 222,
      },
      {
        id: 'blue_2',
        name: 'Silas the Blade',
        team: 'blue',
        role: 'enemy',
        loadout: 'arming_sword',
        morphologyPreset: 'standard_human',
        conflictLevel: 'lethal',
        allowEscalation: true,
        scriptedSeedOffset: 333,
      },
    ],
  },

  the_armored_giant: {
    id: 'the_armored_giant',
    title: 'The Armored Giant',
    subtitle: '1v1 · Elevated Ring-Out Platform · Harnischfechten',
    description:
      'A razor-fast glass prodigy (165 ms reflexes) faces a ~249 kg armored ogre on a raised stone dais. Out-tempo his heavy swings or force a ring-out.',
    matchFormat: '1v1',
    arenaId: 'elevated_ring',
    rulesetId: 'hema_harnischfechten',
    friendlyFire: false,
    allowEscalation: true,
    maxDuration: 8.0,
    defaultSeed: 77,
    defaultPhysicsProfile: 'train_fast',
    protagonistId: 'red',
    fighters: [
      {
        id: 'red',
        name: 'Glass Prodigy',
        team: 'red',
        role: 'protagonist',
        loadout: 'arming_sword',
        morphologyPreset: 'glass_prodigy',
        morphologyOverrides: {
          reactionDelayMs: 165,
        },
        conflictLevel: 'lethal',
        allowEscalation: true,
        scriptedSeedOffset: 121,
      },
      {
        id: 'blue',
        name: 'Iron Ogre',
        team: 'blue',
        role: 'enemy',
        loadout: 'mace',
        morphologyPreset: 'ogre',
        morphologyOverrides: {
          reactionDelayMs: 270,
        },
        conflictLevel: 'no_quarter',
        allowEscalation: true,
        scriptedSeedOffset: 242,
      },
    ],
  },

  overwhelming_odds: {
    id: 'overwhelming_odds',
    title: 'Overwhelming Odds',
    subtitle: '1v3 · Courtyard Ambush · Friendly Fire ON',
    description:
      'Three distinct killers corner a lone longsword duelist: a berserk mace raider, a relentless spearman, and a hesitant watchman who can be intimidated into yielding.',
    matchFormat: '1v3',
    arenaId: 'courtyard_ambush',
    rulesetId: 'bio_economic',
    friendlyFire: true,
    allowEscalation: true,
    maxDuration: 8.5,
    defaultSeed: 99,
    defaultPhysicsProfile: 'train_fast',
    protagonistId: 'red',
    fighters: [
      {
        id: 'red',
        name: 'Lone Duelist',
        team: 'red',
        role: 'protagonist',
        loadout: 'longsword',
        morphologyPreset: 'standard_human',
        morphologyOverrides: {
          reactionDelayMs: 170,
          vo2Max: 56,
        },
        conflictLevel: 'lethal',
        allowEscalation: true,
        scriptedSeedOffset: 131,
      },
      {
        id: 'blue',
        name: 'Grum the Ravager',
        team: 'blue',
        role: 'enemy',
        loadout: 'mace',
        morphologyPreset: 'stocky_brawler',
        conflictLevel: 'bloodlust',
        allowEscalation: true,
        scriptedSeedOffset: 262,
      },
      {
        id: 'blue_2',
        name: 'Corvus the Lancer',
        team: 'blue',
        role: 'enemy',
        loadout: 'spear',
        morphologyPreset: 'tall_outfighter',
        conflictLevel: 'no_quarter',
        allowEscalation: true,
        scriptedSeedOffset: 393,
      },
      {
        id: 'blue_3',
        name: 'Alden of the Watch',
        team: 'blue',
        role: 'enemy',
        loadout: 'sword_buckler',
        morphologyPreset: 'standard_human',
        conflictLevel: 'social_fight',
        allowEscalation: true,
        scriptedSeedOffset: 524,
      },
    ],
  },
};

export const ENCOUNTER_LIST: readonly EncounterConfig[] = [
  ENCOUNTERS.tavern_misunderstanding,
  ENCOUNTERS.protect_the_witness,
  ENCOUNTERS.the_armored_giant,
  ENCOUNTERS.overwhelming_odds,
];

export function getEncounterConfig(encounterId: string): EncounterConfig {
  if (encounterId in ENCOUNTERS) {
    return ENCOUNTERS[encounterId as EncounterId];
  }
  return ENCOUNTERS.tavern_misunderstanding;
}

/**
 * Resolves an EncounterConfig plus optional CharacterProfile overrides into
 * CombatWorld FighterSpawnSpecs and per-fighter frozen RL2 policies / seeds.
 */
export function resolveEncounterSim(
  encounter: EncounterConfig,
  overrides?: EncounterCharacterOverrides,
): ResolvedEncounterSim {
  const roster: FighterSpawnSpec[] = [];
  const fighterPolicies: Partial<Record<FighterId, NonNullable<EncounterFighterBlueprint['policyJSON']>>> = {};
  const fighterSeedOffsets: Record<string, number> = {};

  for (const bp of encounter.fighters) {
    const override = overrides?.[bp.id];
    const morphology = override
      ? cloneMorphology(override.morphology)
      : buildMorphology(bp);
    const loadout = override?.loadout ?? bp.loadout;
    const conflictLevel = override?.conflictLevel ?? bp.conflictLevel;
    const allowEscalation = override?.allowEscalation ?? bp.allowEscalation;
    const name = override?.name ?? bp.name;

    roster.push({
      id: bp.id,
      name,
      team: bp.team,
      loadout,
      morphology,
      conflictLevel,
      allowEscalation,
    });

    const policy = override?.policyJSON ?? bp.policyJSON;
    if (policy) {
      fighterPolicies[bp.id] = policy;
    }
    fighterSeedOffsets[bp.id] = bp.scriptedSeedOffset;
  }

  return {
    encounter,
    roster,
    fighterPolicies,
    fighterSeedOffsets,
  };
}

/**
 * Builds the deterministic SimConfig used to create or reconfigure a CombatWorld
 * for a given encounter and TimelinePlan (honoring plan.physicsProfile strictly).
 */
export function buildEncounterSimConfig(
  resolved: ResolvedEncounterSim,
  plan: TimelinePlan,
): Partial<SimConfig> {
  const { encounter, roster } = resolved;
  const redSpec = roster.find((f) => f.id === encounter.protagonistId) ?? roster[0];
  const blueSpec = roster.find((f) => f.team === 'blue') ?? roster[1];

  return {
    rulesetId: encounter.rulesetId,
    arenaId: encounter.arenaId,
    matchFormat: encounter.matchFormat,
    friendlyFire: encounter.friendlyFire,
    allowEscalation: encounter.allowEscalation,
    redLoadout: redSpec.loadout,
    blueLoadout: blueSpec.loadout,
    redMorphology: redSpec.morphology,
    blueMorphology: blueSpec.morphology,
    redConflictLevel: redSpec.conflictLevel,
    blueConflictLevel: blueSpec.conflictLevel,
    fighters: roster,
    physicsProfile: plan.physicsProfile,
    physicsHz: plan.physicsProfile === 'visual_high' ? 360 : 240,
    jointStiffnessScale: 1.0,
    disarmThreshold: 22,
    observationLatencyMs: redSpec.morphology?.reactionDelayMs ?? 210,
    seed: plan.seed,
  };
}
