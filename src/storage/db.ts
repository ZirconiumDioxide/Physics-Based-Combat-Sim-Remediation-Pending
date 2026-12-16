// Persistent IndexedDB storage for Training Sessions, Named Fighter Library,
// Named Character Cast Roster (Milestone 4.5), and Highlight Reels.
// Includes a transparent in-memory Map fallback for headless Node.js / Vitest environments.
// 100% headless TypeScript (zero React/DOM/Three.js imports).

import type { ConflictLevelSelection } from '../sim/bioEconomics';
import {
  cloneMorphology,
  MORPHOLOGY_PRESETS,
  type MorphologyProfile,
} from '../sim/morphology';
import type { InitialPhysiologyConfig } from '../sim/physiology';
import type { ArenaId, RulesetId, WeaponPresetId } from '../sim/types';
import type { HighlightReplayPacket } from '../rl/highlights';
import {
  conservativeRating,
  createDefaultGlicko2,
  ensureGlicko2,
  type Glicko2Rating,
} from '../rl/glicko2';
import type { GenerationMetrics, TrainerConfig } from '../rl/trainer/types';
import type { DPPOConfig } from '../rl/v2/dppoTrainer';
import { DEFAULT_RL2_ARCH, RL2ActorCritic, type RL2PolicyJSON } from '../rl/v2/network';
import { RunningMeanStd, type RunningMeanStdJSON } from '../rl/v2/normalizer';
import type { MorphologyHistoryPoint, PBTManagerJSON } from '../rl/v2/pbtManager';
import type { PSISamplerJSON } from '../rl/v2/psiSampler';

const DB_NAME = 'aegis_combat_lab_v1';
const DB_VERSION = 2;

export type StoreName = 'sessions' | 'fighters' | 'highlights' | 'characters';
export type RLEngineKind = 'rl2' | 'es';
export type SkillTier = 'Novice' | 'Adept' | 'Veteran' | 'Grandmaster';

export const SKILL_TIERS: readonly SkillTier[] = [
  'Novice',
  'Adept',
  'Veteran',
  'Grandmaster',
] as const;

export interface CharacterProfile {
  id: string;
  name: string;
  title?: string;
  morphology: MorphologyProfile;
  initialPhysiology?: InitialPhysiologyConfig;
  loadout: WeaponPresetId;
  conflictLevel: ConflictLevelSelection;
  allowEscalation: boolean;
  skillTier: SkillTier;
  iterationsTrained: number;
  elo: number;
  glicko?: Glicko2Rating;
  policyJSON: RL2PolicyJSON;
  createdAt: number;
  isStarter?: boolean;
}

export interface StoredHoFEntry {
  id: string;
  generation: number;
  elo: number;
  weights: number[];
  createdAt: number;
}

export interface StoredSpeciesState {
  theta: number[];
  prevGenWeights: number[];
  adamM: number[];
  adamV: number[];
  elo: number;
  bestElo: number;
  glicko?: Glicko2Rating;
  hof: StoredHoFEntry[];
}

export interface StoredRL2SessionState {
  dppoConfig: DPPOConfig;
  pbt: PBTManagerJSON;
  psi: PSISamplerJSON;
  proprioRms: RunningMeanStdJSON;
  contextRms: RunningMeanStdJSON;
  morphHistory?: MorphologyHistoryPoint[];
}

export interface StoredSessionRecord {
  id: string;
  engine?: RLEngineKind;
  label: string;
  generation: number;
  updatedAt: number;
  totalSimSteps: number;
  totalBouts: number;
  config: TrainerConfig;
  redSpecies?: StoredSpeciesState;
  blueSpecies?: StoredSpeciesState;
  rl2State?: StoredRL2SessionState;
  history: GenerationMetrics[];
  heatmapCells: number[];
  heatmapSamples: number;
}

export interface StoredFighterRecord {
  id: string;
  engine?: RLEngineKind;
  name: string;
  side: 'red' | 'blue';
  loadout: WeaponPresetId;
  rulesetId: RulesetId;
  arenaId: ArenaId;
  generation: number;
  elo: number;
  glicko?: Glicko2Rating;
  fullBodyUnlock: number;
  paramCount: number;
  weights: number[];
  rl2Policy?: RL2PolicyJSON;
  morphology?: MorphologyProfile;
  morphGenes?: number[];
  createdAt: number;
  notes?: string;
}

export type StoredHighlightRecord = HighlightReplayPacket;

function buildStarterPolicyJSON(
  seed: number,
  label: string,
  loadout: WeaponPresetId,
  morphology: MorphologyProfile,
  elo: number,
  generation: number,
): RL2PolicyJSON {
  const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, seed);
  const pRms = new RunningMeanStd(DEFAULT_RL2_ARCH.proprioDim);
  const cRms = new RunningMeanStd(DEFAULT_RL2_ARCH.contextDim);
  return net.toJSON(pRms, cRms, {
    label,
    generation,
    elo,
    loadout,
    rulesetId: 'bio_economic',
    morphology: cloneMorphology(morphology),
  });
}

let cachedStarters: CharacterProfile[] | null = null;

/**
 * 5 Built-in Starter Character Blueprints (Milestone 4.5) ready to customize, train, duplicate, or deploy.
 */
export function getStarterCharacterBlueprints(): CharacterProfile[] {
  if (cachedStarters) {
    return cachedStarters.map((c) => structuredClone(c));
  }

  const baseTime = 1735689600000;
  const specs: Array<{
    id: string;
    name: string;
    title: string;
    morph: MorphologyProfile;
    loadout: WeaponPresetId;
    conflictLevel: ConflictLevelSelection;
    allowEscalation: boolean;
    skillTier: SkillTier;
    iterationsTrained: number;
    elo: number;
    seed: number;
  }> = [
    {
      id: 'starter-alden',
      name: 'Alden',
      title: 'Agile Arming Sword',
      morph: {
        ...cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
        presetId: 'custom',
        torsoBulk: 0.92,
        reactionDelayMs: 175,
        vo2Max: 54,
      },
      loadout: 'arming_sword',
      conflictLevel: 'lethal',
      allowEscalation: true,
      skillTier: 'Novice',
      iterationsTrained: 25,
      elo: 1020,
      seed: 45101,
    },
    {
      id: 'starter-garrick',
      name: 'Garrick',
      title: 'Armored Longsword Veteran',
      morph: {
        ...cloneMorphology(MORPHOLOGY_PRESETS.tall_outfighter.profile),
        presetId: 'custom',
        muscleStrengthScale: 1.15,
        torsoBulk: 1.12,
      },
      loadout: 'longsword',
      conflictLevel: 'lethal',
      allowEscalation: true,
      skillTier: 'Veteran',
      iterationsTrained: 600,
      elo: 1185,
      seed: 45202,
    },
    {
      id: 'starter-bram',
      name: 'Bram',
      title: 'Timid Spearman',
      morph: {
        ...cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
        presetId: 'custom',
        armLengthScale: 1.04,
        reactionDelayMs: 210,
      },
      loadout: 'spear',
      conflictLevel: 'social_fight',
      allowEscalation: true,
      skillTier: 'Novice',
      iterationsTrained: 15,
      elo: 975,
      seed: 45303,
    },
    {
      id: 'starter-grum',
      name: 'Grum',
      title: '249 kg Mace Ogre',
      morph: cloneMorphology(MORPHOLOGY_PRESETS.ogre.profile),
      loadout: 'mace',
      conflictLevel: 'no_quarter',
      allowEscalation: false,
      skillTier: 'Adept',
      iterationsTrained: 300,
      elo: 1130,
      seed: 45404,
    },
    {
      id: 'starter-vex',
      name: 'Vex',
      title: '165 ms Glass Prodigy',
      morph: cloneMorphology(MORPHOLOGY_PRESETS.glass_prodigy.profile),
      loadout: 'sword_buckler',
      conflictLevel: 'combat_sport',
      allowEscalation: true,
      skillTier: 'Grandmaster',
      iterationsTrained: 1000,
      elo: 1290,
      seed: 45505,
    },
  ];

  cachedStarters = specs.map((s, idx) => {
    const starterRd =
      s.skillTier === 'Grandmaster'
        ? 48
        : s.skillTier === 'Veteran'
          ? 64
          : s.skillTier === 'Adept'
            ? 96
            : 148;
    const starterMatches = Math.max(4, Math.round(s.iterationsTrained / 12));
    const glicko = createDefaultGlicko2(s.elo, starterRd, 0.06, starterMatches);
    return {
      id: s.id,
      name: s.name,
      title: s.title,
      morphology: s.morph,
      loadout: s.loadout,
      conflictLevel: s.conflictLevel,
      allowEscalation: s.allowEscalation,
      skillTier: s.skillTier,
      iterationsTrained: s.iterationsTrained,
      elo: Math.round(glicko.rating),
      glicko,
      policyJSON: buildStarterPolicyJSON(
        s.seed,
        `${s.name} · ${s.title}`,
        s.loadout,
        s.morph,
        s.elo,
        s.iterationsTrained,
      ),
      createdAt: baseTime + idx * 1000,
      isStarter: true,
    };
  });

  return cachedStarters.map((c) => structuredClone(c));
}

export class AegisDatabase {
  private dbPromise: Promise<IDBDatabase> | null = null;
  private memSessions = new Map<string, StoredSessionRecord>();
  private memFighters = new Map<string, StoredFighterRecord>();
  private memHighlights = new Map<string, StoredHighlightRecord>();
  private memCharacters = new Map<string, CharacterProfile>();

  private hasIndexedDB(): boolean {
    return typeof indexedDB !== 'undefined' && indexedDB !== null;
  }

  private openDB(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains('sessions')) {
          db.createObjectStore('sessions', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('fighters')) {
          db.createObjectStore('fighters', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('highlights')) {
          db.createObjectStore('highlights', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('characters')) {
          db.createObjectStore('characters', { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
    });
    return this.dbPromise;
  }

  private async putRecord(store: StoreName, value: { id: string }): Promise<void> {
    if (!this.hasIndexedDB()) {
      if (store === 'sessions') {
        this.memSessions.set(value.id, structuredClone(value as StoredSessionRecord));
      } else if (store === 'fighters') {
        this.memFighters.set(value.id, structuredClone(value as StoredFighterRecord));
      } else if (store === 'characters') {
        this.memCharacters.set(value.id, structuredClone(value as CharacterProfile));
      } else {
        this.memHighlights.set(value.id, structuredClone(value as StoredHighlightRecord));
      }
      return;
    }

    const db = await this.openDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, 'readwrite');
      tx.objectStore(store).put(value);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error(`Failed to put into ${store}`));
    });
  }

  private async getRecord<T>(store: StoreName, id: string): Promise<T | null> {
    if (!this.hasIndexedDB()) {
      if (store === 'sessions') {
        const found = this.memSessions.get(id);
        return found ? (structuredClone(found) as unknown as T) : null;
      }
      if (store === 'fighters') {
        const found = this.memFighters.get(id);
        return found ? (structuredClone(found) as unknown as T) : null;
      }
      if (store === 'characters') {
        const found = this.memCharacters.get(id);
        return found ? (structuredClone(found) as unknown as T) : null;
      }
      const found = this.memHighlights.get(id);
      return found ? (structuredClone(found) as unknown as T) : null;
    }

    const db = await this.openDB();
    return new Promise<T | null>((resolve, reject) => {
      const tx = db.transaction(store, 'readonly');
      const req = tx.objectStore(store).get(id);
      req.onsuccess = () => resolve((req.result as T | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error(`Failed to get from ${store}`));
    });
  }

  private async getAllRecords<T>(store: StoreName): Promise<T[]> {
    if (!this.hasIndexedDB()) {
      const raw: unknown[] =
        store === 'sessions'
          ? Array.from(this.memSessions.values())
          : store === 'fighters'
            ? Array.from(this.memFighters.values())
            : store === 'characters'
              ? Array.from(this.memCharacters.values())
              : Array.from(this.memHighlights.values());
      return raw.map((item) => structuredClone(item) as T);
    }

    const db = await this.openDB();
    return new Promise<T[]>((resolve, reject) => {
      const tx = db.transaction(store, 'readonly');
      const req = tx.objectStore(store).getAll();
      req.onsuccess = () => resolve((req.result as T[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error(`Failed to list ${store}`));
    });
  }

  private async deleteRecord(store: StoreName, id: string): Promise<void> {
    if (!this.hasIndexedDB()) {
      if (store === 'sessions') this.memSessions.delete(id);
      else if (store === 'fighters') this.memFighters.delete(id);
      else if (store === 'characters') this.memCharacters.delete(id);
      else this.memHighlights.delete(id);
      return;
    }

    const db = await this.openDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, 'readwrite');
      tx.objectStore(store).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error(`Failed to delete from ${store}`));
    });
  }

  // --- Sessions ---
  public async saveSession(record: StoredSessionRecord): Promise<void> {
    await this.putRecord('sessions', record);
  }

  public async listSessions(): Promise<StoredSessionRecord[]> {
    const all = await this.getAllRecords<StoredSessionRecord>('sessions');
    return all.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  public async getLatestSession(): Promise<StoredSessionRecord | null> {
    const list = await this.listSessions();
    return list[0] ?? null;
  }

  public async deleteSession(id: string): Promise<void> {
    await this.deleteRecord('sessions', id);
  }

  // --- Fighter Library ---
  public async saveFighter(record: StoredFighterRecord): Promise<void> {
    let glicko = ensureGlicko2(record.glicko, record.elo, record.generation);
    if (
      record.glicko &&
      typeof record.elo === 'number' &&
      Number.isFinite(record.elo) &&
      Math.round(glicko.rating) !== Math.round(record.elo)
    ) {
      glicko = { ...glicko, rating: record.elo };
    }
    const normalized: StoredFighterRecord = {
      ...record,
      elo: Math.round(glicko.rating),
      glicko,
      morphology: record.morphology ? cloneMorphology(record.morphology) : undefined,
    };
    await this.putRecord('fighters', normalized);
  }

  public async listFighters(): Promise<StoredFighterRecord[]> {
    const all = await this.getAllRecords<StoredFighterRecord>('fighters');
    for (const f of all) {
      if (f.morphology) f.morphology = cloneMorphology(f.morphology);
      f.glicko = ensureGlicko2(f.glicko, f.elo, f.generation);
      f.elo = Math.round(f.glicko.rating);
    }
    return all.sort(
      (a, b) =>
        conservativeRating(b.glicko!) - conservativeRating(a.glicko!) ||
        b.elo - a.elo ||
        b.createdAt - a.createdAt,
    );
  }

  public async getFighter(id: string): Promise<StoredFighterRecord | null> {
    const f = await this.getRecord<StoredFighterRecord>('fighters', id);
    if (f) {
      if (f.morphology) f.morphology = cloneMorphology(f.morphology);
      f.glicko = ensureGlicko2(f.glicko, f.elo, f.generation);
      f.elo = Math.round(f.glicko.rating);
    }
    return f;
  }

  public async deleteFighter(id: string): Promise<void> {
    await this.deleteRecord('fighters', id);
  }

  // --- Persistent Named Character Cast Roster (Milestone 4.5) ---
  public async saveCharacter(profile: CharacterProfile): Promise<void> {
    let glicko = ensureGlicko2(
      profile.glicko,
      profile.elo,
      Math.max(0, Math.round(profile.iterationsTrained / 10)),
    );
    if (
      profile.glicko &&
      typeof profile.elo === 'number' &&
      Number.isFinite(profile.elo) &&
      Math.round(glicko.rating) !== Math.round(profile.elo)
    ) {
      glicko = { ...glicko, rating: profile.elo };
    }
    const normalized: CharacterProfile = {
      ...profile,
      elo: Math.round(glicko.rating),
      glicko,
      morphology: cloneMorphology(profile.morphology),
    };
    await this.putRecord('characters', normalized);
  }

  public async listCharacters(): Promise<CharacterProfile[]> {
    const all = await this.getAllRecords<CharacterProfile>('characters');
    for (const c of all) {
      if (c.morphology) c.morphology = cloneMorphology(c.morphology);
      c.glicko = ensureGlicko2(
        c.glicko,
        c.elo,
        Math.max(0, Math.round(c.iterationsTrained / 10)),
      );
      c.elo = Math.round(c.glicko.rating);
    }
    return all.sort(
      (a, b) =>
        conservativeRating(b.glicko!) - conservativeRating(a.glicko!) ||
        b.elo - a.elo ||
        b.iterationsTrained - a.iterationsTrained ||
        b.createdAt - a.createdAt,
    );
  }

  public async getCharacter(id: string): Promise<CharacterProfile | null> {
    const c = await this.getRecord<CharacterProfile>('characters', id);
    if (c) {
      if (c.morphology) c.morphology = cloneMorphology(c.morphology);
      c.glicko = ensureGlicko2(
        c.glicko,
        c.elo,
        Math.max(0, Math.round(c.iterationsTrained / 10)),
      );
      c.elo = Math.round(c.glicko.rating);
    }
    return c;
  }

  public async deleteCharacter(id: string): Promise<void> {
    await this.deleteRecord('characters', id);
  }

  public async ensureStarterCharacters(): Promise<CharacterProfile[]> {
    const existing = await this.listCharacters();
    if (existing.length > 0) return existing;
    const starters = getStarterCharacterBlueprints();
    for (const c of starters) {
      await this.saveCharacter(c);
    }
    return this.listCharacters();
  }

  // --- Highlight Reels ---
  public async saveHighlight(record: StoredHighlightRecord): Promise<void> {
    await this.putRecord('highlights', record);
    // Keep top 24 highlights by excitement score / recency so storage stays lean
    const all = await this.listHighlights();
    if (all.length > 24) {
      const toPrune = all.slice(24);
      for (const old of toPrune) {
        await this.deleteRecord('highlights', old.id);
      }
    }
  }

  public async listHighlights(): Promise<StoredHighlightRecord[]> {
    const all = await this.getAllRecords<StoredHighlightRecord>('highlights');
    return all.sort(
      (a, b) => b.excitementScore - a.excitementScore || b.createdAt - a.createdAt,
    );
  }

  public async deleteHighlight(id: string): Promise<void> {
    await this.deleteRecord('highlights', id);
  }

  public async clearAll(): Promise<void> {
    if (!this.hasIndexedDB()) {
      this.memSessions.clear();
      this.memFighters.clear();
      this.memHighlights.clear();
      this.memCharacters.clear();
      return;
    }
    const db = await this.openDB();
    for (const store of ['sessions', 'fighters', 'highlights', 'characters'] as const) {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(store, 'readwrite');
        tx.objectStore(store).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error(`Failed to clear ${store}`));
      });
    }
  }
}

export { AegisDatabase as CombatStorage };
export const aegisDB = new AegisDatabase();
