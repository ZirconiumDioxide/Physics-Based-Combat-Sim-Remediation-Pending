// Pre-Built Character Brains Loader (Prompt 5.5)
// Fetches baked CharacterProfile JSON files listed in /brains/manifest.json
// and merges them cleanly into the persistent Character Cast (IndexedDB / in-memory).
// 100% headless TypeScript (zero React/DOM/Three/Next imports; safe in SSR & tests).

import type { ConflictLevelSelection } from '../sim/bioEconomics';
import type { MorphologyPresetId } from '../sim/morphology';
import type { WeaponPresetId } from '../sim/types';
import {
  aegisDB,
  type AegisDatabase,
  type CharacterProfile,
  type SkillTier,
} from './db';

export interface PrebuiltBrainManifestEntry {
  id: string;
  name: string;
  title?: string;
  file: string;
  loadout: WeaponPresetId;
  morphologyPreset?: MorphologyPresetId | 'custom';
  conflictLevel?: ConflictLevelSelection;
  skillTier?: SkillTier;
  elo?: number;
  iterationsTrained?: number;
}

export interface PrebuiltBrainManifest {
  version: number;
  updatedAt: number;
  brains: PrebuiltBrainManifestEntry[];
}

export interface ImportPrebuiltBrainsResult {
  imported: number;
  updated: number;
  skipped: number;
  totalFound: number;
  profiles: CharacterProfile[];
}

export function isValidCharacterProfile(data: unknown): data is CharacterProfile {
  if (!data || typeof data !== 'object') return false;
  const obj = data as Partial<CharacterProfile>;
  if (typeof obj.id !== 'string' || !obj.id.trim()) return false;
  if (typeof obj.name !== 'string' || !obj.name.trim()) return false;
  if (typeof obj.loadout !== 'string') return false;
  if (!obj.morphology || typeof obj.morphology !== 'object') return false;
  if (!obj.policyJSON || typeof obj.policyJSON !== 'object') return false;
  if (!Array.isArray(obj.policyJSON.weights) || obj.policyJSON.weights.length === 0) {
    return false;
  }
  return true;
}

/**
 * Fetches `/brains/manifest.json` and loads every valid pre-built `CharacterProfile` JSON.
 * Gracefully returns `[]` if offline, 404, empty manifest, or running in a headless environment
 * without relative-URL `fetch`.
 */
export async function loadPrebuiltBrains(
  baseUrl = '/brains',
  fetchImpl: typeof fetch | undefined = typeof fetch === 'function' ? fetch : undefined,
): Promise<CharacterProfile[]> {
  if (!fetchImpl) return [];
  const trimmedBase = baseUrl.replace(/\/+$/, '');
  const manifestUrl = `${trimmedBase}/manifest.json`;

  let manifest: PrebuiltBrainManifest | null = null;
  try {
    const res = await fetchImpl(manifestUrl, { cache: 'no-store' });
    if (!res.ok) return [];
    const parsed = (await res.json()) as Partial<PrebuiltBrainManifest>;
    if (!parsed || !Array.isArray(parsed.brains) || parsed.brains.length === 0) {
      return [];
    }
    manifest = {
      version: typeof parsed.version === 'number' ? parsed.version : 1,
      updatedAt: typeof parsed.updatedAt === 'number' ? parsed.updatedAt : Date.now(),
      brains: parsed.brains,
    };
  } catch {
    return [];
  }

  const loaded: CharacterProfile[] = [];
  for (const entry of manifest.brains) {
    if (!entry || typeof entry.file !== 'string' || !entry.file.trim()) continue;
    const cleanRel = entry.file.replace(/^\/+/, '');
    const fileUrl = `${trimmedBase}/${cleanRel}`;
    try {
      const res = await fetchImpl(fileUrl, { cache: 'no-store' });
      if (!res.ok) continue;
      const json: unknown = await res.json();
      if (isValidCharacterProfile(json)) {
        loaded.push(json);
      }
    } catch {
      // Skip unreadable/missing individual brain files gracefully
    }
  }
  return loaded;
}

/**
 * Imports all pre-built brains discovered under `/brains/manifest.json` into the Cast database.
 * Existing characters with the same ID are only upgraded if the baked brain has strictly more
 * `iterationsTrained` or higher `elo`.
 */
export async function importPrebuiltBrainsIntoCast(
  db: AegisDatabase = aegisDB,
  baseUrl = '/brains',
  fetchImpl: typeof fetch | undefined = typeof fetch === 'function' ? fetch : undefined,
): Promise<ImportPrebuiltBrainsResult> {
  const profiles = await loadPrebuiltBrains(baseUrl, fetchImpl);
  let imported = 0;
  let updated = 0;
  let skipped = 0;

  for (const profile of profiles) {
    const existing = await db.getCharacter(profile.id);
    if (!existing) {
      await db.saveCharacter(profile);
      imported += 1;
    } else if (
      profile.iterationsTrained > existing.iterationsTrained ||
      profile.elo > existing.elo
    ) {
      await db.saveCharacter(profile);
      updated += 1;
    } else {
      skipped += 1;
    }
  }

  return {
    imported,
    updated,
    skipped,
    totalFound: profiles.length,
    profiles,
  };
}
