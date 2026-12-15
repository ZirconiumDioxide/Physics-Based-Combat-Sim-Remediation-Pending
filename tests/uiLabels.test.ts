import { describe, expect, it } from 'vitest';
import {
  CONFLICT_UI_LABELS,
  extractCharacterBaseName,
  formatFloatingCalloutLabel,
  groupCharactersByBaseName,
  RULESET_UI_LABELS,
  shouldDisplayFloatingCallout,
  SHOWCASE_PRESETS,
} from '../lib/uiLabels';
import { getStarterCharacterBlueprints, type CharacterProfile } from '../src/storage/db';

describe('UI/UX Overhaul — Plain-English Labels, Showcase Presets, Cast Grouping & Callout Filtering', () => {
  it('provides plain-English labels and descriptions for all 5 rulesets and all 9 conflict selections', () => {
    expect(RULESET_UI_LABELS.hema_blossfechten.label).toBe('Unarmored Sword Duel');
    expect(RULESET_UI_LABELS.hema_harnischfechten.label).toBe('Armored Plate Combat');
    expect(RULESET_UI_LABELS.unarmed_boxing.label).toBe('Boxing');
    expect(RULESET_UI_LABELS.ring_out.label).toBe('Ring-Out');
    expect(RULESET_UI_LABELS.bio_economic.label).toBe('Survival Stakes');

    expect(CONFLICT_UI_LABELS.bloodlust.label).toBe('Berserker');
    expect(CONFLICT_UI_LABELS.no_quarter.label).toBe('No Mercy');
    expect(CONFLICT_UI_LABELS.lethal.label).toBe('Self-Defense');
    expect(CONFLICT_UI_LABELS.submission.label).toBe('Non-Lethal');
    expect(CONFLICT_UI_LABELS.social_fight.label).toBe('Bar Fight');
    expect(CONFLICT_UI_LABELS.combat_sport.label).toBe('Sport Sparring');
    expect(CONFLICT_UI_LABELS.evasion_flight.label).toBe('Flee / Survive');
    expect(CONFLICT_UI_LABELS.passive_compliance.label).toBe('Non-Violent');

    expect(SHOWCASE_PRESETS.length).toBe(5);
    expect(SHOWCASE_PRESETS.map((p) => p.title)).toEqual([
      'Sword Duel',
      'David vs. Goliath',
      'Courtyard Ambush (1v3)',
      'Misjudged Brawl',
      'Heavyweight Boxing',
    ]);
  });

  it('groups auto-saved skill-tier checkpoints by character base name into unified cards', () => {
    const starters = getStarterCharacterBlueprints();
    const base = starters[0];
    const autoSaved: CharacterProfile[] = [
      { ...base, id: 'aa-1', name: 'Aegis Apprentice (Novice)', skillTier: 'Novice', elo: 1010, iterationsTrained: 50 },
      { ...base, id: 'aa-2', name: 'Aegis Apprentice (Adept)', skillTier: 'Adept', elo: 1120, iterationsTrained: 200 },
      { ...base, id: 'aa-3', name: 'Aegis Apprentice (Veteran)', skillTier: 'Veteran', elo: 1210, iterationsTrained: 500 },
      { ...base, id: 'aa-4', name: 'Aegis Apprentice (Grandmaster)', skillTier: 'Grandmaster', elo: 1340, iterationsTrained: 1000 },
    ];

    expect(extractCharacterBaseName('Aegis Apprentice (Grandmaster)')).toBe('Aegis Apprentice');
    const groups = groupCharactersByBaseName([...starters, ...autoSaved]);

    // 5 starters + 1 grouped Aegis Apprentice = 6 cards (not 9 flat rows!)
    expect(groups.length).toBe(6);
    const apprentice = groups.find((g) => g.baseName === 'Aegis Apprentice');
    expect(apprentice).toBeDefined();
    expect(apprentice!.tiers).toEqual(['Novice', 'Adept', 'Veteran', 'Grandmaster']);
    expect(apprentice!.defaultProfile.skillTier).toBe('Grandmaster');
    expect(apprentice!.highestElo).toBe(1340);
  });

  it('suppresses FLAT_SLAP and low-impact spam by default while allowing high-impact events and verbose mode', () => {
    const flatSlap = { type: 'FLAT_SLAP' as const, damage: 0, heavy: false, label: 'FLAT SLAP (0 dmg)' };
    const lightParry = { type: 'PARRY' as const, damage: 0, heavy: false, label: 'PARRY' };
    const cleanCut = { type: 'CUT' as const, damage: 24, heavy: true, label: 'CUT (24 dmg)' };
    const fracture = { type: 'FRACTURE' as const, damage: 18, heavy: true, label: 'ARM FRACTURE' };
    const disarm = { type: 'DISARM' as const, damage: 0, heavy: true, label: 'DISARM' };
    const tripped = { type: 'TRIPPED' as const, damage: 0, heavy: false, label: 'TRIPPED' };
    const yieldEv = { type: 'YIELD' as const, damage: 0, heavy: false, label: 'YIELD' };

    expect(shouldDisplayFloatingCallout(flatSlap, false)).toBe(false);
    expect(shouldDisplayFloatingCallout(lightParry, false)).toBe(false);
    expect(shouldDisplayFloatingCallout(flatSlap, true)).toBe(true);
    expect(shouldDisplayFloatingCallout(lightParry, true)).toBe(true);

    expect(shouldDisplayFloatingCallout(cleanCut, false)).toBe(true);
    expect(formatFloatingCalloutLabel(cleanCut, false)).toBe('CLEAN CUT (24)');
    expect(shouldDisplayFloatingCallout(fracture, false)).toBe(true);
    expect(shouldDisplayFloatingCallout(disarm, false)).toBe(true);
    expect(shouldDisplayFloatingCallout(tripped, false)).toBe(true);
    expect(shouldDisplayFloatingCallout(yieldEv, false)).toBe(true);
    expect(formatFloatingCalloutLabel(yieldEv, false)).toBe('SURRENDER');
  });
});
