import { describe, expect, it } from 'vitest';
import {
  conservativeRating,
  createDefaultGlicko2,
  DEFAULT_GLICKO2_RATING,
  DEFAULT_GLICKO2_RD,
  DEFAULT_GLICKO2_VOLATILITY,
  ensureGlicko2,
  formatGlicko2,
  fromLegacyElo,
  MAX_GLICKO2_RD,
  ratingConfidenceBadge,
  updateGlicko2,
} from '../src/rl/glicko2';
import {
  assembleTournamentPayoffMatrix,
  type TournamentEntrant,
  type TournamentMatchResult,
} from '../src/rl/trainer/tournament';
import { PBTManager } from '../src/rl/v2/pbtManager';
import { DEFAULT_MORPHOLOGY } from '../src/sim/morphology';
import {
  CombatStorage,
  getStarterCharacterBlueprints,
} from '../src/storage/db';

describe('Glicko-2 Rating System (src/rl/glicko2.ts)', () => {
  it('initializes at 1000-centered baseline with standard RD and volatility', () => {
    const g = createDefaultGlicko2();
    expect(g.rating).toBe(DEFAULT_GLICKO2_RATING);
    expect(g.rd).toBe(DEFAULT_GLICKO2_RD);
    expect(g.volatility).toBe(DEFAULT_GLICKO2_VOLATILITY);
    expect(g.matchesPlayed).toBe(0);
    expect(formatGlicko2(g)).toBe('1000 ± 350');
  });

  it('rewards beating stronger opponents more than beating weaker opponents and shrinks RD', () => {
    const player = createDefaultGlicko2(1000, 200, 0.06, 2);
    const weakOpp = createDefaultGlicko2(820, 60, 0.06, 20);
    const strongOpp = createDefaultGlicko2(1280, 60, 0.06, 20);

    const afterWeakWin = updateGlicko2(player, [{ opponent: weakOpp, score: 1 }]);
    const afterStrongWin = updateGlicko2(player, [{ opponent: strongOpp, score: 1 }]);

    expect(afterWeakWin.rating).toBeGreaterThan(player.rating);
    expect(afterStrongWin.rating).toBeGreaterThan(afterWeakWin.rating);
    expect(afterStrongWin.rd).toBeLessThan(player.rd);
    expect(afterWeakWin.rd).toBeLessThan(player.rd);
    expect(afterStrongWin.matchesPlayed).toBe(3);
  });

  it('increases volatility on surprising upsets and expands RD during inactive periods', () => {
    const established = createDefaultGlicko2(1000, 65, 0.06, 25);
    const strongFav = createDefaultGlicko2(1420, 45, 0.06, 40);
    const equalOpp = createDefaultGlicko2(1000, 50, 0.06, 30);

    // Expected draw against equal opponent vs surprising 3-0 upset sweep vs heavy favorite
    const expectedOutcome = updateGlicko2(established, [
      { opponent: equalOpp, score: 0.5 },
      { opponent: equalOpp, score: 0.5 },
      { opponent: equalOpp, score: 0.5 },
    ]);
    const upsetSweep = updateGlicko2(established, [
      { opponent: strongFav, score: 1 },
      { opponent: strongFav, score: 1 },
      { opponent: strongFav, score: 1 },
    ]);

    expect(upsetSweep.volatility).toBeGreaterThan(expectedOutcome.volatility);
    expect(upsetSweep.volatility).toBeGreaterThan(established.volatility);

    // Zero matches in rating period keeps rating constant and slightly grows RD (capped at 350)
    const inactive = updateGlicko2(established, []);
    expect(inactive.rating).toBe(established.rating);
    expect(inactive.rd).toBeGreaterThan(established.rd);
    expect(inactive.rd).toBeLessThanOrEqual(MAX_GLICKO2_RD);

    const cappedInactive = updateGlicko2(createDefaultGlicko2(1000, 350, 0.06, 0), []);
    expect(cappedInactive.rd).toBe(MAX_GLICKO2_RD);
  });

  it('ranks verified veterans above lucky low-sample provisional newcomers via conservativeRating', () => {
    const veteran = createDefaultGlicko2(1200, 40, 0.055, 45);
    const luckyNewcomer = createDefaultGlicko2(1250, 250, 0.06, 2);

    expect(conservativeRating(veteran)).toBe(1120);
    expect(conservativeRating(luckyNewcomer)).toBe(750);
    expect(conservativeRating(veteran)).toBeGreaterThan(conservativeRating(luckyNewcomer));

    expect(ratingConfidenceBadge(250)).toBe('Provisional');
    expect(ratingConfidenceBadge(121)).toBe('Provisional');
    expect(ratingConfidenceBadge(120)).toBe('Establishing');
    expect(ratingConfidenceBadge(76)).toBe('Establishing');
    expect(ratingConfidenceBadge(75)).toBe('Verified');
    expect(ratingConfidenceBadge(40)).toBe('Verified');
  });

  it('migrates legacy Elo-only values cleanly via fromLegacyElo and ensureGlicko2', () => {
    const migrated = fromLegacyElo(1240);
    expect(migrated.rating).toBe(1240);
    expect(migrated.rd).toBeGreaterThan(120);
    expect(ratingConfidenceBadge(migrated.rd)).toBe('Provisional');

    const fallback = ensureGlicko2(undefined, 1135, 0);
    expect(fallback.rating).toBe(1135);
    expect(fallback.volatility).toBe(DEFAULT_GLICKO2_VOLATILITY);
  });
});

describe('Glicko-2 Integration with PBT, Tournaments & Storage', () => {
  it('uses conservativeRating for PBT best-agent selection and exploit/explore replacement', () => {
    const pbt = new PBTManager(3, 1337, 2);
    // Agent 0: established veteran (1180 ± 45 => conservative 1090)
    pbt.agents[0].glicko = createDefaultGlicko2(1180, 45, 0.055, 35);
    pbt.agents[0].elo = 1180;
    // Agent 1: lucky provisional newcomer (1230 ± 260 => conservative 710)
    pbt.agents[1].glicko = createDefaultGlicko2(1230, 260, 0.06, 2);
    pbt.agents[1].elo = 1230;
    // Agent 2: mid-tier establishing (1050 ± 90 => conservative 870)
    pbt.agents[2].glicko = createDefaultGlicko2(1050, 90, 0.06, 12);
    pbt.agents[2].elo = 1050;

    expect(pbt.getBestAgent().id).toBe(0);

    const exploit = pbt.maybeExploitAndExplore(2, false);
    expect(exploit).not.toBeNull();
    expect(exploit?.sourceAgentId).toBe(0);
    expect(exploit?.replacedAgentId).toBe(1);
  });

  it('computes antisymmetric Tournament Payoff Matrix and Glicko-2 standings sorted by conservativeRating', () => {
    const entrants: TournamentEntrant[] = [
      {
        id: 'vet',
        name: 'Veteran Blade',
        kind: 'held_out',
        loadout: 'longsword',
        rulesetId: 'hema_blossfechten',
        elo: 1180,
        glicko: createDefaultGlicko2(1180, 50, 0.055, 30),
        botId: 'feinter',
      },
      {
        id: 'prodigy',
        name: 'Provisional Prodigy',
        kind: 'held_out',
        loadout: 'spear',
        rulesetId: 'hema_blossfechten',
        elo: 1120,
        glicko: createDefaultGlicko2(1120, 260, 0.06, 1),
        botId: 'aggressive',
      },
      {
        id: 'brawler',
        name: 'Heavy Brawler',
        kind: 'held_out',
        loadout: 'sword_buckler',
        rulesetId: 'hema_blossfechten',
        elo: 980,
        glicko: createDefaultGlicko2(980, 80, 0.06, 15),
        botId: 'defensive',
      },
    ];

    const results: TournamentMatchResult[] = [
      {
        taskId: 0,
        redIdx: 0,
        blueIdx: 1,
        redWins: 3,
        blueWins: 1,
        draws: 0,
        doubleHits: 0,
        boutsRun: 4,
        avgDamageRed: 42,
        avgDamageBlue: 18,
      },
      {
        taskId: 1,
        redIdx: 0,
        blueIdx: 2,
        redWins: 4,
        blueWins: 0,
        draws: 0,
        doubleHits: 0,
        boutsRun: 4,
        avgDamageRed: 55,
        avgDamageBlue: 9,
      },
      {
        taskId: 2,
        redIdx: 1,
        blueIdx: 2,
        redWins: 2,
        blueWins: 1,
        draws: 1,
        doubleHits: 1,
        boutsRun: 4,
        avgDamageRed: 28,
        avgDamageBlue: 22,
      },
    ];

    const matrix = assembleTournamentPayoffMatrix(entrants, results, 4);

    // Exact antisymmetry on all off-diagonal pairs
    for (let i = 0; i < entrants.length; i++) {
      expect(matrix.winRates[i][i]).toBeNull();
      for (let j = i + 1; j < entrants.length; j++) {
        const a = matrix.winRates[i][j];
        const b = matrix.winRates[j][i];
        expect(a).not.toBeNull();
        expect(b).not.toBeNull();
        expect((a ?? 0) + (b ?? 0)).toBe(100);
      }
    }

    // Standings strictly sorted by conservativeRating descending
    expect(matrix.standings[0].entrantId).toBe('vet');
    for (let i = 1; i < matrix.standings.length; i++) {
      expect(matrix.standings[i - 1].conservativeRating).toBeGreaterThanOrEqual(
        matrix.standings[i].conservativeRating,
      );
    }
    expect(matrix.standings[0].glicko.rd).toBeLessThan(50);
    expect(matrix.standings[0].tournamentElo).toBe(
      Math.round(matrix.standings[0].glicko.rating),
    );
  });

  it('persists Glicko-2 in CombatStorage and migrates legacy Elo-only records', async () => {
    const storage = new CombatStorage();
    const template = getStarterCharacterBlueprints()[0];
    const now = Date.now();

    // Save a verified veteran and a legacy Elo-only high-raw-Elo record
    await storage.saveCharacter({
      ...template,
      id: 'char_veteran',
      name: 'Verified Master',
      loadout: 'longsword',
      morphology: DEFAULT_MORPHOLOGY,
      skillTier: 'Grandmaster',
      iterationsTrained: 600,
      elo: 1185,
      glicko: createDefaultGlicko2(1185, 42, 0.055, 48),
      createdAt: now,
    });

    await storage.saveCharacter({
      ...template,
      id: 'char_legacy',
      name: 'Legacy Elo Fighter',
      loadout: 'spear',
      morphology: DEFAULT_MORPHOLOGY,
      skillTier: 'Veteran',
      iterationsTrained: 0,
      elo: 1220,
      // Intentionally omit glicko to test backward-compatible migration
      glicko: undefined,
      createdAt: now + 1,
    });

    const list = await storage.listCharacters();
    expect(list.length).toBe(2);
    // Verified Master (1185 - 84 = 1101) must sort ahead of Legacy Provisional (1220 - 400 = 820)
    expect(list[0].id).toBe('char_veteran');
    expect(list[0].glicko?.rd).toBe(42);
    expect(list[1].id).toBe('char_legacy');
    expect(list[1].glicko).toBeDefined();
    expect(list[1].glicko?.rating).toBe(1220);
    expect(list[1].glicko?.rd).toBeGreaterThan(120);
  });
});
