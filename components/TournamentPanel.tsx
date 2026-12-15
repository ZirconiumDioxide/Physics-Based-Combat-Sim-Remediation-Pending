'use client';

import { BookmarkPlus, Play, Swords, Trash2, Trophy } from 'lucide-react';
import { useState } from 'react';
import {
  conservativeRating,
  ensureGlicko2,
  formatGlicko2,
  ratingConfidenceBadge,
} from '../src/rl/glicko2';
import type { HeldOutBotId } from '../src/rl/policyController';
import type {
  TournamentEntrant,
  TournamentPayoffMatrix,
} from '../src/rl/trainer/tournament';
import type { TrainerSimEnv } from '../src/rl/trainer/types';
import { getWeaponSpec } from '../src/sim/equipment';
import type { StoredFighterRecord } from '../src/storage/db';
import { InfoTooltip } from './InfoTooltip';

interface TournamentPanelProps {
  savedFighters: StoredFighterRecord[];
  simEnv: TrainerSimEnv;
  generation: number;
  redElo: number;
  blueElo: number;
  coEvolutionEnabled: boolean;
  isRunningTournament: boolean;
  tournamentMatrix: TournamentPayoffMatrix | null;
  onSaveChampion: (name: string, side: 'red' | 'blue') => Promise<void>;
  onLoadFighter: (fighter: StoredFighterRecord, side: 'red' | 'blue') => void;
  onDeleteFighter: (id: string) => Promise<void>;
  onRunTournament: (
    entrants: TournamentEntrant[],
    boutsPerPair: number,
  ) => Promise<void>;
}

interface BuiltinBotOption {
  id: string;
  botId: HeldOutBotId;
  name: string;
  elo: number;
  defaultSelected: boolean;
}

const BUILTIN_BOTS: BuiltinBotOption[] = [
  {
    id: 'builtin-aggressive',
    botId: 'aggressive',
    name: 'Aggressive Bot',
    elo: 1080,
    defaultSelected: true,
  },
  {
    id: 'builtin-defensive',
    botId: 'defensive',
    name: 'Defensive Bot',
    elo: 1160,
    defaultSelected: true,
  },
  {
    id: 'builtin-passive',
    botId: 'passive',
    name: 'Passive Bot',
    elo: 900,
    defaultSelected: false,
  },
];

function cellColorClass(winPct: number | null): string {
  if (winPct === null) return 'bg-[#12161d] text-slate-600';
  if (winPct >= 75) return 'bg-emerald-500/30 text-emerald-200';
  if (winPct >= 55) return 'bg-emerald-500/15 text-emerald-300';
  if (winPct >= 45) return 'bg-amber-500/15 text-amber-200';
  if (winPct >= 25) return 'bg-rose-500/15 text-rose-300';
  return 'bg-rose-500/30 text-rose-200';
}

function shortLoadoutLabel(loadoutId: StoredFighterRecord['loadout']): string {
  const spec = getWeaponSpec(loadoutId);
  return spec.label;
}

export function TournamentPanel({
  savedFighters,
  simEnv,
  generation,
  redElo,
  blueElo,
  coEvolutionEnabled,
  isRunningTournament,
  tournamentMatrix,
  onSaveChampion,
  onLoadFighter,
  onDeleteFighter,
  onRunTournament,
}: TournamentPanelProps) {
  const [championName, setChampionName] = useState('');
  const [savingSide, setSavingSide] = useState<'red' | 'blue' | null>(null);
  const [boutsPerPair, setBoutsPerPair] = useState(2);
  const [toggledIds, setToggledIds] = useState<Record<string, boolean>>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const isSelected = (id: string, defaultChecked: boolean): boolean =>
    toggledIds[id] ?? defaultChecked;

  const toggleEntrant = (id: string, defaultChecked: boolean) => {
    setToggledIds((prev) => ({
      ...prev,
      [id]: !(prev[id] ?? defaultChecked),
    }));
  };

  const handleSave = async (side: 'red' | 'blue') => {
    setErrorMsg(null);
    setSavingSide(side);
    try {
      await onSaveChampion(championName, side);
      setChampionName('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save fighter');
    } finally {
      setSavingSide(null);
    }
  };

  const selectedEntrants: TournamentEntrant[] = [];
  for (const f of savedFighters) {
    if (isSelected(f.id, true)) {
      const isRL2 = f.engine === 'rl2' && Boolean(f.rl2Policy);
      selectedEntrants.push({
        id: f.id,
        name: f.name,
        kind: isRL2 ? 'rl2' : 'neural',
        loadout: f.loadout,
        rulesetId: f.rulesetId,
        elo: f.elo,
        glicko: ensureGlicko2(f.glicko, f.elo),
        weights: isRL2 ? undefined : f.weights,
        rl2Policy: isRL2 ? f.rl2Policy : undefined,
        fullBodyUnlock: f.fullBodyUnlock,
      });
    }
  }
  for (const bot of BUILTIN_BOTS) {
    if (isSelected(bot.id, bot.defaultSelected)) {
      selectedEntrants.push({
        id: bot.id,
        name: bot.name,
        kind: 'held_out',
        loadout: simEnv.blueLoadout,
        rulesetId: simEnv.rulesetId,
        elo: bot.elo,
        botId: bot.botId,
        seed: bot.botId === 'aggressive' ? 8101 : bot.botId === 'defensive' ? 8202 : 8303,
      });
    }
  }

  const handleRun = async () => {
    if (selectedEntrants.length < 2) {
      setErrorMsg('Select at least 2 entrants to run a tournament.');
      return;
    }
    setErrorMsg(null);
    try {
      await onRunTournament(selectedEntrants, boutsPerPair);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Tournament failed');
    }
  };

  return (
    <div className="space-y-3" data-testid="league-tab-panel">
      {/* Save Current Champion to Persistent Fighter Library */}
      <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Save Champion to Library
          </span>
          <span className="font-mono text-[10px] text-slate-400 tabular-nums">
            G{generation} · R:{redElo}
            {coEvolutionEnabled ? ` / B:${blueElo}` : ''}
          </span>
        </div>

        <input
          type="text"
          data-testid="input-fighter-name"
          value={championName}
          onChange={(e) => setChampionName(e.target.value)}
          placeholder={`e.g. Spear Master G${generation}`}
          className="h-8 w-full rounded border border-white/12 bg-[#12161d] px-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-500 focus:outline-none"
        />

        <div className="flex items-center gap-2">
          <button
            type="button"
            data-testid="btn-save-red-fighter"
            disabled={savingSide !== null}
            onClick={() => void handleSave('red')}
            className="flex flex-1 items-center justify-center gap-1.5 rounded border border-rose-400/40 bg-rose-500/18 px-2.5 py-1.5 text-[11px] font-medium text-rose-100 hover:bg-rose-500/28 disabled:opacity-50 whitespace-nowrap transition-colors cursor-pointer"
          >
            <BookmarkPlus className="h-3.5 w-3.5 shrink-0" />
            <span>{savingSide === 'red' ? 'Saving...' : 'Save Red Champ'}</span>
          </button>

          {coEvolutionEnabled && (
            <button
              type="button"
              data-testid="btn-save-blue-fighter"
              disabled={savingSide !== null}
              onClick={() => void handleSave('blue')}
              className="flex flex-1 items-center justify-center gap-1.5 rounded border border-sky-400/40 bg-sky-500/18 px-2.5 py-1.5 text-[11px] font-medium text-sky-100 hover:bg-sky-500/28 disabled:opacity-50 whitespace-nowrap transition-colors cursor-pointer"
            >
              <BookmarkPlus className="h-3.5 w-3.5 shrink-0" />
              <span>{savingSide === 'blue' ? 'Saving...' : 'Save Blue Champ'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Saved Fighter Library */}
      <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Fighter Library ({savedFighters.length})
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            IndexedDB
          </span>
        </div>

        {savedFighters.length === 0 ? (
          <p className="text-[11px] text-slate-400">
            No saved fighters yet. Train a champion and save it above to build your
            cross-discipline roster.
          </p>
        ) : (
          <div className="max-h-[168px] space-y-1.5 overflow-y-auto pr-0.5">
            {savedFighters.map((fighter) => (
              <div
                key={fighter.id}
                data-testid="saved-fighter-card"
                className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2 py-1.5"
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate text-xs font-medium text-slate-100">
                    {fighter.name}
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400 tabular-nums">
                    <span className="shrink-0 whitespace-nowrap text-sky-300">
                      {fighter.engine === 'rl2' ? 'RL2' : 'ES'}
                    </span>
                    {(() => {
                      const g = ensureGlicko2(fighter.glicko, fighter.elo);
                      const conf = ratingConfidenceBadge(g.rd);
                      return (
                        <InfoTooltip
                          term="glicko2"
                          detail={`${conf} · Rank ${Math.round(conservativeRating(g))} · σ=${g.volatility.toFixed(3)}`}
                          className="shrink-0"
                        >
                          <span className="whitespace-nowrap text-amber-400">
                            {formatGlicko2(g)}
                          </span>
                        </InfoTooltip>
                      );
                    })()}
                    <span className="shrink-0 whitespace-nowrap">
                      G{fighter.generation}
                    </span>
                    <span className="truncate">
                      {shortLoadoutLabel(fighter.loadout)}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    title="Load into Red fighter slot"
                    onClick={() => onLoadFighter(fighter, 'red')}
                    className="rounded border border-rose-400/35 bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/30 transition-colors cursor-pointer"
                  >
                    Red
                  </button>
                  <button
                    type="button"
                    title="Load into Blue fighter slot"
                    onClick={() => onLoadFighter(fighter, 'blue')}
                    className="rounded border border-sky-400/35 bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-200 hover:bg-sky-500/30 transition-colors cursor-pointer"
                  >
                    Blue
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${fighter.name}`}
                    onClick={() => void onDeleteFighter(fighter.id)}
                    className="flex h-6 w-6 items-center justify-center rounded border border-white/10 bg-[#1c222d] text-slate-400 hover:text-rose-300 transition-colors cursor-pointer"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Cross-Discipline Round-Robin Tournament Controls */}
      <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Swords className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span className="truncate text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              Round-Robin Tournament
            </span>
          </div>
          <select
            aria-label="Bouts per pair"
            value={boutsPerPair}
            onChange={(e) => setBoutsPerPair(parseInt(e.target.value, 10))}
            className="h-6 rounded border border-white/12 bg-[#12161d] px-1.5 font-mono text-[10px] text-slate-200 focus:border-amber-500 focus:outline-none"
          >
            <option value={1}>1 bout/pair</option>
            <option value={2}>2 bouts/pair</option>
            <option value={3}>3 bouts/pair</option>
          </select>
        </div>

        {/* Entrant Checkboxes */}
        <div className="space-y-1">
          <div className="text-[10px] text-slate-400">
            Select entrants ({selectedEntrants.length} active):
          </div>
          <div className="grid grid-cols-1 gap-1 max-h-[126px] overflow-y-auto pr-0.5">
            {savedFighters.map((f) => {
              const checked = isSelected(f.id, true);
              return (
                <label
                  key={f.id}
                  className="flex items-center justify-between gap-2 rounded bg-[#12161d] px-2 py-1 text-[11px] text-slate-200 cursor-pointer select-none"
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleEntrant(f.id, true)}
                      className="accent-amber-500 shrink-0"
                    />
                    <span className="truncate">{f.name}</span>
                  </span>
                  <span className="font-mono text-[10px] text-slate-400 shrink-0">
                    {shortLoadoutLabel(f.loadout)}
                  </span>
                </label>
              );
            })}

            {BUILTIN_BOTS.map((bot) => {
              const checked = isSelected(bot.id, bot.defaultSelected);
              return (
                <label
                  key={bot.id}
                  className="flex items-center justify-between gap-2 rounded bg-[#12161d] px-2 py-1 text-[11px] text-slate-300 cursor-pointer select-none"
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleEntrant(bot.id, bot.defaultSelected)}
                      className="accent-amber-500 shrink-0"
                    />
                    <span className="truncate">{bot.name}</span>
                  </span>
                  <span className="font-mono text-[10px] text-slate-500 shrink-0">
                    Baseline
                  </span>
                </label>
              );
            })}
          </div>
        </div>

        <button
          type="button"
          data-testid="btn-run-tournament"
          disabled={isRunningTournament || selectedEntrants.length < 2}
          onClick={() => void handleRun()}
          className="flex w-full items-center justify-center gap-1.5 rounded bg-amber-500 px-3 py-2 text-xs font-semibold text-[#121417] hover:bg-amber-400 disabled:opacity-50 transition-colors cursor-pointer"
        >
          <Play className="h-3.5 w-3.5 shrink-0" />
          <span>
            {isRunningTournament
              ? 'Running Round-Robin...'
              : `Run Round-Robin (${selectedEntrants.length} Fighters)`}
          </span>
        </button>

        {errorMsg && (
          <p className="text-[11px] text-rose-300">{errorMsg}</p>
        )}
      </div>

      {/* Tournament Standings & NxN Payoff Matrix */}
      {tournamentMatrix && (
        <div
          data-testid="payoff-matrix"
          className="space-y-2.5 rounded border border-white/10 bg-[#191f29] p-2.5"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0">
              <Trophy className="h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span className="truncate text-[11px] font-semibold text-slate-200">
                Payoff Matrix (Win %)
              </span>
            </div>
            <span className="font-mono text-[10px] text-slate-400 whitespace-nowrap shrink-0 tabular-nums">
              {tournamentMatrix.boutsPerPair} bout/pair
            </span>
          </div>

          {/* Standings Table */}
          <div className="overflow-hidden rounded border border-white/8 bg-[#12161d]">
            <table className="w-full text-left font-mono text-[10px] tabular-nums">
              <thead>
                <tr className="border-b border-white/8 text-slate-400">
                  <th className="px-2 py-1 font-medium">#</th>
                  <th className="px-1.5 py-1 font-medium">Fighter</th>
                  <th className="px-1.5 py-1 font-medium text-right">W-L-D</th>
                  <th className="px-2 py-1 font-medium text-right">
                    <span className="inline-flex items-center justify-end gap-1">
                      <span>Glicko-2</span>
                      <InfoTooltip term="conservative_rating" />
                    </span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {tournamentMatrix.standings.map((row, idx) => {
                  const g = ensureGlicko2(row.glicko, row.tournamentElo);
                  const conf = ratingConfidenceBadge(g.rd);
                  return (
                    <tr
                      key={row.entrantId}
                      className="border-t border-white/6 text-slate-200"
                    >
                      <td className="px-2 py-1 text-slate-400">{idx + 1}</td>
                      <td className="max-w-[120px] truncate px-1.5 py-1">
                        {row.name}
                      </td>
                      <td className="px-1.5 py-1 text-right text-slate-300">
                        {row.wins}-{row.losses}-{row.draws}
                      </td>
                      <td className="px-2 py-1 text-right font-semibold text-amber-400 whitespace-nowrap">
                        <InfoTooltip
                          term="rating_rd"
                          detail={`${conf} · Rank ${Math.round(row.conservativeRating)} · σ=${g.volatility.toFixed(3)}`}
                        >
                          <span>{formatGlicko2(g)}</span>
                        </InfoTooltip>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Color-Coded NxN Pairwise Win-Rate Grid */}
          <div className="overflow-x-auto rounded border border-white/8 bg-[#12161d] p-1.5">
            <table className="w-full border-collapse font-mono text-[10px] tabular-nums">
              <thead>
                <tr>
                  <th className="px-1 py-1 text-left text-slate-500">Row vs Col</th>
                  {tournamentMatrix.entrants.map((e, colIdx) => (
                    <th
                      key={e.id}
                      title={e.name}
                      className="px-1 py-1 text-center text-slate-400"
                    >
                      F{colIdx + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tournamentMatrix.entrants.map((rowEntrant, rIdx) => (
                  <tr key={rowEntrant.id}>
                    <td
                      title={rowEntrant.name}
                      className="max-w-[96px] truncate px-1 py-1 text-slate-300"
                    >
                      F{rIdx + 1} {rowEntrant.name}
                    </td>
                    {tournamentMatrix.winRates[rIdx].map((pct, cIdx) => (
                      <td
                        key={`${rowEntrant.id}-${cIdx}`}
                        className={`border border-[#191f29] px-1 py-1 text-center font-semibold ${cellColorClass(pct)}`}
                      >
                        {pct === null ? '—' : `${pct}%`}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
