'use client';

import { Brain, Pause, Play, RotateCcw, Volume2, VolumeX } from 'lucide-react';
import { getFighterColorScheme } from '../src/render/meshFactory';
import {
  getConflictProfile,
  type BioEconomicLedger,
} from '../src/sim/bioEconomics';
import type {
  BoutPhase,
  CombatEvent,
  FighterStatusSnapshot,
  MatchFormat,
} from '../src/sim/types';
import { AnatomicalMiniHud } from './AnatomicalMiniHud';

export interface HudSnapshot {
  simTime: number;
  boutPhase: BoutPhase;
  boutBannerText: string;
  afterblowRemaining: number;
  postYieldRemaining?: number;
  clinchDuration: number;
  roundNumber: number;
  red: FighterStatusSnapshot;
  blue: FighterStatusSnapshot;
  fighters?: FighterStatusSnapshot[];
  matchFormat?: MatchFormat;
  friendlyFire?: boolean;
  redLedger?: BioEconomicLedger;
  blueLedger?: BioEconomicLedger;
  lastEvent: CombatEvent | null;
  rulesetShortName: string;
  arenaName: string;
}

interface ScoreboardHUDProps {
  hud: HudSnapshot;
  paused: boolean;
  muted: boolean;
  rlLabOpen: boolean;
  rlTraining: boolean;
  rlGeneration: number;
  showAnatomyHud?: boolean;
  onTogglePause: () => void;
  onResetBout: () => void;
  onToggleMute: () => void;
  onToggleRlLab: () => void;
}

function getBannerAccent(phase: BoutPhase): string {
  switch (phase) {
    case 'AFTERBLOW_WINDOW':
      return 'text-amber-300 border-amber-500/50 bg-[#2b2214]';
    case 'YIELDED':
      return 'text-amber-200 border-amber-400/60 bg-[#2b2211]';
    case 'SURRENDER_ACCEPTED':
    case 'BLUFF_WIN':
      return 'text-emerald-200 border-emerald-400/60 bg-[#11281f]';
    case 'SURRENDER_EXECUTED':
      return 'text-rose-200 border-rose-500/65 bg-[#321218]';
    case 'ESCAPED':
      return 'text-sky-200 border-sky-400/60 bg-[#112333]';
    case 'DOUBLE_HIT':
      return 'text-rose-300 border-rose-500/50 bg-[#2c1519]';
    case 'CLEAN_HIT':
      return 'text-emerald-300 border-emerald-500/50 bg-[#12261e]';
    case 'KNOCKDOWN':
    case 'RING_OUT':
      return 'text-orange-300 border-orange-500/50 bg-[#2b1d12]';
    case 'CLINCH_RESET':
      return 'text-sky-300 border-sky-500/50 bg-[#132230]';
    default:
      return 'text-slate-200 border-white/12 bg-[#161a21]/92';
  }
}

const RESOLVED_LEDGER_PHASES = new Set<BoutPhase>([
  'CLEAN_HIT',
  'DOUBLE_HIT',
  'KNOCKDOWN',
  'RING_OUT',
  'SURRENDER_ACCEPTED',
  'BLUFF_WIN',
  'SURRENDER_EXECUTED',
  'ESCAPED',
]);

function formatOutcomeLabel(outcome: BioEconomicLedger['outcome']): string {
  return outcome.replace(/_/g, ' ');
}

export function ScoreboardHUD({
  hud,
  paused,
  muted,
  rlLabOpen,
  rlTraining,
  rlGeneration,
  showAnatomyHud = true,
  onTogglePause,
  onResetBout,
  onToggleMute,
  onToggleRlLab,
}: ScoreboardHUDProps) {
  const fighters =
    hud.fighters && hud.fighters.length > 0 ? hud.fighters : [hud.red, hud.blue];
  const isMultiFighter = fighters.length > 2;
  const redTeamFighters = fighters.filter(
    (f) => (f.team ?? (f.id.startsWith('red') ? 'red' : 'blue')) === 'red',
  );
  const blueTeamFighters = fighters.filter(
    (f) => (f.team ?? (f.id.startsWith('red') ? 'red' : 'blue')) === 'blue',
  );
  const redConscPct = Math.max(0, Math.min(100, (hud.red.consciousness ?? 1) * 100));
  const blueConscPct = Math.max(0, Math.min(100, (hud.blue.consciousness ?? 1) * 100));

  const renderCompactFighterRow = (f: FighterStatusSnapshot, align: 'left' | 'right') => {
    const scheme = getFighterColorScheme(f.id, f.team);
    const conscPct = Math.max(0, Math.min(100, (f.consciousness ?? 1) * 100));
    const isDown = f.alive === false || f.isKnockedDown || conscPct <= 0.5;
    const isTripped = (f.trippedRemaining ?? 0) > 0.05;
    const hasFracture = Boolean(
      f.physiology && Object.values(f.physiology.regions).some((r) => r.fractured),
    );
    const bloodPct = f.physiology ? Math.round(f.physiology.bloodFraction * 100) : 100;
    const statusTag = isDown
      ? { text: 'KO', cls: 'text-rose-300 border-rose-500/45 bg-rose-950/70' }
      : f.yielded
        ? { text: 'YIELD', cls: 'text-amber-200 border-amber-400/55 bg-amber-950/75' }
        : f.escaped
          ? { text: 'FLED', cls: 'text-sky-200 border-sky-400/55 bg-sky-950/75' }
          : f.escalated
            ? { text: 'ESC', cls: 'text-orange-200 border-orange-400/55 bg-orange-950/75' }
            : !f.weaponHeld
              ? { text: 'DISARM', cls: 'text-sky-300 border-sky-500/45 bg-sky-950/70' }
              : isTripped
                ? { text: 'TRIP', cls: 'text-amber-200 border-amber-500/45 bg-amber-950/70' }
                : hasFracture
                  ? { text: 'FRAC', cls: 'text-yellow-200 border-yellow-500/45 bg-yellow-950/70' }
                  : bloodPct < 88
                    ? { text: `${bloodPct}%B`, cls: 'text-rose-200 border-rose-500/40 bg-rose-950/60' }
                    : null;

    const shortLabel = (f.name ?? f.id.replace('_', ' ')).toUpperCase();

    return (
      <div
        key={f.id}
        data-testid={`fighter-row-${f.id}`}
        className={`flex min-w-[144px] sm:min-w-[172px] flex-col gap-0.5 ${
          isDown ? 'opacity-50' : ''
        }`}
      >
        <div
          className={`flex items-center justify-between gap-1.5 ${
            align === 'right' ? 'flex-row-reverse' : ''
          }`}
        >
          <div
            className={`flex items-center gap-1.5 ${
              align === 'right' ? 'flex-row-reverse' : ''
            }`}
          >
            <span
              className="h-2.5 w-2.5 shrink-0 rounded-[2px] border border-white/25"
              style={{ backgroundColor: scheme.uiHex }}
            />
            <span className="font-display text-xs font-bold tracking-wider text-slate-100 whitespace-nowrap">
              {shortLabel}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            {statusTag && (
              <span
                className={`rounded-[2px] border px-1 py-0 font-mono text-[9px] font-semibold leading-tight ${statusTag.cls}`}
              >
                {statusTag.text}
              </span>
            )}
            <span className="font-mono text-[11px] font-semibold tabular-nums text-slate-200">
              {Math.round(conscPct)}%
            </span>
          </div>
        </div>
        <div className="h-1.5 w-full overflow-hidden rounded-[2px] bg-white/10">
          <div
            className={`h-full transition-transform duration-150 ${
              align === 'right' ? 'origin-right ml-auto' : 'origin-left'
            }`}
            style={{
              backgroundColor: scheme.uiHex,
              transform: `scaleX(${conscPct / 100})`,
            }}
          />
        </div>
      </div>
    );
  };

  return (
    <div className="pointer-events-none fixed inset-x-0 top-0 z-20 flex flex-col items-center px-4 pt-3">
      <div className="flex w-full max-w-[1220px] items-start justify-between gap-4">
        {/* Top-Left Compact Title & Active Config Metadata (zero pills) */}
        <div className="pointer-events-auto hidden md:flex flex-col gap-0.5 rounded-md border border-white/10 bg-[#161a21]/92 px-3 py-2">
          <h1 className="font-display text-lg font-bold tracking-wide text-slate-100 leading-none">
            AEGIS COMBAT SIM
          </h1>
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400 whitespace-nowrap">
            <span>{hud.rulesetShortName}</span>
            <span aria-hidden="true">·</span>
            <span>{hud.arenaName}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums text-slate-300">
              {hud.matchFormat ?? '1v1'} · 360Hz
            </span>
          </div>
        </div>

        {/* Top-Center Live Scoreboard & Bout Banner */}
        <div
          className="pointer-events-auto mx-auto flex flex-col items-center gap-1.5"
          data-testid="scoreboard"
        >
          {isMultiFighter ? (
            <div
              data-testid="multi-fighter-scoreboard"
              className="flex items-center gap-3 rounded-md border border-white/12 bg-[#161a21]/94 px-3.5 py-2 shadow-lg"
            >
              {/* Red Team Stack */}
              <div className="flex flex-col gap-1.5">
                {redTeamFighters.map((f) => renderCompactFighterRow(f, 'left'))}
              </div>

              {/* Center Format, Round & Clock */}
              <div className="flex flex-col items-center border-x border-white/10 px-3 text-center">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-amber-300">
                  {(hud.matchFormat ?? '1v2').toUpperCase()} · RD {hud.roundNumber}
                </span>
                <span className="font-mono text-sm font-semibold tabular-nums text-slate-100">
                  {hud.simTime.toFixed(1)}s
                </span>
                <span
                  className={`font-mono text-[9px] tracking-wide ${
                    hud.friendlyFire === false ? 'text-slate-500' : 'text-rose-300'
                  }`}
                >
                  {hud.friendlyFire === false ? 'FF OFF' : 'FF LIVE'}
                </span>
              </div>

              {/* Blue Team Stack */}
              <div className="flex flex-col gap-1.5">
                {blueTeamFighters.map((f) => renderCompactFighterRow(f, 'right'))}
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-3 rounded-md border border-white/12 bg-[#161a21]/94 px-3.5 py-2 shadow-lg">
              {showAnatomyHud && (
                <div className="pr-2 border-r border-white/10">
                  <AnatomicalMiniHud side="red" physiology={hud.red.physiology} />
                </div>
              )}

              {/* RED Fighter */}
              <div className="flex min-w-[126px] sm:min-w-[162px] flex-col gap-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-display text-sm font-bold tracking-wider text-[#f0645a]">
                    RED
                  </span>
                  <span className="font-mono text-xs text-slate-400 truncate max-w-[115px]">
                    {hud.red.weaponHeld ? hud.red.intentLabel : 'DISARMED'}
                  </span>
                  <span
                    className="font-mono text-base font-semibold tabular-nums text-white"
                    data-testid="score-red"
                  >
                    {hud.red.score >= 0 ? `+${hud.red.score.toFixed(1)}` : hud.red.score.toFixed(1)}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-[2px] bg-white/10">
                  <div
                    className="h-full bg-[#d94136] transition-transform duration-150 origin-left"
                    style={{ transform: `scaleX(${redConscPct / 100})` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
                  <span>{Math.round(redConscPct)}% CONSC</span>
                  <div className="flex items-center gap-1.5">
                    {hud.red.yielded && <span className="text-amber-300">YIELD</span>}
                    {hud.red.escalated && <span className="text-orange-300">ESC</span>}
                    {hud.red.staggerRemaining > 0.05 && (
                      <span className="text-amber-400">STAGGER</span>
                    )}
                    {hud.red.conflictLevel && (
                      <span className="text-[10px] text-slate-500">
                        {getConflictProfile(hud.red.conflictLevel).shortLabel}
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Center Round & Clock */}
              <div className="flex flex-col items-center border-x border-white/10 px-3 text-center">
                <span className="text-[10px] font-medium tracking-wider text-slate-400">
                  RD {hud.roundNumber}
                </span>
                <span className="font-mono text-sm font-semibold tabular-nums text-slate-100">
                  {hud.simTime.toFixed(1)}s
                </span>
              </div>

              {/* BLUE Fighter */}
              <div className="flex min-w-[126px] sm:min-w-[162px] flex-col gap-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span
                    className="font-mono text-base font-semibold tabular-nums text-white"
                    data-testid="score-blue"
                  >
                    {hud.blue.score >= 0
                      ? `+${hud.blue.score.toFixed(1)}`
                      : hud.blue.score.toFixed(1)}
                  </span>
                  <span className="font-mono text-xs text-slate-400 truncate max-w-[115px] text-right">
                    {hud.blue.weaponHeld ? hud.blue.intentLabel : 'DISARMED'}
                  </span>
                  <span className="font-display text-sm font-bold tracking-wider text-[#5ca0f2]">
                    BLUE
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-[2px] bg-white/10">
                  <div
                    className="h-full bg-[#2b7de9] transition-transform duration-150 origin-right ml-auto"
                    style={{ transform: `scaleX(${blueConscPct / 100})` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
                  <div className="flex items-center gap-1.5">
                    {hud.blue.conflictLevel && (
                      <span className="text-[10px] text-slate-500">
                        {getConflictProfile(hud.blue.conflictLevel).shortLabel}
                      </span>
                    )}
                    {hud.blue.staggerRemaining > 0.05 && (
                      <span className="text-amber-400">STAGGER</span>
                    )}
                    {hud.blue.escalated && <span className="text-orange-300">ESC</span>}
                    {hud.blue.yielded && <span className="text-amber-300">YIELD</span>}
                  </div>
                  <span>{Math.round(blueConscPct)}% CONSC</span>
                </div>
              </div>

              {showAnatomyHud && (
                <div className="pl-2 border-l border-white/10">
                  <AnatomicalMiniHud side="blue" physiology={hud.blue.physiology} />
                </div>
              )}
            </div>
          )}

          {/* Bout State Banner */}
          <div
            data-testid="bout-banner"
            className={`flex items-center gap-2 rounded-[4px] border px-3 py-0.5 text-xs font-mono font-medium tracking-wide ${getBannerAccent(hud.boutPhase)}`}
          >
            <span>
              {paused
                ? 'PAUSED'
                : hud.boutPhase === 'YIELDED'
                  ? hud.boutBannerText.replace(/\s*·\s*2\.5s WINDOW/i, '')
                  : hud.boutBannerText}
            </span>
            {hud.boutPhase === 'AFTERBLOW_WINDOW' && hud.afterblowRemaining > 0 && (
              <span className="tabular-nums text-amber-200">
                · {hud.afterblowRemaining.toFixed(2)}s
              </span>
            )}
            {hud.boutPhase === 'YIELDED' && (hud.postYieldRemaining ?? 0) > 0 && (
              <span className="tabular-nums text-amber-200">
                · {(hud.postYieldRemaining ?? 0).toFixed(1)}s WINDOW
              </span>
            )}
            {hud.clinchDuration > 0.6 && hud.boutPhase === 'ACTIVE' && (
              <span className="tabular-nums text-sky-300">
                · CLINCH {hud.clinchDuration.toFixed(1)}s
              </span>
            )}
          </div>

          {/* Compact Post-Bout Bio-Economic Ledger (strictly hidden in Broadcast Mode H) */}
          {RESOLVED_LEDGER_PHASES.has(hud.boutPhase) && hud.redLedger && hud.blueLedger && (
            <div
              data-testid="bio-economic-ledger"
              className="mt-0.5 grid grid-cols-2 gap-2 rounded-md border border-white/14 bg-[#12161e]/94 px-3 py-2 text-[10px] font-mono shadow-xl backdrop-blur-md"
            >
              {(
                [
                  { side: 'RED', color: 'text-[#f0645a]', ledger: hud.redLedger },
                  { side: 'BLUE', color: 'text-[#5ca0f2]', ledger: hud.blueLedger },
                ] as const
              ).map(({ side, color, ledger }) => {
                const prof = getConflictProfile(ledger.conflictLevel);
                return (
                  <div
                    key={side}
                    data-testid={`ledger-${side.toLowerCase()}`}
                    className="flex min-w-[204px] flex-col gap-1 border-white/8 first:border-r first:pr-2.5"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5">
                        <span className={`font-display text-[11px] font-bold ${color}`}>
                          {side}
                        </span>
                        <span className="text-slate-400">{prof.shortLabel}</span>
                        {ledger.escalated && (
                          <span className="rounded-[2px] border border-orange-400/50 bg-orange-950/70 px-1 text-[9px] text-orange-200">
                            ESCALATED
                          </span>
                        )}
                      </div>
                      <span
                        className={`rounded-[2px] border px-1 text-[9px] font-semibold ${
                          ledger.worthIt
                            ? 'border-emerald-400/50 bg-emerald-950/70 text-emerald-200'
                            : 'border-rose-400/50 bg-rose-950/70 text-rose-200'
                        }`}
                      >
                        {ledger.worthIt ? 'WORTH IT' : 'PYRRHIC'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[9px] text-slate-300">
                      <span className="truncate">{formatOutcomeLabel(ledger.outcome)}</span>
                      <span
                        className={`tabular-nums font-semibold ${
                          ledger.netFitness >= 0 ? 'text-emerald-300' : 'text-rose-300'
                        }`}
                      >
                        ROI {ledger.netFitness >= 0 ? '+' : ''}
                        {ledger.netFitness.toFixed(1)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[9px] text-slate-400 tabular-nums">
                      <span>Prize +{ledger.prizeGained.toFixed(0)}</span>
                      <span>Cal -{ledger.caloriesCost.toFixed(1)}</span>
                      <span>Heal {ledger.healingDays}d</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Top-Right Compact Action Controls */}
        <div className="pointer-events-auto flex items-center gap-1.5">
          <button
            type="button"
            data-testid="btn-open-rl-lab"
            aria-expanded={rlLabOpen}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleRlLab();
            }}
            title="Toggle Micro-RL Emergence Lab (L)"
            className={`flex h-9 items-center gap-1.5 rounded-md border px-3 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              rlLabOpen || rlTraining
                ? 'border-amber-400/70 bg-amber-500 text-[#121417] hover:bg-amber-400'
                : 'border-white/14 bg-[#161a21]/92 text-slate-100 hover:bg-[#232934] hover:text-white'
            }`}
          >
            <Brain className="h-3.5 w-3.5" />
            <span>
              {rlTraining
                ? `RL G${rlGeneration}`
                : 'Micro-RL Lab'}
            </span>
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onTogglePause();
            }}
            aria-label={paused ? 'Resume simulation' : 'Pause simulation'}
            title={paused ? 'Resume (Space)' : 'Pause (Space)'}
            className="flex h-9 w-9 items-center justify-center rounded-md border border-white/12 bg-[#161a21]/92 text-slate-200 hover:bg-[#232934] hover:text-white transition-colors cursor-pointer"
          >
            {paused ? <Play className="h-4 w-4" /> : <Pause className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onResetBout();
            }}
            aria-label="Reset bout"
            title="Reset Bout (R)"
            className="flex h-9 w-9 items-center justify-center rounded-md border border-white/12 bg-[#161a21]/92 text-slate-200 hover:bg-[#232934] hover:text-white transition-colors cursor-pointer"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleMute();
            }}
            aria-label={muted ? 'Unmute audio' : 'Mute audio'}
            title={muted ? 'Unmute (M)' : 'Mute (M)'}
            className="flex h-9 w-9 items-center justify-center rounded-md border border-white/12 bg-[#161a21]/92 text-slate-200 hover:bg-[#232934] hover:text-white transition-colors cursor-pointer"
          >
            {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </div>
  );
}
