'use client';

import {
  BrainCircuit,
  Droplets,
  Eye,
  Volume2,
  VolumeX,
  Wrench,
  Zap,
} from 'lucide-react';
import {
  getConflictUiMeta,
  getWeaponShortLabel,
} from '../lib/uiLabels';
import { getFighterColorScheme } from '../src/render/meshFactory';
import { InfoTooltip } from './InfoTooltip';
import type { BioEconomicLedger } from '../src/sim/bioEconomics';
import type {
  AnatomicalRegion,
  BoutPhase,
  CombatEvent,
  FighterStatusSnapshot,
  MatchFormat,
} from '../src/sim/types';

export type ActiveDrawer =
  | 'none'
  | 'match_setup'
  | 'ai_lab'
  | 'cast_replays'
  | 'debug';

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

interface HudOverlayProps {
  hud: HudSnapshot;
  paused: boolean;
  muted: boolean;
  activeDrawer: ActiveDrawer;
  showNeuralMind: boolean;
  showEnergyOverlay: boolean;
  hasNeuralMindData: boolean;
  rlTraining: boolean;
  rlGeneration: number;
  showHudBanners: boolean;
  isReplayActive: boolean;
  onReturnToTitle: () => void;
  onSelectModeTab: (tab: 'arena' | 'ai_lab' | 'cast_replays') => void;
  onToggleNeuralMind: () => void;
  onToggleEnergyOverlay: () => void;
  onToggleMute: () => void;
  onToggleBroadcastMode: () => void;
  onToggleDebugDrawer: () => void;
}

const REGION_SHORT_LABELS: Record<AnatomicalRegion, string> = {
  head: 'HEAD',
  chest: 'CHEST',
  abdomen: 'ABD',
  clavicleL: 'L-CLAV',
  clavicleR: 'R-CLAV',
  armL: 'L-ARM',
  armR: 'R-ARM',
  legL: 'L-LEG',
  legR: 'R-LEG',
};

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

function getBannerAccent(phase: BoutPhase, paused: boolean): string {
  if (paused) {
    return 'text-amber-200 border-amber-400/50 bg-[#251f12]/94';
  }
  switch (phase) {
    case 'AFTERBLOW_WINDOW':
      return 'text-amber-300 border-amber-500/50 bg-[#2b2214]/94';
    case 'YIELDED':
      return 'text-amber-200 border-amber-400/60 bg-[#2b2211]/94';
    case 'SURRENDER_ACCEPTED':
    case 'BLUFF_WIN':
      return 'text-emerald-200 border-emerald-400/60 bg-[#11281f]/94';
    case 'SURRENDER_EXECUTED':
      return 'text-rose-200 border-rose-500/65 bg-[#321218]/94';
    case 'ESCAPED':
      return 'text-sky-200 border-sky-400/60 bg-[#112333]/94';
    case 'DOUBLE_HIT':
      return 'text-rose-300 border-rose-500/50 bg-[#2c1519]/94';
    case 'CLEAN_HIT':
      return 'text-emerald-300 border-emerald-500/50 bg-[#12261e]/94';
    case 'KNOCKDOWN':
    case 'RING_OUT':
      return 'text-orange-300 border-orange-500/50 bg-[#2b1d12]/94';
    case 'CLINCH_RESET':
      return 'text-sky-300 border-sky-500/50 bg-[#132230]/94';
    default:
      return 'text-slate-200 border-white/12 bg-[#161a21]/92';
  }
}

function formatOutcomeLabel(outcome: BioEconomicLedger['outcome']): string {
  return outcome.replace(/_/g, ' ');
}

interface LimbInjuryTag {
  key: string;
  label: string;
  severe: boolean;
}

/**
 * Only returns localized limb indicators when a region is ACTUALLY injured
 * (integrity < 85%) or fractured. Zero green boxes at full health!
 */
function getActiveLimbInjuries(f: FighterStatusSnapshot): LimbInjuryTag[] {
  const phys = f.physiology;
  if (!phys) return [];
  const tags: LimbInjuryTag[] = [];
  const order: AnatomicalRegion[] = [
    'head',
    'chest',
    'abdomen',
    'clavicleR',
    'clavicleL',
    'armR',
    'armL',
    'legR',
    'legL',
  ];
  for (const id of order) {
    const r = phys.regions[id];
    if (!r) continue;
    if (r.fractured) {
      tags.push({
        key: id,
        label: `${REGION_SHORT_LABELS[id]} FRAC`,
        severe: true,
      });
    } else if (r.integrity < 0.85) {
      tags.push({
        key: id,
        label: `${REGION_SHORT_LABELS[id]} ${Math.round(r.integrity * 100)}%`,
        severe: r.integrity < 0.5,
      });
    }
  }
  return tags.slice(0, 3);
}

function getIncapacitationBadge(f: FighterStatusSnapshot): string {
  switch (f.incapacitationReason) {
    case 'CNS_KNOCKOUT':
      return 'CNS KO';
    case 'HEMORRHAGIC_COLLAPSE':
      return 'BLEED KO';
    case 'STRUCTURAL_COLLAPSE':
      return 'COLLAPSE';
    default:
      return 'KO';
  }
}

function renderStatusTags(f: FighterStatusSnapshot): Array<{ text: string; cls: string }> {
  const tags: Array<{ text: string; cls: string }> = [];
  if (f.alive === false || (f.consciousness ?? 1) <= 0.005) {
    tags.push({
      text: getIncapacitationBadge(f),
      cls: 'text-rose-200 border-rose-500/50 bg-rose-950/80',
    });
  } else if (f.yielded) {
    tags.push({ text: 'YIELDED', cls: 'text-amber-200 border-amber-400/55 bg-amber-950/80' });
  } else if (f.escaped) {
    tags.push({ text: 'FLED', cls: 'text-sky-200 border-sky-400/55 bg-sky-950/80' });
  } else {
    if ((f.physiology?.cnsShock ?? 0) > 0.22) {
      tags.push({
        text: `CONC ${Math.round(f.physiology?.peakHeadG ?? 0)}G`,
        cls: 'text-violet-200 border-violet-400/55 bg-violet-950/80',
      });
    }
    if ((f.physiology?.visceralKnockdownTimer ?? 0) > 0.05) {
      tags.push({ text: 'VISCERAL', cls: 'text-amber-200 border-amber-400/55 bg-amber-950/80' });
    }
    if (f.escalated) {
      tags.push({ text: 'ESCALATED', cls: 'text-orange-200 border-orange-400/55 bg-orange-950/80' });
    }
    if (!f.weaponHeld) {
      tags.push({ text: 'DISARMED', cls: 'text-sky-200 border-sky-500/50 bg-sky-950/80' });
    }
    if ((f.trippedRemaining ?? 0) > 0.05) {
      tags.push({ text: 'TRIPPED', cls: 'text-amber-200 border-amber-500/50 bg-amber-950/80' });
    }
    if (f.staggerRemaining > 0.08) {
      tags.push({ text: 'STAGGER', cls: 'text-amber-300 border-amber-500/45 bg-amber-950/75' });
    }
  }
  return tags.slice(0, 2);
}

export function HudOverlay({
  hud,
  paused,
  muted,
  activeDrawer,
  showNeuralMind,
  showEnergyOverlay,
  hasNeuralMindData,
  rlTraining,
  rlGeneration,
  showHudBanners,
  isReplayActive,
  onReturnToTitle,
  onSelectModeTab,
  onToggleNeuralMind,
  onToggleEnergyOverlay,
  onToggleMute,
  onToggleBroadcastMode,
  onToggleDebugDrawer,
}: HudOverlayProps) {
  const fighters =
    hud.fighters && hud.fighters.length > 0 ? hud.fighters : [hud.red, hud.blue];
  const isMultiFighter = fighters.length > 2;
  const redTeamFighters = fighters.filter(
    (f) => (f.team ?? (f.id.startsWith('red') ? 'red' : 'blue')) === 'red',
  );
  const blueTeamFighters = fighters.filter(
    (f) => (f.team ?? (f.id.startsWith('red') ? 'red' : 'blue')) === 'blue',
  );

  const isArenaActive =
    activeDrawer === 'none' ||
    activeDrawer === 'match_setup' ||
    activeDrawer === 'debug';

  const shouldShowBoutBanner =
    showHudBanners &&
    (paused ||
      isReplayActive ||
      hud.boutPhase !== 'ACTIVE' ||
      hud.clinchDuration > 0.6);

  const renderSingleFighterBlock = (
    f: FighterStatusSnapshot,
    side: 'red' | 'blue',
  ) => {
    const isRight = side === 'blue';
    const phys = f.physiology;
    const bio = f.bioenergetics;
    const consciousness = Math.max(0, Math.min(1, f.consciousness ?? phys?.consciousness ?? 1));
    const consciousnessPct = Math.round(consciousness * 100);
    const bloodFrac = phys ? Math.max(0, Math.min(1, phys.bloodFraction)) : 1;
    const bloodPct = Math.round(bloodFrac * 100);
    const bleedMlPerSec = phys?.bleedRateMlPerSec ?? 0;
    const cnsShock = phys?.cnsShock ?? 0;
    const isConcussed = cnsShock > 0.2;
    const isCritBleed = bloodFrac < 0.62;
    const showBlood = Boolean(phys && (bloodFrac < 0.96 || bleedMlPerSec > 8));

    const atpPcr = Math.max(0, Math.min(1, bio?.atpPcrFraction ?? 1));
    const aerobicReserve = Math.max(0, Math.min(1, 1 - (bio?.acidosis ?? 0)));
    const exceedingVo2 = Boolean(bio?.exceedingVo2Max);

    const consciousnessBarCls = isCritBleed
      ? 'bg-rose-500 animate-pulse'
      : isConcussed
        ? 'bg-amber-400 animate-pulse'
        : side === 'red'
          ? 'bg-[#d94136]'
          : 'bg-[#2b7de9]';

    const injuries = getActiveLimbInjuries(f);
    const statusTags = renderStatusTags(f);
    const displayName = f.name?.trim() || (side === 'red' ? 'Red Fighter' : 'Blue Fighter');
    const weaponShort = getWeaponShortLabel(f.weaponPreset);

    return (
      <div
        key={f.id}
        data-testid={`fighter-hud-${side}`}
        className="flex min-w-[164px] sm:min-w-[208px] flex-col gap-1"
      >
        <div
          className={`flex items-baseline justify-between gap-2 ${
            isRight ? 'flex-row-reverse' : ''
          }`}
        >
          <div
            className={`flex items-baseline gap-1.5 min-w-0 ${
              isRight ? 'flex-row-reverse' : ''
            }`}
          >
            <span
              className={`truncate font-display text-xs sm:text-sm font-bold tracking-wide ${
                side === 'red' ? 'text-[#f0645a]' : 'text-[#5ca0f2]'
              }`}
            >
              {displayName}
            </span>
            <span className="hidden sm:inline truncate font-mono text-[10px] text-slate-400">
              {weaponShort}
            </span>
          </div>
          <span
            data-testid={`consciousness-${side}`}
            title="Consciousness (Blood & CNS)"
            className={`shrink-0 font-mono text-[11px] font-semibold tabular-nums ${
              isCritBleed
                ? 'text-rose-300'
                : isConcussed
                  ? 'text-amber-300'
                  : 'text-slate-100'
            }`}
          >
            {consciousnessPct}%
          </span>
        </div>

        {/* Bar 1: Consciousness (flashes amber on concussion or crimson on critical bleed) */}
        <div
          title="Consciousness"
          className="h-2 w-full overflow-hidden rounded-[2px] bg-white/10"
        >
          <div
            className={`h-full transition-transform duration-150 ${consciousnessBarCls} ${
              isRight ? 'origin-right ml-auto' : 'origin-left'
            }`}
            style={{ transform: `scaleX(${consciousness})` }}
          />
        </div>

        {/* Bar 2: Reserve / Breath (amber aerobic headroom + white ATP-PCr burst overlay) */}
        <div
          data-testid={`reserve-bar-${side}`}
          title="Reserve / Breath (White: ATP-PCr Burst · Amber: Aerobic Headroom)"
          className="relative h-1.5 w-full overflow-hidden rounded-[2px] bg-white/10"
        >
          <div
            className={`absolute inset-0 bg-amber-400/60 transition-transform duration-150 ${
              isRight ? 'origin-right' : 'origin-left'
            } ${exceedingVo2 ? 'animate-pulse' : ''}`}
            style={{ transform: `scaleX(${aerobicReserve})` }}
          />
          <div
            className={`absolute inset-y-[1px] inset-x-0 bg-white/92 transition-transform duration-150 ${
              isRight ? 'origin-right' : 'origin-left'
            }`}
            style={{ transform: `scaleX(${atpPcr})` }}
          />
        </div>

        {/* Blood Bar (only when bleeding or blood loss has occurred) */}
        {showBlood && (
          <div
            data-testid={`blood-bar-${side}`}
            className={`flex items-center gap-1.5 ${
              isRight ? 'flex-row-reverse' : ''
            }`}
          >
            <Droplets className="h-2.5 w-2.5 shrink-0 text-rose-400" />
            <div className="h-1 flex-1 overflow-hidden rounded-[2px] bg-rose-950/70">
              <div
                className={`h-full bg-rose-500 transition-transform duration-150 ${
                  isRight ? 'origin-right ml-auto' : 'origin-left'
                }`}
                style={{ transform: `scaleX(${bloodFrac})` }}
              />
            </div>
            <span className="font-mono text-[9px] tabular-nums text-rose-300">
              {bloodPct}%
            </span>
          </div>
        )}

        {/* Active Status & Localized Limb Injuries ONLY (zero boxes at full health!) */}
        {(statusTags.length > 0 || injuries.length > 0) && (
          <div
            data-testid={`injury-strip-${side}`}
            className={`flex flex-wrap items-center gap-1 pt-0.5 ${
              isRight ? 'justify-end' : 'justify-start'
            }`}
          >
            {statusTags.map((t) => (
              <span
                key={t.text}
                className={`rounded-[2px] border px-1 py-0 font-mono text-[9px] font-semibold leading-tight ${t.cls}`}
              >
                {t.text}
              </span>
            ))}
            {injuries.map((inj) => (
              <span
                key={inj.key}
                className={`rounded-[2px] border px-1 py-0 font-mono text-[9px] font-semibold leading-tight tabular-nums ${
                  inj.severe
                    ? 'border-rose-500/55 bg-rose-950/80 text-rose-200'
                    : 'border-amber-500/45 bg-amber-950/75 text-amber-200'
                }`}
              >
                {inj.label}
              </span>
            ))}
          </div>
        )}
      </div>
    );
  };

  const renderCompactMultiRow = (
    f: FighterStatusSnapshot,
    align: 'left' | 'right',
  ) => {
    const scheme = getFighterColorScheme(f.id, f.team);
    const phys = f.physiology;
    const bio = f.bioenergetics;
    const consciousness = Math.max(0, Math.min(1, f.consciousness ?? phys?.consciousness ?? 1));
    const consciousnessPct = Math.round(consciousness * 100);
    const atpPcr = Math.max(0, Math.min(1, bio?.atpPcrFraction ?? 1));
    const aerobicReserve = Math.max(0, Math.min(1, 1 - (bio?.acidosis ?? 0)));
    const isDown = f.alive === false || consciousness <= 0.005;
    const isConcussed = (phys?.cnsShock ?? 0) > 0.2;
    const isCritBleed = (phys?.bloodFraction ?? 1) < 0.62;
    const injuries = getActiveLimbInjuries(f);
    const statusTags = renderStatusTags(f);
    const topTag = statusTags[0]
      ? statusTags[0]
      : injuries[0]
        ? {
            text: injuries[0].label,
            cls: injuries[0].severe
              ? 'text-rose-200 border-rose-500/50 bg-rose-950/80'
              : 'text-amber-200 border-amber-500/45 bg-amber-950/75',
          }
        : null;
    const shortName = f.name?.trim() || f.id.replace('_', ' ');

    return (
      <div
        key={f.id}
        data-testid={`fighter-row-${f.id}`}
        className={`flex min-w-[144px] sm:min-w-[174px] flex-col gap-0.5 ${
          isDown ? 'opacity-50' : ''
        }`}
      >
        <div
          className={`flex items-center justify-between gap-1.5 ${
            align === 'right' ? 'flex-row-reverse' : ''
          }`}
        >
          <div
            className={`flex items-center gap-1.5 min-w-0 ${
              align === 'right' ? 'flex-row-reverse' : ''
            }`}
          >
            <span
              className="h-2 w-2 shrink-0 rounded-[2px] border border-white/25"
              style={{ backgroundColor: scheme.uiHex }}
            />
            <span className="truncate font-display text-xs font-bold tracking-wide text-slate-100">
              {shortName}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {topTag && (
              <span
                className={`rounded-[2px] border px-1 py-0 font-mono text-[9px] font-semibold leading-tight ${topTag.cls}`}
              >
                {topTag.text}
              </span>
            )}
            <span className="font-mono text-[10px] font-semibold tabular-nums text-slate-200">
              {consciousnessPct}%
            </span>
          </div>
        </div>
        <div className="h-1.5 w-full overflow-hidden rounded-[2px] bg-white/10">
          <div
            className={`h-full transition-transform duration-150 ${
              align === 'right' ? 'origin-right ml-auto' : 'origin-left'
            } ${isCritBleed || isConcussed ? 'animate-pulse' : ''}`}
            style={{
              backgroundColor: isCritBleed
                ? '#f43f5e'
                : isConcussed
                  ? '#fbbf24'
                  : scheme.uiHex,
              transform: `scaleX(${consciousness})`,
            }}
          />
        </div>
        <div className="relative h-[3px] w-full overflow-hidden rounded-[1px] bg-white/10">
          <div
            className={`absolute inset-0 bg-amber-400/55 transition-transform duration-150 ${
              align === 'right' ? 'origin-right' : 'origin-left'
            }`}
            style={{ transform: `scaleX(${aerobicReserve})` }}
          />
          <div
            className={`absolute inset-0 bg-white/85 transition-transform duration-150 ${
              align === 'right' ? 'origin-right' : 'origin-left'
            }`}
            style={{ transform: `scaleX(${atpPcr})` }}
          />
        </div>
      </div>
    );
  };

  return (
    <header className="pointer-events-none fixed inset-x-0 top-0 z-20 flex flex-col items-center px-3 sm:px-4 pt-3">
      <div className="flex w-full max-w-[1400px] items-start justify-between gap-3">
        {/* Top Left: Minimal Brand Mark + Clean Mode Tabs (Ready for Day 3 Time Loop tab) */}
        <nav
          aria-label="Primary workspace modes"
          className="pointer-events-auto flex items-center gap-1 rounded-md border border-white/12 bg-[#12161e]/92 p-1 shadow-lg"
        >
          <button
            type="button"
            data-testid="btn-brand-title"
            title="Return to Title Screen"
            onClick={(e) => {
              e.currentTarget.blur();
              onReturnToTitle();
            }}
            className="rounded px-2.5 py-1 font-display text-sm font-bold tracking-[0.14em] text-amber-400 hover:bg-white/6 hover:text-amber-300 transition-colors select-none cursor-pointer"
          >
            AEGIS
          </button>
          <span aria-hidden="true" className="h-4 w-px bg-white/12" />
          <button
            type="button"
            data-testid="nav-tab-arena"
            aria-current={isArenaActive ? 'page' : undefined}
            onClick={(e) => {
              e.currentTarget.blur();
              onSelectModeTab('arena');
            }}
            className={`rounded px-2.5 py-1 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              isArenaActive
                ? 'bg-white/14 text-white'
                : 'text-slate-300 hover:bg-white/6 hover:text-white'
            }`}
          >
            Arena
          </button>
          <button
            type="button"
            data-testid="nav-tab-ai-lab"
            aria-current={activeDrawer === 'ai_lab' ? 'page' : undefined}
            onClick={(e) => {
              e.currentTarget.blur();
              onSelectModeTab('ai_lab');
            }}
            className={`rounded px-2.5 py-1 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              activeDrawer === 'ai_lab'
                ? 'bg-amber-500 text-[#121417]'
                : rlTraining
                  ? 'bg-amber-500/20 text-amber-300 hover:bg-amber-500/30'
                  : 'text-slate-300 hover:bg-white/6 hover:text-white'
            }`}
          >
            {rlTraining ? `AI Lab · G${rlGeneration}` : 'AI Lab'}
          </button>
          <button
            type="button"
            data-testid="nav-tab-cast-replays"
            aria-current={activeDrawer === 'cast_replays' ? 'page' : undefined}
            onClick={(e) => {
              e.currentTarget.blur();
              onSelectModeTab('cast_replays');
            }}
            className={`rounded px-2.5 py-1 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              activeDrawer === 'cast_replays'
                ? 'bg-amber-500 text-[#121417]'
                : 'text-slate-300 hover:bg-white/6 hover:text-white'
            }`}
          >
            Cast &amp; Replays
          </button>
        </nav>

        {/* Top Center: Sleek Minimal Fighter Status Strip */}
        <div
          className="pointer-events-auto mx-auto flex flex-col items-center gap-1.5"
          data-testid="scoreboard"
        >
          {isMultiFighter ? (
            <div
              data-testid="multi-fighter-scoreboard"
              className="flex items-center gap-3 rounded-md border border-white/12 bg-[#12161e]/92 px-3.5 py-2 shadow-lg"
            >
              <div className="flex flex-col gap-1.5">
                {redTeamFighters.map((f) => renderCompactMultiRow(f, 'left'))}
              </div>
              <div className="flex flex-col items-center border-x border-white/10 px-3 text-center">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-amber-300">
                  {(hud.matchFormat ?? '1v3').toUpperCase()} · R{hud.roundNumber}
                </span>
                <span className="font-mono text-xs font-semibold tabular-nums text-slate-100">
                  {hud.simTime.toFixed(1)}s
                </span>
              </div>
              <div className="flex flex-col gap-1.5">
                {blueTeamFighters.map((f) => renderCompactMultiRow(f, 'right'))}
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-3 rounded-md border border-white/12 bg-[#12161e]/92 px-3.5 py-2 shadow-lg">
              {renderSingleFighterBlock(hud.red, 'red')}
              <div className="flex flex-col items-center border-x border-white/10 px-2.5 text-center">
                <span className="font-mono text-[10px] font-medium tracking-wider text-slate-400">
                  R{hud.roundNumber}
                </span>
                <span className="font-mono text-xs font-semibold tabular-nums text-slate-100">
                  {hud.simTime.toFixed(1)}s
                </span>
              </div>
              {renderSingleFighterBlock(hud.blue, 'blue')}
            </div>
          )}

          {/* Bout Phase Banner (only when paused, replay, clinch, or bout resolution) */}
          {shouldShowBoutBanner && (
            <div
              data-testid="bout-banner"
              className={`flex items-center gap-2 rounded-[4px] border px-3 py-0.5 text-xs font-mono font-medium tracking-wide ${getBannerAccent(hud.boutPhase, paused)}`}
            >
              <span>
                {paused
                  ? 'PAUSED'
                  : hud.boutPhase === 'YIELDED'
                    ? hud.boutBannerText.replace(/\s*·\s*2\.5s WINDOW/i, '')
                    : hud.boutBannerText}
              </span>
              {hud.boutPhase === 'AFTERBLOW_WINDOW' &&
                hud.afterblowRemaining > 0 && (
                  <span className="tabular-nums text-amber-200">
                    · {hud.afterblowRemaining.toFixed(2)}s
                  </span>
                )}
              {hud.boutPhase === 'YIELDED' &&
                (hud.postYieldRemaining ?? 0) > 0 && (
                  <span className="tabular-nums text-amber-200">
                    · {(hud.postYieldRemaining ?? 0).toFixed(1)}s
                  </span>
                )}
              {hud.clinchDuration > 0.6 && hud.boutPhase === 'ACTIVE' && !paused && (
                <span className="tabular-nums text-sky-300">
                  · CLINCH {hud.clinchDuration.toFixed(1)}s
                </span>
              )}
            </div>
          )}

          {/* Compact Post-Bout Bio-Economic Ledger */}
          {showHudBanners &&
            RESOLVED_LEDGER_PHASES.has(hud.boutPhase) &&
            hud.redLedger &&
            hud.blueLedger && (
              <div
                data-testid="bio-economic-ledger"
                className="mt-0.5 grid grid-cols-2 gap-2 rounded-md border border-white/14 bg-[#12161e]/94 px-3 py-2 text-[10px] font-mono shadow-xl"
              >
                {(
                  [
                    {
                      side: hud.red.name ?? 'RED',
                      key: 'red',
                      color: 'text-[#f0645a]',
                      ledger: hud.redLedger,
                    },
                    {
                      side: hud.blue.name ?? 'BLUE',
                      key: 'blue',
                      color: 'text-[#5ca0f2]',
                      ledger: hud.blueLedger,
                    },
                  ] as const
                ).map(({ side, key, color, ledger }) => {
                  const mindset = getConflictUiMeta(ledger.conflictLevel);
                  return (
                    <div
                      key={key}
                      data-testid={`ledger-${key}`}
                      className="flex min-w-[196px] flex-col gap-1 border-white/8 first:border-r first:pr-2.5"
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className={`truncate font-display text-[11px] font-bold ${color}`}>
                            {side}
                          </span>
                          <span className="shrink-0 text-slate-400">
                            {mindset.shortLabel}
                          </span>
                        </div>
                        <span
                          className={`shrink-0 rounded-[2px] border px-1 text-[9px] font-semibold ${
                            ledger.worthIt
                              ? 'border-emerald-400/50 bg-emerald-950/70 text-emerald-200'
                              : 'border-rose-400/50 bg-rose-950/70 text-rose-200'
                          }`}
                        >
                          {ledger.worthIt ? 'WORTH IT' : 'COSTLY'}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[9px] text-slate-300">
                        <span className="truncate">
                          {formatOutcomeLabel(ledger.outcome)}
                        </span>
                        <InfoTooltip
                          term="bio_economic_roi"
                          className={`tabular-nums font-semibold ${
                            ledger.netFitness >= 0
                              ? 'text-emerald-300'
                              : 'text-rose-300'
                          }`}
                        >
                          Net {ledger.netFitness >= 0 ? '+' : ''}
                          {ledger.netFitness.toFixed(1)}
                        </InfoTooltip>
                      </div>
                      <div className="flex items-center justify-between gap-2 text-[9px] text-slate-400 tabular-nums">
                        <span>Reward +{ledger.prizeGained.toFixed(0)}</span>
                        <span>{ledger.caloriesBurned.toFixed(1)} kcal</span>
                        <span>Heal {ledger.healingDays}d</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
        </div>

        {/* Top Right: Compact Utility Buttons */}
        <div className="pointer-events-auto flex items-center gap-1.5">
          <button
            type="button"
            data-testid="btn-toggle-energy"
            aria-pressed={showEnergyOverlay}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleEnergyOverlay();
            }}
            title="Toggle Live Fighter Energy Telemetry (MET, Watts, VO2 Max, kcal)"
            className={`flex h-9 items-center gap-1.5 rounded-md border px-2.5 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              showEnergyOverlay
                ? 'border-amber-400/70 bg-amber-500/20 text-amber-200'
                : 'border-white/12 bg-[#12161e]/92 text-slate-300 hover:bg-[#1e2430] hover:text-white'
            }`}
          >
            <Zap className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden lg:inline">Energy</span>
          </button>

          <button
            type="button"
            data-testid="btn-toggle-ai-mind"
            aria-pressed={showNeuralMind}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleNeuralMind();
            }}
            title={
              hasNeuralMindData
                ? 'Toggle AI Mind live decision card'
                : 'Toggle AI Mind (activates when a trained AI fighter is in the arena)'
            }
            className={`flex h-9 items-center gap-1.5 rounded-md border px-2.5 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
              showNeuralMind
                ? 'border-amber-400/70 bg-amber-500/20 text-amber-200'
                : 'border-white/12 bg-[#12161e]/92 text-slate-300 hover:bg-[#1e2430] hover:text-white'
            }`}
          >
            <BrainCircuit className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden lg:inline">AI Mind</span>
          </button>

          <button
            type="button"
            data-testid="btn-toggle-audio"
            aria-label={muted ? 'Unmute audio' : 'Mute audio'}
            title={muted ? 'Unmute Audio (M)' : 'Mute Audio (M)'}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleMute();
            }}
            className="flex h-9 w-9 items-center justify-center rounded-md border border-white/12 bg-[#12161e]/92 text-slate-200 hover:bg-[#1e2430] hover:text-white transition-colors cursor-pointer"
          >
            {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </button>

          <button
            type="button"
            data-testid="btn-clean-view"
            aria-label="Clean cinematic view (H)"
            title="Clean View (H)"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleBroadcastMode();
            }}
            className="flex h-9 w-9 items-center justify-center rounded-md border border-white/12 bg-[#12161e]/92 text-slate-200 hover:bg-[#1e2430] hover:text-white transition-colors cursor-pointer"
          >
            <Eye className="h-4 w-4" />
          </button>

          <button
            type="button"
            data-testid="btn-open-debug"
            aria-expanded={activeDrawer === 'debug'}
            aria-label="Debug and physics tools"
            title="Debug & Physics Tools"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleDebugDrawer();
            }}
            className={`flex h-9 w-9 items-center justify-center rounded-md border transition-colors cursor-pointer ${
              activeDrawer === 'debug'
                ? 'border-amber-400/70 bg-amber-500 text-[#121417]'
                : 'border-white/12 bg-[#12161e]/92 text-slate-200 hover:bg-[#1e2430] hover:text-white'
            }`}
          >
            <Wrench className="h-4 w-4" />
          </button>
        </div>
      </div>
    </header>
  );
}
