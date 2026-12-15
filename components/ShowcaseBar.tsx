'use client';

import {
  Flame,
  Gauge,
  Hand,
  Pause,
  Play,
  RotateCcw,
  Shield,
  SlidersHorizontal,
  Sparkles,
  Swords,
  Users,
  X,
} from 'lucide-react';
import {
  SHOWCASE_PRESETS,
  type ShowcasePreset,
  type ShowcasePresetId,
} from '../lib/uiLabels';

interface ShowcaseBarProps {
  paused: boolean;
  timeScale: number;
  showcasesOpen: boolean;
  activeShowcaseId: ShowcasePresetId | null;
  matchSetupOpen: boolean;
  showOnboardingHint: boolean;
  drawerOpen: boolean;
  onTogglePause: () => void;
  onCycleSpeed: () => void;
  onResetBout: () => void;
  onToggleShowcases: () => void;
  onSelectShowcase: (preset: ShowcasePreset) => void;
  onToggleMatchSetup: () => void;
  onDismissOnboardingHint: () => void;
}

function renderPresetIcon(id: ShowcasePresetId) {
  switch (id) {
    case 'sword_duel':
      return <Swords className="h-3.5 w-3.5 shrink-0" />;
    case 'david_vs_goliath':
      return <Shield className="h-3.5 w-3.5 shrink-0" />;
    case 'courtyard_ambush':
      return <Users className="h-3.5 w-3.5 shrink-0" />;
    case 'misjudged_brawl':
      return <Flame className="h-3.5 w-3.5 shrink-0" />;
    case 'heavyweight_boxing':
      return <Hand className="h-3.5 w-3.5 shrink-0" />;
  }
}

function formatSpeedLabel(scale: number): string {
  if (Math.abs(scale - 0.25) < 0.04) return '0.25x';
  if (Math.abs(scale - 0.5) < 0.04) return '0.5x';
  if (Math.abs(scale - 1.0) < 0.04) return '1x';
  return `${scale.toFixed(2)}x`;
}

export function ShowcaseBar({
  paused,
  timeScale,
  showcasesOpen,
  activeShowcaseId,
  matchSetupOpen,
  showOnboardingHint,
  drawerOpen,
  onTogglePause,
  onCycleSpeed,
  onResetBout,
  onToggleShowcases,
  onSelectShowcase,
  onToggleMatchSetup,
  onDismissOnboardingHint,
}: ShowcaseBarProps) {
  return (
    <div
      className={`pointer-events-none fixed inset-x-0 bottom-3 z-20 flex flex-col items-center gap-2 px-3 transition-[padding] duration-200 ${
        drawerOpen ? 'lg:pr-[396px]' : ''
      }`}
    >
      {/* Subtle Auto-Fading / Dismissible First-Visit Control Hint */}
      {showOnboardingHint && !showcasesOpen && (
        <div
          data-testid="onboarding-hint"
          className="pointer-events-auto flex items-center gap-2 rounded-md border border-white/10 bg-[#12161e]/88 px-3 py-1 text-[11px] text-slate-300 shadow-lg"
        >
          <span>
            Pick a Showcase fight below · Drag to orbit · Space to pause · H for
            cinematic view
          </span>
          <button
            type="button"
            aria-label="Dismiss hint"
            onClick={onDismissOnboardingHint}
            className="text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      )}

      {/* Collapsible 5-Card One-Click Showcase Strip */}
      {showcasesOpen && (
        <section
          aria-label="Curated showcase fights"
          data-testid="showcase-bar"
          className="pointer-events-auto grid w-full max-w-[1040px] grid-cols-1 gap-1.5 rounded-md border border-white/12 bg-[#12161e]/94 p-2 shadow-2xl sm:grid-cols-2 lg:grid-cols-5"
        >
          {SHOWCASE_PRESETS.map((preset) => {
            const active = activeShowcaseId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                data-testid={`showcase-card-${preset.id}`}
                aria-pressed={active}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSelectShowcase(preset);
                }}
                className={`flex flex-col items-start gap-1 rounded border p-2.5 text-left transition-colors cursor-pointer ${
                  active
                    ? 'border-amber-400/75 bg-amber-500/16 text-white'
                    : 'border-white/10 bg-[#181e28] text-slate-200 hover:border-white/25 hover:bg-[#202735]'
                }`}
              >
                <div className="flex w-full items-center gap-1.5">
                  <span className={active ? 'text-amber-300' : 'text-amber-400/80'}>
                    {renderPresetIcon(preset.id)}
                  </span>
                  <span className="truncate font-display text-xs font-bold tracking-wide">
                    {preset.title}
                  </span>
                </div>
                <p className="line-clamp-2 text-[10px] leading-snug text-slate-400">
                  {preset.subtitle}
                </p>
              </button>
            );
          })}
        </section>
      )}

      {/* Compact Floating Bottom Control Dock */}
      <div
        data-testid="bottom-dock"
        className="pointer-events-auto flex items-center gap-1 rounded-md border border-white/12 bg-[#12161e]/94 p-1.5 shadow-2xl"
      >
        <button
          type="button"
          data-testid="btn-play-pause"
          onClick={(e) => {
            e.currentTarget.blur();
            onTogglePause();
          }}
          title={paused ? 'Resume (Space)' : 'Pause (Space)'}
          className={`flex h-8 items-center gap-1.5 rounded px-3 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            paused
              ? 'bg-amber-500 text-[#121417] hover:bg-amber-400'
              : 'bg-white/10 text-white hover:bg-white/16'
          }`}
        >
          {paused ? (
            <>
              <Play className="h-3.5 w-3.5 shrink-0" />
              <span>Play</span>
            </>
          ) : (
            <>
              <Pause className="h-3.5 w-3.5 shrink-0" />
              <span>Pause</span>
            </>
          )}
        </button>

        <button
          type="button"
          data-testid="btn-speed-cycle"
          onClick={(e) => {
            e.currentTarget.blur();
            onCycleSpeed();
          }}
          title="Cycle simulation speed (0.25x / 0.5x / 1x)"
          className="flex h-8 items-center gap-1.5 rounded border border-white/10 bg-[#1a202b] px-2.5 font-mono text-xs font-semibold tabular-nums text-slate-200 hover:bg-[#242c3b] hover:text-white whitespace-nowrap transition-colors cursor-pointer"
        >
          <Gauge className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>{formatSpeedLabel(timeScale)}</span>
        </button>

        <button
          type="button"
          data-testid="btn-reset-bout"
          onClick={(e) => {
            e.currentTarget.blur();
            onResetBout();
          }}
          title="Reset Bout (R)"
          className="flex h-8 items-center gap-1.5 rounded border border-white/10 bg-[#1a202b] px-2.5 text-xs font-medium text-slate-200 hover:bg-[#242c3b] hover:text-white whitespace-nowrap transition-colors cursor-pointer"
        >
          <RotateCcw className="h-3.5 w-3.5 shrink-0" />
          <span className="hidden sm:inline">Reset</span>
        </button>

        <span aria-hidden="true" className="mx-0.5 h-5 w-px bg-white/12" />

        <button
          type="button"
          data-testid="btn-toggle-showcases"
          aria-expanded={showcasesOpen}
          onClick={(e) => {
            e.currentTarget.blur();
            onToggleShowcases();
          }}
          className={`flex h-8 items-center gap-1.5 rounded border px-3 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            showcasesOpen
              ? 'border-amber-400/70 bg-amber-500 text-[#121417]'
              : 'border-white/12 bg-[#1a202b] text-slate-100 hover:bg-[#242c3b]'
          }`}
        >
          <Sparkles className="h-3.5 w-3.5 shrink-0" />
          <span>Showcases</span>
        </button>

        <button
          type="button"
          data-testid="btn-open-match-setup"
          aria-expanded={matchSetupOpen}
          onClick={(e) => {
            e.currentTarget.blur();
            onToggleMatchSetup();
          }}
          className={`flex h-8 items-center gap-1.5 rounded border px-3 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            matchSetupOpen
              ? 'border-amber-400/70 bg-amber-500 text-[#121417]'
              : 'border-white/12 bg-[#1a202b] text-slate-100 hover:bg-[#242c3b]'
          }`}
        >
          <SlidersHorizontal className="h-3.5 w-3.5 shrink-0" />
          <span>Match Setup</span>
        </button>
      </div>
    </div>
  );
}
