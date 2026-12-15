'use client';

import {
  Brain,
  Flame,
  Play,
  Shield,
  Swords,
  Users,
} from 'lucide-react';
import {
  SHOWCASE_PRESETS,
  type ShowcasePreset,
  type ShowcasePresetId,
} from '../lib/uiLabels';

interface TitleScreenProps {
  onEnterArena: () => void;
  onOpenAiLab: () => void;
  onOpenCastReplays: () => void;
  onQuickLaunchShowcase: (preset: ShowcasePreset) => void;
}

const QUICK_LAUNCH_IDS: readonly ShowcasePresetId[] = [
  'sword_duel',
  'david_vs_goliath',
  'courtyard_ambush',
  'heavyweight_boxing',
];

function quickLaunchIcon(id: ShowcasePresetId) {
  switch (id) {
    case 'david_vs_goliath':
      return <Shield className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
    case 'courtyard_ambush':
      return <Users className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
    case 'heavyweight_boxing':
      return <Flame className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
    default:
      return <Swords className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
  }
}

export function TitleScreen({
  onEnterArena,
  onOpenAiLab,
  onOpenCastReplays,
  onQuickLaunchShowcase,
}: TitleScreenProps) {
  const quickPresets = QUICK_LAUNCH_IDS.map((id) =>
    SHOWCASE_PRESETS.find((p) => p.id === id),
  ).filter((p): p is ShowcasePreset => Boolean(p));

  return (
    <section
      aria-label="Aegis Title Screen"
      data-testid="title-screen"
      className="fixed inset-0 z-30 flex flex-col justify-between px-6 py-9 sm:py-12 select-none"
      style={{
        background:
          'radial-gradient(ellipse at 50% 44%, rgba(12, 16, 23, 0.08) 0%, rgba(12, 16, 23, 0.56) 66%, rgba(9, 12, 18, 0.9) 100%)',
      }}
    >
      {/* Upper Band: Wordmark & Subtitle */}
      <div className="mx-auto flex max-w-2xl flex-col items-center text-center">
        <div className="mb-3 h-px w-16 bg-amber-400/75" />
        <h1 className="font-display text-5xl sm:text-6xl font-bold tracking-[0.26em] text-slate-50 drop-shadow-[0_4px_24px_rgba(0,0,0,0.85)]">
          AEGIS
        </h1>
        <p className="mt-2.5 max-w-lg text-sm sm:text-base font-medium tracking-wide text-slate-200/95 drop-shadow-[0_2px_12px_rgba(0,0,0,0.9)]">
          Physics-Driven Combat &amp; Evolutionary Biomechanics Simulator
        </p>
      </div>

      {/* Lower Band: Primary Actions + 4 Quick Launch Showcase Cards */}
      <div className="mx-auto flex w-full max-w-3xl flex-col items-center gap-4">
        {/* Primary CTA Row */}
        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            data-start="true"
            data-testid="btn-title-enter-arena"
            onClick={onEnterArena}
            className="flex h-11 items-center gap-2 rounded-md bg-amber-500 px-6 text-sm font-bold tracking-wide text-[#111419] shadow-[0_8px_28px_rgba(245,158,11,0.32)] hover:bg-amber-400 active:scale-[0.99] whitespace-nowrap transition-all cursor-pointer"
          >
            <Play className="h-4 w-4 fill-current shrink-0" />
            <span>Enter Arena</span>
          </button>

          <button
            type="button"
            data-testid="btn-title-ai-lab"
            onClick={onOpenAiLab}
            className="flex h-11 items-center gap-2 rounded-md border border-white/20 bg-[#121721]/90 px-4.5 text-sm font-semibold text-slate-100 shadow-lg hover:border-amber-400/60 hover:bg-[#1a2230] whitespace-nowrap transition-colors cursor-pointer"
          >
            <Brain className="h-4 w-4 shrink-0 text-amber-400" />
            <span>Open AI Lab</span>
          </button>

          <button
            type="button"
            data-testid="btn-title-cast-replays"
            onClick={onOpenCastReplays}
            className="flex h-11 items-center gap-2 rounded-md border border-white/20 bg-[#121721]/90 px-4.5 text-sm font-semibold text-slate-100 shadow-lg hover:border-amber-400/60 hover:bg-[#1a2230] whitespace-nowrap transition-colors cursor-pointer"
          >
            <Users className="h-4 w-4 shrink-0 text-amber-400" />
            <span>Cast &amp; Replays</span>
          </button>
        </div>

        {/* 4 Compact Quick Launch Presets */}
        <div className="w-full space-y-1.5">
          <div className="text-center font-mono text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-400">
            Quick Launch Bout
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {quickPresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                data-testid={`title-quick-${preset.id}`}
                onClick={() => onQuickLaunchShowcase(preset)}
                className="group flex flex-col items-start gap-1 rounded-md border border-white/14 bg-[#10151e]/88 px-3 py-2.5 text-left shadow-lg hover:border-amber-400/70 hover:bg-[#18202d]/95 transition-colors cursor-pointer"
              >
                <div className="flex w-full items-center gap-1.5 min-w-0">
                  {quickLaunchIcon(preset.id)}
                  <span className="truncate text-xs font-semibold text-slate-100 group-hover:text-amber-200">
                    {preset.title}
                  </span>
                </div>
                <span className="line-clamp-1 text-[10px] text-slate-400">
                  {preset.subtitle}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="font-mono text-[10px] tracking-wide text-slate-400/90">
          Press Enter or Space to enter · Drag to orbit in Arena
        </div>
      </div>
    </section>
  );
}
