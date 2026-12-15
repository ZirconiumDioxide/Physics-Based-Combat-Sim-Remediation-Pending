'use client';

import {
  BrainCircuit,
  ChevronDown,
  ChevronUp,
  ShieldAlert,
} from 'lucide-react';
import { useState } from 'react';
import type { NeuralMindSnapshot } from '../src/rl/v2/policyController';
import { InfoTooltip } from './InfoTooltip';

interface NeuralMindOverlayProps {
  mind: NeuralMindSnapshot | null;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
}

function channelWidth(val: number): number {
  const mag = Math.min(1, Math.abs(val) / 2.2);
  return Math.round(6 + mag * 94);
}

export function NeuralMindOverlay({ mind }: NeuralMindOverlayProps) {
  const [showInternals, setShowInternals] = useState(false);

  if (!mind) {
    return (
      <section
        aria-label="AI Mind status"
        data-testid="neural-mind-overlay"
        className="pointer-events-auto fixed left-3 top-20 z-20 w-[256px] rounded-md border border-white/14 bg-[#12161e]/92 p-3 shadow-xl"
      >
        <div className="flex items-center gap-1.5 border-b border-white/10 pb-1.5">
          <BrainCircuit className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span className="font-display text-[11px] font-bold tracking-wider text-slate-100">
            AI MIND
          </span>
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-slate-300">
          Live thought telemetry activates when a trained neural fighter is in
          the arena. Deploy a character from{' '}
          <span className="font-semibold text-amber-300">Cast &amp; Replays</span>{' '}
          or start training in{' '}
          <span className="font-semibold text-amber-300">AI Lab</span>.
        </p>
      </section>
    );
  }

  const dangerPct = Math.round(clamp01(mind.pDanger) * 100);
  const dangerLevel =
    dangerPct >= 62 ? 'High' : dangerPct >= 34 ? 'Elevated' : 'Low';
  const dangerColor =
    dangerPct >= 62
      ? 'text-rose-300'
      : dangerPct >= 34
        ? 'text-amber-300'
        : 'text-emerald-300';
  const dangerBar =
    dangerPct >= 62
      ? 'bg-rose-500'
      : dangerPct >= 34
        ? 'bg-amber-400'
        : 'bg-emerald-400';

  const channels = [
    {
      key: 'prize',
      label: 'Win Confidence',
      value: mind.vPrize,
      barClass: mind.vPrize >= 0 ? 'bg-emerald-400' : 'bg-emerald-500/45',
      textClass: 'text-emerald-300',
    },
    {
      key: 'injury',
      label: 'Injury Fear',
      value: mind.vInjury,
      barClass: 'bg-amber-400',
      textClass: 'text-amber-300',
    },
    {
      key: 'death',
      label: 'Lethal Threat',
      value: mind.vDeath,
      barClass: 'bg-rose-500',
      textClass: 'text-rose-300',
    },
    {
      key: 'restraint',
      label: 'Self-Control',
      value: mind.vRestraint ?? 0,
      barClass: 'bg-violet-400',
      textClass: 'text-violet-300',
    },
    {
      key: 'energy',
      label: 'Energy Cost',
      value: mind.vEnergy,
      barClass: 'bg-sky-400',
      textClass: 'text-sky-300',
    },
  ];
  const yieldPct = Math.round(clamp01(mind.yieldIntent ?? 0) * 100);

  return (
    <section
      aria-label="AI Mind live decision state"
      data-testid="neural-mind-overlay"
      className="pointer-events-auto fixed left-3 top-20 z-20 w-[256px] rounded-md border border-white/14 bg-[#12161e]/92 p-2.5 shadow-xl"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <BrainCircuit className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span className="truncate font-display text-[11px] font-bold tracking-wider text-slate-100">
            AI MIND
          </span>
        </div>
        <span className="max-w-[116px] truncate font-mono text-[10px] text-slate-400">
          {mind.label}
        </span>
      </div>

      {/* Plain-English 5-Channel Decision Assessment */}
      <div className="mt-2 space-y-1.5">
        {channels.map((ch) => (
          <div
            key={ch.key}
            data-testid={`neural-mind-${ch.key}`}
            className="space-y-0.5"
          >
            <div className="flex items-center justify-between font-mono text-[10px] tabular-nums">
              <span className="text-slate-300">{ch.label}</span>
              <span className={ch.textClass}>
                {ch.value >= 0 ? '+' : ''}
                {ch.value.toFixed(2)}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-sm bg-white/8">
              <div
                className={`h-full transition-all duration-100 ${ch.barClass}`}
                style={{ width: `${channelWidth(ch.value)}%` }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Danger Alert & Surrender Urge */}
      <div className="mt-2.5 space-y-1 border-t border-white/10 pt-2">
        <div className="flex items-center justify-between font-mono text-[10px] tabular-nums">
          <span className="flex items-center gap-1 text-slate-300">
            <ShieldAlert className="h-3 w-3 text-rose-400" />
            <span>Danger Alert</span>
          </span>
          <span
            data-testid="neural-mind-danger"
            className={`font-semibold ${dangerColor}`}
          >
            {dangerPct}% · {dangerLevel}
          </span>
        </div>
        <div className="h-1.5 w-full overflow-hidden rounded-sm bg-white/8">
          <div
            className={`h-full transition-all duration-100 ${dangerBar}`}
            style={{ width: `${Math.max(4, dangerPct)}%` }}
          />
        </div>
        {yieldPct > 0 && (
          <div className="flex items-center justify-between pt-0.5 font-mono text-[10px] tabular-nums">
            <span className="text-slate-400">Surrender Urge</span>
            <span
              data-testid="neural-mind-yield"
              className={
                yieldPct >= 72
                  ? 'font-semibold text-amber-300'
                  : 'text-slate-200'
              }
            >
              {yieldPct}%
            </span>
          </div>
        )}
      </div>

      {/* Progressive Disclosure: Raw MoE Motor Experts */}
      <div className="mt-2 border-t border-white/10 pt-1.5">
        <button
          type="button"
          data-testid="btn-toggle-neural-internals"
          aria-expanded={showInternals}
          onClick={() => setShowInternals((v) => !v)}
          className="flex w-full items-center justify-between rounded px-1 py-0.5 text-[10px] font-medium text-slate-400 hover:text-slate-200 cursor-pointer"
        >
          <span>Show Neural Internals</span>
          {showInternals ? (
            <ChevronUp className="h-3 w-3" />
          ) : (
            <ChevronDown className="h-3 w-3" />
          )}
        </button>

        {showInternals && (
          <div className="mt-1.5 space-y-1.5">
            <div className="flex items-center justify-between text-[9px] font-semibold uppercase tracking-wider text-slate-400">
              <span className="inline-flex items-center gap-1">
                <span>MoE Motor Experts</span>
                <InfoTooltip term="moe_experts" />
              </span>
              <span className="font-mono text-amber-300 tabular-nums">
                Active: E{mind.dominantExpert + 1}
              </span>
            </div>
            <div
              data-testid="neural-mind-experts"
              className="grid grid-cols-6 gap-1"
            >
              {mind.expertWeights.slice(0, 6).map((w, idx) => {
                const pct = Math.round(clamp01(w) * 100);
                const isDom = idx === mind.dominantExpert;
                return (
                  <div key={idx} className="flex flex-col items-center gap-0.5">
                    <div className="flex h-9 w-full items-end overflow-hidden rounded-sm border border-white/8 bg-[#0c0f15] p-0.5">
                      <div
                        className={`w-full rounded-[1px] transition-all duration-100 ${
                          isDom ? 'bg-amber-400' : 'bg-sky-400/55'
                        }`}
                        style={{ height: `${Math.max(8, pct)}%` }}
                      />
                    </div>
                    <span
                      className={`font-mono text-[9px] tabular-nums ${
                        isDom ? 'font-semibold text-amber-300' : 'text-slate-400'
                      }`}
                    >
                      E{idx + 1}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
