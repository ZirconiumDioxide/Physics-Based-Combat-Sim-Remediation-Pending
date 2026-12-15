'use client';

import { Zap } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { getFighterColorScheme } from '../src/render/meshFactory';
import type { FighterStatusSnapshot } from '../src/sim/types';
import { InfoTooltip } from './InfoTooltip';

export interface EnergyHistorySample {
  simTime: number;
  met: number;
  ceilingMet: number;
  metabolicWatts: number;
}

interface EnergyMetricsOverlayProps {
  fighters: FighterStatusSnapshot[];
  historyByFighter: Record<string, EnergyHistorySample[]>;
  stackOffsetForAiMind?: boolean;
}

function getMetZone(met: number): {
  label: string;
  textCls: string;
  stroke: string;
} {
  if (met > 12) {
    return {
      label: 'Surge',
      textCls: 'text-rose-300',
      stroke: '#fb7185',
    };
  }
  if (met >= 4) {
    return {
      label: 'Aerobic',
      textCls: 'text-amber-300',
      stroke: '#fbbf24',
    };
  }
  return {
    label: 'Calm',
    textCls: 'text-emerald-300',
    stroke: '#34d399',
  };
}

function EnergySparkline({
  samples,
  ceilingMet,
  accentStroke,
}: {
  samples: EnergyHistorySample[];
  ceilingMet: number;
  accentStroke: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 236;
    const h = canvas.clientHeight || 44;
    if (
      canvas.width !== Math.round(w * dpr) ||
      canvas.height !== Math.round(h * dpr)
    ) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#0b0f16';
    ctx.fillRect(0, 0, w, h);

    const padT = 6;
    const padB = 5;
    const plotH = Math.max(8, h - padT - padB);

    const maxSampleMet = samples.reduce((m, s) => Math.max(m, s.met), 0);
    const maxMet = Math.max(ceilingMet * 1.35, maxSampleMet * 1.15, 16);

    const yOf = (metVal: number) =>
      padT + plotH * (1 - Math.max(0, Math.min(1, metVal / maxMet)));

    // Horizontal dashed VO2 Max aerobic ceiling line
    const ceilY = yOf(ceilingMet);
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(0, ceilY);
    ctx.lineTo(w, ceilY);
    ctx.stroke();
    ctx.restore();

    if (samples.length >= 2) {
      const denom = Math.max(1, samples.length - 1);

      // Subtle translucent area fill under MET trace
      ctx.beginPath();
      samples.forEach((s, idx) => {
        const x = (idx / denom) * w;
        const y = yOf(s.met);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(w, h);
      ctx.lineTo(0, h);
      ctx.closePath();
      ctx.fillStyle =
        accentStroke === '#fb7185'
          ? 'rgba(251, 113, 133, 0.14)'
          : accentStroke === '#fbbf24'
            ? 'rgba(251, 191, 36, 0.14)'
            : 'rgba(52, 211, 153, 0.14)';
      ctx.fill();

      // MET curve
      ctx.strokeStyle = accentStroke;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      samples.forEach((s, idx) => {
        const x = (idx / denom) * w;
        const y = yOf(s.met);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    } else if (samples.length === 1) {
      const y = yOf(samples[0].met);
      ctx.strokeStyle = accentStroke;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // VO2 ceiling label
    ctx.font = '9px monospace';
    ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
    ctx.textAlign = 'right';
    ctx.fillText(
      `VO2 ${ceilingMet.toFixed(1)} MET`,
      w - 4,
      Math.max(10, ceilY - 2),
    );
  }, [samples, ceilingMet, accentStroke]);

  return (
    <canvas
      ref={canvasRef}
      data-testid="energy-sparkline"
      className="h-[44px] w-full rounded border border-white/8"
    />
  );
}

export function EnergyMetricsOverlay({
  fighters,
  historyByFighter,
  stackOffsetForAiMind = false,
}: EnergyMetricsOverlayProps) {
  const visibleFighters = fighters.slice(0, 4);

  return (
    <section
      aria-label="Live Fighter Energy Consumption"
      data-testid="energy-metrics-overlay"
      className={`pointer-events-auto fixed top-20 z-20 flex max-h-[calc(100vh-148px)] w-[264px] flex-col gap-2 overflow-y-auto pr-0.5 ${
        stackOffsetForAiMind ? 'left-[278px]' : 'left-3'
      }`}
    >
      <div className="flex items-center justify-between rounded-md border border-white/14 bg-[#10141c]/90 px-2.5 py-1.5 shadow-lg">
        <span className="flex items-center gap-1.5 font-display text-[11px] font-bold tracking-wider text-slate-100">
          <Zap className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>ENERGY TELEMETRY</span>
        </span>
        <InfoTooltip term="met_intensity" testId="tooltip-energy-header" />
      </div>

      {visibleFighters.map((f) => {
        const bio = f.bioenergetics;
        const team = f.team ?? (f.id.startsWith('red') ? 'red' : 'blue');
        const scheme = getFighterColorScheme(f.id, team);
        const met = bio?.instantMET ?? 1.0;
        const zone = getMetZone(met);
        const effVo2 = bio?.effectiveVo2Max ?? 48;
        const baseVo2 = bio?.vo2Max ?? 48;
        const ceilingMet = Math.max(1, effVo2 / 3.5);
        const mechW = Math.round(bio?.mechanicalWatts ?? 0);
        const metabW = Math.round(bio?.metabolicWatts ?? (bio?.basalWatts ?? 90));
        const atpPct = Math.round((bio?.atpPcrFraction ?? 1) * 100);
        const epocKj = (bio?.oxygenDebtJ ?? 0) / 1000;
        const kcal = bio?.kcalBurned ?? 0;
        const samples = historyByFighter[f.id] ?? [];

        return (
          <div
            key={f.id}
            data-testid={`energy-card-${f.id}`}
            className="space-y-1.5 rounded-md border border-white/14 bg-[#10141c]/90 p-2.5 shadow-xl"
          >
            {/* Fighter Header + Live MET Intensity & Zone */}
            <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span
                  className="h-2.5 w-1.5 shrink-0 rounded-[1px]"
                  style={{ backgroundColor: scheme.uiHex }}
                />
                <span className="truncate font-display text-xs font-bold tracking-wide text-slate-100">
                  {f.name?.trim() || f.id.toUpperCase()}
                </span>
              </div>
              <div
                data-testid={`energy-met-${f.id}`}
                className={`shrink-0 font-mono text-[11px] font-bold tabular-nums whitespace-nowrap ${zone.textCls}`}
              >
                {met.toFixed(1)} MET · {zone.label}
              </div>
            </div>

            {/* Live MET Sparkline vs VO2 Max Ceiling */}
            <EnergySparkline
              samples={samples}
              ceilingMet={ceilingMet}
              accentStroke={zone.stroke}
            />

            {/* Concrete Bioenergetics Metrics Grid */}
            <div className="grid grid-cols-2 gap-x-2.5 gap-y-1 font-mono text-[10px] tabular-nums">
              <div className="flex items-center justify-between gap-1">
                <InfoTooltip
                  term="mechanical_metabolic_watts"
                  className="text-slate-400"
                >
                  Mech W
                </InfoTooltip>
                <span className="text-slate-100 font-semibold">{mechW} W</span>
              </div>

              <div className="flex items-center justify-between gap-1">
                <InfoTooltip
                  term="mechanical_metabolic_watts"
                  className="text-slate-400"
                >
                  Metab W
                </InfoTooltip>
                <span className="text-amber-300 font-semibold">{metabW} W</span>
              </div>

              <div className="flex items-center justify-between gap-1">
                <InfoTooltip term="vo2_max" className="text-slate-400">
                  VO₂ Max
                </InfoTooltip>
                <span
                  className={
                    effVo2 < baseVo2 * 0.9
                      ? 'text-rose-300 font-semibold'
                      : 'text-slate-100'
                  }
                >
                  {effVo2.toFixed(0)}/{baseVo2.toFixed(0)}
                </span>
              </div>

              <div className="flex items-center justify-between gap-1">
                <InfoTooltip term="atp_pcr" className="text-slate-400">
                  ATP-PCr
                </InfoTooltip>
                <span
                  className={
                    atpPct < 30 ? 'text-amber-300 font-semibold' : 'text-white'
                  }
                >
                  {atpPct}%
                </span>
              </div>

              <div className="flex items-center justify-between gap-1">
                <InfoTooltip term="epoc_o2_debt" className="text-slate-400">
                  O₂ Debt
                </InfoTooltip>
                <span
                  className={
                    epocKj > 4 ? 'text-amber-300 font-semibold' : 'text-slate-200'
                  }
                >
                  {epocKj.toFixed(1)} kJ
                </span>
              </div>

              <div className="flex items-center justify-between gap-1">
                <InfoTooltip term="met_intensity" className="text-slate-400">
                  Burned
                </InfoTooltip>
                <span
                  data-testid={`energy-kcal-${f.id}`}
                  className="text-emerald-300 font-semibold"
                >
                  {kcal.toFixed(2)} kcal
                </span>
              </div>
            </div>
          </div>
        );
      })}
    </section>
  );
}
