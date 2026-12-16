'use client';

import type { AnatomicalRegion, PhysiologySnapshot } from '../src/sim/physiology';

interface AnatomicalMiniHudProps {
  side: 'red' | 'blue';
  physiology?: PhysiologySnapshot;
}

function getLimbClass(
  region: PhysiologySnapshot['regions'][AnatomicalRegion] | undefined,
): string {
  if (!region) {
    return 'bg-emerald-400/80 border-emerald-300/40';
  }
  if (region.prosthetic) {
    return 'bg-slate-400 border-slate-200/80';
  }
  if (region.fractured) {
    return 'bg-rose-500 border-rose-200 animate-pulse';
  }
  if (region.integrity < 0.5) {
    return 'bg-red-500/90 border-red-300/60';
  }
  if (region.integrity < 0.8) {
    return 'bg-amber-400/90 border-amber-200/60';
  }
  return 'bg-emerald-400/80 border-emerald-200/40';
}

function limbTitle(
  label: string,
  region: PhysiologySnapshot['regions'][AnatomicalRegion] | undefined,
): string {
  if (!region) return `${label}: 100%`;
  const pct = Math.round(region.integrity * 100);
  if (region.prosthetic) return `${label}: Prosthetic (passive spring)`;
  if (region.fractured) return `${label}: FRACTURED (${pct}%)`;
  return `${label}: ${pct}%`;
}

export function AnatomicalMiniHud({ side, physiology }: AnatomicalMiniHudProps) {
  const regions = physiology?.regions;
  const bloodFrac = physiology?.bloodFraction ?? 1;
  const bloodPct = Math.round(bloodFrac * 100);
  const bleedMlPerSec = physiology?.bleedRateMlPerSec ?? 0;
  const stress = physiology?.stress ?? 0;
  const concussed = (physiology?.cnsShock ?? 0) > 0.2 || (physiology?.concussionTimer ?? 0) > 0.05;
  const collapsed = physiology?.hemorrhagicCollapse ?? false;

  const isBleeding = bleedMlPerSec > 8;
  const stressColor = concussed
    ? 'bg-violet-400'
    : stress > 0.7
      ? 'bg-rose-400'
      : stress >= 0.2
        ? 'bg-amber-400'
        : 'bg-sky-400/80';

  const bloodBarColor =
    collapsed || bloodPct < 55
      ? 'bg-rose-600'
      : bloodPct < 75
        ? 'bg-red-500'
        : 'bg-rose-500/85';

  const silhouette = (
    <div
      className="relative h-[40px] w-[26px] shrink-0"
      aria-label={`${side} anatomical status`}
    >
      {/* Head */}
      <div
        title={limbTitle('Head', regions?.head)}
        className={`absolute left-[9px] top-0 h-[8px] w-[8px] rounded-[2px] border ${getLimbClass(regions?.head)}`}
      />
      {/* Clavicles */}
      <div
        title={limbTitle('Left Clavicle', regions?.clavicleL)}
        className={`absolute left-[6px] top-[9.5px] h-[2.5px] w-[6px] rounded-[1px] border ${getLimbClass(regions?.clavicleL)}`}
      />
      <div
        title={limbTitle('Right Clavicle', regions?.clavicleR)}
        className={`absolute right-[6px] top-[9.5px] h-[2.5px] w-[6px] rounded-[1px] border ${getLimbClass(regions?.clavicleR)}`}
      />
      {/* Chest */}
      <div
        title={limbTitle('Chest', regions?.chest)}
        className={`absolute left-[7px] top-[12px] h-[7px] w-[12px] rounded-[2px] border ${getLimbClass(regions?.chest)}`}
      />
      {/* Abdomen */}
      <div
        title={limbTitle('Abdomen', regions?.abdomen)}
        className={`absolute left-[7.5px] top-[19px] h-[6px] w-[11px] rounded-[2px] border ${getLimbClass(regions?.abdomen)}`}
      />
      {/* Left Arm */}
      <div
        title={limbTitle('Left Arm', regions?.armL)}
        className={`absolute left-[1px] top-[10px] h-[14px] w-[4.5px] rounded-[1px] border ${getLimbClass(regions?.armL)}`}
      />
      {/* Right Arm */}
      <div
        title={limbTitle('Right Arm', regions?.armR)}
        className={`absolute right-[1px] top-[10px] h-[14px] w-[4.5px] rounded-[1px] border ${getLimbClass(regions?.armR)}`}
      />
      {/* Left Leg */}
      <div
        title={limbTitle('Left Leg', regions?.legL)}
        className={`absolute left-[7px] top-[26px] h-[14px] w-[5px] rounded-[1px] border ${getLimbClass(regions?.legL)}`}
      />
      {/* Right Leg */}
      <div
        title={limbTitle('Right Leg', regions?.legR)}
        className={`absolute right-[7px] top-[26px] h-[14px] w-[5px] rounded-[1px] border ${getLimbClass(regions?.legR)}`}
      />
    </div>
  );

  const meters = (
    <div className="flex w-[54px] flex-col gap-1 font-mono text-[9px] leading-none tabular-nums">
      <div className="flex flex-col gap-0.5">
        <div className="flex items-center justify-between text-slate-400">
          <span className={isBleeding ? 'text-rose-400 font-semibold' : ''}>
            {collapsed ? 'KO' : isBleeding ? 'BLD!' : 'BLD'}
          </span>
          <span className={bloodPct < 60 ? 'text-rose-300' : 'text-slate-200'}>
            {bloodPct}%
          </span>
        </div>
        <div className="h-[4px] w-full overflow-hidden rounded-[1px] bg-white/10">
          <div
            className={`h-full origin-left transition-transform duration-150 ${bloodBarColor} ${isBleeding ? 'animate-pulse' : ''}`}
            style={{ transform: `scaleX(${Math.max(0, Math.min(1, bloodPct / 100))})` }}
          />
        </div>
      </div>

      <div className="flex flex-col gap-0.5">
        <div className="flex items-center justify-between text-slate-400">
          <span className={concussed ? 'text-violet-300 font-semibold' : ''}>
            {concussed ? 'CONC' : 'STR'}
          </span>
          <span className="text-slate-300">{Math.round(stress * 100)}%</span>
        </div>
        <div className="h-[4px] w-full overflow-hidden rounded-[1px] bg-white/10">
          <div
            className={`h-full origin-left transition-transform duration-150 ${stressColor}`}
            style={{ transform: `scaleX(${Math.max(0, Math.min(1, stress))})` }}
          />
        </div>
      </div>
    </div>
  );

  return (
    <div
      data-testid={`anatomy-hud-${side}`}
      className="hidden sm:flex items-center gap-1.5 border-white/10"
    >
      {side === 'red' ? (
        <>
          {silhouette}
          {meters}
        </>
      ) : (
        <>
          {meters}
          {silhouette}
        </>
      )}
    </div>
  );
}
