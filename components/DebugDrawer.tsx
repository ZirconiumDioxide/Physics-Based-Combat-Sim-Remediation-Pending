'use client';

import { Activity, Camera, Crosshair, Sliders, Wrench, X } from 'lucide-react';
import type { CameraMode } from '../src/render/CombatRenderer';
import type { ManualManeuverId } from '../src/sim/types';
import type { HudSnapshot } from './HudOverlay';
import { InfoTooltip } from './InfoTooltip';
import type { SandboxControlsState } from './MatchSetupDrawer';

interface DebugDrawerProps {
  open: boolean;
  hud: HudSnapshot;
  state: SandboxControlsState;
  onClose: () => void;
  onChangeTimeScale: (val: number) => void;
  onChangeJointStiffness: (val: number) => void;
  onChangeDisarmThreshold: (val: number) => void;
  onChangeObservationLatency: (val: number) => void;
  onToggleFloatingTelemetry: () => void;
  onToggleVerboseCallouts: () => void;
  onToggleHudBanners: () => void;
  onToggleDebugOverlay: () => void;
  onToggleForceVectors: () => void;
  onToggleBladeTrails: () => void;
  onToggleLimbInjuryTint: () => void;
  onChangeCameraMode: (mode: CameraMode) => void;
  onToggleRedManualOnly: () => void;
  onTriggerManeuver: (maneuver: ManualManeuverId) => void;
}

const CAMERA_OPTIONS: Array<{ id: CameraMode; label: string }> = [
  { id: 'follow', label: 'Follow' },
  { id: 'orbit', label: 'Orbit' },
  { id: 'free', label: 'Free' },
  { id: 'first_person', label: '1st Person' },
];

export function DebugDrawer({
  open,
  hud,
  state,
  onClose,
  onChangeTimeScale,
  onChangeJointStiffness,
  onChangeDisarmThreshold,
  onChangeObservationLatency,
  onToggleFloatingTelemetry,
  onToggleVerboseCallouts,
  onToggleHudBanners,
  onToggleDebugOverlay,
  onToggleForceVectors,
  onToggleBladeTrails,
  onToggleLimbInjuryTint,
  onChangeCameraMode,
  onToggleRedManualOnly,
  onTriggerManeuver,
}: DebugDrawerProps) {
  if (!open) return null;

  return (
    <aside
      aria-label="Debug and Physics Tools"
      data-testid="debug-drawer"
      className="fixed right-3 top-16 bottom-4 z-30 flex w-[372px] max-w-[calc(100vw-24px)] flex-col overflow-hidden rounded-md border border-white/14 bg-[#141820]/96 shadow-2xl"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <Wrench className="h-4 w-4 shrink-0 text-amber-400" />
          <h2 className="truncate font-display text-sm font-bold tracking-wider text-slate-100 leading-none">
            PHYSICS &amp; DEBUG
          </h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close Debug Drawer"
          className="flex h-7 w-7 items-center justify-center rounded border border-white/10 bg-[#1e242f] text-slate-300 hover:bg-[#2a3242] hover:text-white cursor-pointer"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-3 overflow-y-auto px-3.5 py-3">
        {/* Clinical Biometrics (Real Bioenergetics & 3-Pillar Physiology Telemetry) */}
        <div
          data-testid="clinical-biometrics-panel"
          className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              <span>Clinical Biometrics</span>
            </span>
            <span className="font-mono text-[10px] text-slate-400">
              MET · VO₂ · EPOC · G-Force
            </span>
          </div>
          <div className="space-y-2">
            {(hud.fighters && hud.fighters.length > 0
              ? hud.fighters
              : [hud.red, hud.blue]
            ).map((f) => {
              const phys = f.physiology;
              const bio = f.bioenergetics;
              const isRed = (f.team ?? (f.id.startsWith('red') ? 'red' : 'blue')) === 'red';
              const met = bio?.instantMET ?? 1.0;
              const peakMet = bio?.peakMET ?? 1.0;
              const effVo2 = bio?.effectiveVo2Max ?? 48;
              const baseVo2 = bio?.vo2Max ?? 48;
              const atpPct = Math.round((bio?.atpPcrFraction ?? 1) * 100);
              const epocKj = (bio?.oxygenDebtJ ?? 0) / 1000;
              const acidosisPct = Math.round((bio?.acidosis ?? 0) * 100);
              const kcal = bio?.kcalBurned ?? 0;
              const bloodMl = Math.round(phys?.bloodVolumeMl ?? 5250);
              const bloodPct = Math.round((phys?.bloodFraction ?? 1) * 100);
              const bleedRate = Math.round(phys?.bleedRateMlPerSec ?? 0);
              const peakG = phys?.peakHeadG ?? 0;
              const cnsPct = Math.round((phys?.cnsShock ?? 0) * 100);

              return (
                <div
                  key={f.id}
                  data-testid={`biometrics-fighter-${f.id}`}
                  className="rounded border border-white/8 bg-[#12161d] p-2 font-mono text-[10px] tabular-nums"
                >
                  <div className="mb-1.5 flex items-center justify-between border-b border-white/8 pb-1">
                    <span
                      className={`font-display text-xs font-bold tracking-wide ${
                        isRed ? 'text-[#f0645a]' : 'text-[#5ca0f2]'
                      }`}
                    >
                      {f.name ?? f.id.toUpperCase()}
                    </span>
                    <span
                      className={`text-[10px] font-semibold ${
                        f.alive === false
                          ? 'text-rose-400'
                          : bio?.exceedingVo2Max
                            ? 'text-amber-300'
                            : 'text-emerald-300'
                      }`}
                    >
                      {f.alive === false
                        ? f.incapacitationReason?.replace(/_/g, ' ') ?? 'INCAPACITATED'
                        : `${Math.round((f.consciousness ?? 1) * 100)}% CONSC`}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-slate-300">
                    <div className="flex justify-between">
                      <InfoTooltip term="met_intensity" className="text-slate-500">
                        MET
                      </InfoTooltip>
                      <span className={bio?.exceedingVo2Max ? 'text-amber-300' : 'text-slate-100'}>
                        {met.toFixed(1)} <span className="text-slate-500">pk {peakMet.toFixed(1)}</span>
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="vo2_max" className="text-slate-500">
                        VO₂ max
                      </InfoTooltip>
                      <span className={effVo2 < baseVo2 * 0.9 ? 'text-rose-300' : 'text-slate-100'}>
                        {effVo2.toFixed(0)}/{baseVo2.toFixed(0)}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="atp_pcr" className="text-slate-500">
                        ATP-PCr
                      </InfoTooltip>
                      <span className={atpPct < 30 ? 'text-amber-300' : 'text-white'}>
                        {atpPct}%
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="epoc_o2_debt" className="text-slate-500">
                        O₂ Debt
                      </InfoTooltip>
                      <span className={acidosisPct > 35 ? 'text-amber-300' : 'text-slate-200'}>
                        {epocKj.toFixed(1)}kJ ({acidosisPct}%)
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="mechanical_metabolic_watts" className="text-slate-500">
                        Energy
                      </InfoTooltip>
                      <span className="text-slate-200">{kcal.toFixed(2)} kcal</span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="consciousness_perfusion" className="text-slate-500">
                        Blood
                      </InfoTooltip>
                      <span className={bloodPct < 75 ? 'text-rose-300' : 'text-slate-200'}>
                        {bloodMl}mL ({bloodPct}%)
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Bleed</span>
                      <span className={bleedRate > 10 ? 'text-rose-400 font-semibold' : 'text-slate-400'}>
                        {bleedRate} mL/s
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <InfoTooltip term="head_g_force" className="text-slate-500">
                        Head G
                      </InfoTooltip>
                      <span className={peakG > 45 || cnsPct > 20 ? 'text-violet-300 font-semibold' : 'text-slate-300'}>
                        {peakG.toFixed(0)}G ({cnsPct}%)
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Callouts & Visual Overlays */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Callouts &amp; Visual Overlays
          </div>
          <div className="space-y-1.5">
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Verbose Hit Callouts (Show Flat Slaps)</span>
              <input
                type="checkbox"
                data-testid="toggle-verbose-callouts"
                checked={state.verboseCallouts}
                onChange={onToggleVerboseCallouts}
                className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Floating Hit Callouts</span>
              <input
                type="checkbox"
                data-testid="toggle-floating-telemetry"
                checked={state.floatingTelemetry}
                onChange={onToggleFloatingTelemetry}
                className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Bout Event Banners &amp; Ledger</span>
              <input
                type="checkbox"
                data-testid="toggle-hud-banners"
                checked={state.showHudBanners}
                onChange={onToggleHudBanners}
                className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Physics Wireframes</span>
              <input
                type="checkbox"
                data-testid="toggle-debug-overlay"
                checked={state.debugOverlay}
                onChange={onToggleDebugOverlay}
                className="h-3.5 w-3.5 accent-sky-400 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Impact Force Vectors</span>
              <input
                type="checkbox"
                data-testid="toggle-force-vectors"
                checked={state.forceVectors}
                onChange={onToggleForceVectors}
                className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Weapon Motion Trails</span>
              <input
                type="checkbox"
                data-testid="toggle-blade-trails"
                checked={state.bladeTrails}
                onChange={onToggleBladeTrails}
                className="h-3.5 w-3.5 accent-amber-300 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 rounded border border-white/8 bg-[#12161d] px-2.5 py-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <span>Limb Injury Tint</span>
              <input
                type="checkbox"
                data-testid="toggle-injury-tint"
                checked={state.limbInjuryTint}
                onChange={onToggleLimbInjuryTint}
                className="h-3.5 w-3.5 accent-rose-400 cursor-pointer"
              />
            </label>
          </div>
        </div>

        {/* Camera Mode */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            <Camera className="h-3.5 w-3.5 text-amber-400" />
            <span>Camera Angle</span>
          </div>
          <div className="grid grid-cols-4 gap-1">
            {CAMERA_OPTIONS.map((cam) => (
              <button
                key={cam.id}
                type="button"
                onClick={() => onChangeCameraMode(cam.id)}
                className={`rounded border py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                  state.cameraMode === cam.id
                    ? 'border-amber-400 bg-amber-500 text-[#121417]'
                    : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                }`}
              >
                {cam.label}
              </button>
            ))}
          </div>
        </div>

        {/* Physics Sliders */}
        <div className="space-y-2.5 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            <Sliders className="h-3.5 w-3.5 text-amber-400" />
            <span>Physics Tuning (360Hz)</span>
          </div>

          <div className="space-y-2">
            <div className="flex flex-col gap-1">
              <div className="flex justify-between text-[11px]">
                <label htmlFor="debug-timescale" className="text-slate-300">
                  Time Scale
                </label>
                <span className="font-mono tabular-nums text-amber-400">
                  {state.timeScale.toFixed(2)}x
                </span>
              </div>
              <input
                id="debug-timescale"
                type="range"
                min={0.1}
                max={1.5}
                step={0.05}
                value={state.timeScale}
                onChange={(e) => onChangeTimeScale(parseFloat(e.target.value))}
                className="aegis-slider w-full"
              />
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex justify-between text-[11px]">
                <label htmlFor="debug-stiffness" className="text-slate-300">
                  Joint Stiffness
                </label>
                <span className="font-mono tabular-nums text-amber-400">
                  {state.jointStiffness.toFixed(2)}x
                </span>
              </div>
              <input
                id="debug-stiffness"
                type="range"
                min={0.4}
                max={1.8}
                step={0.05}
                value={state.jointStiffness}
                onChange={(e) =>
                  onChangeJointStiffness(parseFloat(e.target.value))
                }
                className="aegis-slider w-full"
              />
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex justify-between text-[11px]">
                <label htmlFor="debug-disarm" className="text-slate-300">
                  Disarm Threshold
                </label>
                <span className="font-mono tabular-nums text-amber-400">
                  {state.disarmThreshold.toFixed(0)} N·s
                </span>
              </div>
              <input
                id="debug-disarm"
                type="range"
                min={6}
                max={45}
                step={1}
                value={state.disarmThreshold}
                onChange={(e) =>
                  onChangeDisarmThreshold(parseFloat(e.target.value))
                }
                className="aegis-slider w-full"
              />
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex justify-between text-[11px]">
                <label
                  htmlFor="debug-latency"
                  className="inline-flex items-center gap-1 text-slate-300"
                >
                  <span>Observation Latency</span>
                  <InfoTooltip term="reaction_delay" />
                </label>
                <span className="font-mono tabular-nums text-amber-400">
                  {Math.round(state.observationLatencyMs)} ms
                </span>
              </div>
              <input
                id="debug-latency"
                type="range"
                min={0}
                max={300}
                step={10}
                value={state.observationLatencyMs}
                onChange={(e) =>
                  onChangeObservationLatency(parseFloat(e.target.value))
                }
                className="aegis-slider w-full"
              />
            </div>
          </div>
        </div>

        {/* Manual Test Rig (Keys 1-5) */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <Crosshair className="h-3.5 w-3.5 text-[#f0645a]" />
              <span>Manual Test Rig (1–5)</span>
            </span>
            <button
              type="button"
              onClick={onToggleRedManualOnly}
              className={`rounded border px-2 py-0.5 text-[10px] font-semibold cursor-pointer ${
                state.redManualOnly
                  ? 'border-rose-400/60 bg-rose-500/20 text-rose-200'
                  : 'border-white/12 bg-[#12161d] text-slate-300 hover:text-white'
              }`}
            >
              {state.redManualOnly ? 'Red: Manual Hold' : 'Red: Auto AI'}
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {(
              [
                ['overhead_cut', 'Overhead Cut [1]'],
                ['thrust', 'Thrust [2]'],
                ['flat_slap', 'Flat Slap [3]'],
                ['high_force_shove', 'High-Force Shove [4]'],
                ['parry_bind', 'Parry Bind [5]'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => onTriggerManeuver(id)}
                className="rounded border border-white/12 bg-[#12161d] px-2.5 py-1.5 text-left text-[11px] font-medium text-slate-200 hover:border-amber-400/60 hover:bg-amber-500/15 hover:text-white transition-colors cursor-pointer"
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </aside>
  );
}
