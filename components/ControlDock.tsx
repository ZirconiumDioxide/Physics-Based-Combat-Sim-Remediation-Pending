'use client';

import {
  ChevronDown,
  ChevronUp,
  Crosshair,
  Eye,
  RotateCcw,
  Sliders,
  Swords,
  UserCog,
} from 'lucide-react';
import { useState } from 'react';
import type { CameraMode } from '../src/render/CombatRenderer';
import { ARENA_LIST } from '../src/sim/arenas';
import {
  CONFLICT_PROFILE_LIST,
  type ConflictLevelSelection,
} from '../src/sim/bioEconomics';
import { isUnarmedPreset, WEAPON_LIST } from '../src/sim/equipment';
import {
  clampMorphology,
  cloneMorphology,
  computeMorphologyMetrics,
  getMorphologyBounds,
  MORPHOLOGY_PRESET_LIST,
  MORPHOLOGY_PRESETS,
  type MorphologyPresetId,
  type MorphologyProfile,
} from '../src/sim/morphology';
import { RULESET_LIST } from '../src/sim/rulesets';
import type {
  ArenaId,
  ManualManeuverId,
  MatchFormat,
  RulesetId,
  WeaponPresetId,
} from '../src/sim/types';

export interface SandboxControlsState {
  rulesetId: RulesetId;
  arenaId: ArenaId;
  matchFormat: MatchFormat;
  friendlyFire: boolean;
  redLoadout: WeaponPresetId;
  blueLoadout: WeaponPresetId;
  redMorphology: MorphologyProfile;
  blueMorphology: MorphologyProfile;
  redConflictLevel: ConflictLevelSelection;
  blueConflictLevel: ConflictLevelSelection;
  allowEscalation: boolean;
  timeScale: number;
  jointStiffness: number;
  disarmThreshold: number;
  observationLatencyMs: number;
  debugOverlay: boolean;
  forceVectors: boolean;
  bladeTrails: boolean;
  floatingTelemetry: boolean;
  showHudBanners: boolean;
  showAnatomyHud: boolean;
  limbInjuryTint: boolean;
  cameraMode: CameraMode;
  redManualOnly: boolean;
}

interface ControlDockProps {
  state: SandboxControlsState;
  collapsed: boolean;
  broadcastMode: boolean;
  rlLabOpen?: boolean;
  onToggleCollapse: () => void;
  onChangeRuleset: (id: RulesetId) => void;
  onChangeArena: (id: ArenaId) => void;
  onChangeMatchFormat: (fmt: MatchFormat) => void;
  onToggleFriendlyFire: () => void;
  onChangeRedLoadout: (id: WeaponPresetId) => void;
  onChangeBlueLoadout: (id: WeaponPresetId) => void;
  onChangeRedMorphology: (profile: MorphologyProfile) => void;
  onChangeBlueMorphology: (profile: MorphologyProfile) => void;
  onChangeRedConflictLevel: (level: ConflictLevelSelection) => void;
  onChangeBlueConflictLevel: (level: ConflictLevelSelection) => void;
  onToggleAllowEscalation: () => void;
  onResetBout: () => void;
  onChangeTimeScale: (val: number) => void;
  onChangeJointStiffness: (val: number) => void;
  onChangeDisarmThreshold: (val: number) => void;
  onChangeObservationLatency: (val: number) => void;
  onToggleDebugOverlay: () => void;
  onToggleForceVectors: () => void;
  onToggleBladeTrails: () => void;
  onToggleFloatingTelemetry: () => void;
  onToggleHudBanners: () => void;
  onToggleAnatomyHud: () => void;
  onToggleLimbInjuryTint: () => void;
  onToggleBroadcastMode: () => void;
  onChangeCameraMode: (mode: CameraMode) => void;
  onToggleRedManualOnly: () => void;
  onTriggerManeuver: (maneuver: ManualManeuverId) => void;
}

type DockTab = 'matchup' | 'physics' | 'testrig';

export function ControlDock({
  state,
  collapsed,
  broadcastMode,
  rlLabOpen = false,
  onToggleCollapse,
  onChangeRuleset,
  onChangeArena,
  onChangeMatchFormat,
  onToggleFriendlyFire,
  onChangeRedLoadout,
  onChangeBlueLoadout,
  onChangeRedMorphology,
  onChangeBlueMorphology,
  onChangeRedConflictLevel,
  onChangeBlueConflictLevel,
  onToggleAllowEscalation,
  onResetBout,
  onChangeTimeScale,
  onChangeJointStiffness,
  onChangeDisarmThreshold,
  onChangeObservationLatency,
  onToggleDebugOverlay,
  onToggleForceVectors,
  onToggleBladeTrails,
  onToggleFloatingTelemetry,
  onToggleHudBanners,
  onToggleAnatomyHud,
  onToggleLimbInjuryTint,
  onToggleBroadcastMode,
  onChangeCameraMode,
  onToggleRedManualOnly,
  onTriggerManeuver,
}: ControlDockProps) {
  const [activeTab, setActiveTab] = useState<DockTab>('matchup');
  const [customMorphOpen, setCustomMorphOpen] = useState(false);
  const [morphEditSide, setMorphEditSide] = useState<'red' | 'blue'>('red');

  const isUnarmedForced = state.rulesetId === 'unarmed_boxing';
  const redMetrics = computeMorphologyMetrics(state.redMorphology);
  const blueMetrics = computeMorphologyMetrics(state.blueMorphology);
  const activeMorph =
    morphEditSide === 'red' ? state.redMorphology : state.blueMorphology;
  const activeMorphMetrics = morphEditSide === 'red' ? redMetrics : blueMetrics;
  const activeBounds = getMorphologyBounds(activeMorph.superhumanOverride);
  const updateActiveMorphField = (
    key: keyof Omit<MorphologyProfile, 'presetId'>,
    val: number,
  ) => {
    const next = clampMorphology({
      ...activeMorph,
      presetId: undefined,
      [key]: val,
    });
    if (morphEditSide === 'red') {
      onChangeRedMorphology(next);
    } else {
      onChangeBlueMorphology(next);
    }
  };
  const toggleSuperhumanOverride = (enabled: boolean) => {
    const next = clampMorphology({
      ...activeMorph,
      presetId: undefined,
      superhumanOverride: enabled,
    });
    if (morphEditSide === 'red') {
      onChangeRedMorphology(next);
    } else {
      onChangeBlueMorphology(next);
    }
  };

  return (
    <div
      className={`pointer-events-none fixed inset-x-0 bottom-3 z-20 flex flex-col items-center px-3 transition-[padding] duration-200 ${
        rlLabOpen ? 'lg:pr-[396px]' : ''
      }`}
    >
      {/* Collapse / Expand Handle */}
      <button
        type="button"
        onClick={(e) => {
          e.currentTarget.blur();
          onToggleCollapse();
        }}
        aria-expanded={!collapsed}
        aria-label={collapsed ? 'Show Controls' : 'Hide Controls'}
        className="pointer-events-auto mb-1 flex items-center gap-1.5 rounded-t-md border border-b-0 border-white/12 bg-[#161a21]/94 px-3 py-1 text-xs font-medium text-slate-300 hover:text-white transition-colors cursor-pointer"
      >
        {collapsed ? (
          <>
            <ChevronUp className="h-3.5 w-3.5" />
            <span>Show Controls</span>
          </>
        ) : (
          <>
            <ChevronDown className="h-3.5 w-3.5" />
            <span>Hide Controls</span>
          </>
        )}
      </button>

      {/* Unified Collapsible Bottom Control Dock */}
      {!collapsed && (
        <section
          aria-label="Combat simulation controls"
          className="pointer-events-auto w-full max-w-[1040px] rounded-md border border-white/12 bg-[#161a21]/95 shadow-2xl"
        >
          {/* Dock Navigation Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-4 py-2">
            <div className="flex items-center gap-1" role="tablist" aria-label="Control sections">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'matchup'}
                onClick={() => setActiveTab('matchup')}
                className={`flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  activeTab === 'matchup'
                    ? 'bg-amber-500 text-[#121417]'
                    : 'text-slate-300 hover:bg-white/6 hover:text-white'
                }`}
              >
                <Swords className="h-3.5 w-3.5" />
                <span>Matchup &amp; Arena</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'physics'}
                onClick={() => setActiveTab('physics')}
                className={`flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  activeTab === 'physics'
                    ? 'bg-amber-500 text-[#121417]'
                    : 'text-slate-300 hover:bg-white/6 hover:text-white'
                }`}
              >
                <Sliders className="h-3.5 w-3.5" />
                <span>Physics &amp; Debug</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'testrig'}
                onClick={() => setActiveTab('testrig')}
                className={`flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  activeTab === 'testrig'
                    ? 'bg-amber-500 text-[#121417]'
                    : 'text-slate-300 hover:bg-white/6 hover:text-white'
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                <span>Test Rig &amp; Camera</span>
              </button>
            </div>

            <div className="flex items-center gap-3">
              <span className="hidden sm:inline text-[11px] text-slate-400">
                1–5 Test Swings · Space Pause · R Reset · H Clean UI
              </span>
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onResetBout();
                }}
                className="flex items-center gap-1.5 rounded border border-white/15 bg-[#222833] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2d3544] whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Reset Bout</span>
              </button>
            </div>
          </div>

          {/* Tab Panels */}
          <div className="px-4 py-3">
            {activeTab === 'matchup' && (
              <div className="flex flex-col gap-2.5">
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-[0.82fr_1.22fr_1.12fr_0.92fr_0.92fr]">
                  <div className="flex min-w-0 flex-col gap-1">
                    <label
                      htmlFor="select-match-format"
                      className="text-[11px] font-medium text-amber-300"
                    >
                      Match Format
                    </label>
                    <select
                      id="select-match-format"
                      data-testid="select-match-format"
                      value={state.matchFormat}
                      onChange={(e) => onChangeMatchFormat(e.target.value as MatchFormat)}
                      className="h-9 w-full min-w-0 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs font-medium text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      <option value="1v1">1v1 Duel</option>
                      <option value="1v2">1v2 Ambush</option>
                      <option value="1v3">1v3 Outnumbered</option>
                      <option value="2v2">2v2 Skirmish</option>
                    </select>
                  </div>

                  <div className="flex min-w-0 flex-col gap-1">
                    <label
                      htmlFor="select-ruleset"
                      className="text-[11px] font-medium text-slate-400"
                    >
                      Ruleset
                    </label>
                    <select
                      id="select-ruleset"
                      value={state.rulesetId}
                      onChange={(e) => onChangeRuleset(e.target.value as RulesetId)}
                      className="h-9 w-full min-w-0 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {RULESET_LIST.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex min-w-0 flex-col gap-1">
                    <label
                      htmlFor="select-arena"
                      className="text-[11px] font-medium text-slate-400"
                    >
                      Arena
                    </label>
                    <select
                      id="select-arena"
                      value={state.arenaId}
                      onChange={(e) => onChangeArena(e.target.value as ArenaId)}
                      className="h-9 w-full min-w-0 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {ARENA_LIST.map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex min-w-0 flex-col gap-1">
                    <label
                      htmlFor="select-red-loadout"
                      className="text-[11px] font-medium text-[#f0645a]"
                    >
                      Red Loadout
                    </label>
                    <select
                      id="select-red-loadout"
                      value={
                        isUnarmedForced
                          ? isUnarmedPreset(state.redLoadout)
                            ? state.redLoadout === 'unarmed'
                              ? 'unarmed_bare'
                              : state.redLoadout
                            : 'boxing_gloves'
                          : state.redLoadout
                      }
                      onChange={(e) => onChangeRedLoadout(e.target.value as WeaponPresetId)}
                      className="h-9 w-full min-w-0 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {WEAPON_LIST.filter(
                        (w) =>
                          w.id !== 'unarmed' &&
                          (!isUnarmedForced || isUnarmedPreset(w.id)),
                      ).map((w) => (
                        <option key={w.id} value={w.id}>
                          {w.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex min-w-0 flex-col gap-1">
                    <label
                      htmlFor="select-blue-loadout"
                      className="text-[11px] font-medium text-[#5ca0f2]"
                    >
                      Blue Loadout
                    </label>
                    <select
                      id="select-blue-loadout"
                      value={
                        isUnarmedForced
                          ? isUnarmedPreset(state.blueLoadout)
                            ? state.blueLoadout === 'unarmed'
                              ? 'unarmed_bare'
                              : state.blueLoadout
                            : 'boxing_gloves'
                          : state.blueLoadout
                      }
                      onChange={(e) => onChangeBlueLoadout(e.target.value as WeaponPresetId)}
                      className="h-9 w-full min-w-0 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {WEAPON_LIST.filter(
                        (w) =>
                          w.id !== 'unarmed' &&
                          (!isUnarmedForced || isUnarmedPreset(w.id)),
                      ).map((w) => (
                        <option key={w.id} value={w.id}>
                          {w.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* Per-Fighter Morphology Presets, Friendly Fire & Custom Morphology Drawer Toggle */}
                <div className="grid grid-cols-1 gap-2.5 border-t border-white/8 pt-2.5 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_auto_auto] items-end">
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <label htmlFor="select-red-morphology" className="font-medium text-[#f0645a]">
                        Red Morphology
                      </label>
                      <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                        {redMetrics.heightMeters.toFixed(2)}m · {Math.round(redMetrics.totalMassKg)}kg
                      </span>
                    </div>
                    <select
                      id="select-red-morphology"
                      data-testid="select-red-morphology"
                      value={state.redMorphology.presetId ?? 'custom'}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (val !== 'custom' && val in MORPHOLOGY_PRESETS) {
                          onChangeRedMorphology(
                            cloneMorphology(MORPHOLOGY_PRESETS[val as MorphologyPresetId].profile),
                          );
                        }
                      }}
                      className="h-8 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {MORPHOLOGY_PRESET_LIST.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                      {(!state.redMorphology.presetId || state.redMorphology.presetId === 'custom') && (
                        <option value="custom">Custom Build</option>
                      )}
                    </select>
                  </div>

                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <label htmlFor="select-blue-morphology" className="font-medium text-[#5ca0f2]">
                        Blue Morphology
                      </label>
                      <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                        {blueMetrics.heightMeters.toFixed(2)}m · {Math.round(blueMetrics.totalMassKg)}kg
                      </span>
                    </div>
                    <select
                      id="select-blue-morphology"
                      data-testid="select-blue-morphology"
                      value={state.blueMorphology.presetId ?? 'custom'}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (val !== 'custom' && val in MORPHOLOGY_PRESETS) {
                          onChangeBlueMorphology(
                            cloneMorphology(MORPHOLOGY_PRESETS[val as MorphologyPresetId].profile),
                          );
                        }
                      }}
                      className="h-8 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      {MORPHOLOGY_PRESET_LIST.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                      {(!state.blueMorphology.presetId || state.blueMorphology.presetId === 'custom') && (
                        <option value="custom">Custom Build</option>
                      )}
                    </select>
                  </div>

                  <label className="flex h-8 items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-friendly-fire"
                      checked={state.friendlyFire}
                      onChange={onToggleFriendlyFire}
                      className="h-3.5 w-3.5 accent-rose-500 cursor-pointer"
                    />
                    <span>Friendly Fire</span>
                  </label>

                  <button
                    type="button"
                    data-testid="btn-toggle-custom-morphology"
                    aria-expanded={customMorphOpen}
                    onClick={() => setCustomMorphOpen((o) => !o)}
                    className={`flex h-8 items-center justify-center gap-1.5 rounded border px-3 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                      customMorphOpen
                        ? 'border-amber-400/60 bg-amber-500/20 text-amber-200'
                        : 'border-white/12 bg-[#1f2530] text-slate-200 hover:bg-[#2a3242]'
                    }`}
                  >
                    <UserCog className="h-3.5 w-3.5 shrink-0" />
                    <span>Custom Morphology</span>
                    {customMorphOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                    ) : (
                      <ChevronUp className="h-3.5 w-3.5 shrink-0" />
                    )}
                  </button>
                </div>

                {/* Bio-Economic Conflict Level Profiles & Mid-Bout Escalation */}
                <div className="grid grid-cols-1 gap-2.5 border-t border-white/8 pt-2.5 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_auto] items-end">
                  <div className="flex flex-col gap-1">
                    <label
                      htmlFor="select-red-conflict"
                      className="text-[11px] font-medium text-[#f0645a]"
                    >
                      Red Conflict Level
                    </label>
                    <select
                      id="select-red-conflict"
                      data-testid="select-red-conflict-level"
                      value={state.redConflictLevel}
                      onChange={(e) =>
                        onChangeRedConflictLevel(e.target.value as ConflictLevelSelection)
                      }
                      className="h-8 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      <option value="hidden_random">Hidden Random (Fog-of-War)</option>
                      {CONFLICT_PROFILE_LIST.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex flex-col gap-1">
                    <label
                      htmlFor="select-blue-conflict"
                      className="text-[11px] font-medium text-[#5ca0f2]"
                    >
                      Blue Conflict Level
                    </label>
                    <select
                      id="select-blue-conflict"
                      data-testid="select-blue-conflict-level"
                      value={state.blueConflictLevel}
                      onChange={(e) =>
                        onChangeBlueConflictLevel(e.target.value as ConflictLevelSelection)
                      }
                      className="h-8 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    >
                      <option value="hidden_random">Hidden Random (Fog-of-War)</option>
                      {CONFLICT_PROFILE_LIST.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <label className="flex h-8 items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2.5 text-xs font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-allow-escalation"
                      checked={state.allowEscalation}
                      onChange={onToggleAllowEscalation}
                      className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
                    />
                    <span>Allow Escalation</span>
                  </label>
                </div>

                {/* Collapsible Custom Morphology Sliders & Live Biomechanical Readout */}
                {customMorphOpen && (
                  <div
                    data-testid="custom-morphology-drawer"
                    className="space-y-2.5 rounded border border-white/10 bg-[#12161d] p-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 pb-2">
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          data-testid="morph-tab-red"
                          onClick={() => setMorphEditSide('red')}
                          className={`rounded px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                            morphEditSide === 'red'
                              ? 'bg-[#e05248] text-white'
                              : 'bg-white/6 text-slate-300 hover:text-white'
                          }`}
                        >
                          Red Fighter
                        </button>
                        <button
                          type="button"
                          data-testid="morph-tab-blue"
                          onClick={() => setMorphEditSide('blue')}
                          className={`rounded px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                            morphEditSide === 'blue'
                              ? 'bg-[#3d82d6] text-white'
                              : 'bg-white/6 text-slate-300 hover:text-white'
                          }`}
                        >
                          Blue Fighter
                        </button>
                      </div>

                      <div
                        data-testid="morph-metrics-readout"
                        className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums text-slate-200"
                      >
                        <span className="text-amber-300">
                          {activeMorphMetrics.heightMeters.toFixed(2)} m
                        </span>
                        <span className="text-slate-600">|</span>
                        <span className="text-sky-300">
                          {activeMorphMetrics.totalMassKg.toFixed(0)} kg
                        </span>
                        <span className="text-slate-600">|</span>
                        <span className="text-emerald-300">
                          {activeMorphMetrics.metabolicCostRate.toFixed(2)}× metab
                        </span>
                        <span className="text-slate-600">|</span>
                        <span className="text-rose-300">
                          {Math.round(activeMorph.reactionDelayMs)} ms
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 rounded border border-white/10 bg-[#171c25] px-2.5 py-1.5">
                      <label htmlFor="toggle-superhuman-override-dock" className="flex flex-col cursor-pointer">
                        <span className="text-[11px] font-medium text-slate-200">
                          Superhuman / Non-Human Override
                        </span>
                        <span className="text-[10px] text-slate-400">
                          {activeMorph.superhumanOverride
                            ? 'Superhuman bounds unlocked (40–320 ms, 3× strength)'
                            : 'Grounded human bounds (160–320 ms visual latency)'}
                        </span>
                      </label>
                      <div className="flex items-center gap-1.5">
                        {activeMorph.superhumanOverride && (
                          <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wide text-amber-300">
                            Superhuman bounds unlocked
                          </span>
                        )}
                        <input
                          id="toggle-superhuman-override-dock"
                          data-testid="toggle-superhuman-override"
                          type="checkbox"
                          checked={Boolean(activeMorph.superhumanOverride)}
                          onChange={(e) => toggleSuperhumanOverride(e.target.checked)}
                          className="h-3.5 w-3.5 accent-amber-500 cursor-pointer"
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3 lg:grid-cols-4">
                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-height" className="text-slate-400">Height</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.heightScale.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-height"
                          data-testid="slider-morph-height"
                          type="range"
                          min={activeBounds.heightScale.min}
                          max={activeBounds.heightScale.max}
                          step={0.02}
                          value={activeMorph.heightScale}
                          onChange={(e) => updateActiveMorphField('heightScale', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-arms" className="text-slate-400">Arm Length</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.armLengthScale.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-arms"
                          data-testid="slider-morph-arms"
                          type="range"
                          min={activeBounds.armLengthScale.min}
                          max={activeBounds.armLengthScale.max}
                          step={0.02}
                          value={activeMorph.armLengthScale}
                          onChange={(e) => updateActiveMorphField('armLengthScale', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-legs" className="text-slate-400">Leg Length</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.legLengthScale.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-legs"
                          type="range"
                          min={activeBounds.legLengthScale.min}
                          max={activeBounds.legLengthScale.max}
                          step={0.02}
                          value={activeMorph.legLengthScale}
                          onChange={(e) => updateActiveMorphField('legLengthScale', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-bulk" className="text-slate-400">Bulk</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.torsoBulk.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-bulk"
                          data-testid="slider-morph-bulk"
                          type="range"
                          min={activeBounds.torsoBulk.min}
                          max={activeBounds.torsoBulk.max}
                          step={0.02}
                          value={activeMorph.torsoBulk}
                          onChange={(e) => updateActiveMorphField('torsoBulk', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-strength" className="text-slate-400">Strength</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.muscleStrengthScale.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-strength"
                          type="range"
                          min={activeBounds.muscleStrengthScale.min}
                          max={activeBounds.muscleStrengthScale.max}
                          step={0.05}
                          value={activeMorph.muscleStrengthScale}
                          onChange={(e) => updateActiveMorphField('muscleStrengthScale', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-stiffness" className="text-slate-400">Stiffness</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.jointStiffnessScale.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-stiffness"
                          type="range"
                          min={activeBounds.jointStiffnessScale.min}
                          max={activeBounds.jointStiffnessScale.max}
                          step={0.05}
                          value={activeMorph.jointStiffnessScale}
                          onChange={(e) => updateActiveMorphField('jointStiffnessScale', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-fragility" className="text-slate-400">Fragility</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {activeMorph.boneFragility.toFixed(2)}×
                          </span>
                        </div>
                        <input
                          id="morph-fragility"
                          type="range"
                          min={activeBounds.boneFragility.min}
                          max={activeBounds.boneFragility.max}
                          step={0.05}
                          value={activeMorph.boneFragility}
                          onChange={(e) => updateActiveMorphField('boneFragility', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <label htmlFor="morph-delay" className="text-slate-400">Reaction Delay</label>
                          <span className="font-mono tabular-nums text-amber-300">
                            {Math.round(activeMorph.reactionDelayMs)} ms
                          </span>
                        </div>
                        <input
                          id="morph-delay"
                          data-testid="slider-morph-delay"
                          type="range"
                          min={activeBounds.reactionDelayMs.min}
                          max={activeBounds.reactionDelayMs.max}
                          step={5}
                          value={activeMorph.reactionDelayMs}
                          onChange={(e) => updateActiveMorphField('reactionDelayMs', parseFloat(e.target.value))}
                          className="aegis-slider w-full"
                        />
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'physics' && (
              <div className="flex flex-col gap-3">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="slider-timescale" className="text-slate-300">
                        Time Scale
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">
                        {state.timeScale.toFixed(2)}x
                      </span>
                    </div>
                    <input
                      id="slider-timescale"
                      type="range"
                      min={0.1}
                      max={1.5}
                      step={0.05}
                      value={state.timeScale}
                      onChange={(e) => onChangeTimeScale(parseFloat(e.target.value))}
                      className="aegis-slider w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="slider-stiffness" className="text-slate-300">
                        Joint Stiffness
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">
                        {state.jointStiffness.toFixed(2)}x
                      </span>
                    </div>
                    <input
                      id="slider-stiffness"
                      type="range"
                      min={0.4}
                      max={1.8}
                      step={0.05}
                      value={state.jointStiffness}
                      onChange={(e) => onChangeJointStiffness(parseFloat(e.target.value))}
                      className="aegis-slider w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="slider-disarm" className="text-slate-300">
                        Disarm Threshold
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">
                        {state.disarmThreshold.toFixed(0)} N·s
                      </span>
                    </div>
                    <input
                      id="slider-disarm"
                      type="range"
                      min={6}
                      max={45}
                      step={1}
                      value={state.disarmThreshold}
                      onChange={(e) => onChangeDisarmThreshold(parseFloat(e.target.value))}
                      className="aegis-slider w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="slider-latency" className="text-slate-300">
                        Obs Latency
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">
                        {Math.round(state.observationLatencyMs)} ms
                      </span>
                    </div>
                    <input
                      id="slider-latency"
                      type="range"
                      min={0}
                      max={300}
                      step={10}
                      value={state.observationLatencyMs}
                      onChange={(e) => onChangeObservationLatency(parseFloat(e.target.value))}
                      className="aegis-slider w-full"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-white/8">
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-floating-telemetry"
                      checked={state.floatingTelemetry}
                      onChange={onToggleFloatingTelemetry}
                      className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
                    />
                    <span>Hit Telemetry</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-hud-banners"
                      checked={state.showHudBanners}
                      onChange={onToggleHudBanners}
                      className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
                    />
                    <span>HUD Banners</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-debug-overlay"
                      checked={state.debugOverlay}
                      onChange={onToggleDebugOverlay}
                      className="h-3.5 w-3.5 accent-sky-400 cursor-pointer"
                    />
                    <span>Debug</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-force-vectors"
                      checked={state.forceVectors}
                      onChange={onToggleForceVectors}
                      className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
                    />
                    <span>Forces</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-blade-trails"
                      checked={state.bladeTrails}
                      onChange={onToggleBladeTrails}
                      className="h-3.5 w-3.5 accent-amber-300 cursor-pointer"
                    />
                    <span>Trails</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-anatomy-hud"
                      checked={state.showAnatomyHud}
                      onChange={onToggleAnatomyHud}
                      className="h-3.5 w-3.5 accent-emerald-400 cursor-pointer"
                    />
                    <span>Anatomy HUD</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded border border-white/12 bg-[#1f2530] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:border-white/25 cursor-pointer select-none whitespace-nowrap">
                    <input
                      type="checkbox"
                      data-testid="toggle-injury-tint"
                      checked={state.limbInjuryTint}
                      onChange={onToggleLimbInjuryTint}
                      className="h-3.5 w-3.5 accent-rose-400 cursor-pointer"
                    />
                    <span>Injury Tint</span>
                  </label>
                  <button
                    type="button"
                    data-testid="toggle-broadcast-mode"
                    aria-pressed={broadcastMode}
                    onClick={onToggleBroadcastMode}
                    className={`ml-auto flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-[11px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
                      broadcastMode
                        ? 'border-emerald-400/60 bg-emerald-500/20 text-emerald-200'
                        : 'border-white/14 bg-[#232934] text-slate-200 hover:bg-amber-500 hover:text-[#121417]'
                    }`}
                  >
                    <Eye className="h-3.5 w-3.5" />
                    <span>Broadcast Mode [H]</span>
                  </button>
                </div>
              </div>
            )}

            {activeTab === 'testrig' && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                {/* Manual Test Rig Actions (applied to Red fighter) */}
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mr-1 text-xs font-medium text-[#f0645a]">
                    Red Test Actions:
                  </span>
                  <button
                    type="button"
                    onClick={() => onTriggerManeuver('overhead_cut')}
                    className="rounded border border-white/12 bg-[#232934] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-amber-500 hover:text-[#121417] whitespace-nowrap transition-colors cursor-pointer"
                  >
                    Overhead Cut [1]
                  </button>
                  <button
                    type="button"
                    onClick={() => onTriggerManeuver('thrust')}
                    className="rounded border border-white/12 bg-[#232934] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-amber-500 hover:text-[#121417] whitespace-nowrap transition-colors cursor-pointer"
                  >
                    Thrust [2]
                  </button>
                  <button
                    type="button"
                    onClick={() => onTriggerManeuver('flat_slap')}
                    className="rounded border border-white/12 bg-[#232934] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-amber-500 hover:text-[#121417] whitespace-nowrap transition-colors cursor-pointer"
                  >
                    Flat Slap [3]
                  </button>
                  <button
                    type="button"
                    onClick={() => onTriggerManeuver('high_force_shove')}
                    className="rounded border border-white/12 bg-[#232934] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-amber-500 hover:text-[#121417] whitespace-nowrap transition-colors cursor-pointer"
                  >
                    High-Force Shove [4]
                  </button>
                  <button
                    type="button"
                    onClick={() => onTriggerManeuver('parry_bind')}
                    className="rounded border border-white/12 bg-[#232934] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-amber-500 hover:text-[#121417] whitespace-nowrap transition-colors cursor-pointer"
                  >
                    Parry Bind [5]
                  </button>
                  <button
                    type="button"
                    aria-pressed={state.redManualOnly}
                    onClick={onToggleRedManualOnly}
                    className={`rounded border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                      state.redManualOnly
                        ? 'border-rose-400/60 bg-rose-500/20 text-rose-200'
                        : 'border-white/12 bg-[#1f2530] text-slate-400 hover:text-white'
                    }`}
                  >
                    {state.redManualOnly ? 'Red: Manual Hold' : 'Red: Auto AI'}
                  </button>
                </div>

                {/* Camera Mode Switcher */}
                <div className="flex items-center gap-1 rounded border border-white/10 bg-[#12151b] p-1">
                  {(['follow', 'orbit', 'first_person', 'free'] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      aria-pressed={state.cameraMode === mode}
                      onClick={() => onChangeCameraMode(mode)}
                      className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                        state.cameraMode === mode
                          ? 'bg-slate-200 text-[#121417]'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {mode === 'follow'
                        ? 'Follow Cam'
                        : mode === 'orbit'
                          ? 'Orbit Cam'
                          : mode === 'first_person'
                            ? '1st Person'
                            : 'Free Cam'}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
