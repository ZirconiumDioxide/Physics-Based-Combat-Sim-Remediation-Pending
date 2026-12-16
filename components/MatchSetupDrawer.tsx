'use client';

import {
  ChevronDown,
  ChevronUp,
  RotateCcw,
  SlidersHorizontal,
  UserCog,
  X,
} from 'lucide-react';
import { useState } from 'react';
import {
  ARENA_UI_LABELS,
  CONFLICT_UI_LABELS,
  getConflictUiMeta,
  getRulesetUiMeta,
  RULESET_UI_LABELS,
  WEAPON_UI_LABELS,
} from '../lib/uiLabels';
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
  MatchFormat,
  RulesetId,
  WeaponPresetId,
} from '../src/sim/types';
import { InfoTooltip } from './InfoTooltip';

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
  verboseCallouts: boolean;
  showHudBanners: boolean;
  showAnatomyHud: boolean;
  limbInjuryTint: boolean;
  cameraMode: CameraMode;
  redManualOnly: boolean;
}

interface MatchSetupDrawerProps {
  open: boolean;
  state: SandboxControlsState;
  onClose: () => void;
  onChangeMatchFormat: (fmt: MatchFormat) => void;
  onChangeRuleset: (id: RulesetId) => void;
  onChangeArena: (id: ArenaId) => void;
  onChangeRedLoadout: (id: WeaponPresetId) => void;
  onChangeBlueLoadout: (id: WeaponPresetId) => void;
  onChangeRedMorphology: (profile: MorphologyProfile) => void;
  onChangeBlueMorphology: (profile: MorphologyProfile) => void;
  onChangeRedConflictLevel: (level: ConflictLevelSelection) => void;
  onChangeBlueConflictLevel: (level: ConflictLevelSelection) => void;
  onToggleAllowEscalation: () => void;
  onToggleFriendlyFire: () => void;
  onResetBout: () => void;
}

export function MatchSetupDrawer({
  open,
  state,
  onClose,
  onChangeMatchFormat,
  onChangeRuleset,
  onChangeArena,
  onChangeRedLoadout,
  onChangeBlueLoadout,
  onChangeRedMorphology,
  onChangeBlueMorphology,
  onChangeRedConflictLevel,
  onChangeBlueConflictLevel,
  onToggleAllowEscalation,
  onToggleFriendlyFire,
  onResetBout,
}: MatchSetupDrawerProps) {
  const [customMorphOpen, setCustomMorphOpen] = useState(false);
  const [morphEditSide, setMorphEditSide] = useState<'red' | 'blue'>('red');

  if (!open) return null;

  const isUnarmedForced = state.rulesetId === 'unarmed_boxing';
  const rulesetMeta = getRulesetUiMeta(state.rulesetId);
  const redMindsetMeta = getConflictUiMeta(state.redConflictLevel);
  const blueMindsetMeta = getConflictUiMeta(state.blueConflictLevel);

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
    <aside
      aria-label="Match Setup"
      data-testid="match-setup-drawer"
      className="fixed right-3 top-16 bottom-4 z-30 flex w-[372px] max-w-[calc(100vw-24px)] flex-col overflow-hidden rounded-md border border-white/14 bg-[#141820]/96 shadow-2xl"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <SlidersHorizontal className="h-4 w-4 shrink-0 text-amber-400" />
          <h2 className="truncate font-display text-sm font-bold tracking-wider text-slate-100 leading-none">
            MATCH SETUP
          </h2>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onResetBout}
            title="Reset Bout (R)"
            className="flex h-7 items-center gap-1 rounded border border-white/12 bg-[#1e242f] px-2 text-[11px] font-medium text-slate-200 hover:bg-[#2a3242] hover:text-white cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Match Setup"
            className="flex h-7 w-7 items-center justify-center rounded border border-white/10 bg-[#1e242f] text-slate-300 hover:bg-[#2a3242] hover:text-white cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-3 overflow-y-auto px-3.5 py-3">
        {/* Format, Ruleset & Arena */}
        <div className="space-y-2.5 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <label
                htmlFor="select-match-format"
                className="text-[11px] font-medium text-slate-300"
              >
                Match Format
              </label>
              <select
                id="select-match-format"
                data-testid="select-match-format"
                value={state.matchFormat}
                onChange={(e) =>
                  onChangeMatchFormat(e.target.value as MatchFormat)
                }
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                <option value="1v1">1v1 Duel</option>
                <option value="1v2">1v2 Ambush</option>
                <option value="1v3">1v3 Outnumbered</option>
                <option value="2v2">2v2 Skirmish</option>
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label
                htmlFor="select-arena"
                className="text-[11px] font-medium text-slate-300"
              >
                Arena
              </label>
              <select
                id="select-arena"
                data-testid="select-arena"
                value={state.arenaId}
                onChange={(e) => onChangeArena(e.target.value as ArenaId)}
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {ARENA_LIST.map((a) => (
                  <option key={a.id} value={a.id}>
                    {ARENA_UI_LABELS[a.id] ?? a.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <label
              htmlFor="select-ruleset"
              className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-300"
            >
              <span>Ruleset</span>
              <InfoTooltip term="afterblow_window" testId="tooltip-ruleset" />
            </label>
            <select
              id="select-ruleset"
              data-testid="select-ruleset"
              value={state.rulesetId}
              onChange={(e) => onChangeRuleset(e.target.value as RulesetId)}
              className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
            >
              {RULESET_LIST.map((r) => (
                <option key={r.id} value={r.id}>
                  {RULESET_UI_LABELS[r.id]?.label ?? r.name}
                </option>
              ))}
            </select>
            <p className="text-[10px] leading-snug text-slate-400">
              {rulesetMeta.description}
            </p>
          </div>

          <div className="flex items-center justify-between gap-2 border-t border-white/8 pt-2">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <input
                type="checkbox"
                data-testid="toggle-friendly-fire"
                checked={state.friendlyFire}
                onChange={onToggleFriendlyFire}
                className="h-3.5 w-3.5 accent-rose-500 cursor-pointer"
              />
              <span>Friendly Fire</span>
            </label>

            <label className="flex items-center gap-1.5 text-[11px] text-slate-200 cursor-pointer select-none">
              <input
                type="checkbox"
                data-testid="toggle-allow-escalation"
                checked={state.allowEscalation}
                onChange={onToggleAllowEscalation}
                className="h-3.5 w-3.5 accent-amber-400 cursor-pointer"
              />
              <span>Allow Escalation</span>
              <InfoTooltip
                term="dynamic_escalation"
                testId="tooltip-escalation"
              />
            </label>
          </div>
        </div>

        {/* Weapons */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Weapons
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <label
                htmlFor="select-red-loadout"
                className="text-[11px] font-medium text-[#f0645a]"
              >
                Red Weapon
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
                onChange={(e) =>
                  onChangeRedLoadout(e.target.value as WeaponPresetId)
                }
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {WEAPON_LIST.filter(
                  (w) =>
                    w.id !== 'unarmed' &&
                    (!isUnarmedForced || isUnarmedPreset(w.id)),
                ).map((w) => (
                  <option key={w.id} value={w.id}>
                    {WEAPON_UI_LABELS[w.id]?.label ?? w.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label
                htmlFor="select-blue-loadout"
                className="text-[11px] font-medium text-[#5ca0f2]"
              >
                Blue Weapon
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
                onChange={(e) =>
                  onChangeBlueLoadout(e.target.value as WeaponPresetId)
                }
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {WEAPON_LIST.filter(
                  (w) =>
                    w.id !== 'unarmed' &&
                    (!isUnarmedForced || isUnarmedPreset(w.id)),
                ).map((w) => (
                  <option key={w.id} value={w.id}>
                    {WEAPON_UI_LABELS[w.id]?.label ?? w.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Fighter Mindset (8 Conflict Levels in Plain English) */}
        <div className="space-y-2.5 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Fighter Mindset
          </div>

          <div className="space-y-1">
            <label
              htmlFor="select-red-conflict"
              className="text-[11px] font-medium text-[#f0645a]"
            >
              Red Mindset
            </label>
            <select
              id="select-red-conflict"
              data-testid="select-red-conflict-level"
              value={state.redConflictLevel}
              onChange={(e) =>
                onChangeRedConflictLevel(
                  e.target.value as ConflictLevelSelection,
                )
              }
              className="h-8 w-full rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
            >
              <option value="hidden_random">
                {CONFLICT_UI_LABELS.hidden_random.label}
              </option>
              {CONFLICT_PROFILE_LIST.map((p) => (
                <option key={p.id} value={p.id}>
                  {CONFLICT_UI_LABELS[p.id]?.label ?? p.name}
                </option>
              ))}
            </select>
            <p className="text-[10px] leading-snug text-slate-400">
              {redMindsetMeta.description}
            </p>
          </div>

          <div className="space-y-1">
            <label
              htmlFor="select-blue-conflict"
              className="text-[11px] font-medium text-[#5ca0f2]"
            >
              Blue Mindset
            </label>
            <select
              id="select-blue-conflict"
              data-testid="select-blue-conflict-level"
              value={state.blueConflictLevel}
              onChange={(e) =>
                onChangeBlueConflictLevel(
                  e.target.value as ConflictLevelSelection,
                )
              }
              className="h-8 w-full rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
            >
              <option value="hidden_random">
                {CONFLICT_UI_LABELS.hidden_random.label}
              </option>
              {CONFLICT_PROFILE_LIST.map((p) => (
                <option key={p.id} value={p.id}>
                  {CONFLICT_UI_LABELS[p.id]?.label ?? p.name}
                </option>
              ))}
            </select>
            <p className="text-[10px] leading-snug text-slate-400">
              {blueMindsetMeta.description}
            </p>
          </div>
        </div>

        {/* Body Builds (Morphology) */}
        <div className="space-y-2.5 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              Body Builds
            </span>
            <button
              type="button"
              data-testid="btn-toggle-custom-morphology"
              aria-expanded={customMorphOpen}
              onClick={() => setCustomMorphOpen((o) => !o)}
              className="flex items-center gap-1 rounded border border-white/12 bg-[#12161d] px-2 py-0.5 text-[10px] font-medium text-slate-200 hover:border-amber-400/50 hover:text-amber-200 cursor-pointer"
            >
              <UserCog className="h-3 w-3 shrink-0" />
              <span>Customize</span>
              {customMorphOpen ? (
                <ChevronUp className="h-3 w-3 shrink-0" />
              ) : (
                <ChevronDown className="h-3 w-3 shrink-0" />
              )}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-[10px]">
                <label
                  htmlFor="select-red-morphology"
                  className="font-medium text-[#f0645a]"
                >
                  Red Build
                </label>
                <span className="font-mono text-slate-400 tabular-nums">
                  {redMetrics.heightMeters.toFixed(2)}m ·{' '}
                  {Math.round(redMetrics.totalMassKg)}kg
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
                      cloneMorphology(
                        MORPHOLOGY_PRESETS[val as MorphologyPresetId].profile,
                      ),
                    );
                  }
                }}
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {MORPHOLOGY_PRESET_LIST.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
                {(!state.redMorphology.presetId ||
                  state.redMorphology.presetId === 'custom') && (
                  <option value="custom">Custom Build</option>
                )}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-[10px]">
                <label
                  htmlFor="select-blue-morphology"
                  className="font-medium text-[#5ca0f2]"
                >
                  Blue Build
                </label>
                <span className="font-mono text-slate-400 tabular-nums">
                  {blueMetrics.heightMeters.toFixed(2)}m ·{' '}
                  {Math.round(blueMetrics.totalMassKg)}kg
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
                      cloneMorphology(
                        MORPHOLOGY_PRESETS[val as MorphologyPresetId].profile,
                      ),
                    );
                  }
                }}
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {MORPHOLOGY_PRESET_LIST.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
                {(!state.blueMorphology.presetId ||
                  state.blueMorphology.presetId === 'custom') && (
                  <option value="custom">Custom Build</option>
                )}
              </select>
            </div>
          </div>

          {customMorphOpen && (
            <div
              data-testid="custom-morphology-drawer"
              className="space-y-2.5 rounded border border-white/8 bg-[#12161d] p-2.5"
            >
              <div className="flex items-center justify-between gap-2 border-b border-white/8 pb-2">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="morph-tab-red"
                    onClick={() => setMorphEditSide('red')}
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold cursor-pointer ${
                      morphEditSide === 'red'
                        ? 'bg-[#e05248] text-white'
                        : 'bg-white/6 text-slate-300 hover:text-white'
                    }`}
                  >
                    Red
                  </button>
                  <button
                    type="button"
                    data-testid="morph-tab-blue"
                    onClick={() => setMorphEditSide('blue')}
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold cursor-pointer ${
                      morphEditSide === 'blue'
                        ? 'bg-[#3d82d6] text-white'
                        : 'bg-white/6 text-slate-300 hover:text-white'
                    }`}
                  >
                    Blue
                  </button>
                </div>
                <span
                  data-testid="morph-metrics-readout"
                  className="font-mono text-[10px] tabular-nums text-slate-300"
                >
                  {activeMorphMetrics.heightMeters.toFixed(2)}m ·{' '}
                  {activeMorphMetrics.totalMassKg.toFixed(0)}kg ·{' '}
                  {Math.round(activeMorph.reactionDelayMs)}ms
                </span>
              </div>

              <div
                data-testid="morph-aerobic-readout"
                className="flex items-center justify-between rounded border border-white/6 bg-[#171c25] px-2 py-1 font-mono text-[10px] tabular-nums text-slate-300"
              >
                <span className="text-slate-400">
                  VO₂ {Math.round(activeMorphMetrics.vo2Max)} mL/kg/min
                </span>
                <span className="text-emerald-300">
                  {Math.round(activeMorphMetrics.basalWatts)}W basal ·{' '}
                  {Math.round(activeMorphMetrics.maxAerobicWatts)}W max
                </span>
              </div>

              <label className="flex items-center justify-between gap-2 rounded border border-white/10 bg-[#171c25] px-2 py-1.5 cursor-pointer">
                <div className="flex flex-col">
                  <span className="text-[11px] font-medium text-slate-200">
                    Superhuman / Non-Human Override
                  </span>
                  <span className="text-[10px] text-slate-400">
                    {activeMorph.superhumanOverride
                      ? 'Superhuman bounds unlocked (40–320 ms, 3× strength)'
                      : 'Grounded human bounds (160–320 ms visual latency)'}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  {activeMorph.superhumanOverride && (
                    <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wide text-amber-300">
                      Unlocked
                    </span>
                  )}
                  <input
                    type="checkbox"
                    data-testid="toggle-superhuman-override"
                    checked={Boolean(activeMorph.superhumanOverride)}
                    onChange={(e) => toggleSuperhumanOverride(e.target.checked)}
                    className="h-3.5 w-3.5 accent-amber-500 cursor-pointer"
                  />
                </div>
              </label>

              <div className="grid grid-cols-2 gap-x-3 gap-y-2">
                {(
                  [
                    ['Height', 'heightScale', 0.02, '×'],
                    ['Arm Length', 'armLengthScale', 0.02, '×'],
                    ['Leg Length', 'legLengthScale', 0.02, '×'],
                    ['Bulk', 'torsoBulk', 0.02, '×'],
                    ['Strength', 'muscleStrengthScale', 0.05, '×'],
                    ['Stiffness', 'jointStiffnessScale', 0.05, '×'],
                    ['Fragility', 'boneFragility', 0.05, '×'],
                    ['Reaction Delay', 'reactionDelayMs', 5, 'ms'],
                    ['VO₂ Max', 'vo2Max', 1, 'vo2'],
                  ] as const
                ).map(([label, key, step, unit]) => {
                  const bounds = activeBounds[key];
                  const val = activeMorph[key];
                  const tipTerm =
                    key === 'vo2Max'
                      ? 'vo2_max'
                      : key === 'boneFragility'
                        ? 'bone_fragility'
                        : key === 'reactionDelayMs'
                          ? 'reaction_delay'
                          : undefined;
                  return (
                    <div key={key} className="flex flex-col gap-0.5">
                      <div className="flex justify-between text-[10px]">
                        <span className="inline-flex items-center gap-1 text-slate-400">
                          <span>{label}</span>
                          {tipTerm && (
                            <InfoTooltip
                              term={tipTerm}
                              testId={`tooltip-morph-${key}`}
                            />
                          )}
                        </span>
                        <span className="font-mono tabular-nums text-amber-300">
                          {unit === 'ms'
                            ? `${Math.round(val)} ms`
                            : unit === 'vo2'
                              ? `${Math.round(val)} mL/kg`
                              : `${val.toFixed(2)}${unit}`}
                        </span>
                      </div>
                      <input
                        aria-label={label}
                        data-testid={`morph-slider-${key}`}
                        type="range"
                        min={bounds.min}
                        max={bounds.max}
                        step={step}
                        value={val}
                        onChange={(e) =>
                          updateActiveMorphField(key, parseFloat(e.target.value))
                        }
                        className="aegis-slider w-full"
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
