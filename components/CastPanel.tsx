'use client';

import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Edit3,
  PackagePlus,
  Plus,
  Sparkles,
  Swords,
  Trash2,
  Upload,
  Users,
  X,
} from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  getConflictUiMeta,
  getWeaponShortLabel,
  groupCharactersByBaseName,
} from '../lib/uiLabels';
import {
  conservativeRating,
  ensureGlicko2,
  formatGlicko2,
  ratingConfidenceBadge,
} from '../src/rl/glicko2';
import {
  type CharacterProfile,
  SKILL_TIERS,
  type SkillTier,
} from '../src/storage/db';
import type { ImportPrebuiltBrainsResult } from '../src/storage/prebuiltBrains';
import { InfoTooltip } from './InfoTooltip';

export type ArenaDeploySlot = 'red' | 'blue' | 'blue_2' | 'blue_3';

export interface DeployedSlotInfo {
  id: string;
  name: string;
  skillTier: SkillTier;
}

interface CastPanelProps {
  characters: CharacterProfile[];
  deployedSlots: Partial<Record<ArenaDeploySlot, DeployedSlotInfo>>;
  activeTeacherId: string | null;
  currentGeneration: number;
  currentElo: number;
  onSaveCurrentChampion: (name: string, tier: SkillTier) => Promise<void>;
  onRenameCharacter: (id: string, newName: string) => Promise<void>;
  onDuplicateCharacter: (profile: CharacterProfile) => Promise<void>;
  onDeleteCharacter: (id: string) => Promise<void>;
  onImportCharacterJSON: (jsonText: string) => Promise<void>;
  onImportBakedCast: () => Promise<ImportPrebuiltBrainsResult>;
  onDeployToSlot: (profile: CharacterProfile, slot: ArenaDeploySlot) => void;
  onDeployPreset1v3: () => void;
  onSelectKickstartTeacher: (profile: CharacterProfile | null) => void;
}

const TIER_SHORT: Record<SkillTier, string> = {
  Novice: 'Novice',
  Adept: 'Adept',
  Veteran: 'Veteran',
  Grandmaster: 'Master',
};

const TIER_ACCENT: Record<SkillTier, string> = {
  Novice: 'text-slate-200 border-slate-400/50 bg-slate-500/20',
  Adept: 'text-sky-200 border-sky-400/50 bg-sky-500/20',
  Veteran: 'text-emerald-200 border-emerald-400/50 bg-emerald-500/20',
  Grandmaster: 'text-amber-200 border-amber-400/60 bg-amber-500/20',
};

const SLOT_LABELS: Array<{ slot: ArenaDeploySlot; short: string; label: string }> = [
  { slot: 'red', short: 'Red', label: 'Red' },
  { slot: 'blue', short: 'Blue', label: 'Blue #1' },
  { slot: 'blue_2', short: 'B2', label: 'Blue #2' },
  { slot: 'blue_3', short: 'B3', label: 'Blue #3' },
];

export function CastPanel({
  characters,
  deployedSlots,
  activeTeacherId,
  currentGeneration,
  currentElo,
  onSaveCurrentChampion,
  onRenameCharacter,
  onDuplicateCharacter,
  onDeleteCharacter,
  onImportCharacterJSON,
  onImportBakedCast,
  onDeployToSlot,
  onDeployPreset1v3,
  onSelectKickstartTeacher,
}: CastPanelProps) {
  const [selectedTierByGroup, setSelectedTierByGroup] = useState<
    Record<string, SkillTier>
  >({});
  const [expandedSquadGroup, setExpandedSquadGroup] = useState<string | null>(
    null,
  );
  const [newName, setNewName] = useState('');
  const [newTier, setNewTier] = useState<SkillTier>('Adept');
  const [saving, setSaving] = useState(false);
  const [importingBaked, setImportingBaked] = useState(false);
  const [bakedStatus, setBakedStatus] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const groupedRoster = useMemo(
    () => groupCharactersByBaseName(characters),
    [characters],
  );

  const handleSave = async () => {
    setSaving(true);
    try {
      const clean = newName.trim() || `Champion G${currentGeneration}`;
      await onSaveCurrentChampion(clean, newTier);
      setNewName('');
    } finally {
      setSaving(false);
    }
  };

  const handleImportBaked = async () => {
    setImportingBaked(true);
    setImportError(null);
    try {
      const res = await onImportBakedCast();
      if (res.totalFound === 0) {
        setBakedStatus(
          'No baked brains in /brains yet — run bun run train:cast',
        );
      } else if (res.imported + res.updated > 0) {
        setBakedStatus(
          `Loaded ${res.imported} new / ${res.updated} updated baked fighter(s)`,
        );
      } else {
        setBakedStatus(
          `All ${res.totalFound} baked fighter(s) already up to date`,
        );
      }
    } catch (err) {
      setBakedStatus(
        err instanceof Error ? err.message : 'Failed to load baked cast',
      );
    } finally {
      setImportingBaked(false);
    }
  };

  const handleExportProfile = (profile: CharacterProfile) => {
    const blob = new Blob([JSON.stringify(profile, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `aegis-cast-${profile.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-${profile.skillTier.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      void onImportCharacterJSON(String(reader.result ?? ''))
        .then(() => setImportError(null))
        .catch((err) =>
          setImportError(
            err instanceof Error
              ? err.message
              : 'Invalid CharacterProfile JSON',
          ),
        );
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const startRename = (profile: CharacterProfile) => {
    setEditingId(profile.id);
    setEditDraft(profile.name);
  };

  const commitRename = async (id: string) => {
    const trimmed = editDraft.trim();
    if (trimmed) {
      await onRenameCharacter(id, trimmed);
    }
    setEditingId(null);
    setEditDraft('');
  };

  const hasDeployed = Object.keys(deployedSlots).length > 0;

  return (
    <div data-testid="cast-panel" className="space-y-3">
      {/* Header Card: 1v3 Preset + Save Trained Champion */}
      <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-200">
            <Users className="h-3.5 w-3.5 text-amber-400" />
            <span>
              Fighters ({groupedRoster.length})
            </span>
          </span>
          <button
            type="button"
            data-testid="btn-deploy-1v3-preset"
            onClick={onDeployPreset1v3}
            className="flex items-center gap-1 rounded bg-amber-500 px-2.5 py-1 text-[10px] font-semibold text-[#121417] hover:bg-amber-400 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            <Swords className="h-3 w-3 shrink-0" />
            <span>1v3 Master Ambush</span>
          </button>
        </div>

        {/* Active Deployed Arena Slots (only shown when cast fighters are deployed) */}
        {hasDeployed && (
          <div className="grid grid-cols-2 gap-1 rounded border border-white/8 bg-[#12161d] p-1.5 font-mono text-[10px]">
            {SLOT_LABELS.filter(({ slot }) => Boolean(deployedSlots[slot])).map(
              ({ slot, label }) => {
                const info = deployedSlots[slot]!;
                return (
                  <div
                    key={slot}
                    className="flex items-center justify-between gap-1.5 truncate rounded border border-white/5 bg-[#0c1017] px-2 py-1"
                  >
                    <span
                      className={
                        slot === 'red'
                          ? 'shrink-0 font-semibold text-rose-300'
                          : 'shrink-0 font-semibold text-sky-300'
                      }
                    >
                      {label}
                    </span>
                    <span className="truncate text-slate-200">{info.name}</span>
                  </div>
                );
              },
            )}
          </div>
        )}

        {/* Save Current Trained Fighter + Import */}
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            data-testid="input-cast-save-name"
            placeholder={`Save trained AI (${currentElo} rating)...`}
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            className="h-7 min-w-0 flex-1 rounded border border-white/12 bg-[#12161d] px-2 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-amber-500 focus:outline-none"
          />
          <select
            aria-label="Skill tier for saved character"
            value={newTier}
            onChange={(e) => setNewTier(e.target.value as SkillTier)}
            className="h-7 rounded border border-white/12 bg-[#12161d] px-1.5 text-[10px] text-slate-200 focus:border-amber-500 focus:outline-none"
          >
            {SKILL_TIERS.map((tier) => (
              <option key={tier} value={tier}>
                {TIER_SHORT[tier]}
              </option>
            ))}
          </select>
          <button
            type="button"
            data-testid="btn-save-to-cast"
            disabled={saving}
            onClick={() => void handleSave()}
            className="flex h-7 items-center gap-1 rounded border border-amber-400/50 bg-amber-500/20 px-2 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/30 disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="h-3 w-3 shrink-0" />
            <span>Save</span>
          </button>
          <button
            type="button"
            data-testid="btn-import-cast-json"
            onClick={() => importInputRef.current?.click()}
            title="Import fighter JSON"
            className="flex h-7 w-7 items-center justify-center rounded border border-white/12 bg-[#232a36] text-slate-200 hover:bg-[#2f3848] shrink-0 cursor-pointer"
          >
            <Upload className="h-3 w-3" />
          </button>
          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleImportFile}
            className="hidden"
          />
        </div>
        <div className="flex items-center justify-between gap-2 border-t border-white/8 pt-1.5">
          <button
            type="button"
            data-testid="btn-import-baked-cast"
            disabled={importingBaked}
            onClick={() => void handleImportBaked()}
            className="flex items-center gap-1.5 rounded border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-1 text-[10px] font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            <PackagePlus className="h-3 w-3 shrink-0" />
            <span>{importingBaked ? 'Loading...' : 'Import Baked Cast'}</span>
          </button>
          <span className="truncate font-mono text-[9px] text-slate-400">
            /brains/manifest.json
          </span>
        </div>
        {bakedStatus && (
          <p
            data-testid="baked-cast-status"
            className="text-[10px] text-emerald-300/90"
          >
            {bakedStatus}
          </p>
        )}
        {importError && (
          <p className="text-[10px] text-rose-300">{importError}</p>
        )}
      </div>

      {/* Grouped Character Roster Cards */}
      <div className="space-y-2">
        {groupedRoster.length === 0 ? (
          <div className="rounded border border-white/8 bg-[#191f29] p-4 text-center text-[11px] text-slate-400">
            No saved fighters yet. Train one in AI Lab or import a fighter JSON.
          </div>
        ) : (
          groupedRoster.map((group) => {
            const preferredTier = selectedTierByGroup[group.baseKey];
            const activeProfile =
              (preferredTier && group.byTier[preferredTier]) ||
              group.defaultProfile;
            const isTeacher = activeTeacherId === activeProfile.id;
            const isEditing = editingId === activeProfile.id;
            const squadOpen = expandedSquadGroup === group.baseKey;
            const weaponLabel = getWeaponShortLabel(activeProfile.loadout);
            const mindsetLabel = getConflictUiMeta(
              activeProfile.conflictLevel,
            ).shortLabel;
            const groupSlug = group.baseName
              .toLowerCase()
              .replace(/[^a-z0-9]+/g, '-');

            return (
              <div
                key={group.baseKey}
                data-testid={`cast-group-${groupSlug}`}
                className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5"
              >
                {/* Header Row */}
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    {isEditing ? (
                      <div className="flex items-center gap-1">
                        <input
                          type="text"
                          data-testid="input-rename-character"
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter')
                              void commitRename(activeProfile.id);
                            if (e.key === 'Escape') setEditingId(null);
                          }}
                          autoFocus
                          className="h-6 min-w-0 flex-1 rounded border border-amber-400/60 bg-[#12161d] px-1.5 text-xs text-white focus:outline-none"
                        />
                        <button
                          type="button"
                          data-testid="btn-confirm-rename"
                          onClick={() => void commitRename(activeProfile.id)}
                          aria-label="Confirm rename"
                          className="flex h-6 w-6 items-center justify-center rounded bg-amber-500 text-[#121417] cursor-pointer"
                        >
                          <Check className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          aria-label="Cancel rename"
                          className="flex h-6 w-6 items-center justify-center rounded border border-white/12 text-slate-300 cursor-pointer"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </div>
                    ) : (
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="truncate text-xs font-semibold text-slate-100">
                          {group.baseName}
                        </span>
                        {(() => {
                          const g = ensureGlicko2(
                            activeProfile.glicko,
                            activeProfile.elo,
                          );
                          const conf = ratingConfidenceBadge(g.rd);
                          const confColor =
                            conf === 'Verified'
                              ? 'text-emerald-300'
                              : conf === 'Establishing'
                                ? 'text-sky-300'
                                : 'text-slate-400';
                          return (
                            <InfoTooltip
                              term="glicko2"
                              detail={`${conf} · Rank ${Math.round(conservativeRating(g))} · σ=${g.volatility.toFixed(3)} · ${g.matchesPlayed} bouts`}
                              className="shrink-0"
                              testId={`glicko-tip-${groupSlug}`}
                            >
                              <span
                                data-testid={`cast-rating-${groupSlug}`}
                                className="font-mono text-[10px] tabular-nums text-amber-300 whitespace-nowrap"
                              >
                                {formatGlicko2(g)}{' '}
                                <span className={`font-sans font-medium ${confColor}`}>
                                  · {conf}
                                </span>
                              </span>
                            </InfoTooltip>
                          );
                        })()}
                      </div>
                    )}
                    <div className="mt-0.5 truncate font-mono text-[10px] text-slate-400 tabular-nums">
                      {weaponLabel} · {mindsetLabel} ·{' '}
                      {activeProfile.iterationsTrained} iters
                    </div>
                  </div>

                  {/* Utility Actions */}
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        onSelectKickstartTeacher(
                          isTeacher ? null : activeProfile,
                        )
                      }
                      title={
                        isTeacher
                          ? 'Active Training Teacher (click to clear)'
                          : 'Use as Training Teacher'
                      }
                      className={`flex h-6 w-6 items-center justify-center rounded border transition-colors cursor-pointer ${
                        isTeacher
                          ? 'border-amber-400 bg-amber-500/25 text-amber-300'
                          : 'border-white/10 bg-[#12161d] text-slate-400 hover:text-amber-300'
                      }`}
                    >
                      <Sparkles className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      data-testid={`btn-rename-${groupSlug}`}
                      onClick={() => startRename(activeProfile)}
                      title="Rename fighter"
                      className="flex h-6 w-6 items-center justify-center rounded border border-white/10 bg-[#12161d] text-slate-400 hover:text-white cursor-pointer"
                    >
                      <Edit3 className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDuplicateCharacter(activeProfile)}
                      title="Duplicate fighter"
                      className="flex h-6 w-6 items-center justify-center rounded border border-white/10 bg-[#12161d] text-slate-400 hover:text-white cursor-pointer"
                    >
                      <Copy className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportProfile(activeProfile)}
                      title="Export fighter JSON"
                      className="flex h-6 w-6 items-center justify-center rounded border border-white/10 bg-[#12161d] text-slate-400 hover:text-white cursor-pointer"
                    >
                      <Download className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDeleteCharacter(activeProfile.id)}
                      title="Delete selected checkpoint"
                      className="flex h-6 w-6 items-center justify-center rounded border border-white/10 bg-[#12161d] text-slate-400 hover:text-rose-300 cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>

                {/* Tier Selector Strip (shows grouped checkpoints cleanly inside one card) */}
                {group.tiers.length > 0 && (
                  <div
                    role="group"
                    aria-label={`${group.baseName} skill tiers`}
                    className="flex flex-wrap items-center gap-1"
                  >
                    {group.tiers.map((tier) => {
                      const selected = activeProfile.skillTier === tier;
                      return (
                        <button
                          key={tier}
                          type="button"
                          data-testid={`tier-${groupSlug}-${tier.toLowerCase()}`}
                          aria-pressed={selected}
                          onClick={() =>
                            setSelectedTierByGroup((prev) => ({
                              ...prev,
                              [group.baseKey]: tier,
                            }))
                          }
                          className={`rounded border px-2 py-0.5 text-[10px] font-semibold transition-colors cursor-pointer ${
                            selected
                              ? TIER_ACCENT[tier]
                              : 'border-white/10 bg-[#12161d] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {TIER_SHORT[tier]}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Crisp Primary Deploy Buttons ([Red] [Blue] + optional B2/B3 expander) */}
                <div className="space-y-1.5 border-t border-white/8 pt-1.5">
                  <div className="flex items-center gap-1.5">
                    {(['red', 'blue'] as const).map((slot) => {
                      const isDeployedHere =
                        deployedSlots[slot]?.id === activeProfile.id;
                      const activeClass =
                        slot === 'red'
                          ? 'bg-rose-500/85 text-white border-rose-400'
                          : 'bg-sky-500/85 text-white border-sky-400';
                      return (
                        <button
                          key={slot}
                          type="button"
                          data-testid={`deploy-${groupSlug}-${slot}`}
                          onClick={() => onDeployToSlot(activeProfile, slot)}
                          className={`flex-1 rounded border py-1 text-[11px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
                            isDeployedHere
                              ? activeClass
                              : 'border-white/12 bg-[#12161d] text-slate-200 hover:border-white/30 hover:text-white'
                          }`}
                        >
                          {slot === 'red' ? 'Deploy Red' : 'Deploy Blue'}
                        </button>
                      );
                    })}
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedSquadGroup(squadOpen ? null : group.baseKey)
                      }
                      title="Deploy to extra squad slots (1v2 / 1v3)"
                      className="flex h-7 items-center gap-0.5 rounded border border-white/12 bg-[#12161d] px-2 text-[10px] text-slate-400 hover:text-white cursor-pointer"
                    >
                      <span>Squad</span>
                      {squadOpen ? (
                        <ChevronUp className="h-3 w-3" />
                      ) : (
                        <ChevronDown className="h-3 w-3" />
                      )}
                    </button>
                  </div>

                  {squadOpen && (
                    <div className="grid grid-cols-2 gap-1.5">
                      {(['blue_2', 'blue_3'] as const).map((slot) => {
                        const isDeployedHere =
                          deployedSlots[slot]?.id === activeProfile.id;
                        return (
                          <button
                            key={slot}
                            type="button"
                            data-testid={`deploy-${groupSlug}-${slot}`}
                            onClick={() => onDeployToSlot(activeProfile, slot)}
                            className={`rounded border py-1 text-[10px] font-semibold transition-colors cursor-pointer ${
                              isDeployedHere
                                ? 'border-sky-400 bg-sky-500/80 text-white'
                                : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                            }`}
                          >
                            {slot === 'blue_2'
                              ? 'Deploy Blue #2 (1v2)'
                              : 'Deploy Blue #3 (1v3)'}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
