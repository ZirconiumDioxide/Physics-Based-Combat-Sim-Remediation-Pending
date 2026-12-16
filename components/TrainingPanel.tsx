'use client';

import {
  Activity,
  Brain,
  ChevronDown,
  ChevronUp,
  Dna,
  Download,
  History,
  Lock,
  Pause,
  Play,
  RotateCcw,
  Save,
  ShieldCheck,
  Sliders,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import {
  getRulesetUiMeta,
  TRAINING_SESSION_PRESETS,
  WEAPON_UI_LABELS,
} from '../lib/uiLabels';
import type {
  CurriculumMode,
  GenerationMetrics,
  GuardHeatmapData,
  TrainerConfig,
  TrainerSnapshot,
  WatchLiveMode,
} from '../src/rl/trainer/types';
import type {
  DPPOConfig,
  RL2DiagnosticsSnapshot,
} from '../src/rl/v2/dppoTrainer';
import type { MorphologyHistoryPoint } from '../src/rl/v2/pbtManager';
import { getArena } from '../src/sim/arenas';
import { isUnarmedPreset, WEAPON_LIST } from '../src/sim/equipment';
import { computeMorphologyMetrics } from '../src/sim/morphology';
import type { RulesetId, WeaponPresetId } from '../src/sim/types';
import {
  conservativeRating,
  ensureGlicko2,
  formatGlicko2,
  ratingConfidenceBadge,
} from '../src/rl/glicko2';
import type {
  CharacterProfile,
  RLEngineKind,
  StoredSessionRecord,
} from '../src/storage/db';
import { InfoTooltip } from './InfoTooltip';

function formatEta(etaSeconds: number | null): string {
  if (etaSeconds === null || !Number.isFinite(etaSeconds) || etaSeconds <= 0) {
    return '—';
  }
  if (etaSeconds < 60) return `${etaSeconds}s`;
  const m = Math.floor(etaSeconds / 60);
  const s = etaSeconds % 60;
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

interface TrainingPanelProps {
  open: boolean;
  onClose: () => void;
  activeLoadout: WeaponPresetId;
  activeRulesetId: RulesetId;
  onChangeTrainingLoadout: (id: WeaponPresetId) => void;
  rlEngine: RLEngineKind;
  onChangeRlEngine: (engine: RLEngineKind) => void;
  turboMode: boolean;
  onToggleTurboMode: () => void;
  rl2Diagnostics: RL2DiagnosticsSnapshot | null;
  onUpdateDPPOConfig: (partial: Partial<DPPOConfig>) => void;
  onSelectKickstartTeacher: (profile: CharacterProfile | null) => void;
  snapshot: TrainerSnapshot;
  watchMode: WatchLiveMode;
  onChangeWatchMode: (mode: WatchLiveMode) => void;
  onStart: () => void;
  onPause: () => void;
  onResetBrain: () => void;
  onSaveSession: () => Promise<void>;
  savedSession: StoredSessionRecord | null;
  onResumeSavedSession: (session: StoredSessionRecord) => void;
  onDismissSavedSession: () => void;
  onUpdateConfig: (partial: Partial<TrainerConfig>) => void;
  onExportJSON: () => void;
  onImportJSON: (jsonText: string) => void;
  onRunProbe: () => void;
  onRunStressTest: () => void;
  characters: CharacterProfile[];
}

function drawLearningCurveChart(
  canvas: HTMLCanvasElement,
  history: GenerationMetrics[],
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 340;
  const h = canvas.clientHeight || 104;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0f1318';
  ctx.fillRect(0, 0, w, h);

  const padL = 34;
  const padR = 14;
  const padT = 10;
  const padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {
    const y = padT + (plotH * i) / 2;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
  }

  if (history.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '11px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Press Start Training to track skill rating', w * 0.5, h * 0.54);
    return;
  }

  const elos = history.map((m) => m.elo);
  const minElo = Math.min(950, Math.min(...elos) - 15);
  const maxElo = Math.max(1100, Math.max(...elos) + 15);

  const xOf = (idx: number) =>
    history.length === 1
      ? padL + plotW * 0.5
      : padL + (idx / (history.length - 1)) * plotW;

  // Elo sparkline (amber)
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < history.length; i++) {
    const x = xOf(i);
    const t = (elos[i] - minElo) / Math.max(1, maxElo - minElo);
    const y = padT + plotH * (1 - t);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Win rate subtle overlay (emerald)
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.75)';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < history.length; i++) {
    const x = xOf(i);
    const t = Math.max(0, Math.min(1, history[i].winRate / 100));
    const y = padT + plotH * (1 - t);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.font = '10px monospace';
  ctx.fillStyle = '#f59e0b';
  ctx.textAlign = 'left';
  ctx.fillText(`${Math.round(maxElo)}`, 3, padT + 7);
  ctx.fillText(`${Math.round(minElo)}`, 3, padT + plotH);

  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'left';
  ctx.fillText(`Iter ${history[0].generation}`, padL, h - 4);
  ctx.textAlign = 'right';
  ctx.fillText(
    `Iter ${history[history.length - 1].generation}`,
    padL + plotW,
    h - 4,
  );
}

function drawEmergenceMetricsChart(
  canvas: HTMLCanvasElement,
  history: GenerationMetrics[],
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 340;
  const h = canvas.clientHeight || 104;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0f1318';
  ctx.fillRect(0, 0, w, h);

  const padL = 30;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {
    const y = padT + (plotH * i) / 2;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
  }

  ctx.font = '10px monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'left';
  ctx.fillText('100%', 2, padT + 7);
  ctx.fillText('50%', 5, padT + plotH * 0.5 + 3);
  ctx.fillText('0%', 9, padT + plotH);

  if (history.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'center';
    ctx.fillText('Waiting for emergence metrics...', w * 0.5, h * 0.54);
    return;
  }

  const xOf = (idx: number) =>
    history.length === 1
      ? padL + plotW * 0.5
      : padL + (idx / (history.length - 1)) * plotW;

  const drawPctSeries = (values: number[], color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.65;
    ctx.beginPath();
    for (let i = 0; i < values.length; i++) {
      const x = xOf(i);
      const t = Math.max(0, Math.min(1, values[i] / 100));
      const y = padT + plotH * (1 - t);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  drawPctSeries(
    history.map((m) => m.winRate),
    '#34d399',
  );
  drawPctSeries(
    history.map((m) => m.doubleHitRate),
    '#fb7185',
  );
  drawPctSeries(
    history.map((m) => m.avgEdgeAlignment),
    '#fb923c',
  );
  drawPctSeries(
    history.map((m) => Math.min(100, m.bladeBindsPerBout * 33)),
    '#fde047',
  );

  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'left';
  ctx.fillText(`G${history[0].generation}`, padL, h - 4);
  ctx.textAlign = 'right';
  ctx.fillText(
    `G${history[history.length - 1].generation}`,
    padL + plotW,
    h - 4,
  );
}

function heatColor(t: number): string {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.04) return '#11161d';
  if (c < 0.35) {
    const u = c / 0.35;
    return `rgb(${Math.round(17 + u * 115)},${Math.round(22 + u * 35)},${Math.round(29 + u * 25)})`;
  }
  if (c < 0.72) {
    const u = (c - 0.35) / 0.37;
    return `rgb(${Math.round(132 + u * 115)},${Math.round(57 + u * 105)},${Math.round(54 - u * 30)})`;
  }
  const u = (c - 0.72) / 0.28;
  return `rgb(${Math.round(247 + u * 8)},${Math.round(162 + u * 88)},${Math.round(24 + u * 195)})`;
}

function drawGuardHeatmap(
  canvas: HTMLCanvasElement,
  heatmap: GuardHeatmapData,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 340;
  const h = canvas.clientHeight || 148;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0f1318';
  ctx.fillRect(0, 0, w, h);

  const n = heatmap.size;
  let maxVal = 0;
  for (let i = 0; i < heatmap.cells.length; i++) {
    if (heatmap.cells[i] > maxVal) maxVal = heatmap.cells[i];
  }

  const cellW = w / n;
  const cellH = h / n;

  for (let gy = 0; gy < n; gy++) {
    for (let gx = 0; gx < n; gx++) {
      const val = heatmap.cells[gy * n + gx] ?? 0;
      const norm = maxVal > 1e-4 ? Math.sqrt(val / maxVal) : 0;
      ctx.fillStyle = heatColor(norm);
      const drawY = h - (gy + 1) * cellH;
      ctx.fillRect(gx * cellW, drawY, cellW + 0.5, cellH + 0.5);
    }
  }

  ctx.strokeStyle = 'rgba(255,255,255,0.16)';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(w * 0.5, 0);
  ctx.lineTo(w * 0.5, h);
  ctx.stroke();
  const shoulderY = h * (1 - 0.46);
  ctx.beginPath();
  ctx.moveTo(0, shoulderY);
  ctx.lineTo(w, shoulderY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = '10px monospace';
  ctx.fillStyle = 'rgba(226,232,240,0.72)';
  ctx.textAlign = 'left';
  ctx.fillText('High-L', 6, 13);
  ctx.textAlign = 'right';
  ctx.fillText('High-R', w - 6, 13);
  ctx.textAlign = 'left';
  ctx.fillText('Mid Guard', 6, shoulderY + 13);
  ctx.textAlign = 'right';
  ctx.fillText('Low Guard', w - 6, h - 6);
}

function drawMorphologyEvolutionChart(
  canvas: HTMLCanvasElement,
  history: MorphologyHistoryPoint[],
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 340;
  const h = canvas.clientHeight || 104;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr)
  ) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0f1318';
  ctx.fillRect(0, 0, w, h);

  const padL = 30;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = Math.max(10, w - padL - padR);
  const plotH = Math.max(10, h - padT - padB);

  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = 1;
  ctx.font = '9px monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'right';
  for (const val of [0.7, 1.0, 1.3, 1.5]) {
    const t = (val - 0.65) / 0.9;
    const y = padT + plotH * (1 - t);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${val.toFixed(1)}×`, padL - 4, y + 3);
  }

  if (history.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '11px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Start training to evolve fighter bodies...', w * 0.5, h * 0.5 + 3);
    return;
  }

  const xOf = (idx: number) =>
    history.length <= 1
      ? padL + plotW * 0.5
      : padL + (idx / (history.length - 1)) * plotW;
  const yOf = (scaleVal: number) => {
    const clamped = Math.max(0.65, Math.min(1.55, scaleVal));
    return padT + plotH * (1 - (clamped - 0.65) / 0.9);
  };

  const drawSeries = (
    getter: (pt: MorphologyHistoryPoint) => number,
    color: string,
    dashed = false,
  ) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.setLineDash(dashed ? [3, 2] : []);
    ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = xOf(idx);
      const y = yOf(getter(pt));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  };

  drawSeries((pt) => pt.champHeight, '#f59e0b');
  drawSeries((pt) => pt.champArmLength, '#38bdf8');
  drawSeries((pt) => pt.champBulk, '#34d399');
  drawSeries((pt) => 150 / Math.max(70, pt.champReactionDelayMs), '#fb7185', true);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '9px monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`G${history[0].generation}`, padL, h - 4);
  ctx.textAlign = 'right';
  ctx.fillText(`G${history[history.length - 1].generation}`, w - padR, h - 4);
}

export function TrainingPanel({
  open,
  onClose,
  activeLoadout,
  activeRulesetId,
  onChangeTrainingLoadout,
  rlEngine,
  onChangeRlEngine,
  turboMode,
  onToggleTurboMode,
  rl2Diagnostics,
  onUpdateDPPOConfig,
  onSelectKickstartTeacher,
  snapshot,
  watchMode,
  onChangeWatchMode,
  onStart,
  onPause,
  onResetBrain,
  onSaveSession,
  savedSession,
  onResumeSavedSession,
  onDismissSavedSession,
  onUpdateConfig,
  onExportJSON,
  onImportJSON,
  onRunProbe,
  onRunStressTest,
  characters,
}: TrainingPanelProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const learningCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const emergenceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const morphCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [savingSession, setSavingSession] = useState(false);

  const morphHistory = rl2Diagnostics?.morphHistory;

  useEffect(() => {
    if (!open) return;
    if (learningCanvasRef.current) {
      drawLearningCurveChart(learningCanvasRef.current, snapshot.history);
    }
    if (advancedOpen) {
      if (emergenceCanvasRef.current) {
        drawEmergenceMetricsChart(emergenceCanvasRef.current, snapshot.history);
      }
      if (heatmapCanvasRef.current) {
        drawGuardHeatmap(heatmapCanvasRef.current, snapshot.heatmap);
      }
      if (morphCanvasRef.current && morphHistory) {
        drawMorphologyEvolutionChart(morphCanvasRef.current, morphHistory);
      }
    }
  }, [open, advancedOpen, snapshot.history, snapshot.heatmap, morphHistory]);

  if (!open) return null;

  const latest =
    snapshot.history.length > 0
      ? snapshot.history[snapshot.history.length - 1]
      : null;

  const targetIterations = rl2Diagnostics?.dppoConfig.targetIterations ?? 1000;
  const progressPct = rl2Diagnostics?.autoCurriculum.progressPct ?? 0;
  const stageLabel = rl2Diagnostics?.autoCurriculum.stage ?? 'Novice';
  const fighterName =
    rl2Diagnostics?.dppoConfig.characterName ?? 'Aegis Apprentice';
  const activeRulesetMeta = getRulesetUiMeta(activeRulesetId);
  const activeTerrainArena = getArena(snapshot.activeTerrainStage);
  const isUnarmedForced = activeRulesetId === 'unarmed_boxing';

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        setImportError(null);
        onImportJSON(String(reader.result ?? ''));
      } catch (err) {
        setImportError(
          err instanceof Error ? err.message : 'Invalid fighter JSON',
        );
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleManualSave = async () => {
    setSavingSession(true);
    try {
      await onSaveSession();
    } finally {
      setSavingSession(false);
    }
  };

  return (
    <aside
      aria-label="AI Lab"
      data-testid="training-panel"
      className="fixed right-3 top-16 bottom-4 z-30 flex w-[378px] max-w-[calc(100vw-24px)] flex-col overflow-hidden rounded-md border border-white/14 bg-[#141820]/96 shadow-2xl"
    >
      {/* Clean Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <Brain className="h-4 w-4 shrink-0 text-amber-400" />
          <div className="min-w-0">
            <h2 className="truncate font-display text-sm font-bold tracking-wider text-slate-100 leading-none">
              AI LAB
            </h2>
            <p className="mt-0.5 truncate text-[10px] text-slate-400">
              Train a fighter by self-play · {activeRulesetMeta.shortLabel}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close AI Lab"
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded border border-white/10 bg-[#1e242f] text-slate-300 hover:bg-[#2a3242] hover:text-white transition-colors cursor-pointer"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Saved Session Resume Banner */}
      {savedSession && (
        <div
          data-testid="resume-session-banner"
          className="flex items-center justify-between gap-2 border-b border-amber-400/30 bg-[#251f14] px-3 py-2"
        >
          <div className="flex items-center gap-2 min-w-0">
            <History className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <div className="min-w-0">
              <div className="truncate text-[11px] font-semibold text-amber-100">
                Resume Saved Training (Iter {savedSession.generation})
              </div>
              <div className="truncate font-mono text-[10px] text-amber-300/80 tabular-nums">
                {Math.round(
                  savedSession.engine === 'rl2'
                    ? (savedSession.rl2State?.pbt.agents[0]?.elo ?? 1000)
                    : (savedSession.redSpecies?.elo ?? 1000),
                )}{' '}
                Elo
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              data-testid="btn-resume-session"
              onClick={() => onResumeSavedSession(savedSession)}
              className="rounded bg-amber-500 px-2 py-1 text-[10px] font-semibold text-[#121417] hover:bg-amber-400 whitespace-nowrap cursor-pointer"
            >
              Resume
            </button>
            <button
              type="button"
              aria-label="Dismiss saved session"
              onClick={onDismissSavedSession}
              className="flex h-6 w-6 items-center justify-center rounded border border-white/12 text-slate-300 hover:text-white cursor-pointer"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        </div>
      )}

      {/* Scrollable Body */}
      <div className="flex-1 space-y-3 overflow-y-auto px-3.5 py-3">
        {/* SIMPLE DEFAULT VIEW: Fighter Identity + Loadout */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <label
                htmlFor="input-fighter-name"
                className="text-[11px] font-medium text-slate-300"
              >
                Fighter Name
              </label>
              <input
                id="input-fighter-name"
                data-testid="input-fighter-name"
                type="text"
                value={fighterName}
                onChange={(e) =>
                  onUpdateDPPOConfig({ characterName: e.target.value })
                }
                placeholder="Aegis Apprentice"
                className="h-8 rounded border border-white/12 bg-[#12161d] px-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div className="flex flex-col gap-1">
              <label
                htmlFor="select-train-loadout"
                className="text-[11px] font-medium text-slate-300"
              >
                Weapon
              </label>
              <select
                id="select-train-loadout"
                value={
                  isUnarmedForced
                    ? isUnarmedPreset(activeLoadout)
                      ? activeLoadout === 'unarmed'
                        ? 'unarmed_bare'
                        : activeLoadout
                      : 'boxing_gloves'
                    : activeLoadout
                }
                onChange={(e) =>
                  onChangeTrainingLoadout(e.target.value as WeaponPresetId)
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

          {/* 3 Plain-English Training Presets */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-slate-300">
                Training Session
              </span>
              <span
                data-testid="ac-stage-label"
                className="font-mono text-[10px] font-semibold text-amber-300 tabular-nums"
              >
                {stageLabel} · {snapshot.generation}/{targetIterations}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1">
              {TRAINING_SESSION_PRESETS.map((preset) => {
                const active = targetIterations === preset.targetIterations;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`preset-session-${preset.id}`}
                    onClick={() =>
                      onUpdateDPPOConfig(
                        preset.id === 'quick'
                          ? {
                              targetIterations: preset.targetIterations,
                              scriptedKickstartIters: 35,
                              fastTrainingPhysics: true,
                              fastStage1SingleAgent: true,
                            }
                          : {
                              targetIterations: preset.targetIterations,
                            },
                      )
                    }
                    className={`flex flex-col items-center rounded border px-1.5 py-1.5 text-center transition-colors cursor-pointer ${
                      active
                        ? 'border-amber-400 bg-amber-500/20 text-amber-100'
                        : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                    }`}
                  >
                    <span className="text-[11px] font-semibold leading-tight">
                      {preset.label}
                    </span>
                    <span className="mt-0.5 font-mono text-[9px] text-slate-400 tabular-nums">
                      {preset.targetIterations.toLocaleString()} iters
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#0f1318]">
              <div
                className="h-full bg-amber-400 transition-all duration-300"
                style={{ width: `${Math.min(100, progressPct)}%` }}
              />
            </div>
          </div>

          {/* Headless Turbo Toggle + Start/Pause CTA */}
          <div className="space-y-2 pt-1">
            <button
              type="button"
              data-testid="btn-turbo-mode"
              onClick={onToggleTurboMode}
              className={`flex w-full items-center justify-between rounded border px-2.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                turboMode
                  ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                  : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
              }`}
            >
              <span className="flex items-center gap-1.5">
                <Zap className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                <span>Headless Turbo Mode</span>
              </span>
              <span className="font-mono text-[10px]">
                {turboMode ? 'ON (Max Speed)' : 'OFF'}
              </span>
            </button>

            <div className="flex items-center gap-1.5">
              {snapshot.isRunning ? (
                <button
                  type="button"
                  data-testid="btn-toggle-training"
                  onClick={onPause}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded bg-rose-500/90 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 transition-colors cursor-pointer"
                >
                  <Pause className="h-3.5 w-3.5" />
                  <span>Pause Training</span>
                </button>
              ) : (
                <button
                  type="button"
                  data-testid="btn-toggle-training"
                  onClick={onStart}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded bg-amber-500 px-3 py-2 text-xs font-semibold text-[#121417] hover:bg-amber-400 transition-colors cursor-pointer"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Start Training</span>
                </button>
              )}

              <button
                type="button"
                data-testid="btn-save-session"
                disabled={savingSession}
                onClick={() => void handleManualSave()}
                title="Save progress"
                className="flex h-8 w-8 items-center justify-center rounded border border-white/12 bg-[#232a36] text-slate-200 hover:bg-[#2f3848] hover:text-white disabled:opacity-50 cursor-pointer"
              >
                <Save className="h-3.5 w-3.5" />
              </button>

              <button
                type="button"
                onClick={onResetBrain}
                title="Reset fighter brain"
                className="flex h-8 w-8 items-center justify-center rounded border border-white/12 bg-[#232a36] text-slate-200 hover:bg-[#2f3848] hover:text-white cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {snapshot.lastError && (
            <div className="rounded border border-rose-500/40 bg-rose-950/60 px-2 py-1 text-[11px] text-rose-200">
              {snapshot.lastError}
            </div>
          )}
        </div>

        {/* SIMPLE DEFAULT VIEW: 2 Clear Live Metrics + Sparkline */}
        <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
          <div className="grid grid-cols-2 gap-2">
            {(() => {
              const champG = ensureGlicko2(
                snapshot.championGlicko,
                snapshot.championElo,
              );
              const conf = ratingConfidenceBadge(champG.rd);
              const confCls =
                conf === 'Verified'
                  ? 'text-emerald-300'
                  : conf === 'Establishing'
                    ? 'text-sky-300'
                    : 'text-slate-400';
              return (
                <div className="rounded border border-white/8 bg-[#12161d] px-3 py-2">
                  <div className="flex items-center justify-between gap-1 text-[10px] font-medium text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <span>Skill Rating</span>
                      <InfoTooltip
                        term="glicko2"
                        detail={`Conservative Rank ${Math.round(conservativeRating(champG))} · Volatility σ=${champG.volatility.toFixed(3)} · ${champG.matchesPlayed} bouts`}
                        testId="tooltip-rl-glicko"
                      />
                    </span>
                    <span className={`text-[9px] font-semibold ${confCls}`}>
                      {conf}
                    </span>
                  </div>
                  <div
                    data-testid="rl-elo"
                    className="mt-0.5 font-mono text-base font-bold tabular-nums text-amber-400 whitespace-nowrap"
                  >
                    {formatGlicko2(champG)}
                  </div>
                </div>
              );
            })()}
            <div className="rounded border border-white/8 bg-[#12161d] px-3 py-2">
              <div className="text-[10px] font-medium text-slate-400">
                Win Rate
              </div>
              <div
                data-testid="rl-win-rate"
                className="mt-0.5 font-mono text-base font-bold tabular-nums text-emerald-300"
              >
                {latest ? `${latest.winRate.toFixed(0)}%` : '—'}
              </div>
            </div>
          </div>

          <canvas
            ref={learningCanvasRef}
            className="h-[100px] w-full rounded border border-white/8"
          />

          <div className="flex items-center justify-between font-mono text-[10px] text-slate-400 tabular-nums">
            <span data-testid="rl-generation">
              Iter {snapshot.generation} ·{' '}
              {snapshot.stepsPerSec >= 1000
                ? `${(snapshot.stepsPerSec / 1000).toFixed(1)}k`
                : snapshot.stepsPerSec}{' '}
              steps/s
            </span>
            <span>ETA {formatEta(rl2Diagnostics?.etaSeconds ?? null)}</span>
          </div>
        </div>

        {/* COLLAPSED BY DEFAULT: Advanced ML Settings Accordion */}
        <div className="rounded border border-white/10 bg-[#191f29]">
          <button
            type="button"
            data-testid="btn-toggle-advanced-ml"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((o) => !o)}
            className="flex w-full items-center justify-between px-3 py-2.5 text-left text-xs font-semibold text-slate-200 hover:text-white cursor-pointer"
          >
            <span className="flex items-center gap-1.5">
              <Sliders className="h-3.5 w-3.5 text-amber-400" />
              <span>Advanced ML Settings</span>
            </span>
            {advancedOpen ? (
              <ChevronUp className="h-4 w-4 text-slate-400" />
            ) : (
              <ChevronDown className="h-4 w-4 text-slate-400" />
            )}
          </button>

          {advancedOpen && (
            <div
              data-testid="advanced-ml-section"
              className="space-y-3 border-t border-white/10 p-2.5"
            >
              {/* RL Engine Switcher */}
              <div className="space-y-1.5">
                <span className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  <span>Learning Algorithm</span>
                  <InfoTooltip
                    term={rlEngine === 'rl2' ? 'rl2_dppo' : 'legacy_es'}
                    testId="tooltip-rl-engine"
                  />
                </span>
                <div className="grid grid-cols-2 gap-1">
                  <button
                    type="button"
                    data-testid="btn-engine-rl2"
                    onClick={() => onChangeRlEngine('rl2')}
                    className={`rounded px-2 py-1.5 text-[11px] font-semibold cursor-pointer ${
                      rlEngine === 'rl2'
                        ? 'bg-amber-500 text-[#121417]'
                        : 'border border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                    }`}
                  >
                    RL 2.0 (DPPO + PBT)
                  </button>
                  <button
                    type="button"
                    data-testid="btn-engine-es"
                    onClick={() => onChangeRlEngine('es')}
                    className={`rounded px-2 py-1.5 text-[11px] font-semibold cursor-pointer ${
                      rlEngine === 'es'
                        ? 'bg-amber-500 text-[#121417]'
                        : 'border border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                    }`}
                  >
                    Legacy (OpenAI-ES)
                  </button>
                </div>
              </div>

              {/* 3D Viewport Watch Live Mode & JSON Import/Export */}
              <div className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2">
                <div className="flex flex-col gap-1">
                  <label
                    htmlFor="select-watch-mode"
                    className="text-[10px] font-medium text-slate-300"
                  >
                    3D Arena Watch Live Mode
                  </label>
                  <select
                    id="select-watch-mode"
                    data-testid="select-watch-mode"
                    value={watchMode}
                    onChange={(e) =>
                      onChangeWatchMode(e.target.value as WatchLiveMode)
                    }
                    className="h-7 rounded border border-white/12 bg-[#191f29] px-2 text-[11px] text-slate-100 focus:border-amber-500 focus:outline-none"
                  >
                    <option value="scripted_demo">Scripted Demo</option>
                    <option value="champ_vs_scripted">
                      Trained Fighter vs. Bot
                    </option>
                    <option value="co_evo_live">
                      Co-Evolution (Red vs. Blue)
                    </option>
                    <option value="champ_vs_prev">
                      Fighter vs. Previous Checkpoint
                    </option>
                    <option value="champ_vs_hof">
                      Fighter vs. Hall of Fame
                    </option>
                    <option value="champ_mirror">Mirror Match</option>
                  </select>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onExportJSON}
                    className="flex flex-1 items-center justify-center gap-1 rounded border border-white/12 bg-[#1f2632] px-2 py-1.5 text-[10px] font-medium text-slate-200 hover:text-white cursor-pointer"
                  >
                    <Download className="h-3 w-3 shrink-0" />
                    <span>Export Weights</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="flex flex-1 items-center justify-center gap-1 rounded border border-white/12 bg-[#1f2632] px-2 py-1.5 text-[10px] font-medium text-slate-200 hover:text-white cursor-pointer"
                  >
                    <Upload className="h-3 w-3 shrink-0" />
                    <span>Import Weights</span>
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".json,application/json"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                </div>
                {importError && (
                  <p className="text-[10px] text-rose-300">{importError}</p>
                )}
              </div>

              {/* RL 2.0 DPPO / PLR / Kickstart / PBT / PSI Controls */}
              {rlEngine === 'rl2' && rl2Diagnostics ? (
                <>
                  <div className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2">
                    <div className="flex items-center justify-between gap-2">
                      <label
                        htmlFor="input-target-iters"
                        className="text-[10px] font-medium text-slate-300"
                      >
                        Custom Target Iterations
                      </label>
                      <input
                        id="input-target-iters"
                        data-testid="input-target-iters"
                        type="number"
                        min={20}
                        max={50000}
                        step={50}
                        value={targetIterations}
                        onChange={(e) => {
                          const val = parseInt(e.target.value, 10);
                          if (Number.isFinite(val) && val > 0) {
                            onUpdateDPPOConfig({ targetIterations: val });
                          }
                        }}
                        className="h-6 w-20 rounded border border-white/12 bg-[#191f29] px-1.5 text-right font-mono text-[11px] tabular-nums text-amber-300 focus:border-amber-500 focus:outline-none"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-1.5">
                      <div className="flex flex-col gap-1">
                        <label
                          htmlFor="select-meta-loops"
                          className="inline-flex items-center gap-1 text-[10px] text-slate-400"
                        >
                          <span>Meta-RL Loops (k)</span>
                          <InfoTooltip term="meta_rl_loops" />
                        </label>
                        <select
                          id="select-meta-loops"
                          data-testid="select-meta-loops"
                          value={rl2Diagnostics.dppoConfig.metaLoopCount ?? 1}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              metaLoopCount: parseInt(e.target.value, 10),
                            })
                          }
                          className="h-7 rounded border border-white/12 bg-[#191f29] px-1.5 font-mono text-[10px] text-slate-100 focus:border-amber-500 focus:outline-none"
                        >
                          <option value={1}>k=1 (Standard)</option>
                          <option value={2}>k=2 (Time-Loop)</option>
                          <option value={3}>k=3 (Time-Loop)</option>
                          <option value={4}>k=4 (Full AdA)</option>
                        </select>
                      </div>

                      <div className="flex flex-col gap-1">
                        <label
                          htmlFor="select-kickstart-teacher"
                          className="inline-flex items-center gap-1 text-[10px] text-slate-400"
                        >
                          <span>Kickstart Teacher</span>
                          <InfoTooltip term="kickstart_teacher" />
                        </label>
                        <select
                          id="select-kickstart-teacher"
                          data-testid="select-kickstart-teacher"
                          value={
                            rl2Diagnostics.dppoConfig.distillTeacherId ?? ''
                          }
                          onChange={(e) => {
                            const id = e.target.value;
                            const found =
                              characters.find((c) => c.id === id) ?? null;
                            onSelectKickstartTeacher(found);
                          }}
                          className="h-7 rounded border border-white/12 bg-[#191f29] px-1.5 text-[10px] text-slate-100 focus:border-amber-500 focus:outline-none"
                        >
                          <option value="">None (From Scratch)</option>
                          {characters.map((c) => (
                            <option key={c.id} value={c.id}>
                              {c.name}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="space-y-1.5 border-t border-white/8 pt-1.5">
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span className="inline-flex items-center gap-1">
                          <span>Prioritized State Init (PSI)</span>
                          <InfoTooltip term="psi" testId="tooltip-psi" />
                        </span>
                        <input
                          type="checkbox"
                          data-testid="toggle-psi"
                          checked={rl2Diagnostics.dppoConfig.psiEnabled}
                          onChange={(e) =>
                            onUpdateDPPOConfig({ psiEnabled: e.target.checked })
                          }
                          className="accent-amber-500"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span className="flex items-center gap-1">
                          <Lock className="h-3 w-3 text-sky-300" />
                          <span>Freeze Motor Decoder</span>
                          <InfoTooltip term="freeze_motor_decoder" />
                        </span>
                        <input
                          type="checkbox"
                          data-testid="toggle-freeze-decoder"
                          checked={rl2Diagnostics.dppoConfig.freezeMotorDecoder}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              freezeMotorDecoder: e.target.checked,
                            })
                          }
                          className="accent-amber-500"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span className="flex items-center gap-1">
                          <Dna className="h-3 w-3 text-emerald-300" />
                          <span>Co-Evolve Body Morphology</span>
                          <InfoTooltip term="co_evolve_morphology" />
                        </span>
                        <input
                          type="checkbox"
                          data-testid="toggle-co-evolve-morphology"
                          checked={rl2Diagnostics.dppoConfig.coEvolveMorphology}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              coEvolveMorphology: e.target.checked,
                            })
                          }
                          className="accent-emerald-400"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span>Terrain Curriculum</span>
                        <input
                          type="checkbox"
                          data-testid="toggle-terrain-curriculum"
                          checked={
                            rl2Diagnostics.dppoConfig.terrainCurriculumEnabled
                          }
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              terrainCurriculumEnabled: e.target.checked,
                            })
                          }
                          className="accent-amber-500"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span className="inline-flex items-center gap-1">
                          <span>Scripted Kickstart (BC)</span>
                          <InfoTooltip term="scripted_kickstart" />
                        </span>
                        <input
                          type="checkbox"
                          data-testid="toggle-scripted-kickstart"
                          checked={
                            (rl2Diagnostics.dppoConfig.scriptedKickstartIters ??
                              35) > 0
                          }
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              scriptedKickstartIters: e.target.checked ? 35 : 0,
                              daggerMixIters: e.target.checked ? 10 : 0,
                            })
                          }
                          className="accent-amber-500"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span>Fast Training Physics (240 Hz / 6 iters)</span>
                        <input
                          type="checkbox"
                          data-testid="toggle-fast-physics"
                          checked={
                            rl2Diagnostics.dppoConfig.fastTrainingPhysics ??
                            true
                          }
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              fastTrainingPhysics: e.target.checked,
                            })
                          }
                          className="accent-emerald-400"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span>Single-Agent Stage 1 → Auto-Fork PBT</span>
                        <input
                          type="checkbox"
                          data-testid="toggle-fast-stage1"
                          checked={
                            rl2Diagnostics.dppoConfig.fastStage1SingleAgent ??
                            true
                          }
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              fastStage1SingleAgent: e.target.checked,
                            })
                          }
                          className="accent-amber-500"
                        />
                      </label>
                      <label className="flex items-center justify-between gap-2 text-[11px] text-slate-200 cursor-pointer select-none">
                        <span className="inline-flex items-center gap-1">
                          <span>Domain Randomize</span>
                          <InfoTooltip term="domain_randomize" />
                        </span>
                        <input
                          type="checkbox"
                          data-testid="toggle-domain-randomize"
                          checked={Boolean(
                            rl2Diagnostics.dppoConfig.domainRandomize
                              ?.morphologies ||
                              rl2Diagnostics.dppoConfig.domainRandomize
                                ?.conflictLevels,
                          )}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              domainRandomize: {
                                morphologies: e.target.checked,
                                conflictLevels: e.target.checked,
                                weapons: false,
                              },
                            })
                          }
                          className="accent-emerald-400"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 gap-2 border-t border-white/8 pt-1.5">
                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="inline-flex items-center gap-1 text-slate-400">
                            <span>PBT Pop</span>
                            <InfoTooltip term="pbt_population" />
                          </span>
                          <span className="font-mono tabular-nums text-amber-400">
                            {rl2Diagnostics.dppoConfig.pbtPopulation}
                          </span>
                        </div>
                        <input
                          aria-label="PBT Population"
                          type="range"
                          min={1}
                          max={6}
                          step={1}
                          value={rl2Diagnostics.dppoConfig.pbtPopulation}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              pbtPopulation: parseInt(e.target.value, 10),
                            })
                          }
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="text-slate-400">Workers</span>
                          <span className="font-mono tabular-nums text-amber-400">
                            {rl2Diagnostics.dppoConfig.workerCount}
                          </span>
                        </div>
                        <input
                          aria-label="Rollout Workers"
                          type="range"
                          min={1}
                          max={6}
                          step={1}
                          value={rl2Diagnostics.dppoConfig.workerCount}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              workerCount: parseInt(e.target.value, 10),
                            })
                          }
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="text-slate-400">Batch Steps</span>
                          <span className="font-mono tabular-nums text-amber-400">
                            {rl2Diagnostics.dppoConfig.batchSteps}
                          </span>
                        </div>
                        <input
                          aria-label="Batch Steps"
                          type="range"
                          min={1024}
                          max={4096}
                          step={512}
                          value={rl2Diagnostics.dppoConfig.batchSteps}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              batchSteps: parseInt(e.target.value, 10),
                            })
                          }
                          className="aegis-slider w-full"
                        />
                      </div>

                      <div className="flex flex-col gap-0.5">
                        <div className="flex justify-between text-[10px]">
                          <span className="text-slate-400">Shaping</span>
                          <span className="font-mono tabular-nums text-amber-400">
                            {snapshot.effectiveShapingWeight.toFixed(2)}
                          </span>
                        </div>
                        <input
                          aria-label="Shaping Weight"
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={rl2Diagnostics.dppoConfig.shapingWeight}
                          onChange={(e) =>
                            onUpdateDPPOConfig({
                              shapingWeight: parseFloat(e.target.value),
                            })
                          }
                          className="aegis-slider w-full"
                        />
                      </div>
                    </div>
                  </div>

                  {/* Live DPPO + PLR Diagnostics */}
                  <div
                    data-testid="dppo-diagnostics"
                    className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2"
                  >
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="font-semibold text-slate-300">
                        DPPO &amp; PLR Telemetry
                      </span>
                      <span className="font-mono text-slate-400 tabular-nums">
                        {snapshot.paramCount.toLocaleString()} params
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-[10px] tabular-nums">
                      <div>
                        <div className="inline-flex items-center justify-center gap-0.5 text-[9px] text-slate-400">
                          <span>KL Div</span>
                          <InfoTooltip term="kl_divergence" />
                        </div>
                        <div className="font-semibold text-sky-300">
                          {snapshot.generation > 0
                            ? rl2Diagnostics.approxKl.toFixed(4)
                            : '—'}
                        </div>
                      </div>
                      <div>
                        <div className="inline-flex items-center justify-center gap-0.5 text-[9px] text-slate-400">
                          <span>Entropy</span>
                          <InfoTooltip term="policy_entropy" />
                        </div>
                        <div className="font-semibold text-emerald-300">
                          {snapshot.generation > 0
                            ? rl2Diagnostics.entropy.toFixed(2)
                            : '—'}
                        </div>
                      </div>
                      <div>
                        <div className="inline-flex items-center justify-center gap-0.5 text-[9px] text-slate-400">
                          <span>PLR Regret</span>
                          <InfoTooltip term="plr" />
                        </div>
                        <div className="font-semibold text-amber-300">
                          {rl2Diagnostics.autoCurriculum.plrStats.avgRegret > 0
                            ? rl2Diagnostics.autoCurriculum.plrStats.avgRegret.toFixed(
                                2,
                              )
                            : '—'}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 border-t border-white/8 pt-1.5 font-mono text-[10px] tabular-nums">
                      <span
                        data-testid="dppo-bc-loss"
                        className={
                          rl2Diagnostics.effectiveBcWeight > 0
                            ? 'text-amber-300'
                            : 'text-slate-400'
                        }
                      >
                        BC Loss:{' '}
                        {rl2Diagnostics.effectiveBcWeight > 0 ||
                        rl2Diagnostics.bcLoss > 0
                          ? `${rl2Diagnostics.bcLoss.toFixed(3)} (w=${rl2Diagnostics.effectiveBcWeight.toFixed(2)})`
                          : 'Off'}
                      </span>
                      <span className="text-slate-400">
                        {rl2Diagnostics.activePhysicsProfile === 'train_fast'
                          ? '240Hz Fast'
                          : '360Hz High'}{' '}
                        ·{' '}
                        {rl2Diagnostics.stage1Forked
                          ? 'PBT Forked'
                          : 'S1 Single'}
                      </span>
                    </div>

                    {(rl2Diagnostics.dppoConfig.coEvolveMorphology ||
                      rl2Diagnostics.morphHistory.length > 0) &&
                      (() => {
                        const champM = computeMorphologyMetrics(
                          rl2Diagnostics.championMorphology,
                        );
                        return (
                          <div className="space-y-1 border-t border-white/8 pt-2">
                            <div className="flex items-center justify-between font-mono text-[9px] text-slate-300 tabular-nums">
                              <span className="text-emerald-300">
                                Body Evolution
                              </span>
                              <span>
                                {champM.heightMeters.toFixed(2)}m ·{' '}
                                {Math.round(champM.totalMassKg)}kg
                              </span>
                            </div>
                            <canvas
                              ref={morphCanvasRef}
                              className="h-[104px] w-full rounded border border-white/6"
                            />
                          </div>
                        );
                      })()}
                  </div>
                </>
              ) : (
                /* Legacy ES Advanced Controls */
                <div className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-semibold text-slate-300">
                      OpenAI-ES Settings
                    </span>
                    <span className="font-mono text-sky-300">
                      {activeTerrainArena.name}
                    </span>
                  </div>
                  <label className="flex items-center justify-between text-[11px] text-slate-200 cursor-pointer">
                    <span>Co-Evolution (Red vs Blue)</span>
                    <input
                      type="checkbox"
                      checked={snapshot.config.coEvolutionEnabled}
                      onChange={(e) =>
                        onUpdateConfig({ coEvolutionEnabled: e.target.checked })
                      }
                      className="accent-amber-500"
                    />
                  </label>
                  <label className="flex items-center justify-between text-[11px] text-slate-200 cursor-pointer">
                    <span>Terrain Curriculum</span>
                    <input
                      type="checkbox"
                      checked={snapshot.config.terrainCurriculumEnabled}
                      onChange={(e) =>
                        onUpdateConfig({
                          terrainCurriculumEnabled: e.target.checked,
                        })
                      }
                      className="accent-amber-500"
                    />
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="flex flex-col gap-0.5">
                      <div className="flex justify-between text-[10px]">
                        <span className="text-slate-400">Population</span>
                        <span className="font-mono text-amber-400">
                          {snapshot.config.populationSize}
                        </span>
                      </div>
                      <input
                        aria-label="ES Population"
                        type="range"
                        min={8}
                        max={48}
                        step={2}
                        value={snapshot.config.populationSize}
                        onChange={(e) =>
                          onUpdateConfig({
                            populationSize: parseInt(e.target.value, 10),
                          })
                        }
                        className="aegis-slider w-full"
                      />
                    </div>
                    <div className="flex flex-col gap-0.5">
                      <div className="flex justify-between text-[10px]">
                        <span className="text-slate-400">Mutation σ</span>
                        <span className="font-mono text-amber-400">
                          {snapshot.config.sigma.toFixed(3)}
                        </span>
                      </div>
                      <input
                        aria-label="Mutation Sigma"
                        type="range"
                        min={0.01}
                        max={0.12}
                        step={0.005}
                        value={snapshot.config.sigma}
                        onChange={(e) =>
                          onUpdateConfig({ sigma: parseFloat(e.target.value) })
                        }
                        className="aegis-slider w-full"
                      />
                    </div>
                  </div>
                  <select
                    aria-label="Curriculum Mode"
                    value={snapshot.config.curriculumMode}
                    onChange={(e) =>
                      onUpdateConfig({
                        curriculumMode: e.target.value as CurriculumMode,
                      })
                    }
                    className="h-7 w-full rounded border border-white/12 bg-[#191f29] px-2 text-[11px] text-slate-200"
                  >
                    <option value="auto">Auto Curriculum</option>
                    <option value="warm_start">Warm-Start Only</option>
                    <option value="league_self_play">League Self-Play</option>
                  </select>
                </div>
              )}

              {/* Emergence Metrics & Guard Heatmap */}
              <div className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2">
                <div className="flex items-center justify-between text-[10px]">
                  <span className="font-semibold text-slate-300">
                    Emergence Breakdown
                  </span>
                  <span className="font-mono text-slate-400 tabular-nums">
                    Edge {latest ? `${latest.avgEdgeAlignment.toFixed(0)}%` : '—'}{' '}
                    · Dbl {latest ? `${latest.doubleHitRate.toFixed(0)}%` : '—'}
                  </span>
                </div>
                <canvas
                  ref={emergenceCanvasRef}
                  className="h-[96px] w-full rounded border border-white/8"
                />
                <div className="flex items-center justify-between pt-1 text-[10px]">
                  <span className="font-semibold text-slate-300">
                    Guard Stance Heatmap
                  </span>
                  <span className="font-mono text-slate-400 tabular-nums">
                    {snapshot.heatmap.sampleCount} samples
                  </span>
                </div>
                <canvas
                  ref={heatmapCanvasRef}
                  className="h-[140px] w-full rounded border border-white/8"
                />
              </div>

              {/* Diagnostic Suites: Probe & Stress Test */}
              <div className="space-y-2 rounded border border-white/8 bg-[#12161d] p-2">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="btn-run-probe"
                    disabled={snapshot.isProbing}
                    onClick={onRunProbe}
                    className="flex flex-1 items-center justify-center gap-1 rounded border border-sky-400/50 bg-sky-500/15 px-2 py-1.5 text-[10px] font-semibold text-sky-200 hover:bg-sky-500/25 disabled:opacity-50 cursor-pointer"
                  >
                    <ShieldCheck className="h-3 w-3 shrink-0" />
                    <span>
                      {snapshot.isProbing ? 'Probing...' : 'Defensive Probe'}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="btn-run-stress"
                    disabled={snapshot.isStressTesting}
                    onClick={onRunStressTest}
                    className="flex flex-1 items-center justify-center gap-1 rounded border border-amber-400/50 bg-amber-500/15 px-2 py-1.5 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-50 cursor-pointer"
                  >
                    <Activity className="h-3 w-3 shrink-0" />
                    <span>
                      {snapshot.isStressTesting ? 'Testing...' : 'Stress Test'}
                    </span>
                  </button>
                </div>

                {snapshot.lastProbeResult && (
                  <div
                    data-testid="probe-results"
                    className="grid grid-cols-4 gap-1 rounded border border-white/8 bg-[#191f29] p-1.5 text-center font-mono text-[10px] tabular-nums"
                  >
                    <div>
                      <div className="text-[9px] text-slate-400">Defended</div>
                      <div className="font-semibold text-emerald-300">
                        {snapshot.lastProbeResult.parriedOrEvadedPct.toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">Riposte</div>
                      <div className="font-semibold text-amber-300">
                        {snapshot.lastProbeResult.cleanRipostePct.toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">Hit</div>
                      <div className="font-semibold text-rose-300">
                        {snapshot.lastProbeResult.hitPct.toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">Double</div>
                      <div className="font-semibold text-orange-300">
                        {snapshot.lastProbeResult.doubleHitPct.toFixed(0)}%
                      </div>
                    </div>
                  </div>
                )}

                {snapshot.lastStressResult && (
                  <div
                    data-testid="stress-results"
                    className="grid grid-cols-4 gap-1 rounded border border-white/8 bg-[#191f29] p-1.5 text-center font-mono text-[10px] tabular-nums"
                  >
                    <div>
                      <div className="text-[9px] text-slate-400">Robust</div>
                      <div className="font-semibold text-amber-300">
                        {snapshot.lastStressResult.robustnessScorePct}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">Friction</div>
                      <div className="font-semibold text-sky-300">
                        {snapshot.lastStressResult.frictionScorePct}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">Shoves</div>
                      <div className="font-semibold text-emerald-300">
                        {snapshot.lastStressResult.shoveRecoveryPct}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[9px] text-slate-400">+20% Wt</div>
                      <div className="font-semibold text-orange-300">
                        {snapshot.lastStressResult.heavyWeaponScorePct}%
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
