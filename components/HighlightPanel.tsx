'use client';

import {
  Camera,
  Film,
  Pause,
  Play,
  RotateCcw,
  Square,
  Trash2,
  Video,
  X,
} from 'lucide-react';
import type { CameraMode } from '../src/render/CombatRenderer';
import {
  HIGHLIGHT_TAG_LABELS,
  type HighlightReplayPacket,
  type HighlightTag,
} from '../src/rl/highlights';
import { getWeaponSpec } from '../src/sim/equipment';

interface HighlightPanelProps {
  highlights: HighlightReplayPacket[];
  activeReplay: HighlightReplayPacket | null;
  paused: boolean;
  timeScale: number;
  cameraMode: CameraMode;
  isRecordingClip: boolean;
  onPlayHighlight: (packet: HighlightReplayPacket) => void;
  onRestartHighlight: () => void;
  onExitHighlight: () => void;
  onTogglePause: () => void;
  onChangeTimeScale: (scale: number) => void;
  onChangeCameraMode: (mode: CameraMode) => void;
  onToggleRecordClip: () => void;
  onDeleteHighlight: (id: string) => Promise<void>;
}

function tagAccentClass(tag: HighlightTag): string {
  switch (tag) {
    case 'PHYSICAL_DISARM':
      return 'border-sky-400/45 bg-sky-500/15 text-sky-200';
    case 'PARRY_RIPOSTE':
      return 'border-amber-400/45 bg-amber-500/15 text-amber-200';
    case 'PROP_KO':
      return 'border-orange-400/45 bg-orange-500/15 text-orange-200';
    case 'RING_OUT':
      return 'border-purple-400/45 bg-purple-500/15 text-purple-200';
    case 'COMEBACK_STAGGER':
      return 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200';
    case 'LONG_BIND':
      return 'border-yellow-400/45 bg-yellow-500/15 text-yellow-200';
    default:
      return 'border-rose-400/45 bg-rose-500/15 text-rose-200';
  }
}

const SLOW_MO_PRESETS = [0.1, 0.25, 0.5, 1.0] as const;

export function HighlightPanel({
  highlights,
  activeReplay,
  paused,
  timeScale,
  cameraMode,
  isRecordingClip,
  onPlayHighlight,
  onRestartHighlight,
  onExitHighlight,
  onTogglePause,
  onChangeTimeScale,
  onChangeCameraMode,
  onToggleRecordClip,
  onDeleteHighlight,
}: HighlightPanelProps) {
  return (
    <div className="space-y-3" data-testid="highlights-tab-panel">
      {/* Active Highlight Theater Transport & Camera Controls */}
      {activeReplay ? (
        <div
          data-testid="highlight-theater-controls"
          className="space-y-2.5 rounded border border-amber-400/40 bg-[#1c212b] p-2.5"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-amber-400">
                <Film className="h-3.5 w-3.5 shrink-0" />
                <span>Replay Theater Active</span>
              </div>
              <div className="mt-0.5 truncate text-xs font-semibold text-slate-100">
                {activeReplay.title}
              </div>
            </div>
            <button
              type="button"
              data-testid="btn-exit-replay"
              onClick={onExitHighlight}
              className="flex items-center gap-1 rounded border border-white/14 bg-[#262d3a] px-2 py-1 text-[10px] font-medium text-slate-200 hover:bg-[#323b4c] whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            >
              <X className="h-3 w-3" />
              <span>Exit Replay</span>
            </button>
          </div>

          {/* Play / Pause / Restart / Record Clip */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onTogglePause}
              className="flex flex-1 items-center justify-center gap-1.5 rounded bg-amber-500 px-2.5 py-1.5 text-[11px] font-semibold text-[#121417] hover:bg-amber-400 transition-colors cursor-pointer"
            >
              {paused ? (
                <>
                  <Play className="h-3.5 w-3.5" />
                  <span>Resume</span>
                </>
              ) : (
                <>
                  <Pause className="h-3.5 w-3.5" />
                  <span>Pause</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={onRestartHighlight}
              title="Restart deterministic replay from frame 0"
              className="flex items-center gap-1 rounded border border-white/12 bg-[#232a36] px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-[#2f3848] transition-colors cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Restart</span>
            </button>

            <button
              type="button"
              data-testid="btn-record-clip"
              onClick={onToggleRecordClip}
              className={`flex items-center gap-1 rounded border px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                isRecordingClip
                  ? 'border-rose-400/70 bg-rose-500/25 text-rose-100 hover:bg-rose-500/35'
                  : 'border-white/12 bg-[#232a36] text-slate-200 hover:bg-[#2f3848]'
              }`}
            >
              {isRecordingClip ? (
                <>
                  <Square className="h-3 w-3" />
                  <span>Stop .webm</span>
                </>
              ) : (
                <>
                  <Video className="h-3.5 w-3.5" />
                  <span>Record</span>
                </>
              )}
            </button>
          </div>

          {/* Slow-Mo Speed Controls */}
          <div className="space-y-1">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>Playback Speed</span>
              <span className="font-mono tabular-nums text-amber-400">
                {timeScale.toFixed(2)}x
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {SLOW_MO_PRESETS.map((speed) => (
                <button
                  key={speed}
                  type="button"
                  onClick={() => onChangeTimeScale(speed)}
                  className={`rounded border py-1 font-mono text-[10px] tabular-nums transition-colors cursor-pointer ${
                    Math.abs(timeScale - speed) < 0.02
                      ? 'border-amber-400/70 bg-amber-500/25 text-amber-200 font-semibold'
                      : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                  }`}
                >
                  {speed}x
                </button>
              ))}
            </div>
          </div>

          {/* Cinematic Camera Presets */}
          <div className="space-y-1">
            <div className="flex items-center gap-1 text-[10px] text-slate-400">
              <Camera className="h-3 w-3" />
              <span>Theater Camera</span>
            </div>
            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  { id: 'follow', label: 'Action Follow' },
                  { id: 'orbit', label: 'Cinematic Orbit' },
                  { id: 'first_person', label: '1st Person' },
                ] as const
              ).map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onChangeCameraMode(preset.id)}
                  className={`rounded border px-1.5 py-1 text-[10px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    cameraMode === preset.id
                      ? 'border-sky-400/70 bg-sky-500/20 text-sky-100'
                      : 'border-white/10 bg-[#12161d] text-slate-300 hover:text-white'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded border border-white/10 bg-[#191f29] p-2.5 text-[11px] text-slate-400">
          Workers automatically bookmark high-excitement bouts (parry-ripostes, physical
          disarms, long steel binds, ring-outs, and prop KOs) as lightweight deterministic
          replay packets.
        </div>
      )}

      {/* Captured Highlight Reels List */}
      <div className="space-y-2 rounded border border-white/10 bg-[#191f29] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Highlight Reel ({highlights.length})
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            Seed + Weights Replay
          </span>
        </div>

        {highlights.length === 0 ? (
          <p className="text-[11px] text-slate-400">
            No highlights captured yet. Start training in the Train tab to auto-bookmark
            emergent exchanges.
          </p>
        ) : (
          <div className="space-y-2">
            {highlights.map((hl) => {
              const isPlayingThis = activeReplay?.id === hl.id;
              const redWeapon = getWeaponSpec(hl.simEnv.redLoadout).label;
              const blueWeapon = getWeaponSpec(hl.simEnv.blueLoadout).label;
              return (
                <div
                  key={hl.id}
                  data-testid="highlight-card"
                  className={`space-y-1.5 rounded border p-2 ${
                    isPlayingThis
                      ? 'border-amber-400/60 bg-[#212734]'
                      : 'border-white/8 bg-[#12161d]'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wide ${tagAccentClass(hl.tag)}`}
                        >
                          {HIGHLIGHT_TAG_LABELS[hl.tag]}
                        </span>
                        <span className="font-mono text-[10px] text-amber-400 tabular-nums">
                          Score {hl.excitementScore}
                        </span>
                      </div>
                      <div className="mt-1 truncate text-xs font-medium text-slate-100">
                        {hl.title}
                      </div>
                    </div>

                    <button
                      type="button"
                      aria-label={`Delete highlight ${hl.title}`}
                      onClick={() => void onDeleteHighlight(hl.id)}
                      className="flex h-6 w-6 shrink-0 items-center justify-center rounded border border-white/10 bg-[#1b212b] text-slate-400 hover:text-rose-300 transition-colors cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>

                  <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-slate-400 tabular-nums">
                    <span className="truncate">
                      G{hl.generation} · {redWeapon} vs {blueWeapon}
                    </span>
                    <span className="shrink-0">
                      {hl.summary.damageDealt} dmg · {hl.summary.parryCount} parries
                    </span>
                  </div>

                  <button
                    type="button"
                    data-testid="btn-watch-highlight"
                    onClick={() => onPlayHighlight(hl)}
                    className={`flex w-full items-center justify-center gap-1.5 rounded px-2.5 py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
                      isPlayingThis
                        ? 'bg-amber-500 text-[#121417] hover:bg-amber-400'
                        : 'border border-white/12 bg-[#232a36] text-slate-100 hover:bg-amber-500 hover:text-[#121417]'
                    }`}
                  >
                    <Play className="h-3 w-3" />
                    <span>{isPlayingThis ? 'Replay Again' : 'Watch in 3D Theater'}</span>
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
