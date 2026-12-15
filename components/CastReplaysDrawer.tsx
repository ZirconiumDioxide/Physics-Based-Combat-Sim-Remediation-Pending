'use client';

import { Film, Trophy, Users, X } from 'lucide-react';
import { useState } from 'react';
import type { CameraMode } from '../src/render/CombatRenderer';
import type { HighlightReplayPacket } from '../src/rl/highlights';
import type {
  TournamentEntrant,
  TournamentPayoffMatrix,
} from '../src/rl/trainer/tournament';
import type { TrainerConfig } from '../src/rl/trainer/types';
import type {
  CharacterProfile,
  SkillTier,
  StoredFighterRecord,
} from '../src/storage/db';
import type { ImportPrebuiltBrainsResult } from '../src/storage/prebuiltBrains';
import {
  type ArenaDeploySlot,
  CastPanel,
  type DeployedSlotInfo,
} from './CastPanel';
import { HighlightPanel } from './HighlightPanel';
import { TournamentPanel } from './TournamentPanel';

type CastDrawerTab = 'cast' | 'league' | 'replays';

interface CastReplaysDrawerProps {
  open: boolean;
  onClose: () => void;
  // Cast
  characters: CharacterProfile[];
  deployedSlots: Partial<Record<ArenaDeploySlot, DeployedSlotInfo>>;
  activeTeacherId: string | null;
  currentGeneration: number;
  currentElo: number;
  onSaveCurrentChampionToCast: (name: string, tier: SkillTier) => Promise<void>;
  onRenameCharacter: (id: string, newName: string) => Promise<void>;
  onDuplicateCharacter: (profile: CharacterProfile) => Promise<void>;
  onDeleteCharacter: (id: string) => Promise<void>;
  onImportCharacterJSON: (jsonText: string) => Promise<void>;
  onImportBakedCast: () => Promise<ImportPrebuiltBrainsResult>;
  onDeployCharacterToSlot: (
    profile: CharacterProfile,
    slot: ArenaDeploySlot,
  ) => void;
  onDeployPreset1v3: () => void;
  onSelectKickstartTeacher: (profile: CharacterProfile | null) => void;
  // League
  savedFighters: StoredFighterRecord[];
  simEnv: TrainerConfig['simEnv'];
  redElo: number;
  blueElo: number;
  coEvolutionEnabled: boolean;
  isRunningTournament: boolean;
  tournamentMatrix: TournamentPayoffMatrix | null;
  onSaveChampionToLibrary: (name: string, side: 'red' | 'blue') => Promise<void>;
  onLoadFighterFromLibrary: (
    fighter: StoredFighterRecord,
    side: 'red' | 'blue',
  ) => void;
  onDeleteFighterFromLibrary: (id: string) => Promise<void>;
  onRunTournament: (
    entrants: TournamentEntrant[],
    boutsPerPair: number,
  ) => Promise<void>;
  // Replays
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

export function CastReplaysDrawer({
  open,
  onClose,
  characters,
  deployedSlots,
  activeTeacherId,
  currentGeneration,
  currentElo,
  onSaveCurrentChampionToCast,
  onRenameCharacter,
  onDuplicateCharacter,
  onDeleteCharacter,
  onImportCharacterJSON,
  onImportBakedCast,
  onDeployCharacterToSlot,
  onDeployPreset1v3,
  onSelectKickstartTeacher,
  savedFighters,
  simEnv,
  redElo,
  blueElo,
  coEvolutionEnabled,
  isRunningTournament,
  tournamentMatrix,
  onSaveChampionToLibrary,
  onLoadFighterFromLibrary,
  onDeleteFighterFromLibrary,
  onRunTournament,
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
}: CastReplaysDrawerProps) {
  const [activeTab, setActiveTab] = useState<CastDrawerTab>('cast');

  if (!open) return null;

  return (
    <aside
      aria-label="Cast and Replays"
      data-testid="cast-replays-drawer"
      className="fixed right-3 top-16 bottom-4 z-30 flex w-[378px] max-w-[calc(100vw-24px)] flex-col overflow-hidden rounded-md border border-white/14 bg-[#141820]/96 shadow-2xl"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <Users className="h-4 w-4 shrink-0 text-amber-400" />
          <h2 className="truncate font-display text-sm font-bold tracking-wider text-slate-100 leading-none">
            CAST &amp; REPLAYS
          </h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close Cast and Replays"
          className="flex h-7 w-7 items-center justify-center rounded border border-white/10 bg-[#1e242f] text-slate-300 hover:bg-[#2a3242] hover:text-white cursor-pointer"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* 3-Tab Navigation */}
      <div
        role="tablist"
        aria-label="Cast and Replays tabs"
        className="grid grid-cols-3 gap-1 border-b border-white/10 bg-[#11151c] px-2.5 py-1.5"
      >
        <button
          type="button"
          role="tab"
          data-testid="tab-cast"
          aria-selected={activeTab === 'cast'}
          onClick={() => setActiveTab('cast')}
          className={`flex items-center justify-center gap-1 rounded py-1.5 text-[11px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            activeTab === 'cast'
              ? 'bg-amber-500 text-[#121417]'
              : 'text-slate-300 hover:bg-white/6 hover:text-white'
          }`}
        >
          <Users className="h-3.5 w-3.5 shrink-0" />
          <span>Cast</span>
        </button>
        <button
          type="button"
          role="tab"
          data-testid="tab-league"
          aria-selected={activeTab === 'league'}
          onClick={() => setActiveTab('league')}
          className={`flex items-center justify-center gap-1 rounded py-1.5 text-[11px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            activeTab === 'league'
              ? 'bg-amber-500 text-[#121417]'
              : 'text-slate-300 hover:bg-white/6 hover:text-white'
          }`}
        >
          <Trophy className="h-3.5 w-3.5 shrink-0" />
          <span>League</span>
        </button>
        <button
          type="button"
          role="tab"
          data-testid="tab-highlights"
          aria-selected={activeTab === 'replays'}
          onClick={() => setActiveTab('replays')}
          className={`flex items-center justify-center gap-1 rounded py-1.5 text-[11px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
            activeTab === 'replays'
              ? 'bg-amber-500 text-[#121417]'
              : 'text-slate-300 hover:bg-white/6 hover:text-white'
          }`}
        >
          <Film className="h-3.5 w-3.5 shrink-0" />
          <span>Replays ({highlights.length})</span>
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto px-3.5 py-3">
        {activeTab === 'cast' && (
          <CastPanel
            characters={characters}
            deployedSlots={deployedSlots}
            activeTeacherId={activeTeacherId}
            currentGeneration={currentGeneration}
            currentElo={currentElo}
            onSaveCurrentChampion={onSaveCurrentChampionToCast}
            onRenameCharacter={onRenameCharacter}
            onDuplicateCharacter={onDuplicateCharacter}
            onDeleteCharacter={onDeleteCharacter}
            onImportCharacterJSON={onImportCharacterJSON}
            onImportBakedCast={onImportBakedCast}
            onDeployToSlot={onDeployCharacterToSlot}
            onDeployPreset1v3={onDeployPreset1v3}
            onSelectKickstartTeacher={onSelectKickstartTeacher}
          />
        )}

        {activeTab === 'league' && (
          <TournamentPanel
            savedFighters={savedFighters}
            simEnv={simEnv}
            generation={currentGeneration}
            redElo={redElo}
            blueElo={blueElo}
            coEvolutionEnabled={coEvolutionEnabled}
            isRunningTournament={isRunningTournament}
            tournamentMatrix={tournamentMatrix}
            onSaveChampion={onSaveChampionToLibrary}
            onLoadFighter={onLoadFighterFromLibrary}
            onDeleteFighter={onDeleteFighterFromLibrary}
            onRunTournament={onRunTournament}
          />
        )}

        {activeTab === 'replays' && (
          <HighlightPanel
            highlights={highlights}
            activeReplay={activeReplay}
            paused={paused}
            timeScale={timeScale}
            cameraMode={cameraMode}
            isRecordingClip={isRecordingClip}
            onPlayHighlight={onPlayHighlight}
            onRestartHighlight={onRestartHighlight}
            onExitHighlight={onExitHighlight}
            onTogglePause={onTogglePause}
            onChangeTimeScale={onChangeTimeScale}
            onChangeCameraMode={onChangeCameraMode}
            onToggleRecordClip={onToggleRecordClip}
            onDeleteHighlight={onDeleteHighlight}
          />
        )}
      </div>
    </aside>
  );
}
