'use client';

import { Pause, Play, Zap } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  type CameraMode,
  CombatRenderer,
  type FloatingCallout,
} from '../src/render/CombatRenderer';
import type {
  HighlightReplayController,
  HighlightReplayPacket,
} from '../src/rl/highlights';
import {
  computeParamCount,
  DEFAULT_POLICY_ARCH,
  NeuralPolicy,
} from '../src/rl/network';
import {
  createHeldOutBot,
  NeuralPolicyController,
} from '../src/rl/policyController';
import {
  createDefaultTrainerConfig,
  ESTrainer,
} from '../src/rl/trainer/esOptimizer';
import type {
  TournamentEntrant,
  TournamentPayoffMatrix,
} from '../src/rl/trainer/tournament';
import type {
  TrainerConfig,
  TrainerSnapshot,
  WatchLiveMode,
} from '../src/rl/trainer/types';
import {
  createDefaultDPPOConfig,
  type DPPOConfig,
  DPPOTrainer,
  type DPPOTrainerSnapshot,
} from '../src/rl/v2/dppoTrainer';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
} from '../src/rl/v2/network';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import {
  type NeuralMindSnapshot,
  RL2PolicyController,
} from '../src/rl/v2/policyController';
import { getArena } from '../src/sim/arenas';
import type { ConflictLevelSelection } from '../src/sim/bioEconomics';
import {
  ManualTestRigController,
  ScriptedFighterController,
} from '../src/sim/controllers';
import {
  cloneMorphology,
  DEFAULT_MORPHOLOGY,
  morphologyFullSignature,
  type MorphologyProfile,
} from '../src/sim/morphology';
import { getRuleset } from '../src/sim/rulesets';
import type {
  AgentController,
  ArenaId,
  FighterSpawnSpec,
  HitType,
  ManualManeuverId,
  MatchFormat,
  RulesetId,
  WeaponPresetId,
} from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';
import {
  aegisDB,
  type CharacterProfile,
  type RLEngineKind,
  type SkillTier,
  type StoredFighterRecord,
  type StoredSessionRecord,
} from '../src/storage/db';
import { importPrebuiltBrainsIntoCast } from '../src/storage/prebuiltBrains';
import {
  getRulesetUiMeta,
  SHOWCASE_PRESETS,
  type ShowcasePreset,
  type ShowcasePresetId,
} from '../lib/uiLabels';
import type { ArenaDeploySlot, DeployedSlotInfo } from './CastPanel';
import { CastReplaysDrawer } from './CastReplaysDrawer';
import { DebugDrawer } from './DebugDrawer';
import {
  EnergyMetricsOverlay,
  type EnergyHistorySample,
} from './EnergyMetricsOverlay';
import {
  type ActiveDrawer,
  HudOverlay,
  type HudSnapshot,
} from './HudOverlay';
import {
  MatchSetupDrawer,
  type SandboxControlsState,
} from './MatchSetupDrawer';
import { NeuralMindOverlay } from './NeuralMindOverlay';
import { ShowcaseBar } from './ShowcaseBar';
import { TitleScreen } from './TitleScreen';
import { TrainingPanel } from './TrainingPanel';

function calloutColorClass(type: HitType): string {
  switch (type) {
    case 'CUT':
      return 'text-orange-200 border-orange-400/70 bg-[#2b170e]/92';
    case 'THRUST':
      return 'text-rose-200 border-rose-400/70 bg-[#2d1218]/92';
    case 'DISARM':
      return 'text-sky-100 border-sky-400/80 bg-[#0f2536]/94';
    case 'PARRY':
      return 'text-amber-200 border-amber-400/70 bg-[#2a210f]/92';
    case 'ARMOR_DEFLECT':
      return 'text-blue-200 border-blue-400/65 bg-[#121e30]/92';
    case 'FLAT_SLAP':
      return 'text-slate-300 border-slate-400/50 bg-[#1a1f28]/90';
    case 'FRACTURE':
      return 'text-yellow-100 border-yellow-400/80 bg-[#36260d]/95';
    case 'BLEED_START':
    case 'CRITICAL_BLEED':
      return 'text-rose-100 border-rose-500/85 bg-[#360d14]/95';
    case 'FRIENDLY_FIRE':
      return 'text-rose-100 border-rose-400/90 bg-[#3f0e1c]/95';
    case 'TRIPPED':
      return 'text-stone-100 border-amber-400/75 bg-[#2a2216]/94';
    case 'YIELD':
      return 'text-amber-100 border-amber-400/85 bg-[#2e2410]/95';
    case 'SURRENDER_ACCEPTED':
      return 'text-emerald-100 border-emerald-400/85 bg-[#102b20]/95';
    case 'SURRENDER_EXECUTED':
      return 'text-rose-100 border-rose-500/90 bg-[#3a0d16]/95';
    case 'RESTRAINT_VIOLATION':
      return 'text-violet-100 border-violet-400/90 bg-[#2b1238]/95';
    case 'ESCALATION':
      return 'text-orange-100 border-orange-400/90 bg-[#381b0c]/95';
    case 'ESCAPED':
      return 'text-sky-100 border-sky-400/85 bg-[#0f2536]/95';
    default:
      return 'text-amber-100 border-amber-300/60 bg-[#221d14]/90';
  }
}

function buildReplayController(spec: HighlightReplayController): AgentController {
  if (spec.kind === 'rl2') {
    return RL2PolicyController.fromJSON(spec.policyJson, {
      name: spec.label,
      label: spec.label,
      fullBodyUnlock: spec.fullBodyUnlock,
      stochastic: false,
    });
  }
  if (spec.kind === 'neural') {
    const policy = new NeuralPolicy(
      DEFAULT_POLICY_ARCH,
      1,
      new Float32Array(spec.weights),
    );
    return new NeuralPolicyController(policy, {
      name: spec.label,
      label: spec.label,
      fullBodyUnlock: spec.fullBodyUnlock,
    });
  }
  return createHeldOutBot(spec.botId, spec.seed);
}

const DEFAULT_SHOWCASE = SHOWCASE_PRESETS[0];

const INITIAL_CONTROLS: SandboxControlsState = {
  rulesetId: DEFAULT_SHOWCASE.rulesetId,
  arenaId: DEFAULT_SHOWCASE.arenaId,
  matchFormat: DEFAULT_SHOWCASE.matchFormat,
  friendlyFire: DEFAULT_SHOWCASE.friendlyFire,
  redLoadout: DEFAULT_SHOWCASE.redLoadout,
  blueLoadout: DEFAULT_SHOWCASE.blueLoadout,
  redMorphology: cloneMorphology(DEFAULT_SHOWCASE.redMorphology),
  blueMorphology: cloneMorphology(DEFAULT_SHOWCASE.blueMorphology),
  redConflictLevel: DEFAULT_SHOWCASE.redConflictLevel,
  blueConflictLevel: DEFAULT_SHOWCASE.blueConflictLevel,
  allowEscalation: DEFAULT_SHOWCASE.allowEscalation,
  timeScale: 1.0,
  jointStiffness: 1.0,
  disarmThreshold: 22,
  observationLatencyMs: 150,
  debugOverlay: false,
  forceVectors: false,
  bladeTrails: true,
  floatingTelemetry: true,
  verboseCallouts: false,
  showHudBanners: true,
  showAnatomyHud: false,
  limbInjuryTint: true,
  cameraMode: 'follow',
  redManualOnly: false,
};

function buildShowcaseFighters(preset: ShowcasePreset): FighterSpawnSpec[] {
  const redSpec: FighterSpawnSpec = {
    id: 'red',
    name: preset.redName,
    team: 'red',
    loadout: preset.redLoadout,
    morphology: cloneMorphology(preset.redMorphology),
    conflictLevel: preset.redConflictLevel,
    allowEscalation: preset.allowEscalation,
  };
  const makeBlue = (id: 'blue' | 'blue_2' | 'blue_3', suffix?: string): FighterSpawnSpec => ({
    id,
    name: suffix ? `${preset.blueName} ${suffix}` : preset.blueName,
    team: 'blue',
    loadout: preset.blueLoadout,
    morphology: cloneMorphology(preset.blueMorphology),
    conflictLevel: preset.blueConflictLevel,
    allowEscalation: preset.allowEscalation,
  });

  if (preset.matchFormat === '1v3') {
    return [redSpec, makeBlue('blue', '#1'), makeBlue('blue_2', '#2'), makeBlue('blue_3', '#3')];
  }
  if (preset.matchFormat === '1v2') {
    return [redSpec, makeBlue('blue', '#1'), makeBlue('blue_2', '#2')];
  }
  if (preset.matchFormat === '2v2') {
    return [
      { ...redSpec, name: `${preset.redName} #1` },
      { ...redSpec, id: 'red_2', name: `${preset.redName} #2` },
      makeBlue('blue', '#1'),
      makeBlue('blue_2', '#2'),
    ];
  }
  return [redSpec, makeBlue('blue')];
}

const INITIAL_HUD: HudSnapshot = {
  simTime: 0,
  boutPhase: 'ACTIVE',
  boutBannerText: 'INITIALIZING 360Hz PHYSICS...',
  afterblowRemaining: 0,
  clinchDuration: 0,
  roundNumber: 1,
  red: {
    id: 'red',
    consciousness: 1,
    incapacitationReason: 'NONE',
    score: 0,
    weaponHeld: true,
    hasOffhandItem: false,
    offhandGripActive: false,
    weaponPreset: 'arming_sword',
    staggerRemaining: 0,
    stiffnessScale: 1,
    isKnockedDown: false,
    intentLabel: 'Ready Guard',
    guardPose: 'pflug',
    attackPhase: 'idle',
    pelvisPos: { x: -1, y: 0.96, z: 0 },
    headPos: { x: -1, y: 1.63, z: 0 },
  },
  blue: {
    id: 'blue',
    consciousness: 1,
    incapacitationReason: 'NONE',
    score: 0,
    weaponHeld: true,
    hasOffhandItem: false,
    offhandGripActive: false,
    weaponPreset: 'arming_sword',
    staggerRemaining: 0,
    stiffnessScale: 1,
    isKnockedDown: false,
    intentLabel: 'Ready Guard',
    guardPose: 'pflug',
    attackPhase: 'idle',
    pelvisPos: { x: 1, y: 0.96, z: 0 },
    headPos: { x: 1, y: 1.63, z: 0 },
  },
  lastEvent: null,
  matchFormat: '1v1',
  friendlyFire: true,
  rulesetShortName: 'Blossfechten',
  arenaName: 'Flat Duel Floor',
};

const INITIAL_TRAINER_CONFIG = createDefaultTrainerConfig({
  rulesetId: INITIAL_CONTROLS.rulesetId,
  arenaId: INITIAL_CONTROLS.arenaId,
  redLoadout: INITIAL_CONTROLS.redLoadout,
  blueLoadout: INITIAL_CONTROLS.blueLoadout,
});

const INITIAL_TRAINER_SNAPSHOT: TrainerSnapshot = {
  sessionId: 'init',
  isRunning: false,
  isProbing: false,
  isStressTesting: false,
  isRunningTournament: false,
  generation: 0,
  championElo: 1000,
  bestElo: 1000,
  blueChampionElo: 1000,
  blueBestElo: 1000,
  paramCount: computeParamCount(DEFAULT_POLICY_ARCH),
  activeStage: 'warm_start',
  activeTerrainStage: 'flat_duel',
  effectiveShapingWeight: 1.0,
  effectiveFullBodyUnlock: 0.18,
  stepsPerSec: 0,
  boutsPerSec: 0,
  totalSimSteps: 0,
  totalBouts: 0,
  hofCount: 1,
  blueHofCount: 1,
  highlightsCount: 0,
  lastAutoSaveGen: 0,
  config: INITIAL_TRAINER_CONFIG,
  history: [],
  heatmap: {
    size: 16,
    cells: new Array(256).fill(0),
    sampleCount: 0,
  },
  lastProbeResult: null,
  lastStressResult: null,
  statusNote: 'Ready to train',
  lastError: null,
};

export function CombatSandbox() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const worldRef = useRef<CombatWorld | null>(null);
  const rendererRef = useRef<CombatRenderer | null>(null);
  const trainerRef = useRef<ESTrainer | null>(null);
  const rl2TrainerRef = useRef<DPPOTrainer | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);

  const [controls, setControls] = useState<SandboxControlsState>(INITIAL_CONTROLS);
  const [hud, setHud] = useState<HudSnapshot>(INITIAL_HUD);
  const [callouts, setCallouts] = useState<FloatingCallout[]>([]);
  const [paused, setPaused] = useState(false);
  const [muted, setMuted] = useState(false);
  const [activeDrawer, setActiveDrawer] = useState<ActiveDrawer>('none');
  const [showcasesOpen, setShowcasesOpen] = useState(false);
  const [activeShowcaseId, setActiveShowcaseId] =
    useState<ShowcasePresetId | null>('sword_duel');
  const [showTitleScreen, setShowTitleScreen] = useState(true);
  const [showEnergyOverlay, setShowEnergyOverlay] = useState(false);
  const [energyHistory, setEnergyHistory] = useState<
    Record<string, EnergyHistorySample[]>
  >({});
  const [showOnboardingHint, setShowOnboardingHint] = useState(true);
  const [broadcastMode, setBroadcastMode] = useState(false);
  const [broadcastHintVisible, setBroadcastHintVisible] = useState(false);
  const [rlEngine, setRlEngine] = useState<RLEngineKind>('rl2');
  const [showNeuralMind, setShowNeuralMind] = useState(false);
  const [mindSnapshot, setMindSnapshot] = useState<NeuralMindSnapshot | null>(null);
  const [watchMode, setWatchMode] = useState<WatchLiveMode>('scripted_demo');
  const [esSnap, setEsSnap] = useState<TrainerSnapshot>(INITIAL_TRAINER_SNAPSHOT);
  const [rl2Snap, setRl2Snap] = useState<DPPOTrainerSnapshot | null>(null);
  const [savedSession, setSavedSession] = useState<StoredSessionRecord | null>(null);
  const [savedFighters, setSavedFighters] = useState<StoredFighterRecord[]>([]);
  const [characters, setCharacters] = useState<CharacterProfile[]>([]);
  const [deployedSlots, setDeployedSlots] = useState<
    Partial<Record<ArenaDeploySlot, DeployedSlotInfo>>
  >({});
  const [turboMode, setTurboMode] = useState(false);
  const [highlights, setHighlights] = useState<HighlightReplayPacket[]>([]);
  const [activeReplay, setActiveReplay] = useState<HighlightReplayPacket | null>(null);
  const [tournamentMatrix, setTournamentMatrix] =
    useState<TournamentPayoffMatrix | null>(null);
  const [isRecordingClip, setIsRecordingClip] = useState(false);
  const [ready, setReady] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);

  // Live mutable refs so the 60Hz/240Hz loop never restarts on React state updates
  const pausedRef = useRef(false);
  const turboModeRef = useRef(false);
  const showTitleScreenRef = useRef(true);
  const showEnergyOverlayRef = useRef(false);
  const energyHistoryRef = useRef<Record<string, EnergyHistorySample[]>>({});
  const lastEnergySimTimeRef = useRef(0);
  const deployedProfilesRef = useRef<
    Partial<Record<ArenaDeploySlot, CharacterProfile>>
  >({});
  const timeScaleRef = useRef(1.0);
  const arenaIdRef = useRef<ArenaId>('flat_duel');
  const rulesetIdRef = useRef<RulesetId>('hema_blossfechten');
  const watchModeRef = useRef<WatchLiveMode>('scripted_demo');
  const rlEngineRef = useRef<RLEngineKind>('rl2');
  const activeReplayRef = useRef<HighlightReplayPacket | null>(null);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  useEffect(() => {
    showTitleScreenRef.current = showTitleScreen;
    rendererRef.current?.setTitleOrbitMode(showTitleScreen);
  }, [showTitleScreen, ready]);

  useEffect(() => {
    if (!ready) return;
    document.body.dataset.state = showTitleScreen
      ? 'title'
      : paused
        ? 'paused'
        : 'playing';
  }, [ready, showTitleScreen, paused]);

  useEffect(() => {
    showEnergyOverlayRef.current = showEnergyOverlay;
  }, [showEnergyOverlay]);

  useEffect(() => {
    turboModeRef.current = turboMode;
  }, [turboMode]);

  useEffect(() => {
    timeScaleRef.current = controls.timeScale;
  }, [controls.timeScale]);

  useEffect(() => {
    arenaIdRef.current = controls.arenaId;
    rulesetIdRef.current = controls.rulesetId;
  }, [controls.arenaId, controls.rulesetId]);

  useEffect(() => {
    watchModeRef.current = watchMode;
  }, [watchMode]);

  useEffect(() => {
    rlEngineRef.current = rlEngine;
  }, [rlEngine]);

  useEffect(() => {
    activeReplayRef.current = activeReplay;
  }, [activeReplay]);

  // Auto-fade the 1-line onboarding hint 9 seconds after entering the Arena
  useEffect(() => {
    if (!showOnboardingHint || showTitleScreen) return;
    const timer = window.setTimeout(() => setShowOnboardingHint(false), 9000);
    return () => window.clearTimeout(timer);
  }, [showOnboardingHint, showTitleScreen]);

  // Brief 2-second corner hint auto-fade when entering Clean Broadcast Mode (H)
  useEffect(() => {
    if (!broadcastHintVisible) return;
    const timer = window.setTimeout(() => setBroadcastHintVisible(false), 2000);
    return () => window.clearTimeout(timer);
  }, [broadcastHintVisible]);

  const activeTrainerSnap: TrainerSnapshot =
    rlEngine === 'rl2' && rl2Snap ? rl2Snap : esSnap;

  // Load persisted sessions, Fighter Library, Character Cast, and Highlight Reels from IndexedDB on mount
  useEffect(() => {
    let cancelled = false;
    void Promise.all([
      aegisDB.getLatestSession(),
      aegisDB.listFighters(),
      aegisDB.listHighlights(),
      aegisDB.ensureStarterCharacters(),
    ])
      .then(([latestSession, fighters, storedHighlights, castList]) => {
        if (cancelled) return;
        if (latestSession && latestSession.generation > 0) {
          setSavedSession(latestSession);
        }
        setSavedFighters(fighters);
        setHighlights(storedHighlights);
        setCharacters(castList);
      })
      .catch(() => {
        // IndexedDB unavailable in restricted iframe contexts — degrade gracefully
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const stopClipRecording = useCallback(() => {
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') {
      rec.stop();
    }
    recorderRef.current = null;
    setIsRecordingClip(false);
  }, []);

  const applyWatchModeToWorld = useCallback(
    (mode: WatchLiveMode, resetWorld = true, engineOverride?: RLEngineKind) => {
      const world = worldRef.current;
      const engine = engineOverride ?? rlEngineRef.current;
      const esTrainer = trainerRef.current;
      const rl2Trainer = rl2TrainerRef.current;
      if (!world) return;

      world.setAutoResetOnBoutEnd(true);

      if (mode === 'scripted_demo') {
        const cfg = world.getConfig();
        const redCtrl = new ManualTestRigController(
          new ScriptedFighterController(cfg.seed + 101),
          controls.redManualOnly,
        );
        const blueCtrl = new ScriptedFighterController(cfg.seed + 202);
        world.setControllers(redCtrl, blueCtrl);
      } else if (engine === 'rl2' && rl2Trainer) {
        const pair = rl2Trainer.buildWatchLiveControllers(mode);
        if (pair) {
          world.setControllers(pair.red, pair.blue);
        }
      } else if (esTrainer) {
        const pair = esTrainer.buildWatchLiveControllers(mode);
        if (pair) {
          world.setControllers(pair.red, pair.blue);
        }
      }

      if (resetWorld) {
        world.resetBout(true);
        rendererRef.current?.resetVisualState();
        setCallouts([]);
      }
    },
    [controls.redManualOnly],
  );

  // Instantiate both RL 2.0 DPPOTrainer (default) and Legacy ESTrainer ONCE
  useEffect(() => {
    const initialEnv = {
      rulesetId: INITIAL_CONTROLS.rulesetId,
      arenaId: INITIAL_CONTROLS.arenaId,
      redLoadout: INITIAL_CONTROLS.redLoadout,
      blueLoadout: INITIAL_CONTROLS.blueLoadout,
      redMorphology: cloneMorphology(INITIAL_CONTROLS.redMorphology),
      blueMorphology: cloneMorphology(INITIAL_CONTROLS.blueMorphology),
    };

    const esTrainer = new ESTrainer(createDefaultTrainerConfig(initialEnv));
    trainerRef.current = esTrainer;

    const rl2Trainer = new DPPOTrainer(createDefaultDPPOConfig(initialEnv));
    rl2TrainerRef.current = rl2Trainer;

    const handleHighlight = (packet: HighlightReplayPacket) => {
      setHighlights((prev) => {
        const filtered = prev.filter((h) => h.id !== packet.id);
        return [packet, ...filtered]
          .sort(
            (a, b) =>
              b.excitementScore - a.excitementScore || b.createdAt - a.createdAt,
          )
          .slice(0, 24);
      });
    };

    const unsubEsSnap = esTrainer.subscribe((snap) => setEsSnap(snap));
    const unsubEsHighlight = esTrainer.onHighlightCaptured(handleHighlight);

    const unsubRl2Snap = rl2Trainer.subscribe((snap) => setRl2Snap(snap));
    const unsubRl2Highlight = rl2Trainer.onHighlightCaptured(handleHighlight);
    const unsubRl2Milestone = rl2Trainer.onCharacterMilestone((profile) => {
      setCharacters((prev) =>
        [profile, ...prev.filter((c) => c.id !== profile.id)].sort(
          (a, b) => b.elo - a.elo || b.createdAt - a.createdAt,
        ),
      );
    });

    // Hot-swap RL 2.0 Champion weights + normalizers + evolved morphology into live 3D viewport
    const unsubRl2Champ = rl2Trainer.onChampionUpdated(
      (params, proprioRms, contextRms, freezeMotorDecoder, gen, championMorphology) => {
        const world = worldRef.current;
        const mode = watchModeRef.current;
        if (
          !world ||
          rlEngineRef.current !== 'rl2' ||
          mode === 'scripted_demo' ||
          activeReplayRef.current
        ) {
          return;
        }
        if (championMorphology) {
          const curRedSig = morphologyFullSignature(world.getConfig().redMorphology);
          const nextSig = morphologyFullSignature(championMorphology);
          if (curRedSig !== nextSig) {
            const cloned = cloneMorphology(championMorphology);
            world.reconfigure({ redMorphology: cloned }, false);
            setControls((prev) => ({ ...prev, redMorphology: cloned }));
          }
        }
        const unlock = rl2Trainer.getEffectiveFullBodyUnlock();
        const redCtrl = world.getController('red');
        if (redCtrl instanceof RL2PolicyController) {
          redCtrl.hotSwapWeights(params, proprioRms, contextRms, freezeMotorDecoder);
          redCtrl.setFullBodyUnlock(unlock);
          redCtrl.setLabel(`RL2 G${gen}`);
        }
        const blueCtrl = world.getController('blue');
        if (blueCtrl instanceof RL2PolicyController && mode === 'champ_mirror') {
          blueCtrl.hotSwapWeights(params, proprioRms, contextRms, freezeMotorDecoder);
          blueCtrl.setFullBodyUnlock(unlock);
          blueCtrl.setLabel(`RL2 Mirror G${gen}`);
        }
      },
    );

    // Hot-swap Legacy ES Champion weights into live 3D viewport
    const unsubEsChamp = esTrainer.onChampionUpdated((weights, gen) => {
      const world = worldRef.current;
      const mode = watchModeRef.current;
      if (
        !world ||
        rlEngineRef.current !== 'es' ||
        mode === 'scripted_demo' ||
        activeReplayRef.current
      ) {
        return;
      }

      const unlock = esTrainer.getEffectiveFullBodyUnlock();
      const redCtrl = world.getController('red');
      if (redCtrl instanceof NeuralPolicyController) {
        redCtrl.setWeights(weights);
        redCtrl.setFullBodyUnlock(unlock);
        redCtrl.setLabel(`Red G${gen}`);
      }

      const blueCtrl = world.getController('blue');
      if (blueCtrl instanceof NeuralPolicyController) {
        blueCtrl.setFullBodyUnlock(unlock);
        if (mode === 'co_evo_live') {
          blueCtrl.setWeights(esTrainer.getBlueChampionWeights());
          blueCtrl.setLabel(`Blue G${gen}`);
        } else if (mode === 'champ_mirror') {
          blueCtrl.setWeights(weights);
          blueCtrl.setLabel(`Mirror G${gen}`);
        } else if (mode === 'champ_vs_prev') {
          blueCtrl.setWeights(esTrainer.getPreviousGenWeights());
          blueCtrl.setLabel(`Prev G${Math.max(0, gen - 1)}`);
        } else if (mode === 'champ_vs_hof' && gen % 2 === 0) {
          const entry = esTrainer.getRandomHoFEntry('red');
          if (entry) {
            blueCtrl.setWeights(entry.weights);
            blueCtrl.setLabel(`HoF G${entry.generation}`);
          }
        }
      }
    });

    return () => {
      unsubEsSnap();
      unsubEsChamp();
      unsubEsHighlight();
      unsubRl2Snap();
      unsubRl2Champ();
      unsubRl2Highlight();
      unsubRl2Milestone();
      esTrainer.dispose();
      rl2Trainer.dispose();
      trainerRef.current = null;
      rl2TrainerRef.current = null;
    };
  }, []);

  // Mount Rapier3D CombatWorld + Three.js CombatRenderer ONCE
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let cancelled = false;
    let scheduledHandle: { cancel: () => void } | null = null;
    let world: CombatWorld | null = null;
    let renderer: CombatRenderer | null = null;

    const boot = async () => {
      try {
        world = await CombatWorld.create({
          rulesetId: INITIAL_CONTROLS.rulesetId,
          arenaId: INITIAL_CONTROLS.arenaId,
          matchFormat: INITIAL_CONTROLS.matchFormat,
          friendlyFire: INITIAL_CONTROLS.friendlyFire,
          redLoadout: INITIAL_CONTROLS.redLoadout,
          blueLoadout: INITIAL_CONTROLS.blueLoadout,
          redMorphology: cloneMorphology(INITIAL_CONTROLS.redMorphology),
          blueMorphology: cloneMorphology(INITIAL_CONTROLS.blueMorphology),
          redConflictLevel: INITIAL_CONTROLS.redConflictLevel,
          blueConflictLevel: INITIAL_CONTROLS.blueConflictLevel,
          allowEscalation: INITIAL_CONTROLS.allowEscalation,
          fighters: buildShowcaseFighters(DEFAULT_SHOWCASE),
          jointStiffnessScale: INITIAL_CONTROLS.jointStiffness,
          disarmThreshold: INITIAL_CONTROLS.disarmThreshold,
          observationLatencyMs: INITIAL_CONTROLS.observationLatencyMs,
          physicsHz: 360,
          physicsProfile: 'visual_high',
        });
        if (cancelled) {
          world.dispose();
          return;
        }
        const autoStart =
          new URLSearchParams(window.location.search).get('autostart') === '1';
        if (autoStart) {
          showTitleScreenRef.current = false;
          setShowTitleScreen(false);
        }
        renderer = new CombatRenderer(container);
        renderer.setForceVectorsVisible(INITIAL_CONTROLS.forceVectors);
        renderer.setInjuryTintVisible(INITIAL_CONTROLS.limbInjuryTint);
        renderer.setVerboseCallouts(INITIAL_CONTROLS.verboseCallouts);
        renderer.setTitleOrbitMode(showTitleScreenRef.current);
        worldRef.current = world;
        rendererRef.current = renderer;
        setReady(true);
        document.body.dataset.state = showTitleScreenRef.current
          ? 'title'
          : 'playing';

        const stepDt = world.getFixedDt();
        let lastTime = performance.now();
        let accumulator = 0;
        let lastHudSync = 0;

        const tick = () => {
          if (cancelled || !world || !renderer) return;

          // Headless Turbo Mode: pause Three.js rendering & live arena physics completely
          // so parallel RL 2.0 Rollout & Learner Web Workers receive 100% CPU headroom.
          if (turboModeRef.current) {
            lastTime = performance.now();
            accumulator = 0;
            const timerId = window.setTimeout(tick, 220);
            scheduledHandle = { cancel: () => window.clearTimeout(timerId) };
            return;
          }

          const now = performance.now();
          const dtCap = renderer.isSoftwareGl ? 0.1 : 0.05;
          const rawDt = Math.min((now - lastTime) / 1000, dtCap);
          lastTime = now;

          if (!pausedRef.current) {
            const effectiveScale =
              timeScaleRef.current * renderer.getSlowMoMultiplier();
            accumulator += rawDt * effectiveScale;

            const maxSubsteps = renderer.isSoftwareGl ? 36 : 18;
            let steps = 0;
            while (accumulator >= stepDt && steps < maxSubsteps) {
              const events = world.stepPhysicsSubstep();
              if (events.length > 0) {
                renderer.ingestCombatEvents(events);
              }
              accumulator -= stepDt;
              steps++;
            }
            if (steps >= maxSubsteps) {
              accumulator = 0;
            }
          }

          const snap = world.getSnapshot();

          // Auto-pause at end of deterministic Highlight Replay clip
          const replay = activeReplayRef.current;
          if (
            replay &&
            !pausedRef.current &&
            snap.simTime >= replay.maxSimSeconds + 0.65
          ) {
            pausedRef.current = true;
            setPaused(true);
            if (recorderRef.current && recorderRef.current.state !== 'inactive') {
              recorderRef.current.stop();
              recorderRef.current = null;
              setIsRecordingClip(false);
            }
          }

          const projectedCallouts = renderer.renderFrame(
            snap,
            arenaIdRef.current,
            rawDt,
          );

          // Throttle React HUD reconciliation to ~10 Hz
          if (now - lastHudSync > 95) {
            lastHudSync = now;
            const ruleset = getRuleset(rulesetIdRef.current);
            const arena = getArena(arenaIdRef.current);
            setHud({
              simTime: snap.simTime,
              boutPhase: snap.boutPhase,
              boutBannerText: replay
                ? `REPLAY · ${replay.title.toUpperCase()}`
                : snap.boutBannerText,
              afterblowRemaining: snap.afterblowRemaining,
              postYieldRemaining: snap.postYieldRemaining,
              clinchDuration: snap.clinchDuration,
              roundNumber: snap.roundNumber,
              red: snap.red,
              blue: snap.blue,
              fighters: snap.fighters,
              matchFormat: snap.matchFormat ?? '1v1',
              friendlyFire: snap.friendlyFire,
              redLedger: snap.redLedger,
              blueLedger: snap.blueLedger,
              lastEvent:
                snap.recentEvents.length > 0
                  ? snap.recentEvents[snap.recentEvents.length - 1]
                  : null,
              rulesetShortName: getRulesetUiMeta(ruleset.id).shortLabel,
              arenaName: arena.name,
            });
            setCallouts(projectedCallouts);

            // Track ~8s rolling MET/power sparkline history per active fighter at 10Hz
            if (snap.simTime < lastEnergySimTimeRef.current - 0.2) {
              energyHistoryRef.current = {};
            }
            lastEnergySimTimeRef.current = snap.simTime;
            const activeFighters =
              snap.fighters && snap.fighters.length > 0
                ? snap.fighters
                : [snap.red, snap.blue];
            for (const f of activeFighters) {
              const bio = f.bioenergetics;
              const sample: EnergyHistorySample = {
                simTime: snap.simTime,
                met: bio?.instantMET ?? 1,
                ceilingMet: Math.max(1, (bio?.effectiveVo2Max ?? 48) / 3.5),
                metabolicWatts: bio?.metabolicWatts ?? (bio?.basalWatts ?? 90),
              };
              const prevList = energyHistoryRef.current[f.id] ?? [];
              prevList.push(sample);
              if (prevList.length > 80) {
                prevList.splice(0, prevList.length - 80);
              }
              energyHistoryRef.current[f.id] = prevList;
            }
            if (showEnergyOverlayRef.current) {
              const nextHistory: Record<string, EnergyHistorySample[]> = {};
              for (const f of activeFighters) {
                nextHistory[f.id] = [...(energyHistoryRef.current[f.id] ?? [])];
              }
              setEnergyHistory(nextHistory);
            }

            // Sample live RL 2.0 Neural Mind telemetry at 10Hz (zero 60Hz React overhead)
            const redCtrl = world.getController('red');
            const blueCtrl = world.getController('blue');
            if (redCtrl instanceof RL2PolicyController) {
              setMindSnapshot(redCtrl.getMindSnapshot());
            } else if (blueCtrl instanceof RL2PolicyController) {
              setMindSnapshot(blueCtrl.getMindSnapshot());
            } else {
              setMindSnapshot(null);
            }
          }

          scheduledHandle = renderer.scheduleNextFrame(tick);
        };

        scheduledHandle = renderer.scheduleNextFrame(tick);
      } catch (err) {
        if (!cancelled) {
          setInitError(
            err instanceof Error
              ? err.message
              : 'Failed to initialize physics engine.',
          );
        }
      }
    };

    void boot();

    return () => {
      cancelled = true;
      scheduledHandle?.cancel();
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        recorderRef.current.stop();
      }
      world?.dispose();
      renderer?.dispose();
      worldRef.current = null;
      rendererRef.current = null;
    };
  }, []);

  const clearEnergyHistory = useCallback(() => {
    energyHistoryRef.current = {};
    lastEnergySimTimeRef.current = 0;
    setEnergyHistory({});
  }, []);

  const handleResetBout = useCallback(() => {
    clearEnergyHistory();
    if (activeReplayRef.current) {
      const replay = activeReplayRef.current;
      worldRef.current?.reset(replay.episodeSeed, true);
      rendererRef.current?.resetVisualState();
      setCallouts([]);
      setPaused(false);
      return;
    }
    worldRef.current?.resetBout(true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, [clearEnergyHistory]);

  const handleSelectShowcase = useCallback(
    (preset: ShowcasePreset) => {
      const world = worldRef.current;
      if (!world) return;
      stopClipRecording();
      setActiveReplay(null);
      activeReplayRef.current = null;
      if (turboModeRef.current) {
        setTurboMode(false);
        turboModeRef.current = false;
      }
      setShowOnboardingHint(false);
      setActiveShowcaseId(preset.id);
      deployedProfilesRef.current = {};
      setDeployedSlots({});
      setWatchMode('scripted_demo');
      watchModeRef.current = 'scripted_demo';

      const fighters = buildShowcaseFighters(preset);
      const redMorph = cloneMorphology(preset.redMorphology);
      const blueMorph = cloneMorphology(preset.blueMorphology);

      world.setAutoResetOnBoutEnd(true);
      world.reconfigure(
        {
          matchFormat: preset.matchFormat,
          rulesetId: preset.rulesetId,
          arenaId: preset.arenaId,
          friendlyFire: preset.friendlyFire,
          allowEscalation: preset.allowEscalation,
          redLoadout: preset.redLoadout,
          blueLoadout: preset.blueLoadout,
          redMorphology: redMorph,
          blueMorphology: blueMorph,
          redConflictLevel: preset.redConflictLevel,
          blueConflictLevel: preset.blueConflictLevel,
          fighters,
        },
        true,
      );

      const cfg = world.getConfig();
      for (let i = 0; i < fighters.length; i++) {
        const spec = fighters[i];
        if (spec.id === 'red') {
          world.setController(
            'red',
            new ManualTestRigController(
              new ScriptedFighterController(cfg.seed + 101),
              controls.redManualOnly,
            ),
          );
        } else {
          world.setController(
            spec.id,
            new ScriptedFighterController(cfg.seed + 202 + i * 73),
          );
        }
      }

      world.resetBout(true);
      rendererRef.current?.resetVisualState();
      clearEnergyHistory();
      setCallouts([]);
      pausedRef.current = false;
      setPaused(false);

      arenaIdRef.current = preset.arenaId;
      rulesetIdRef.current = preset.rulesetId;
      const nextEnv = {
        rulesetId: preset.rulesetId,
        arenaId: preset.arenaId,
        redLoadout: preset.redLoadout,
        blueLoadout: preset.blueLoadout,
        redMorphology: redMorph,
        blueMorphology: blueMorph,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);

      setControls((prev) => ({
        ...prev,
        matchFormat: preset.matchFormat,
        rulesetId: preset.rulesetId,
        arenaId: preset.arenaId,
        friendlyFire: preset.friendlyFire,
        allowEscalation: preset.allowEscalation,
        redLoadout: preset.redLoadout,
        blueLoadout: preset.blueLoadout,
        redMorphology: redMorph,
        blueMorphology: blueMorph,
        redConflictLevel: preset.redConflictLevel,
        blueConflictLevel: preset.blueConflictLevel,
      }));
    },
    [clearEnergyHistory, controls.redManualOnly, stopClipRecording],
  );

  const handleEnterArena = useCallback(() => {
    showTitleScreenRef.current = false;
    setShowTitleScreen(false);
    setActiveDrawer('none');
    setShowcasesOpen(false);
    setPaused(false);
  }, []);

  const handleOpenAiLabFromTitle = useCallback(() => {
    showTitleScreenRef.current = false;
    setShowTitleScreen(false);
    setShowOnboardingHint(false);
    setShowcasesOpen(false);
    setActiveDrawer('ai_lab');
  }, []);

  const handleOpenCastFromTitle = useCallback(() => {
    showTitleScreenRef.current = false;
    setShowTitleScreen(false);
    setShowOnboardingHint(false);
    setShowcasesOpen(false);
    setActiveDrawer('cast_replays');
  }, []);

  const handleQuickLaunchFromTitle = useCallback(
    (preset: ShowcasePreset) => {
      showTitleScreenRef.current = false;
      setShowTitleScreen(false);
      setActiveDrawer('none');
      setShowcasesOpen(false);
      handleSelectShowcase(preset);
    },
    [handleSelectShowcase],
  );

  const handleReturnToTitle = useCallback(() => {
    setActiveDrawer('none');
    setShowcasesOpen(false);
    setBroadcastMode(false);
    setBroadcastHintVisible(false);
    showTitleScreenRef.current = true;
    setShowTitleScreen(true);
    setPaused(false);
  }, []);

  const handleToggleEnergyOverlay = useCallback(() => {
    setShowEnergyOverlay((prev) => {
      const next = !prev;
      showEnergyOverlayRef.current = next;
      if (next) {
        const seeded: Record<string, EnergyHistorySample[]> = {};
        for (const [id, list] of Object.entries(energyHistoryRef.current)) {
          seeded[id] = [...list];
        }
        setEnergyHistory(seeded);
      }
      return next;
    });
  }, []);

  const handleCycleSpeed = useCallback(() => {
    setControls((prev) => {
      const nextScale =
        prev.timeScale >= 0.9 ? 0.5 : prev.timeScale >= 0.4 ? 0.25 : 1.0;
      return { ...prev, timeScale: nextScale };
    });
  }, []);

  const handleSelectModeTab = useCallback(
    (tab: 'arena' | 'ai_lab' | 'cast_replays') => {
      setShowOnboardingHint(false);
      if (tab === 'arena') {
        setActiveDrawer('none');
      } else {
        setShowcasesOpen(false);
        setActiveDrawer((cur) => (cur === tab ? 'none' : tab));
      }
    },
    [],
  );

  const handleToggleDrawer = useCallback((drawer: ActiveDrawer) => {
    setShowOnboardingHint(false);
    setShowcasesOpen(false);
    setActiveDrawer((cur) => (cur === drawer ? 'none' : drawer));
  }, []);

  const handleChangeRuleset = useCallback((id: RulesetId) => {
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    const r = getRuleset(id);
    setControls((prev) => {
      const nextArena = r.defaultArena;
      const nextRed = r.forceUnarmed ? 'unarmed' : r.defaultLoadout;
      const nextBlue = r.forceUnarmed ? 'unarmed' : r.defaultLoadout;
      worldRef.current?.setAutoResetOnBoutEnd(true);
      worldRef.current?.reconfigure(
        {
          rulesetId: id,
          arenaId: nextArena,
          redLoadout: nextRed,
          blueLoadout: nextBlue,
        },
        true,
      );
      trainerRef.current?.updateSimEnv({
        rulesetId: id,
        arenaId: nextArena,
        redLoadout: nextRed,
        blueLoadout: nextBlue,
      });
      rl2TrainerRef.current?.updateSimEnv({
        rulesetId: id,
        arenaId: nextArena,
        redLoadout: nextRed,
        blueLoadout: nextBlue,
        redMorphology: prev.redMorphology,
        blueMorphology: prev.blueMorphology,
      });
      rendererRef.current?.resetVisualState();
      return {
        ...prev,
        rulesetId: id,
        arenaId: nextArena,
        redLoadout: nextRed,
        blueLoadout: nextBlue,
      };
    });
  }, []);

  const handleChangeArena = useCallback((id: ArenaId) => {
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      const nextEnv = {
        rulesetId: prev.rulesetId,
        arenaId: id,
        redLoadout: prev.redLoadout,
        blueLoadout: prev.blueLoadout,
        redMorphology: prev.redMorphology,
        blueMorphology: prev.blueMorphology,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);
      return { ...prev, arenaId: id };
    });
    worldRef.current?.reconfigure({ arenaId: id }, true);
    rendererRef.current?.resetVisualState();
  }, []);

  const handleChangeMatchFormat = useCallback((fmt: MatchFormat) => {
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      worldRef.current?.reconfigure(
        {
          matchFormat: fmt,
          friendlyFire: prev.friendlyFire,
        },
        true,
      );
      return { ...prev, matchFormat: fmt };
    });
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleToggleFriendlyFire = useCallback(() => {
    setControls((prev) => {
      const next = !prev.friendlyFire;
      worldRef.current?.reconfigure({ friendlyFire: next }, false);
      return { ...prev, friendlyFire: next };
    });
  }, []);

  const handleChangeRedLoadout = useCallback((id: WeaponPresetId) => {
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      const nextEnv = {
        rulesetId: prev.rulesetId,
        arenaId: prev.arenaId,
        redLoadout: id,
        blueLoadout: prev.blueLoadout,
        redMorphology: prev.redMorphology,
        blueMorphology: prev.blueMorphology,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);
      return { ...prev, redLoadout: id };
    });
    worldRef.current?.reconfigure({ redLoadout: id }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleChangeBlueLoadout = useCallback((id: WeaponPresetId) => {
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      const nextEnv = {
        rulesetId: prev.rulesetId,
        arenaId: prev.arenaId,
        redLoadout: prev.redLoadout,
        blueLoadout: id,
        redMorphology: prev.redMorphology,
        blueMorphology: prev.blueMorphology,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);
      return { ...prev, blueLoadout: id };
    });
    worldRef.current?.reconfigure({ blueLoadout: id }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleChangeRedMorphology = useCallback((profile: MorphologyProfile) => {
    const cloned = cloneMorphology(profile);
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      const nextEnv = {
        rulesetId: prev.rulesetId,
        arenaId: prev.arenaId,
        redLoadout: prev.redLoadout,
        blueLoadout: prev.blueLoadout,
        redMorphology: cloned,
        blueMorphology: prev.blueMorphology,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);
      return { ...prev, redMorphology: cloned };
    });
    worldRef.current?.reconfigure({ redMorphology: cloned }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleChangeBlueMorphology = useCallback((profile: MorphologyProfile) => {
    const cloned = cloneMorphology(profile);
    setActiveShowcaseId(null);
    setActiveReplay(null);
    activeReplayRef.current = null;
    worldRef.current?.setAutoResetOnBoutEnd(true);
    setControls((prev) => {
      const nextEnv = {
        rulesetId: prev.rulesetId,
        arenaId: prev.arenaId,
        redLoadout: prev.redLoadout,
        blueLoadout: prev.blueLoadout,
        redMorphology: prev.redMorphology,
        blueMorphology: cloned,
      };
      trainerRef.current?.updateSimEnv(nextEnv);
      rl2TrainerRef.current?.updateSimEnv(nextEnv);
      return { ...prev, blueMorphology: cloned };
    });
    worldRef.current?.reconfigure({ blueMorphology: cloned }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleChangeRedConflictLevel = useCallback((level: ConflictLevelSelection) => {
    setActiveShowcaseId(null);
    setControls((prev) => ({ ...prev, redConflictLevel: level }));
    worldRef.current?.reconfigure({ redConflictLevel: level }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleChangeBlueConflictLevel = useCallback((level: ConflictLevelSelection) => {
    setActiveShowcaseId(null);
    setControls((prev) => ({ ...prev, blueConflictLevel: level }));
    worldRef.current?.reconfigure({ blueConflictLevel: level }, true);
    rendererRef.current?.resetVisualState();
    setCallouts([]);
  }, []);

  const handleToggleAllowEscalation = useCallback(() => {
    setControls((prev) => {
      const next = !prev.allowEscalation;
      worldRef.current?.updateRuntimeParams({ allowEscalation: next });
      return { ...prev, allowEscalation: next };
    });
  }, []);

  const handleChangeTimeScale = useCallback((val: number) => {
    setControls((prev) => ({ ...prev, timeScale: val }));
  }, []);

  const handleChangeJointStiffness = useCallback((val: number) => {
    setControls((prev) => ({ ...prev, jointStiffness: val }));
    worldRef.current?.updateRuntimeParams({ jointStiffnessScale: val });
  }, []);

  const handleChangeDisarmThreshold = useCallback((val: number) => {
    setControls((prev) => ({ ...prev, disarmThreshold: val }));
    worldRef.current?.updateRuntimeParams({ disarmThreshold: val });
  }, []);

  const handleChangeObservationLatency = useCallback((val: number) => {
    setControls((prev) => ({ ...prev, observationLatencyMs: val }));
    worldRef.current?.updateRuntimeParams({ observationLatencyMs: val });
  }, []);

  const handleToggleDebugOverlay = useCallback(() => {
    setControls((prev) => {
      const next = !prev.debugOverlay;
      rendererRef.current?.setDebugOverlay(next);
      return { ...prev, debugOverlay: next };
    });
  }, []);

  const handleToggleForceVectors = useCallback(() => {
    setControls((prev) => {
      const next = !prev.forceVectors;
      rendererRef.current?.setForceVectorsVisible(next);
      return { ...prev, forceVectors: next };
    });
  }, []);

  const handleToggleBladeTrails = useCallback(() => {
    setControls((prev) => {
      const next = !prev.bladeTrails;
      rendererRef.current?.setBladeTrailsVisible(next);
      return { ...prev, bladeTrails: next };
    });
  }, []);

  const handleToggleFloatingTelemetry = useCallback(() => {
    setControls((prev) => ({ ...prev, floatingTelemetry: !prev.floatingTelemetry }));
  }, []);

  const handleToggleVerboseCallouts = useCallback(() => {
    setControls((prev) => {
      const next = !prev.verboseCallouts;
      rendererRef.current?.setVerboseCallouts(next);
      return { ...prev, verboseCallouts: next };
    });
  }, []);

  const handleToggleHudBanners = useCallback(() => {
    setControls((prev) => ({ ...prev, showHudBanners: !prev.showHudBanners }));
  }, []);

  const handleToggleLimbInjuryTint = useCallback(() => {
    setControls((prev) => {
      const next = !prev.limbInjuryTint;
      rendererRef.current?.setInjuryTintVisible(next);
      return { ...prev, limbInjuryTint: next };
    });
  }, []);

  const handleToggleBroadcastMode = useCallback(() => {
    setBroadcastMode((prev) => {
      const next = !prev;
      setBroadcastHintVisible(next);
      if (next) {
        setActiveDrawer('none');
        setShowcasesOpen(false);
        rendererRef.current?.setDebugOverlay(false);
        rendererRef.current?.setForceVectorsVisible(false);
      } else {
        setControls((cur) => {
          rendererRef.current?.setDebugOverlay(cur.debugOverlay);
          rendererRef.current?.setForceVectorsVisible(cur.forceVectors);
          return cur;
        });
      }
      return next;
    });
  }, []);

  const handleChangeCameraMode = useCallback((mode: CameraMode) => {
    setControls((prev) => ({ ...prev, cameraMode: mode }));
    rendererRef.current?.setCameraMode(mode);
  }, []);

  const handleToggleRedManualOnly = useCallback(() => {
    setControls((prev) => {
      const next = !prev.redManualOnly;
      worldRef.current?.setManualOnlyMode('red', next);
      return { ...prev, redManualOnly: next };
    });
  }, []);

  const handleTriggerManeuver = useCallback((maneuver: ManualManeuverId) => {
    setPaused(false);
    worldRef.current?.triggerManualManeuver('red', maneuver);
  }, []);

  const handleToggleMute = useCallback(() => {
    setMuted((prev) => {
      const next = !prev;
      rendererRef.current?.setMuted(next);
      return next;
    });
  }, []);

  // Micro-RL & RL 2.0 Training Panel callbacks
  const handleChangeRlEngine = useCallback(
    (nextEngine: RLEngineKind) => {
      if (nextEngine === rlEngineRef.current) return;
      // Pause inactive trainer cleanly
      if (nextEngine === 'rl2') {
        trainerRef.current?.pause();
      } else {
        rl2TrainerRef.current?.pause();
      }
      setRlEngine(nextEngine);
      rlEngineRef.current = nextEngine;
      if (watchModeRef.current !== 'scripted_demo' && !activeReplayRef.current) {
        applyWatchModeToWorld(watchModeRef.current, true, nextEngine);
      }
    },
    [applyWatchModeToWorld],
  );

  const handleChangeWatchMode = useCallback(
    (mode: WatchLiveMode) => {
      stopClipRecording();
      setActiveReplay(null);
      activeReplayRef.current = null;
      setWatchMode(mode);
      watchModeRef.current = mode;
      applyWatchModeToWorld(mode, true);
    },
    [applyWatchModeToWorld, stopClipRecording],
  );

  const handleStartTraining = useCallback(() => {
    stopClipRecording();
    setActiveReplay(null);
    activeReplayRef.current = null;
    const engine = rlEngineRef.current;
    if (watchModeRef.current === 'scripted_demo') {
      const nextMode: WatchLiveMode =
        engine === 'es' && esSnap.config.coEvolutionEnabled
          ? 'co_evo_live'
          : 'champ_vs_scripted';
      setWatchMode(nextMode);
      watchModeRef.current = nextMode;
      applyWatchModeToWorld(nextMode, true, engine);
    }
    if (engine === 'rl2') {
      trainerRef.current?.pause();
      rl2TrainerRef.current?.start();
    } else {
      rl2TrainerRef.current?.pause();
      trainerRef.current?.start();
    }
  }, [applyWatchModeToWorld, stopClipRecording, esSnap.config.coEvolutionEnabled]);

  const handlePauseTraining = useCallback(() => {
    if (rlEngineRef.current === 'rl2') {
      rl2TrainerRef.current?.pause();
    } else {
      trainerRef.current?.pause();
    }
  }, []);

  const handleResetBrain = useCallback(() => {
    if (rlEngineRef.current === 'rl2') {
      rl2TrainerRef.current?.resetBrain();
    } else {
      trainerRef.current?.resetBrain();
    }
    if (watchModeRef.current !== 'scripted_demo' && !activeReplayRef.current) {
      applyWatchModeToWorld(watchModeRef.current, true);
    }
  }, [applyWatchModeToWorld]);

  const handleSaveSession = useCallback(async () => {
    if (rlEngineRef.current === 'rl2') {
      await rl2TrainerRef.current?.saveSessionNow();
    } else {
      await trainerRef.current?.saveSessionNow();
    }
  }, []);

  const handleResumeSavedSession = useCallback(
    (session: StoredSessionRecord) => {
      const targetEngine: RLEngineKind =
        session.engine === 'rl2' && session.rl2State ? 'rl2' : 'es';
      setRlEngine(targetEngine);
      rlEngineRef.current = targetEngine;
      if (targetEngine === 'rl2') {
        trainerRef.current?.pause();
        rl2TrainerRef.current?.restoreSession(session);
      } else {
        rl2TrainerRef.current?.pause();
        trainerRef.current?.restoreSession(session);
      }
      setSavedSession(null);

      // Sync 3D viewport simEnv to the resumed session
      const env = session.config.simEnv;
      const redMorph = cloneMorphology(env.redMorphology ?? DEFAULT_MORPHOLOGY);
      const blueMorph = cloneMorphology(env.blueMorphology ?? DEFAULT_MORPHOLOGY);
      setControls((prev) => ({
        ...prev,
        rulesetId: env.rulesetId,
        arenaId: env.arenaId,
        redLoadout: env.redLoadout,
        blueLoadout: env.blueLoadout,
        redMorphology: redMorph,
        blueMorphology: blueMorph,
      }));
      arenaIdRef.current = env.arenaId;
      rulesetIdRef.current = env.rulesetId;
      worldRef.current?.reconfigure(
        {
          rulesetId: env.rulesetId,
          arenaId: env.arenaId,
          redLoadout: env.redLoadout,
          blueLoadout: env.blueLoadout,
          redMorphology: redMorph,
          blueMorphology: blueMorph,
        },
        true,
      );

      const targetWatchMode: WatchLiveMode =
        targetEngine === 'es' && session.config.coEvolutionEnabled
          ? 'co_evo_live'
          : 'champ_vs_scripted';
      setWatchMode(targetWatchMode);
      watchModeRef.current = targetWatchMode;
      applyWatchModeToWorld(targetWatchMode, true, targetEngine);
    },
    [applyWatchModeToWorld],
  );

  const handleUpdateTrainerConfig = useCallback(
    (partial: Partial<TrainerConfig>) => {
      trainerRef.current?.updateConfig(partial);
      if (
        partial.coEvolutionEnabled === true &&
        watchModeRef.current === 'champ_vs_scripted'
      ) {
        setWatchMode('co_evo_live');
        watchModeRef.current = 'co_evo_live';
        if (!activeReplayRef.current) {
          applyWatchModeToWorld('co_evo_live', true);
        }
      }
    },
    [applyWatchModeToWorld],
  );

  const handleUpdateDPPOConfig = useCallback((partial: Partial<DPPOConfig>) => {
    rl2TrainerRef.current?.updateConfig(partial);
  }, []);

  const handleToggleTurboMode = useCallback(() => {
    setTurboMode((prev) => {
      const next = !prev;
      turboModeRef.current = next;
      return next;
    });
  }, []);

  const handleSelectKickstartTeacher = useCallback(
    (profile: CharacterProfile | null) => {
      if (!profile) {
        rl2TrainerRef.current?.setKickstartTeacher(null, null, null);
        return;
      }
      rl2TrainerRef.current?.setKickstartTeacher(
        profile.id,
        profile.name,
        profile.policyJSON ?? null,
      );
    },
    [],
  );

  // Persistent Character Cast Roster & Multi-Slot Arena Deployment
  const handleSaveCurrentChampionToCast = useCallback(
    async (name: string, tier: SkillTier) => {
      const trainer = rl2TrainerRef.current;
      if (!trainer) return;
      const snap = trainer.getSnapshot();
      const policyJSON = trainer.buildBestPolicyJSON(name);
      const profile: CharacterProfile = {
        id: `char-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
        name: name.trim() || `Champion G${snap.generation}`,
        title: `${tier} · Gen ${snap.generation}`,
        morphology: cloneMorphology(controls.redMorphology),
        loadout: controls.redLoadout,
        conflictLevel: controls.redConflictLevel,
        allowEscalation: controls.allowEscalation,
        skillTier: tier,
        iterationsTrained: snap.generation,
        elo: snap.championElo,
        policyJSON,
        createdAt: Date.now(),
      };
      await aegisDB.saveCharacter(profile);
      setCharacters((prev) =>
        [profile, ...prev.filter((c) => c.id !== profile.id)].sort(
          (a, b) => b.elo - a.elo || b.createdAt - a.createdAt,
        ),
      );
    },
    [
      controls.redMorphology,
      controls.redLoadout,
      controls.redConflictLevel,
      controls.allowEscalation,
    ],
  );

  const handleRenameCharacter = useCallback(
    async (id: string, newName: string) => {
      const existing = characters.find((c) => c.id === id);
      if (!existing) return;
      const updated: CharacterProfile = { ...existing, name: newName };
      await aegisDB.saveCharacter(updated);
      setCharacters((prev) =>
        prev.map((c) => (c.id === id ? updated : c)),
      );
      setDeployedSlots((prev) => {
        const next = { ...prev };
        for (const k of Object.keys(next) as ArenaDeploySlot[]) {
          if (next[k]?.id === id) {
            next[k] = { ...next[k]!, name: newName };
          }
        }
        return next;
      });
    },
    [characters],
  );

  const handleDuplicateCharacter = useCallback(
    async (profile: CharacterProfile) => {
      const copy: CharacterProfile = {
        ...profile,
        id: `char-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
        name: `${profile.name} Copy`,
        morphology: cloneMorphology(profile.morphology),
        createdAt: Date.now(),
      };
      await aegisDB.saveCharacter(copy);
      setCharacters((prev) =>
        [copy, ...prev].sort((a, b) => b.elo - a.elo || b.createdAt - a.createdAt),
      );
    },
    [],
  );

  const handleDeleteCharacter = useCallback(async (id: string) => {
    await aegisDB.deleteCharacter(id);
    setCharacters((prev) => prev.filter((c) => c.id !== id));
    if (rl2TrainerRef.current?.getSnapshot().rl2.dppoConfig.distillTeacherId === id) {
      rl2TrainerRef.current.setKickstartTeacher(null, null, null);
    }
  }, []);

  const handleImportCharacterJSON = useCallback(async (jsonText: string) => {
    const parsed = JSON.parse(jsonText) as Partial<CharacterProfile>;
    if (!parsed.name || !parsed.loadout || !parsed.morphology) {
      throw new Error('JSON must be a valid CharacterProfile with name, loadout, and morphology.');
    }
    const imported: CharacterProfile = {
      id: `char-import-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      name: String(parsed.name),
      title: parsed.title ?? 'Imported Character',
      morphology: cloneMorphology(parsed.morphology),
      loadout: parsed.loadout,
      conflictLevel: parsed.conflictLevel ?? 'lethal',
      allowEscalation: parsed.allowEscalation ?? true,
      skillTier: parsed.skillTier ?? 'Adept',
      iterationsTrained: parsed.iterationsTrained ?? 0,
      elo: parsed.elo ?? 1050,
      policyJSON:
        parsed.policyJSON ??
        new RL2ActorCritic(DEFAULT_RL2_ARCH, Date.now() & 0xffff).toJSON(
          new RunningMeanStd(DEFAULT_RL2_ARCH.proprioDim),
          new RunningMeanStd(DEFAULT_RL2_ARCH.contextDim),
        ),
      createdAt: Date.now(),
    };
    await aegisDB.saveCharacter(imported);
    setCharacters((prev) =>
      [imported, ...prev].sort((a, b) => b.elo - a.elo || b.createdAt - a.createdAt),
    );
  }, []);

  const handleImportBakedCast = useCallback(async () => {
    const res = await importPrebuiltBrainsIntoCast(aegisDB);
    const updated = await aegisDB.listCharacters();
    setCharacters(updated);
    return res;
  }, []);

  const applyDeployedCastToWorld = useCallback(
    (
      nextProfiles: Partial<Record<ArenaDeploySlot, CharacterProfile>>,
      arenaOverride?: ArenaId,
    ) => {
      const world = worldRef.current;
      if (!world) return;
      stopClipRecording();
      setActiveReplay(null);
      activeReplayRef.current = null;
      if (turboModeRef.current) {
        setTurboMode(false);
        turboModeRef.current = false;
      }

      const fmt: MatchFormat = nextProfiles.blue_3
        ? '1v3'
        : nextProfiles.blue_2
          ? '1v2'
          : '1v1';

      const slotList: ArenaDeploySlot[] =
        fmt === '1v3'
          ? ['red', 'blue', 'blue_2', 'blue_3']
          : fmt === '1v2'
            ? ['red', 'blue', 'blue_2']
            : ['red', 'blue'];

      const fighters: FighterSpawnSpec[] = slotList.map((slot) => {
        const prof = nextProfiles[slot];
        const team: 'red' | 'blue' = slot === 'red' ? 'red' : 'blue';
        if (prof) {
          return {
            id: slot,
            name: `${prof.name} (${prof.skillTier})`,
            team,
            loadout: prof.loadout,
            morphology: cloneMorphology(prof.morphology),
            conflictLevel: prof.conflictLevel,
            allowEscalation: prof.allowEscalation,
          };
        }
        return {
          id: slot,
          name:
            slot === 'red'
              ? 'Red Fighter'
              : slot === 'blue'
                ? 'Blue Fighter'
                : `Blue #${slot.slice(-1)}`,
          team,
          loadout: slot === 'red' ? controls.redLoadout : controls.blueLoadout,
          morphology: cloneMorphology(
            slot === 'red' ? controls.redMorphology : controls.blueMorphology,
          ),
          conflictLevel:
            slot === 'red' ? controls.redConflictLevel : controls.blueConflictLevel,
          allowEscalation: controls.allowEscalation,
        };
      });

      const targetArena = arenaOverride ?? controls.arenaId;
      world.setAutoResetOnBoutEnd(true);
      world.reconfigure(
        {
          matchFormat: fmt,
          friendlyFire: true,
          arenaId: targetArena,
          fighters,
          ...(nextProfiles.red
            ? {
                redLoadout: nextProfiles.red.loadout,
                redMorphology: cloneMorphology(nextProfiles.red.morphology),
                redConflictLevel: nextProfiles.red.conflictLevel,
              }
            : {}),
          ...(nextProfiles.blue
            ? {
                blueLoadout: nextProfiles.blue.loadout,
                blueMorphology: cloneMorphology(nextProfiles.blue.morphology),
                blueConflictLevel: nextProfiles.blue.conflictLevel,
              }
            : {}),
        },
        true,
      );

      // Attach each deployed character's trained RL 2.0 policy controller to its exact FighterId slot
      for (const slot of slotList) {
        const prof = nextProfiles[slot];
        if (prof?.policyJSON) {
          const ctrl = RL2PolicyController.fromJSON(prof.policyJSON, {
            name: prof.name,
            label: `${prof.name} (${prof.skillTier})`,
            fullBodyUnlock: 1.0,
            stochastic: false,
          });
          world.setController(slot, ctrl);
        } else {
          world.setController(
            slot,
            new ScriptedFighterController(
              (slot === 'red' ? 101 : slot === 'blue' ? 202 : slot === 'blue_2' ? 303 : 404),
            ),
          );
        }
      }

      world.resetBout(true);
      rendererRef.current?.resetVisualState();
      setCallouts([]);

      const nextSlotInfo: Partial<Record<ArenaDeploySlot, DeployedSlotInfo>> = {};
      for (const slot of slotList) {
        const p = nextProfiles[slot];
        if (p) {
          nextSlotInfo[slot] = { id: p.id, name: p.name, skillTier: p.skillTier };
        }
      }
      deployedProfilesRef.current = { ...nextProfiles };
      setDeployedSlots(nextSlotInfo);
      arenaIdRef.current = targetArena;
      setControls((prev) => ({
        ...prev,
        matchFormat: fmt,
        arenaId: targetArena,
        friendlyFire: true,
        ...(nextProfiles.red
          ? {
              redLoadout: nextProfiles.red.loadout,
              redMorphology: cloneMorphology(nextProfiles.red.morphology),
              redConflictLevel: nextProfiles.red.conflictLevel,
            }
          : {}),
        ...(nextProfiles.blue
          ? {
              blueLoadout: nextProfiles.blue.loadout,
              blueMorphology: cloneMorphology(nextProfiles.blue.morphology),
              blueConflictLevel: nextProfiles.blue.conflictLevel,
            }
          : {}),
      }));
    },
    [
      controls.arenaId,
      controls.redLoadout,
      controls.blueLoadout,
      controls.redMorphology,
      controls.blueMorphology,
      controls.redConflictLevel,
      controls.blueConflictLevel,
      controls.allowEscalation,
      stopClipRecording,
    ],
  );

  const handleDeployCharacterToSlot = useCallback(
    (profile: CharacterProfile, slot: ArenaDeploySlot) => {
      const next: Partial<Record<ArenaDeploySlot, CharacterProfile>> = {
        ...deployedProfilesRef.current,
        [slot]: profile,
      };
      applyDeployedCastToWorld(next);
    },
    [applyDeployedCastToWorld],
  );

  const handleDeployPreset1v3 = useCallback(() => {
    if (characters.length === 0) return;
    const gm =
      characters.find((c) => c.skillTier === 'Grandmaster') ?? characters[0];
    const challengers = characters.filter((c) => c.id !== gm.id);
    const nov1 =
      challengers.find((c) => c.skillTier === 'Novice') ?? challengers[0] ?? gm;
    const nov2 =
      challengers.find((c) => c.id !== nov1.id && c.skillTier === 'Novice') ??
      challengers[1] ??
      nov1;
    const nov3 =
      challengers.find((c) => c.id !== nov1.id && c.id !== nov2.id) ??
      challengers[2] ??
      nov2;
    applyDeployedCastToWorld(
      {
        red: gm,
        blue: nov1,
        blue_2: nov2,
        blue_3: nov3,
      },
      'courtyard_ambush',
    );
  }, [characters, applyDeployedCastToWorld]);

  const handleExportJSON = useCallback(() => {
    const engine = rlEngineRef.current;
    const json =
      engine === 'rl2'
        ? rl2TrainerRef.current?.exportChampionJSON()
        : trainerRef.current?.exportChampionJSON();
    if (!json) return;
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `aegis-${engine}-champion-gen${activeTrainerSnap.generation}-elo${activeTrainerSnap.championElo}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [activeTrainerSnap.generation, activeTrainerSnap.championElo]);

  const handleImportJSON = useCallback(
    (jsonText: string) => {
      const parsed = JSON.parse(jsonText) as { engine?: string; version?: number };
      const targetEngine: RLEngineKind =
        parsed.engine === 'rl2' || parsed.version === 2 ? 'rl2' : 'es';
      setRlEngine(targetEngine);
      rlEngineRef.current = targetEngine;
      if (targetEngine === 'rl2') {
        rl2TrainerRef.current?.importChampionJSON(jsonText);
      } else {
        trainerRef.current?.importChampionJSON(jsonText);
      }
      if (watchModeRef.current === 'scripted_demo') {
        setWatchMode('champ_vs_scripted');
        watchModeRef.current = 'champ_vs_scripted';
        applyWatchModeToWorld('champ_vs_scripted', true, targetEngine);
      } else {
        applyWatchModeToWorld(watchModeRef.current, true, targetEngine);
      }
    },
    [applyWatchModeToWorld],
  );

  const handleRunProbe = useCallback(() => {
    if (rlEngineRef.current === 'rl2') {
      void rl2TrainerRef.current?.runProbeTest();
    } else {
      void trainerRef.current?.runProbeTest();
    }
  }, []);

  const handleRunStressTest = useCallback(() => {
    if (rlEngineRef.current === 'rl2') {
      void rl2TrainerRef.current?.runPerturbationStressTest();
    } else {
      void trainerRef.current?.runPerturbationStressTest();
    }
  }, []);

  // Fighter Library & Round-Robin Tournament callbacks
  const handleSaveChampionToLibrary = useCallback(
    async (name: string, side: 'red' | 'blue') => {
      const saved =
        rlEngineRef.current === 'rl2'
          ? await rl2TrainerRef.current?.saveChampionToLibrary(name, side)
          : await trainerRef.current?.saveChampionToLibrary(name, side);
      if (!saved) return;
      setSavedFighters((prev) =>
        [saved, ...prev.filter((f) => f.id !== saved.id)].sort(
          (a, b) => b.elo - a.elo || b.createdAt - a.createdAt,
        ),
      );
    },
    [],
  );

  const handleLoadFighterFromLibrary = useCallback(
    (fighter: StoredFighterRecord, side: 'red' | 'blue') => {
      stopClipRecording();
      setActiveReplay(null);
      activeReplayRef.current = null;

      const isRL2 = fighter.engine === 'rl2' && Boolean(fighter.rl2Policy);
      const targetEngine: RLEngineKind = isRL2 ? 'rl2' : 'es';
      setRlEngine(targetEngine);
      rlEngineRef.current = targetEngine;

      if (isRL2) {
        rl2TrainerRef.current?.loadFighterRecord(fighter);
      } else {
        trainerRef.current?.loadFighterRecord(fighter, side);
      }

      const loadedMorph = fighter.morphology ?? fighter.rl2Policy?.metadata?.morphology;
      if (side === 'red') {
        const nextRedMorph = loadedMorph ? cloneMorphology(loadedMorph) : undefined;
        setControls((prev) => ({
          ...prev,
          redLoadout: fighter.loadout,
          ...(nextRedMorph ? { redMorphology: nextRedMorph } : {}),
        }));
        worldRef.current?.reconfigure(
          {
            redLoadout: fighter.loadout,
            ...(nextRedMorph ? { redMorphology: nextRedMorph } : {}),
          },
          true,
        );
        const curEnv = activeTrainerSnap.config.simEnv;
        const nextEnv = {
          ...curEnv,
          redLoadout: fighter.loadout,
          ...(nextRedMorph ? { redMorphology: nextRedMorph } : {}),
        };
        trainerRef.current?.updateSimEnv(nextEnv);
        rl2TrainerRef.current?.updateSimEnv(nextEnv);
      } else {
        const nextBlueMorph = loadedMorph ? cloneMorphology(loadedMorph) : undefined;
        setControls((prev) => ({
          ...prev,
          blueLoadout: fighter.loadout,
          ...(nextBlueMorph ? { blueMorphology: nextBlueMorph } : {}),
        }));
        worldRef.current?.reconfigure(
          {
            blueLoadout: fighter.loadout,
            ...(nextBlueMorph ? { blueMorphology: nextBlueMorph } : {}),
          },
          true,
        );
        const curEnv = activeTrainerSnap.config.simEnv;
        const nextEnv = {
          ...curEnv,
          blueLoadout: fighter.loadout,
          ...(nextBlueMorph ? { blueMorphology: nextBlueMorph } : {}),
        };
        trainerRef.current?.updateSimEnv(nextEnv);
        rl2TrainerRef.current?.updateSimEnv(nextEnv);
      }

      const mode: WatchLiveMode =
        side === 'blue' ? 'co_evo_live' : 'champ_vs_scripted';
      setWatchMode(mode);
      watchModeRef.current = mode;
      applyWatchModeToWorld(mode, true, targetEngine);
    },
    [activeTrainerSnap.config.simEnv, applyWatchModeToWorld, stopClipRecording],
  );

  const handleDeleteFighterFromLibrary = useCallback(async (id: string) => {
    await aegisDB.deleteFighter(id);
    setSavedFighters((prev) => prev.filter((f) => f.id !== id));
  }, []);

  const handleRunTournament = useCallback(
    async (entrants: TournamentEntrant[], boutsPerPair: number) => {
      const matrix =
        rlEngineRef.current === 'rl2'
          ? await rl2TrainerRef.current?.runRoundRobinTournament(
              entrants,
              boutsPerPair,
            )
          : await trainerRef.current?.runRoundRobinTournament(
              entrants,
              boutsPerPair,
            );
      if (matrix) {
        setTournamentMatrix(matrix);
      }
    },
    [],
  );

  // Deterministic Highlight Replay Theater callbacks
  const handlePlayHighlight = useCallback((packet: HighlightReplayPacket) => {
    const world = worldRef.current;
    if (!world) return;

    setActiveReplay(packet);
    activeReplayRef.current = packet;

    // Reconfigure a fresh Rapier world matching the exact highlight environment (zero warmstart drift)
    const replayRedMorph = cloneMorphology(
      packet.simEnv.redMorphology ?? DEFAULT_MORPHOLOGY,
    );
    const replayBlueMorph = cloneMorphology(
      packet.simEnv.blueMorphology ?? DEFAULT_MORPHOLOGY,
    );
    world.reconfigure(
      {
        rulesetId: packet.simEnv.rulesetId,
        arenaId: packet.simEnv.arenaId,
        redLoadout: packet.simEnv.redLoadout,
        blueLoadout: packet.simEnv.blueLoadout,
        redMorphology: replayRedMorph,
        blueMorphology: replayBlueMorph,
      },
      true,
    );
    world.setAutoResetOnBoutEnd(false);

    const redCtrl = buildReplayController(packet.redController);
    const blueCtrl = buildReplayController(packet.blueController);
    world.setControllers(redCtrl, blueCtrl);
    world.reset(packet.episodeSeed, true);

    arenaIdRef.current = packet.simEnv.arenaId;
    rulesetIdRef.current = packet.simEnv.rulesetId;
    setControls((prev) => ({
      ...prev,
      rulesetId: packet.simEnv.rulesetId,
      arenaId: packet.simEnv.arenaId,
      redLoadout: packet.simEnv.redLoadout,
      blueLoadout: packet.simEnv.blueLoadout,
      redMorphology: replayRedMorph,
      blueMorphology: replayBlueMorph,
    }));

    rendererRef.current?.resetVisualState();
    setCallouts([]);
    pausedRef.current = false;
    setPaused(false);
  }, []);

  const handleRestartHighlight = useCallback(() => {
    if (activeReplayRef.current) {
      handlePlayHighlight(activeReplayRef.current);
    }
  }, [handlePlayHighlight]);

  const handleExitHighlight = useCallback(() => {
    stopClipRecording();
    setActiveReplay(null);
    activeReplayRef.current = null;
    setControls((prev) => ({ ...prev, timeScale: 1.0 }));
    timeScaleRef.current = 1.0;
    pausedRef.current = false;
    setPaused(false);
    applyWatchModeToWorld(watchModeRef.current, true);
  }, [applyWatchModeToWorld, stopClipRecording]);

  const handleToggleRecordClip = useCallback(() => {
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      stopClipRecording();
      return;
    }
    const renderer = rendererRef.current;
    if (!renderer || typeof MediaRecorder === 'undefined') return;
    const canvas = renderer.getCanvasElement();
    if (typeof canvas.captureStream !== 'function') return;

    const stream = canvas.captureStream(30);
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9'
      : 'video/webm';

    recordedChunksRef.current = [];
    const rec = new MediaRecorder(stream, { mimeType });
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        recordedChunksRef.current.push(ev.data);
      }
    };
    rec.onstop = () => {
      const chunks = recordedChunksRef.current;
      if (chunks.length > 0) {
        const blob = new Blob(chunks, { type: 'video/webm' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `aegis-clip-${activeReplayRef.current?.id ?? Date.now()}.webm`;
        a.click();
        URL.revokeObjectURL(url);
      }
      recordedChunksRef.current = [];
      setIsRecordingClip(false);
    };
    recorderRef.current = rec;
    rec.start();
    setIsRecordingClip(true);
  }, [stopClipRecording]);

  const handleDeleteHighlight = useCallback(
    async (id: string) => {
      await aegisDB.deleteHighlight(id);
      setHighlights((prev) => prev.filter((h) => h.id !== id));
      if (activeReplayRef.current?.id === id) {
        handleExitHighlight();
      }
    },
    [handleExitHighlight],
  );

  // Global keyboard shortcuts (Enter/Space on Title Screen; Space pause, R reset, H clean broadcast mode, L toggle RL lab, M mute, 1-5 test maneuvers)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        document.activeElement &&
        ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)
      ) {
        return;
      }
      if (showTitleScreenRef.current) {
        if (e.code === 'Enter' || e.code === 'Space') {
          e.preventDefault();
          handleEnterArena();
        }
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        setPaused((p) => !p);
      } else if (e.code === 'KeyR') {
        handleResetBout();
      } else if (e.code === 'KeyH') {
        handleToggleBroadcastMode();
      } else if (e.code === 'KeyL') {
        setShowcasesOpen(false);
        setActiveDrawer((cur) => (cur === 'ai_lab' ? 'none' : 'ai_lab'));
      } else if (e.code === 'KeyM') {
        handleToggleMute();
      } else if (e.code === 'Digit1') {
        handleTriggerManeuver('overhead_cut');
      } else if (e.code === 'Digit2') {
        handleTriggerManeuver('thrust');
      } else if (e.code === 'Digit3') {
        handleTriggerManeuver('flat_slap');
      } else if (e.code === 'Digit4') {
        handleTriggerManeuver('high_force_shove');
      } else if (e.code === 'Digit5') {
        handleTriggerManeuver('parry_bind');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    handleEnterArena,
    handleResetBout,
    handleToggleBroadcastMode,
    handleToggleMute,
    handleTriggerManeuver,
  ]);

  const showFloatingTelemetry =
    controls.floatingTelemetry && !broadcastMode && !showTitleScreen;

  return (
    <main
      className="relative h-screen w-screen overflow-hidden bg-[#1a1f26]"
      data-ready={ready ? 'true' : 'false'}
      data-title-screen={showTitleScreen ? 'true' : 'false'}
      data-energy-overlay={showEnergyOverlay ? 'true' : 'false'}
      data-bout-phase={hud.boutPhase}
      data-ruleset={controls.rulesetId}
      data-arena={controls.arenaId}
      data-match-format={controls.matchFormat}
      data-fighter-count={hud.fighters?.length ?? 2}
      data-red-conflict={hud.red.conflictLevel ?? controls.redConflictLevel}
      data-blue-conflict={hud.blue.conflictLevel ?? controls.blueConflictLevel}
      data-rl-engine={rlEngine}
      data-rl-gen={activeTrainerSnap.generation}
      data-replay-active={activeReplay ? 'true' : 'false'}
      data-broadcast-mode={broadcastMode ? 'true' : 'false'}
      data-floating-telemetry={showFloatingTelemetry ? 'true' : 'false'}
      data-verbose-callouts={controls.verboseCallouts ? 'true' : 'false'}
      data-active-drawer={activeDrawer}
      data-showcase={activeShowcaseId ?? 'custom'}
      data-ai-mind={showNeuralMind ? 'true' : 'false'}
    >
      {/* Dedicated isolated WebGL canvas mount container */}
      <div
        ref={mountRef}
        data-testid="combat-viewport"
        className="absolute inset-0 h-full w-full"
      />

      {/* Graceful loading / error state */}
      {!ready && !initError && (
        <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center bg-[#161a21]">
          <div className="flex flex-col items-center gap-2 text-center">
            <span className="font-display text-2xl font-bold tracking-wider text-slate-100">
              AEGIS PHYSICS COMBAT SANDBOX
            </span>
            <span className="font-mono text-xs text-slate-400">
              Initializing 360Hz Rapier3D WASM &amp; Articulated Rigs...
            </span>
          </div>
        </div>
      )}

      {initError && (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-[#161a21] p-6">
          <div className="max-w-md rounded-md border border-rose-500/40 bg-[#231418] p-5 text-center">
            <h2 className="font-display text-lg font-bold text-rose-200">
              Simulation Failed to Start
            </h2>
            <p className="mt-2 text-sm text-slate-300">{initError}</p>
          </div>
        </div>
      )}

      {/* Headless Turbo Mode Viewport Status Overlay (strictly hidden in H Clean Broadcast Mode & Title Screen!) */}
      {ready && turboMode && !broadcastMode && !showTitleScreen && (
        <div
          data-testid="turbo-mode-overlay"
          className="absolute inset-0 z-20 flex items-center justify-center bg-[#0f131a]/92 p-6"
        >
          <div className="w-full max-w-md space-y-4 rounded-md border border-emerald-400/35 bg-[#151b24] p-5 shadow-2xl">
            <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <Zap className="h-4 w-4 shrink-0 text-emerald-400" />
                <div className="min-w-0">
                  <h2 className="font-display text-sm font-bold tracking-wider text-emerald-200">
                    HEADLESS TURBO MODE ACTIVE
                  </h2>
                  <p className="font-mono text-[10px] text-slate-400 whitespace-nowrap">
                    3D paused · 100% CPU dedicated to DPPO workers
                  </p>
                </div>
              </div>
              <span className="font-mono text-xs font-semibold text-amber-300 tabular-nums">
                {rl2Snap?.rl2.autoCurriculum.stage ?? 'Novice'}
              </span>
            </div>

            {/* Budget Progress */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-mono text-xs tabular-nums">
                <span className="text-slate-300">
                  Iter {activeTrainerSnap.generation} /{' '}
                  {rl2Snap?.rl2.dppoConfig.targetIterations ?? 1000}
                </span>
                <span className="text-amber-300">
                  {rl2Snap?.rl2.autoCurriculum.progressPct.toFixed(1) ?? '0.0'}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#0c1016]">
                <div
                  className="h-full bg-emerald-400 transition-all duration-300"
                  style={{
                    width: `${Math.min(
                      100,
                      rl2Snap?.rl2.autoCurriculum.progressPct ?? 0,
                    )}%`,
                  }}
                />
              </div>
            </div>

            {/* Live Metrics Grid */}
            <div className="grid grid-cols-3 gap-2 rounded border border-white/8 bg-[#10151d] p-2.5 text-center font-mono text-xs tabular-nums">
              <div>
                <div className="text-[10px] text-slate-400">Steps/sec</div>
                <div className="font-semibold text-sky-300">
                  {activeTrainerSnap.stepsPerSec.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">Glicko-2</div>
                <div className="font-semibold text-amber-300">
                  {activeTrainerSnap.championGlicko
                    ? `${Math.round(activeTrainerSnap.championGlicko.rating)} ± ${Math.round(activeTrainerSnap.championGlicko.rd)}`
                    : activeTrainerSnap.championElo}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">PLR Regret</div>
                <div className="font-semibold text-emerald-300">
                  {(
                    rl2Snap?.rl2.autoCurriculum.plrStats.avgRegret ||
                    rl2Snap?.rl2.lastMeanTDRegret ||
                    0
                  ).toFixed(2)}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {activeTrainerSnap.isRunning ? (
                <button
                  type="button"
                  onClick={handlePauseTraining}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded bg-rose-500/90 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 cursor-pointer"
                >
                  <Pause className="h-3.5 w-3.5" />
                  <span>Pause Workers</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStartTraining}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded bg-emerald-500 px-3 py-2 text-xs font-semibold text-[#0d1412] hover:bg-emerald-400 cursor-pointer"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Start Turbo Training</span>
                </button>
              )}
              <button
                type="button"
                data-testid="btn-exit-turbo"
                onClick={handleToggleTurboMode}
                className="flex flex-1 items-center justify-center gap-1.5 rounded border border-white/15 bg-[#232b38] px-3 py-2 text-xs font-semibold text-slate-100 hover:bg-[#2d3748] cursor-pointer"
              >
                <span>Exit Turbo &amp; Watch 3D</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Projected 3D Floating Telemetry Callouts (max 2, compact, toggleable & hidden in Broadcast Mode) */}
      {showFloatingTelemetry && !turboMode && (
        <div
          data-testid="floating-telemetry-layer"
          className="pointer-events-none fixed inset-0 z-10 overflow-hidden"
        >
          {callouts
            .filter((c) => c.visible)
            .map((c) => (
              <div
                key={c.id}
                style={{
                  transform: `translate3d(${Math.round(c.x)}px, ${Math.round(c.y)}px, 0) translate(-50%, -50%)`,
                  opacity: c.opacity,
                }}
                className={`absolute left-0 top-0 whitespace-nowrap rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold shadow-sm ${calloutColorClass(c.type)}`}
              >
                {c.label}
              </div>
            ))}
        </div>
      )}

      {/* Clean 3-Zone Top HUD Bar (strictly hidden in H Clean Broadcast Mode & Title Screen!) */}
      {!broadcastMode && !showTitleScreen && (
        <HudOverlay
          hud={hud}
          paused={paused}
          muted={muted}
          activeDrawer={activeDrawer}
          showNeuralMind={showNeuralMind}
          showEnergyOverlay={showEnergyOverlay}
          hasNeuralMindData={Boolean(mindSnapshot)}
          rlTraining={activeTrainerSnap.isRunning}
          rlGeneration={activeTrainerSnap.generation}
          showHudBanners={controls.showHudBanners}
          isReplayActive={Boolean(activeReplay)}
          onReturnToTitle={handleReturnToTitle}
          onSelectModeTab={handleSelectModeTab}
          onToggleNeuralMind={() => setShowNeuralMind((v) => !v)}
          onToggleEnergyOverlay={handleToggleEnergyOverlay}
          onToggleMute={handleToggleMute}
          onToggleBroadcastMode={handleToggleBroadcastMode}
          onToggleDebugDrawer={() => handleToggleDrawer('debug')}
        />
      )}

      {/* Toggleable Plain-English AI Mind Card (OFF by default, hidden in H Clean Broadcast Mode & Title Screen!) */}
      {!broadcastMode && !showTitleScreen && showNeuralMind && (
        <NeuralMindOverlay mind={mindSnapshot} />
      )}

      {/* Optional Live Fighter Energy Consumption Overlay (OFF by default, hidden in H Clean Broadcast Mode & Title Screen!) */}
      {!broadcastMode &&
        !showTitleScreen &&
        !turboMode &&
        showEnergyOverlay && (
          <EnergyMetricsOverlay
            fighters={
              hud.fighters && hud.fighters.length > 0
                ? hud.fighters
                : [hud.red, hud.blue]
            }
            historyByFighter={energyHistory}
            stackOffsetForAiMind={showNeuralMind}
          />
        )}

      {/* STRICT SINGLE-DRAWER ZONE: At most ONE right-side drawer open at any time */}
      {!broadcastMode && !showTitleScreen && (
        <>
          <MatchSetupDrawer
            open={activeDrawer === 'match_setup'}
            state={controls}
            onClose={() => setActiveDrawer('none')}
            onChangeMatchFormat={(fmt) => {
              setActiveShowcaseId(null);
              handleChangeMatchFormat(fmt);
            }}
            onChangeRuleset={handleChangeRuleset}
            onChangeArena={(id) => {
              setActiveShowcaseId(null);
              handleChangeArena(id);
            }}
            onChangeRedLoadout={(id) => {
              setActiveShowcaseId(null);
              handleChangeRedLoadout(id);
            }}
            onChangeBlueLoadout={(id) => {
              setActiveShowcaseId(null);
              handleChangeBlueLoadout(id);
            }}
            onChangeRedMorphology={(prof) => {
              setActiveShowcaseId(null);
              handleChangeRedMorphology(prof);
            }}
            onChangeBlueMorphology={(prof) => {
              setActiveShowcaseId(null);
              handleChangeBlueMorphology(prof);
            }}
            onChangeRedConflictLevel={(lvl) => {
              setActiveShowcaseId(null);
              handleChangeRedConflictLevel(lvl);
            }}
            onChangeBlueConflictLevel={(lvl) => {
              setActiveShowcaseId(null);
              handleChangeBlueConflictLevel(lvl);
            }}
            onToggleAllowEscalation={handleToggleAllowEscalation}
            onToggleFriendlyFire={handleToggleFriendlyFire}
            onResetBout={handleResetBout}
          />

          <TrainingPanel
            open={activeDrawer === 'ai_lab'}
            onClose={() => setActiveDrawer('none')}
            activeLoadout={controls.redLoadout}
            activeRulesetId={controls.rulesetId}
            onChangeTrainingLoadout={handleChangeRedLoadout}
            rlEngine={rlEngine}
            onChangeRlEngine={handleChangeRlEngine}
            turboMode={turboMode}
            onToggleTurboMode={handleToggleTurboMode}
            rl2Diagnostics={rl2Snap?.rl2 ?? null}
            onUpdateDPPOConfig={handleUpdateDPPOConfig}
            onSelectKickstartTeacher={handleSelectKickstartTeacher}
            snapshot={activeTrainerSnap}
            watchMode={watchMode}
            onChangeWatchMode={handleChangeWatchMode}
            onStart={handleStartTraining}
            onPause={handlePauseTraining}
            onResetBrain={handleResetBrain}
            onSaveSession={handleSaveSession}
            savedSession={savedSession}
            onResumeSavedSession={handleResumeSavedSession}
            onDismissSavedSession={() => setSavedSession(null)}
            onUpdateConfig={handleUpdateTrainerConfig}
            onExportJSON={handleExportJSON}
            onImportJSON={handleImportJSON}
            onRunProbe={handleRunProbe}
            onRunStressTest={handleRunStressTest}
            characters={characters}
          />

          <CastReplaysDrawer
            open={activeDrawer === 'cast_replays'}
            onClose={() => setActiveDrawer('none')}
            characters={characters}
            deployedSlots={deployedSlots}
            activeTeacherId={
              rl2Snap?.rl2.dppoConfig.distillTeacherId ?? null
            }
            currentGeneration={activeTrainerSnap.generation}
            currentElo={activeTrainerSnap.championElo}
            onSaveCurrentChampionToCast={handleSaveCurrentChampionToCast}
            onRenameCharacter={handleRenameCharacter}
            onDuplicateCharacter={handleDuplicateCharacter}
            onDeleteCharacter={handleDeleteCharacter}
            onImportCharacterJSON={handleImportCharacterJSON}
            onImportBakedCast={handleImportBakedCast}
            onDeployCharacterToSlot={(prof, slot) => {
              setActiveShowcaseId(null);
              handleDeployCharacterToSlot(prof, slot);
            }}
            onDeployPreset1v3={() => {
              setActiveShowcaseId(null);
              handleDeployPreset1v3();
            }}
            onSelectKickstartTeacher={handleSelectKickstartTeacher}
            savedFighters={savedFighters}
            simEnv={activeTrainerSnap.config.simEnv}
            redElo={activeTrainerSnap.championElo}
            blueElo={activeTrainerSnap.blueChampionElo}
            coEvolutionEnabled={activeTrainerSnap.config.coEvolutionEnabled}
            isRunningTournament={activeTrainerSnap.isRunningTournament}
            tournamentMatrix={tournamentMatrix}
            onSaveChampionToLibrary={handleSaveChampionToLibrary}
            onLoadFighterFromLibrary={handleLoadFighterFromLibrary}
            onDeleteFighterFromLibrary={handleDeleteFighterFromLibrary}
            onRunTournament={handleRunTournament}
            highlights={highlights}
            activeReplay={activeReplay}
            paused={paused}
            timeScale={controls.timeScale}
            cameraMode={controls.cameraMode}
            isRecordingClip={isRecordingClip}
            onPlayHighlight={handlePlayHighlight}
            onRestartHighlight={handleRestartHighlight}
            onExitHighlight={handleExitHighlight}
            onTogglePause={() => setPaused((p) => !p)}
            onChangeTimeScale={handleChangeTimeScale}
            onChangeCameraMode={handleChangeCameraMode}
            onToggleRecordClip={handleToggleRecordClip}
            onDeleteHighlight={handleDeleteHighlight}
          />

          <DebugDrawer
            open={activeDrawer === 'debug'}
            hud={hud}
            state={controls}
            onClose={() => setActiveDrawer('none')}
            onChangeTimeScale={handleChangeTimeScale}
            onChangeJointStiffness={handleChangeJointStiffness}
            onChangeDisarmThreshold={handleChangeDisarmThreshold}
            onChangeObservationLatency={handleChangeObservationLatency}
            onToggleFloatingTelemetry={handleToggleFloatingTelemetry}
            onToggleVerboseCallouts={handleToggleVerboseCallouts}
            onToggleHudBanners={handleToggleHudBanners}
            onToggleDebugOverlay={handleToggleDebugOverlay}
            onToggleForceVectors={handleToggleForceVectors}
            onToggleBladeTrails={handleToggleBladeTrails}
            onToggleLimbInjuryTint={handleToggleLimbInjuryTint}
            onChangeCameraMode={handleChangeCameraMode}
            onToggleRedManualOnly={handleToggleRedManualOnly}
            onTriggerManeuver={handleTriggerManeuver}
          />
        </>
      )}

      {/* Compact Floating Bottom Dock & Collapsible 5-Card Showcase Strip */}
      {!broadcastMode && !turboMode && !showTitleScreen && (
        <ShowcaseBar
          paused={paused}
          timeScale={controls.timeScale}
          showcasesOpen={showcasesOpen}
          activeShowcaseId={activeShowcaseId}
          matchSetupOpen={activeDrawer === 'match_setup'}
          showOnboardingHint={showOnboardingHint}
          drawerOpen={activeDrawer !== 'none'}
          onTogglePause={() => setPaused((p) => !p)}
          onCycleSpeed={handleCycleSpeed}
          onResetBout={handleResetBout}
          onToggleShowcases={() => {
            setShowOnboardingHint(false);
            setShowcasesOpen((o) => !o);
          }}
          onSelectShowcase={handleSelectShowcase}
          onToggleMatchSetup={() => handleToggleDrawer('match_setup')}
          onDismissOnboardingHint={() => setShowOnboardingHint(false)}
        />
      )}

      {/* Atmospheric Title Screen over live orbiting 3D showcase duel */}
      {ready && showTitleScreen && (
        <TitleScreen
          onEnterArena={handleEnterArena}
          onOpenAiLab={handleOpenAiLabFromTitle}
          onOpenCastReplays={handleOpenCastFromTitle}
          onQuickLaunchShowcase={handleQuickLaunchFromTitle}
        />
      )}

      {/* Brief 2-second subtle corner hint when entering Clean Broadcast Mode (H) */}
      {broadcastMode && !showTitleScreen && broadcastHintVisible && (
        <button
          type="button"
          data-testid="broadcast-hint"
          onClick={handleToggleBroadcastMode}
          className="fixed bottom-3 right-3 z-30 rounded border border-white/15 bg-[#12161e]/85 px-2.5 py-1 font-mono text-[11px] text-slate-300 shadow-lg transition-opacity cursor-pointer"
        >
          Press H to restore UI
        </button>
      )}
    </main>
  );
}
