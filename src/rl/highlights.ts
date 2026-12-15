// Deterministic Highlight Reel scorer & replay packet definitions (zero Three.js/DOM imports)

import type { BoutTelemetry } from './boutEvaluator';
import type { HeldOutBotId } from './policyController';
import type { TrainerSimEnv } from './trainer/types';
import type { RL2PolicyJSON } from './v2/network';

export type HighlightTag =
  | 'PARRY_RIPOSTE'
  | 'LONG_BIND'
  | 'PHYSICAL_DISARM'
  | 'PROP_KO'
  | 'RING_OUT'
  | 'CLEAN_LETHAL_CUT'
  | 'COMEBACK_STAGGER';

export type HighlightReplayController =
  | {
      kind: 'neural';
      weights: number[];
      label: string;
      fullBodyUnlock: number;
    }
  | {
      kind: 'rl2';
      policyJson: RL2PolicyJSON;
      label: string;
      fullBodyUnlock: number;
    }
  | {
      kind: 'held_out';
      botId: HeldOutBotId;
      seed: number;
      label: string;
    };

export interface HighlightReplayPacket {
  id: string;
  title: string;
  tag: HighlightTag;
  excitementScore: number;
  generation: number;
  createdAt: number;
  episodeSeed: number;
  maxSimSeconds: number;
  simEnv: TrainerSimEnv;
  redController: HighlightReplayController;
  blueController: HighlightReplayController;
  summary: {
    redScore: number;
    blueScore: number;
    winner: 'red' | 'blue' | 'draw';
    damageDealt: number;
    parryCount: number;
    disarms: number;
    bladeBindSeconds: number;
    maxSingleHit: number;
  };
}

export interface HighlightEvaluation {
  tag: HighlightTag;
  excitementScore: number;
  title: string;
}

export const HIGHLIGHT_TAG_LABELS: Record<HighlightTag, string> = {
  PARRY_RIPOSTE: 'Parry & Riposte',
  LONG_BIND: 'Extended Blade Bind',
  PHYSICAL_DISARM: 'Physical Disarm',
  PROP_KO: 'Environmental Prop KO',
  RING_OUT: 'Ring-Out Finish',
  CLEAN_LETHAL_CUT: 'Clean Lethal Strike',
  COMEBACK_STAGGER: 'Stagger Comeback',
};

/**
 * Evaluates a completed bout's telemetry to determine if it qualifies as a highlight-worthy exchange.
 * Returns null if the bout lacks memorable combat action.
 */
export function evaluateHighlightExcitement(
  tel: BoutTelemetry,
): HighlightEvaluation | null {
  let score = 0;
  let tag: HighlightTag | null = null;
  let title = '';

  if (tel.disarms > 0) {
    score += 92 + tel.disarms * 12;
    tag = 'PHYSICAL_DISARM';
    title = `Physical Disarm Exchange (${Math.round(tel.damageDealt)} dmg)`;
  } else if (tel.propKo) {
    score += 90 + tel.propHitCount * 10;
    tag = 'PROP_KO';
    title = `Environmental Prop Impact Finish`;
  } else if (tel.ringOut > 0) {
    score += 86 + tel.parryCount * 5;
    tag = 'RING_OUT';
    title = `Ring-Out Elimination (${tel.winner.toUpperCase()} wins)`;
  } else if (tel.parryRiposteCount > 0) {
    score += 84 + tel.parryRiposteCount * 14 + tel.parryCount * 4;
    tag = 'PARRY_RIPOSTE';
    title = `Parry-Riposte Counter (${tel.parryCount} binds)`;
  } else if (tel.comebackStagger) {
    score += 80 + tel.damageDealt * 0.25;
    tag = 'COMEBACK_STAGGER';
    title = `Stagger Recovery Comeback`;
  } else if (tel.bladeBindSeconds >= 0.45 || tel.parryCount >= 3) {
    score += 74 + tel.bladeBindSeconds * 22 + tel.parryCount * 5;
    tag = 'LONG_BIND';
    title = `Steel Bind Duel (${tel.parryCount} clashes)`;
  } else if (tel.cleanLethalCut || tel.maxSingleHitDamage >= 26) {
    score += 70 + tel.maxSingleHitDamage * 0.6 + tel.avgEdgeAlignment * 15;
    tag = 'CLEAN_LETHAL_CUT';
    title = `Clean Lethal Strike (${Math.round(tel.maxSingleHitDamage)} dmg)`;
  } else if (tel.win > 0 && tel.damageDealt >= 22 && tel.doubleHit === 0) {
    score += 56 + tel.damageDealt * 0.45 + tel.parryCount * 6;
    tag = 'CLEAN_LETHAL_CUT';
    title = `Decisive Exchange (${Math.round(tel.damageDealt)} dmg)`;
  }

  if (!tag || score < 55) return null;

  // Reward crisp non-double-hit endings slightly more
  if (tel.doubleHit === 0 && (tel.win > 0 || tel.loss > 0)) {
    score += 6;
  }

  return {
    tag,
    excitementScore: Math.round(Math.min(100, score)),
    title,
  };
}

export function buildHighlightPacket(params: {
  evalResult: HighlightEvaluation;
  telemetry: BoutTelemetry;
  generation: number;
  episodeSeed: number;
  maxSimSeconds: number;
  simEnv: TrainerSimEnv;
  redController: HighlightReplayController;
  blueController: HighlightReplayController;
}): HighlightReplayPacket {
  const {
    evalResult,
    telemetry,
    generation,
    episodeSeed,
    maxSimSeconds,
    simEnv,
    redController,
    blueController,
  } = params;

  return {
    id: `hl-g${generation}-s${episodeSeed}-${evalResult.tag.toLowerCase()}`,
    title: evalResult.title,
    tag: evalResult.tag,
    excitementScore: evalResult.excitementScore,
    generation,
    createdAt: Date.now(),
    episodeSeed,
    maxSimSeconds,
    simEnv: { ...simEnv },
    redController,
    blueController,
    summary: {
      redScore: telemetry.redScore,
      blueScore: telemetry.blueScore,
      winner: telemetry.winner,
      damageDealt: Math.round(telemetry.damageDealt),
      parryCount: telemetry.parryCount,
      disarms: telemetry.disarms,
      bladeBindSeconds: Number(telemetry.bladeBindSeconds.toFixed(2)),
      maxSingleHit: Math.round(telemetry.maxSingleHitDamage),
    },
  };
}
