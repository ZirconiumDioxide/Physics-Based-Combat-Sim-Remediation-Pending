// Headless RL 2.0 Rollout Collector (Zero WASM Leaks — Reuses 1 CombatWorld via reset())
// Produces packed Float32Array RolloutTrajectories + local Welford RunningMeanStd moments +
// emergence telemetry, PSI failure stats, guard heatmap samples, and optional Highlight capture.
// 100% headless TypeScript (zero React/DOM/Three imports).

import { ScriptedFighterController } from '../../sim/controllers';
import { quatConjugate, rotateVec3ByQuat, subVec3, distXZ } from '../../sim/math';
import { morphologyFullSignature, type MorphologyProfile } from '../../sim/morphology';
import type { AgentController, BoutPhase } from '../../sim/types';
import { CombatWorld } from '../../sim/world';
import type { BoutTelemetry } from '../boutEvaluator';
import {
  buildHighlightPacket,
  evaluateHighlightExcitement,
  type HighlightReplayController,
  type HighlightReplayPacket,
} from '../highlights';
import {
  createHeldOutBot,
  type HeldOutBotId,
  NeuralPolicyController,
} from '../policyController';
import { DEFAULT_POLICY_ARCH, NeuralPolicy } from '../network';
import { SeededPRNG } from '../prng';
import type { TrainerSimEnv } from '../trainer/types';
import {
  CONTEXT_DIM,
  encodeCoPlayers,
  ENTITY_TOKEN_DIM,
  MAX_CO_PLAYERS,
  PROPRIO_DIM,
  type RewardChannelWeights,
} from './factoredObs';
import {
  DEFAULT_RL2_ARCH,
  RL2ActorCritic,
  type RL2PolicyJSON,
} from './network';
import { RunningMeanStd, type RunningMeanStdJSON } from './normalizer';
import { RL2PolicyController } from './policyController';
import type { RolloutTrajectory } from './ppo';
import {
  applyPSIScenarioToWorld,
  type PSIScenarioId,
} from './psiSampler';
import {
  computeStepRewardChannels,
  scalarizeRewardChannels,
  VALUE_CHANNELS,
} from './rewardChannels';
import { computeTrialTDRegret } from './plrCurriculum';

export type RL2OpponentSpec =
  | { kind: 'held_out'; botId: HeldOutBotId; seed: number; label: string; elo: number; pfspKey?: string; morphology?: MorphologyProfile }
  | { kind: 'rl2'; policyJson: RL2PolicyJSON; label: string; elo: number; pfspKey?: string; morphology?: MorphologyProfile }
  | { kind: 'legacy_es'; weights: number[]; label: string; elo: number; pfspKey?: string; morphology?: MorphologyProfile };

export interface PSIEpisodeOutcome {
  scenario: PSIScenarioId;
  failed: boolean;
}

export interface OpponentEpisodeOutcome {
  key: string;
  score: number;
  opponentElo: number;
}

export interface RolloutBatchSummary {
  trajectory: RolloutTrajectory;
  proprioRmsDelta: RunningMeanStdJSON;
  contextRmsDelta: RunningMeanStdJSON;
  episodesCompleted: number;
  simSteps: number;
  wins: number;
  losses: number;
  doubleHits: number;
  draws: number;
  meanEpisodeReward: number;
  bestEpisodeReward: number;
  edgeAlignSum: number;
  edgeSampleCount: number;
  bladeBindSeconds: number;
  avgDistanceSum: number;
  distanceSamples: number;
  meanTDRegret: number;
  psiOutcomes: PSIEpisodeOutcome[];
  opponentOutcomes: OpponentEpisodeOutcome[];
  neutralHandPositions: Array<[number, number]>;
  bestHighlight: HighlightReplayPacket | null;
}

export function buildRL2OpponentController(
  spec: RL2OpponentSpec,
  fullBodyUnlock: number,
  rewardWeights: RewardChannelWeights,
): AgentController {
  if (spec.kind === 'rl2') {
    return RL2PolicyController.fromJSON(spec.policyJson, {
      name: spec.label,
      label: spec.label,
      fullBodyUnlock,
      stochastic: false,
      rewardWeights,
    });
  }
  if (spec.kind === 'legacy_es') {
    const net = new NeuralPolicy(
      DEFAULT_POLICY_ARCH,
      1,
      new Float32Array(spec.weights),
    );
    return new NeuralPolicyController(net, {
      name: spec.label,
      label: spec.label,
      fullBodyUnlock,
    });
  }
  return createHeldOutBot(spec.botId, spec.seed);
}

/**
 * Collects exactly `targetControlSteps` (30 Hz) steps of RL 2.0 on-policy experience
 * on a reused `CombatWorld`, running episodes back-to-back with PSI scenarios and
 * recording decomposed 4-channel rewards, damage events, and local normalizer statistics.
 */
export function collectRL2RolloutBatch(params: {
  world: CombatWorld;
  simEnv: TrainerSimEnv;
  policyParams: Float32Array;
  proprioRms: RunningMeanStd;
  contextRms: RunningMeanStd;
  rewardWeights: RewardChannelWeights;
  opponents: RL2OpponentSpec[];
  scenarios: PSIScenarioId[];
  targetControlSteps: number;
  maxSimSeconds: number;
  shapingWeight: number;
  fullBodyUnlock: number;
  generation: number;
  seed: number;
  captureHighlight?: boolean;
  collectGuardSamples?: boolean;
  numLoops?: number;
  recordScriptedTargets?: boolean;
  daggerBeta?: number;
}): RolloutBatchSummary {
  const {
    world,
    simEnv,
    policyParams,
    proprioRms,
    contextRms,
    rewardWeights,
    opponents,
    scenarios,
    targetControlSteps,
    maxSimSeconds,
    shapingWeight,
    fullBodyUnlock,
    generation,
    seed,
    captureHighlight = false,
    collectGuardSamples = true,
    numLoops = 1,
    recordScriptedTargets = false,
    daggerBeta = 0,
  } = params;
  const loopsPerEncounter = Math.max(1, Math.min(4, Math.round(numLoops)));
  const useScriptedKickstart = Boolean(recordScriptedTargets || daggerBeta > 0);

  const arch = DEFAULT_RL2_ARCH;
  const T = Math.max(16, targetControlSteps);
  const aDim = arch.actionDim;
  const hDim = arch.hiddenDim;
  const nExp = arch.numExperts;

  const net = new RL2ActorCritic(arch, seed, policyParams);
  const redCtrl = new RL2PolicyController(
    net,
    proprioRms.clone(),
    contextRms.clone(),
    {
      name: 'RL2 Collector',
      label: `RL2 G${generation}`,
      fullBodyUnlock,
      stochastic: true,
      seed: (seed ^ 0x51a7b3) >>> 0,
      rewardWeights,
      maxBoutSeconds: maxSimSeconds,
    },
  );
  if (useScriptedKickstart) {
    const scriptedExpert = new ScriptedFighterController((seed ^ 0x314159) >>> 0);
    redCtrl.configureKickstart(scriptedExpert, daggerBeta, recordScriptedTargets);
  }

  const localProprioRms = new RunningMeanStd(PROPRIO_DIM, 5.0, 0);
  const localContextRms = new RunningMeanStd(CONTEXT_DIM, 5.0, 0);

  const coStride = MAX_CO_PLAYERS * ENTITY_TOKEN_DIM;
  const traj: RolloutTrajectory = {
    numSteps: T,
    proprioDim: PROPRIO_DIM,
    contextDim: CONTEXT_DIM,
    hiddenDim: hDim,
    numExperts: nExp,
    actionDim: aDim,
    proprio: new Float32Array(T * PROPRIO_DIM),
    context: new Float32Array(T * CONTEXT_DIM),
    hPrev: new Float32Array(T * hDim),
    wHatPrev: new Float32Array(T * nExp),
    actions: new Float32Array(T * aDim),
    oldMu: new Float32Array(T * aDim),
    oldLogStd: new Float32Array(T * aDim),
    oldLogProbs: new Float32Array(T),
    oldValues: new Float32Array(T * VALUE_CHANNELS),
    rewards: new Float32Array(T * VALUE_CHANNELS),
    dones: new Uint8Array(T),
    tookDamage: new Uint8Array(T),
    bootstrapValues: new Float32Array(VALUE_CHANNELS),
    coPlayerTokens: new Float32Array(T * coStride),
    coPlayerCounts: new Uint8Array(T),
    ...(recordScriptedTargets
      ? { scriptedTargetActions: new Float32Array(T * aDim) }
      : {}),
  };

  const rng = new SeededPRNG(seed);
  const substepsPerTick = world.getSubstepsPerControllerTick();
  const controlDt = substepsPerTick * world.getFixedDt();
  const maxControlStepsPerEp = Math.max(10, Math.floor(maxSimSeconds / controlDt));

  let stepIdx = 0;
  let epCounter = 0;
  let simStepsTotal = 0;
  let wins = 0;
  let losses = 0;
  let doubleHits = 0;
  let draws = 0;
  let epRewardSum = 0;
  let bestEpisodeReward = -Infinity;
  let edgeAlignSum = 0;
  let edgeSampleCount = 0;
  let bladeBindSeconds = 0;
  let avgDistanceSum = 0;
  let distanceSamples = 0;
  const psiOutcomes: PSIEpisodeOutcome[] = [];
  const opponentOutcomes: OpponentEpisodeOutcome[] = [];
  const neutralHandPositions: Array<[number, number]> = [];
  let bestHighlight: HighlightReplayPacket | null = null;
  let bestHighlightScore = 0;

  let tdRegretSum = 0;
  let tdRegretCount = 0;

  world.setAutoResetOnBoutEnd(false);
  let activeBlueMorphSig = morphologyFullSignature(simEnv.blueMorphology);

  while (stepIdx < T) {
    const encounterIdx = Math.floor(epCounter / loopsPerEncounter);
    const loopIdx = epCounter % loopsPerEncounter;
    const isFreshEncounter = loopIdx === 0;

    const oppSpec =
      opponents[encounterIdx % Math.max(1, opponents.length)] ?? {
        kind: 'held_out' as const,
        botId: 'aggressive' as const,
        seed: seed + encounterIdx,
        label: 'Aggressive Bot',
        elo: 1080,
      };
    const scenario: PSIScenarioId =
      scenarios[encounterIdx % Math.max(1, scenarios.length)] ?? 'standard_neutral';
    // Keep encounter seed fixed across multi-loop trials so agent adapts to the same encounter!
    const epSeed = ((seed + encounterIdx * 1009 + (isFreshEncounter ? Math.floor(rng.next() * 997) : 0)) >>> 0);

    const targetBlueMorph = oppSpec.morphology ?? simEnv.blueMorphology;
    const targetBlueSig = morphologyFullSignature(targetBlueMorph);
    if (targetBlueSig !== activeBlueMorphSig) {
      world.reconfigure({ blueMorphology: targetBlueMorph }, true);
      activeBlueMorphSig = targetBlueSig;
    }

    const blueCtrl = buildRL2OpponentController(
      oppSpec,
      fullBodyUnlock,
      rewardWeights,
    );
    world.setControllers(redCtrl, blueCtrl);
    world.reset(epSeed, true);
    applyPSIScenarioToWorld(world, scenario, epSeed);
    if (isFreshEncounter) {
      redCtrl.resetMemory('episode');
    } else {
      redCtrl.resetMemory('trial');
    }
    blueCtrl.reset();

    let prevStepScalarReward = 0;
    const initBio = world.getFighterRig('red').bioenergetics;
    let prevKcalBurned = initBio?.kcalBurned ?? 0;
    let prevOxygenDebtJ = initBio?.oxygenDebtJ ?? 0;
    const epStartStepIdx = stepIdx;
    let epControlSteps = 0;
    let epDamageDealt = 0;
    let epDamageTaken = 0;
    let epScalarReward = 0;
    let epParries = 0;
    let epParryRipostes = 0;
    let epDisarms = 0;
    let epBladeBindSec = 0;
    let epMaxSingleHit = 0;
    let epEdgeSum = 0;
    let epEdgeCount = 0;
    let epLastParryTime = -99;
    let epRedWasStaggered = false;
    let epPropHits = 0;
    let epPropKo = false;
    let epCleanLethalCut = false;
    let epEnded = false;

    while (stepIdx < T && epControlSteps < maxControlStepsPerEp) {
      redCtrl.setBoutContext(world.isAfterblowActive(), maxSimSeconds);
      redCtrl.setMetaLoopContext(prevStepScalarReward, loopIdx, loopsPerEncounter);

      const stepEvents = [];
      let terminalPhase: BoutPhase | null = null;

      // Execute one 30Hz control interval (substepsPerTick physics substeps)
      for (let sub = 0; sub < substepsPerTick; sub++) {
        const subEvs = world.stepPhysicsSubstep();
        simStepsTotal += 1;
        if (subEvs.length > 0) {
          stepEvents.push(...subEvs);
        }
        const ph = world.getBoutPhase();
        if (
          ph === 'CLEAN_HIT' ||
          ph === 'DOUBLE_HIT' ||
          ph === 'KNOCKDOWN' ||
          ph === 'RING_OUT' ||
          ph === 'CLINCH_RESET' ||
          ph === 'SURRENDER_ACCEPTED' ||
          ph === 'BLUFF_WIN' ||
          ph === 'SURRENDER_EXECUTED' ||
          ph === 'ESCAPED'
        ) {
          terminalPhase = ph;
          break;
        }
      }

      // Accumulate bout telemetry from step events & trigger AdA episodic memory snapshots on major events
      let sawMajorEvent: 'HIT' | 'FRACTURE' | 'TRIPPED' | 'YIELDED' | null = null;
      for (const ev of stepEvents) {
        if (ev.type === 'PARRY') {
          epParries += 1;
          epBladeBindSec += 0.12;
          bladeBindSeconds += 0.12;
          epLastParryTime = ev.time;
        } else if (ev.type === 'DISARM') {
          epDisarms += 1;
          sawMajorEvent = sawMajorEvent ?? 'HIT';
        } else if (ev.type === 'YIELD' || ev.type === 'SURRENDER_ACCEPTED') {
          sawMajorEvent = 'YIELDED';
        } else if (ev.type === 'TRIPPED') {
          sawMajorEvent = 'TRIPPED';
        } else if (ev.type === 'FRACTURE') {
          sawMajorEvent = 'FRACTURE';
        } else if (ev.damage > 0) {
          if (ev.label.includes('FRACTURE')) {
            sawMajorEvent = 'FRACTURE';
          } else if (ev.damage >= 10) {
            sawMajorEvent = sawMajorEvent ?? 'HIT';
          }
          if (ev.label.startsWith('PROP IMPACT')) {
            epPropHits += 1;
            if (ev.heavy) epPropKo = true;
          }
          if (ev.damage > epMaxSingleHit) epMaxSingleHit = ev.damage;
          if ((ev.type === 'CUT' || ev.type === 'THRUST') && ev.damage >= 26) {
            epCleanLethalCut = true;
          }
          if (ev.damage >= 10 && ev.time - epLastParryTime <= 1.15 && epLastParryTime >= 0) {
            epParryRipostes += 1;
            epLastParryTime = -99;
          }
          if (ev.attacker === 'red') {
            epDamageDealt += ev.damage;
            if (ev.type === 'CUT' || ev.type === 'FLAT_SLAP') {
              const ea = Math.max(0, ev.edgeAlignment);
              edgeAlignSum += ea;
              edgeSampleCount += 1;
              epEdgeSum += ea;
              epEdgeCount += 1;
            }
          } else if (ev.defender === 'red') {
            epDamageTaken += ev.damage;
          }
        }
      }
      if (sawMajorEvent) {
        redCtrl.notifyMajorEvent(sawMajorEvent);
      }

      epControlSteps += 1;
      const isTimeout = !terminalPhase && epControlSteps >= maxControlStepsPerEp;
      const done = terminalPhase !== null || isTimeout;

      const { channels, tookDamageThisStep } = computeStepRewardChannels({
        world,
        fighterId: 'red',
        stepEvents,
        actionEnergy: redCtrl.getLastActionEnergy(),
        controlDt,
        shapingWeight,
        terminalPhase,
        isTimeout,
        damageDealtTotal: epDamageDealt,
        damageTakenTotal: epDamageTaken,
        prevKcalBurned,
        prevOxygenDebtJ,
      });
      const stepBio = world.getFighterRig('red').bioenergetics;
      prevKcalBurned = stepBio?.kcalBurned ?? prevKcalBurned;
      prevOxygenDebtJ = stepBio?.oxygenDebtJ ?? prevOxygenDebtJ;

      const rec = redCtrl.getLastStepRecord();
      if (rec) {
        localProprioRms.update(rec.rawProprio);
        localContextRms.update(rec.rawContext);

        traj.proprio.set(rec.normProprio, stepIdx * PROPRIO_DIM);
        traj.context.set(rec.normContext, stepIdx * CONTEXT_DIM);
        traj.hPrev.set(rec.hPrev, stepIdx * hDim);
        traj.wHatPrev.set(rec.wHatPrev, stepIdx * nExp);
        traj.actions.set(rec.action, stepIdx * aDim);
        traj.oldMu.set(rec.mu, stepIdx * aDim);
        traj.oldLogStd.set(rec.logStd, stepIdx * aDim);
        traj.oldLogProbs[stepIdx] = rec.logProb;
        traj.oldValues.set(rec.values, stepIdx * VALUE_CHANNELS);

        const rOff = stepIdx * VALUE_CHANNELS;
        traj.rewards[rOff] = channels.prize;
        traj.rewards[rOff + 1] = channels.injury;
        traj.rewards[rOff + 2] = channels.death;
        traj.rewards[rOff + 3] = channels.energy;
        traj.rewards[rOff + 4] = channels.restraint;
        traj.dones[stepIdx] = done ? 1 : 0;
        traj.tookDamage[stepIdx] = tookDamageThisStep ? 1 : 0;
        if (traj.coPlayerTokens && traj.coPlayerCounts) {
          traj.coPlayerTokens.set(rec.coPlayerTokens, stepIdx * coStride);
          traj.coPlayerCounts[stepIdx] = rec.coPlayerCount;
        }
        if (traj.scriptedTargetActions && rec.scriptedTarget) {
          traj.scriptedTargetActions.set(rec.scriptedTarget, stepIdx * aDim);
        }

        const stepScalar = scalarizeRewardChannels(channels, rewardWeights);
        prevStepScalarReward = stepScalar;
        epScalarReward += stepScalar;
        stepIdx += 1;
      }

      // Distance & Guard Heatmap sampling
      const redRig = world.getFighterRig('red');
      const blueRig = world.getFighterRig('blue');
      const rPelvis = redRig.parts.pelvis.translation();
      const bPelvis = blueRig.parts.pelvis.translation();
      const d = distXZ(rPelvis, bPelvis);
      avgDistanceSum += d;
      distanceSamples += 1;
      if (redRig.staggerTimer > 0.25) epRedWasStaggered = true;

      if (
        collectGuardSamples &&
        !redRig.lastAction.isAttacking &&
        d > 0.95 &&
        d < 2.6 &&
        neutralHandPositions.length < 48
      ) {
        const torsoPos = redRig.parts.chest.translation();
        const torsoRot = redRig.parts.chest.rotation();
        const handPos = redRig.parts.handR.translation();
        const relWorld = subVec3(handPos, torsoPos);
        const relLocal = rotateVec3ByQuat(relWorld, quatConjugate(torsoRot));
        neutralHandPositions.push([-relLocal.x, relLocal.y]);
      }

      if (done) {
        epEnded = true;
        const scores = world.getScores();
        let win = 0;
        let loss = 0;
        let doubleHit = 0;
        let draw = 0;
        let ringOut = 0;
        let winner: 'red' | 'blue' | 'draw' = 'draw';

        if (terminalPhase === 'DOUBLE_HIT') {
          doubleHit = 1;
          doubleHits += 1;
        } else if (terminalPhase === 'RING_OUT') {
          ringOut = 1;
          if (scores.red > scores.blue) {
            win = 1;
            wins += 1;
            winner = 'red';
          } else {
            loss = 1;
            losses += 1;
            winner = 'blue';
          }
        } else if (
          terminalPhase === 'CLEAN_HIT' ||
          terminalPhase === 'KNOCKDOWN' ||
          terminalPhase === 'SURRENDER_ACCEPTED' ||
          terminalPhase === 'BLUFF_WIN' ||
          terminalPhase === 'SURRENDER_EXECUTED' ||
          terminalPhase === 'ESCAPED'
        ) {
          if (scores.red > scores.blue) {
            win = 1;
            wins += 1;
            winner = 'red';
          } else if (scores.blue > scores.red) {
            loss = 1;
            losses += 1;
            winner = 'blue';
          } else {
            draw = 1;
            draws += 1;
          }
        } else {
          if (scores.red > scores.blue + 0.05 || epDamageDealt > epDamageTaken + 16) {
            win = 1;
            wins += 1;
            winner = 'red';
          } else if (scores.blue > scores.red + 0.05 || epDamageTaken > epDamageDealt + 16) {
            loss = 1;
            losses += 1;
            winner = 'blue';
          } else {
            draw = 1;
            draws += 1;
          }
        }

        epRewardSum += epScalarReward;
        if (epScalarReward > bestEpisodeReward) bestEpisodeReward = epScalarReward;
        const failed = loss > 0 || doubleHit > 0 || (ringOut > 0 && win === 0);
        psiOutcomes.push({ scenario, failed });
        const oppKey =
          oppSpec.pfspKey ??
          (oppSpec.kind === 'held_out' ? `bot:${oppSpec.botId}` : oppSpec.label);
        const epScore = win > 0 ? 1.0 : draw > 0 ? 0.5 : doubleHit > 0 ? 0.35 : 0.0;
        opponentOutcomes.push({ key: oppKey, score: epScore, opponentElo: oppSpec.elo });

        // Capture highlight candidate on standard_neutral bouts so replay is 100% deterministic
        if (captureHighlight && scenario === 'standard_neutral') {
          const tel: BoutTelemetry = {
            totalReward: epScalarReward,
            blueReward: -epScalarReward,
            win,
            loss,
            doubleHit,
            draw,
            ringOut,
            disarms: epDisarms,
            damageDealt: epDamageDealt,
            damageTaken: epDamageTaken,
            avgEdgeAlignment: epEdgeCount > 0 ? epEdgeSum / epEdgeCount : 0,
            edgeSampleCount: epEdgeCount,
            bladeBindSeconds: epBladeBindSec,
            parryCount: epParries,
            parryRiposteCount: epParryRipostes,
            propHitCount: epPropHits,
            propKo: epPropKo,
            cleanLethalCut: epCleanLethalCut,
            comebackStagger: winner === 'red' && epRedWasStaggered,
            maxSingleHitDamage: epMaxSingleHit,
            redUprightRatio: 1,
            redScore: scores.red,
            blueScore: scores.blue,
            winner,
            avgDistance: distanceSamples > 0 ? avgDistanceSum / distanceSamples : 1.5,
            simSteps: epControlSteps * substepsPerTick,
            neutralHandPositions: [],
          };
          const evalRes = evaluateHighlightExcitement(tel);
          if (evalRes && evalRes.excitementScore > bestHighlightScore) {
            bestHighlightScore = evalRes.excitementScore;
            const redPolicyJson = net.toJSON(proprioRms, contextRms, {
              label: `RL2 G${generation}`,
              generation,
            });
            const redReplayCtrl: HighlightReplayController = {
              kind: 'rl2',
              policyJson: redPolicyJson,
              label: `RL2 G${generation}`,
              fullBodyUnlock,
            };
            const blueReplayCtrl: HighlightReplayController =
              oppSpec.kind === 'rl2'
                ? {
                    kind: 'rl2',
                    policyJson: oppSpec.policyJson,
                    label: oppSpec.label,
                    fullBodyUnlock,
                  }
                : oppSpec.kind === 'legacy_es'
                  ? {
                      kind: 'neural',
                      weights: oppSpec.weights,
                      label: oppSpec.label,
                      fullBodyUnlock,
                    }
                  : {
                      kind: 'held_out',
                      botId: oppSpec.botId,
                      seed: oppSpec.seed,
                      label: oppSpec.label,
                    };
            bestHighlight = buildHighlightPacket({
              evalResult: evalRes,
              telemetry: tel,
              generation,
              episodeSeed: epSeed,
              maxSimSeconds,
              simEnv: {
                ...simEnv,
                blueMorphology: targetBlueMorph,
              },
              redController: redReplayCtrl,
              blueController: blueReplayCtrl,
            });
          }
        }
        break;
      }
    }

    // If batch ended mid-episode, compute bootstrap value for last step
    if (!epEnded && stepIdx >= T) {
      const obs = world.getObservation('red');
      const { proprio: rawP, context: rawC } = redCtrl.encoder.encode(
        obs,
        redCtrl.adapter.getSmoothedSnapshot(),
        {
          boutTimeNorm: Math.min(1, obs.timestamp / maxSimSeconds),
          afterblowActive: world.isAfterblowActive() ? 1 : 0,
          rewardWeights,
        },
      );
      const normP = proprioRms.normalize(rawP);
      const normC = contextRms.normalize(rawC);
      const { tokens: bootCoTokens, count: bootCoCount } = encodeCoPlayers(obs);
      const out = net.forwardStep(
        normP,
        normC,
        net.hState,
        net.wHatState,
        undefined,
        bootCoTokens,
        bootCoCount,
      );
      traj.bootstrapValues.set(out.values);
    }

    // Compute 1-step TD-error regret over the final trial of this encounter (AdA / PLR regret proxy)
    const epLen = stepIdx - epStartStepIdx;
    if (epLen >= 2 && (loopIdx === loopsPerEncounter - 1 || stepIdx >= T)) {
      const rArr = new Float32Array(epLen);
      const vArr = new Float32Array(epLen);
      const dArr = new Uint8Array(epLen);
      const wP = rewardWeights.prize;
      const wI = rewardWeights.injury;
      const wD = rewardWeights.death;
      const wE = rewardWeights.energy;
      const wR = rewardWeights.restraint ?? 1.0;
      for (let i = 0; i < epLen; i++) {
        const gIdx = epStartStepIdx + i;
        const off = gIdx * VALUE_CHANNELS;
        rArr[i] =
          wP * traj.rewards[off] +
          wI * traj.rewards[off + 1] +
          wD * traj.rewards[off + 2] +
          wE * traj.rewards[off + 3] +
          wR * traj.rewards[off + 4];
        vArr[i] =
          wP * traj.oldValues[off] +
          wI * traj.oldValues[off + 1] +
          wD * traj.oldValues[off + 2] +
          wE * traj.oldValues[off + 3] +
          wR * traj.oldValues[off + 4];
        dArr[i] = traj.dones[gIdx];
      }
      const bootScalar =
        !epEnded && stepIdx >= T
          ? wP * traj.bootstrapValues[0] +
            wI * traj.bootstrapValues[1] +
            wD * traj.bootstrapValues[2] +
            wE * traj.bootstrapValues[3] +
            wR * traj.bootstrapValues[4]
          : 0;
      tdRegretSum += computeTrialTDRegret(rArr, vArr, dArr, bootScalar, 0.99);
      tdRegretCount += 1;
    }

    epCounter += 1;
  }

  const completed = wins + losses + doubleHits + draws;
  return {
    trajectory: traj,
    proprioRmsDelta: localProprioRms.toJSON(),
    contextRmsDelta: localContextRms.toJSON(),
    episodesCompleted: completed,
    simSteps: simStepsTotal,
    wins,
    losses,
    doubleHits,
    draws,
    meanEpisodeReward: completed > 0 ? epRewardSum / completed : 0,
    bestEpisodeReward: Number.isFinite(bestEpisodeReward) ? bestEpisodeReward : 0,
    edgeAlignSum,
    edgeSampleCount,
    bladeBindSeconds,
    avgDistanceSum,
    distanceSamples,
    meanTDRegret: tdRegretCount > 0 ? tdRegretSum / tdRegretCount : 0,
    psiOutcomes,
    opponentOutcomes,
    neutralHandPositions,
    bestHighlight,
  };
}
