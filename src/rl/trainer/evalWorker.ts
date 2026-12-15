/// <reference lib="webworker" />
// Dedicated zero-WASM-leak Micro-RL evaluation Web Worker.
// Supports Antithetic ES batches, Dual-Species Co-Evolution (Red & Blue sides),
// Defensive Probe Suite, Perturbation Stress Tests, Highlight Capture, and Round-Robin Tournaments.

import { morphologyFullSignature } from '../../sim/morphology';
import { CombatWorld, ensureRapierInitialized } from '../../sim/world';
import { evaluateSingleBout } from '../boutEvaluator';
import {
  buildHighlightPacket,
  evaluateHighlightExcitement,
  type HighlightReplayController,
  type HighlightReplayPacket,
} from '../highlights';
import { DEFAULT_POLICY_ARCH, NeuralPolicy } from '../network';
import { createHeldOutBot, NeuralPolicyController } from '../policyController';
import { fillPerturbationFromSeed } from '../prng';
import { runDefensiveProbeSuite, runPerturbationStressTest } from '../probeTask';
import { runTournamentMatchTask, type TournamentMatchResult } from './tournament';
import type {
  TrainerSimEnv,
  WorkerEvalBatchRequest,
  WorkerProbeRequest,
  WorkerRequest,
  WorkerResponse,
  WorkerRobustnessRequest,
  WorkerTaskResult,
  WorkerTournamentBatchRequest,
} from './types';

let cachedWorld: CombatWorld | null = null;
let cachedEnvKey = '';

const candidatePolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 1);
const candidateCtrl = new NeuralPolicyController(candidatePolicy, {
  name: 'ES Candidate',
  label: 'Candidate',
});

const opponentPolicy = new NeuralPolicy(DEFAULT_POLICY_ARCH, 2);
const opponentCtrl = new NeuralPolicyController(opponentPolicy, {
  name: 'League Opponent',
  label: 'League NN',
});

const noiseScratch = new Float32Array(candidatePolicy.paramCount);
const weightScratch = new Float32Array(candidatePolicy.paramCount);

function envKeyOf(env: TrainerSimEnv): string {
  return `${env.rulesetId}|${env.arenaId}|${env.redLoadout}|${env.blueLoadout}|${morphologyFullSignature(env.redMorphology)}|${morphologyFullSignature(env.blueMorphology)}`;
}

async function getOrCreateWorld(env: TrainerSimEnv): Promise<CombatWorld> {
  await ensureRapierInitialized();
  const key = envKeyOf(env);
  if (!cachedWorld) {
    cachedWorld = await CombatWorld.create({
      rulesetId: env.rulesetId,
      arenaId: env.arenaId,
      redLoadout: env.redLoadout,
      blueLoadout: env.blueLoadout,
      redMorphology: env.redMorphology,
      blueMorphology: env.blueMorphology,
      seed: 1337,
    });
    cachedEnvKey = key;
  } else if (cachedEnvKey !== key) {
    cachedWorld.reconfigure(
      {
        rulesetId: env.rulesetId,
        arenaId: env.arenaId,
        redLoadout: env.redLoadout,
        blueLoadout: env.blueLoadout,
        redMorphology: env.redMorphology,
        blueMorphology: env.blueMorphology,
      },
      true,
    );
    cachedEnvKey = key;
  }
  return cachedWorld;
}

async function handleEvalBatch(req: WorkerEvalBatchRequest): Promise<WorkerResponse> {
  const world = await getOrCreateWorld(req.simEnv);
  const results: WorkerTaskResult[] = [];
  const sigma = req.sigma;
  const unlock = req.fullBodyUnlock ?? 1.0;

  candidateCtrl.setFullBodyUnlock(unlock);
  opponentCtrl.setFullBodyUnlock(unlock);

  for (const task of req.tasks) {
    const side = task.side ?? 'red';
    const base =
      side === 'blue' && req.blueBaseWeights ? req.blueBaseWeights : req.baseWeights;

    // Reconstruct candidate weights in-place (zero allocation)
    if (task.sign === 0 && task.explicitWeights) {
      candidatePolicy.setParams(task.explicitWeights);
    } else {
      fillPerturbationFromSeed(task.noiseSeed, noiseScratch);
      const signedSigma = task.sign * sigma;
      for (let i = 0; i < weightScratch.length; i++) {
        weightScratch[i] = base[i] + signedSigma * noiseScratch[i];
      }
      candidatePolicy.setParams(weightScratch);
    }
    candidateCtrl.setLabel(side === 'blue' ? `Blue G${req.generation}` : `Red G${req.generation}`);

    // Configure opponent (reused NeuralPolicyController or fixed Held-Out Bot)
    const oppController =
      task.opponent.kind === 'neural'
        ? (() => {
            opponentPolicy.setParams(task.opponent.weights);
            opponentCtrl.setLabel(task.opponent.label);
            return opponentCtrl;
          })()
        : createHeldOutBot(task.opponent.botId, task.opponent.seed);

    let totalReward = 0;
    let blueRewardSum = 0;
    let win = 0;
    let loss = 0;
    let doubleHit = 0;
    let draw = 0;
    let ringOut = 0;
    let disarms = 0;
    let damageDealt = 0;
    let damageTaken = 0;
    let edgeAlignWeightedSum = 0;
    let edgeSampleCount = 0;
    let bladeBindSeconds = 0;
    let parryCount = 0;
    let avgDistanceSum = 0;
    let simSteps = 0;
    const neutralHandPositions: Array<[number, number]> = [];
    let bestHighlight: HighlightReplayPacket | null = null;

    const epCount = Math.max(1, task.episodeSeeds.length);
    const boutMaxSeconds = task.maxSimSeconds ?? req.maxSimSeconds;
    for (let e = 0; e < epCount; e++) {
      const epSeed = task.episodeSeeds[e];
      const redController = side === 'red' ? candidateCtrl : oppController;
      const blueController = side === 'red' ? oppController : candidateCtrl;

      const tel = evaluateSingleBout(world, redController, blueController, {
        episodeSeed: epSeed,
        maxSimSeconds: boutMaxSeconds,
        shapingWeight: req.shapingWeight,
        collectGuardSamples: task.collectGuardSamples && side === 'red' && e === 0,
        fullBodyUnlock: unlock,
      });

      if (side === 'red') {
        totalReward += tel.totalReward;
        blueRewardSum += tel.blueReward;
        win += tel.win;
        loss += tel.loss;
        damageDealt += tel.damageDealt;
        damageTaken += tel.damageTaken;
      } else {
        // Blue candidate's perspective: reward = blueReward, win = Red's loss!
        totalReward += tel.blueReward;
        blueRewardSum += tel.blueReward;
        win += tel.loss;
        loss += tel.win;
        damageDealt += tel.damageTaken;
        damageTaken += tel.damageDealt;
      }

      doubleHit += tel.doubleHit;
      draw += tel.draw;
      ringOut += tel.ringOut;
      disarms += tel.disarms;
      edgeAlignWeightedSum += tel.avgEdgeAlignment * tel.edgeSampleCount;
      edgeSampleCount += tel.edgeSampleCount;
      bladeBindSeconds += tel.bladeBindSeconds;
      parryCount += tel.parryCount;
      avgDistanceSum += tel.avgDistance;
      simSteps += tel.simSteps;

      if (tel.neutralHandPositions.length > 0 && neutralHandPositions.length < 32) {
        for (const pt of tel.neutralHandPositions) {
          neutralHandPositions.push(pt);
          if (neutralHandPositions.length >= 32) break;
        }
      }

      // Auto-capture deterministic highlight packet if exciting!
      if (task.captureHighlight) {
        const hlEval = evaluateHighlightExcitement(tel);
        if (
          hlEval &&
          (!bestHighlight || hlEval.excitementScore > bestHighlight.excitementScore)
        ) {
          const candSpec: HighlightReplayController = {
            kind: 'neural',
            weights: Array.from(candidatePolicy.getParams()),
            label: side === 'blue' ? `Blue G${req.generation}` : `Red G${req.generation}`,
            fullBodyUnlock: unlock,
          };
          const oppSpec: HighlightReplayController =
            task.opponent.kind === 'neural'
              ? {
                  kind: 'neural',
                  weights: Array.from(task.opponent.weights),
                  label: task.opponent.label,
                  fullBodyUnlock: unlock,
                }
              : {
                  kind: 'held_out',
                  botId: task.opponent.botId,
                  seed: task.opponent.seed,
                  label: `Bot (${task.opponent.botId})`,
                };

          bestHighlight = buildHighlightPacket({
            evalResult: hlEval,
            telemetry: tel,
            generation: req.generation,
            episodeSeed: epSeed,
            maxSimSeconds: boutMaxSeconds,
            simEnv: req.simEnv,
            redController: side === 'red' ? candSpec : oppSpec,
            blueController: side === 'red' ? oppSpec : candSpec,
          });
        }
      }
    }

    results.push({
      taskId: task.taskId,
      side,
      totalReward: totalReward / epCount,
      blueReward: blueRewardSum / epCount,
      win: win / epCount,
      loss: loss / epCount,
      doubleHit: doubleHit / epCount,
      draw: draw / epCount,
      ringOut,
      disarms,
      damageDealt: damageDealt / epCount,
      damageTaken: damageTaken / epCount,
      avgEdgeAlignment: edgeSampleCount > 0 ? edgeAlignWeightedSum / edgeSampleCount : 0,
      edgeSampleCount,
      bladeBindSeconds: bladeBindSeconds / epCount,
      parryCount: parryCount / epCount,
      avgDistance: avgDistanceSum / epCount,
      simSteps,
      boutsRun: epCount,
      neutralHandPositions,
      bestHighlight,
    });
  }

  return {
    type: 'eval_batch_result',
    requestId: req.requestId,
    results,
  };
}

async function handleProbe(req: WorkerProbeRequest): Promise<WorkerResponse> {
  const world = await getOrCreateWorld(req.simEnv);
  const result = runDefensiveProbeSuite(world, req.weights, req.fullBodyUnlock);
  return {
    type: 'probe_result',
    requestId: req.requestId,
    result,
  };
}

async function handleRobustness(req: WorkerRobustnessRequest): Promise<WorkerResponse> {
  const world = await getOrCreateWorld(req.simEnv);
  const result = await runPerturbationStressTest(
    world,
    req.weights,
    req.simEnv,
    req.fullBodyUnlock,
  );
  return {
    type: 'robustness_result',
    requestId: req.requestId,
    result,
  };
}

async function handleTournamentBatch(
  req: WorkerTournamentBatchRequest,
): Promise<WorkerResponse> {
  const results: TournamentMatchResult[] = [];
  for (const task of req.tasks) {
    const world = await getOrCreateWorld(task.simEnv);
    results.push(runTournamentMatchTask(world, task, req.maxSimSeconds));
  }
  return {
    type: 'tournament_batch_result',
    requestId: req.requestId,
    results,
  };
}

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

workerScope.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'eval_batch') {
      const response = await handleEvalBatch(req);
      workerScope.postMessage(response);
    } else if (req.type === 'probe') {
      const response = await handleProbe(req);
      workerScope.postMessage(response);
    } else if (req.type === 'robustness') {
      const response = await handleRobustness(req);
      workerScope.postMessage(response);
    } else if (req.type === 'tournament_batch') {
      const response = await handleTournamentBatch(req);
      workerScope.postMessage(response);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const errRes: WorkerResponse = {
      type: 'error',
      requestId: req.requestId,
      message,
    };
    workerScope.postMessage(errRes);
  }
};
