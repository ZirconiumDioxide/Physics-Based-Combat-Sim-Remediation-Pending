/// <reference lib="webworker" />
// Dedicated RL 2.0 Rollout Web Worker (Zero WASM Leaks — Reuses 1 CombatWorld via reset())
// Collects on-policy RolloutTrajectories & transfers Float32Array buffers zero-copy.

import { morphologyFullSignature } from '../../sim/morphology';
import type { PhysicsProfileId } from '../../sim/types';
import { CombatWorld } from '../../sim/world';
import { runDefensiveProbeSuite, runPerturbationStressTest } from '../probeTask';
import { runTournamentMatchTask } from '../trainer/tournament';
import type { TrainerSimEnv } from '../trainer/types';
import { RunningMeanStd } from './normalizer';
import { getTrajectoryTransferables } from './ppo';
import { collectRL2RolloutBatch } from './rolloutCollector';
import type {
  RolloutWorkerRequest,
  RolloutWorkerResponse,
} from './workerTypes';

let cachedWorld: CombatWorld | null = null;
let cachedEnvKey = '';
let cachedProfile: PhysicsProfileId = 'train_fast';

function envKey(env: TrainerSimEnv, profile: PhysicsProfileId): string {
  return `${profile}|${env.rulesetId}|${env.arenaId}|${env.redLoadout}|${env.blueLoadout}|${morphologyFullSignature(env.redMorphology)}|${morphologyFullSignature(env.blueMorphology)}`;
}

async function getReusableWorld(
  env: TrainerSimEnv,
  profile: PhysicsProfileId = 'train_fast',
): Promise<CombatWorld> {
  const key = envKey(env, profile);
  if (!cachedWorld || cachedProfile !== profile) {
    if (cachedWorld) {
      cachedWorld.dispose();
    }
    cachedWorld = await CombatWorld.create({
      rulesetId: env.rulesetId,
      arenaId: env.arenaId,
      redLoadout: env.redLoadout,
      blueLoadout: env.blueLoadout,
      redMorphology: env.redMorphology,
      blueMorphology: env.blueMorphology,
      physicsProfile: profile,
      terminateOnClinchStalemate: profile === 'train_fast',
      seed: 2025,
    });
    cachedProfile = profile;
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

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

workerScope.onmessage = async (event: MessageEvent<RolloutWorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'collect_rollout') {
      const world = await getReusableWorld(
        msg.simEnv,
        msg.physicsProfile ?? 'train_fast',
      );
      const proprioRms = RunningMeanStd.fromJSON(msg.proprioRms);
      const contextRms = RunningMeanStd.fromJSON(msg.contextRms);

      const summary = collectRL2RolloutBatch({
        world,
        simEnv: msg.simEnv,
        policyParams: msg.policyParams,
        proprioRms,
        contextRms,
        rewardWeights: msg.rewardWeights,
        opponents: msg.opponents,
        scenarios: msg.scenarios,
        targetControlSteps: msg.targetControlSteps,
        maxSimSeconds: msg.maxSimSeconds,
        shapingWeight: msg.shapingWeight,
        fullBodyUnlock: msg.fullBodyUnlock,
        generation: msg.generation,
        seed: msg.seed,
        captureHighlight: msg.captureHighlight,
        collectGuardSamples: msg.collectGuardSamples,
        numLoops: msg.numLoops,
        recordScriptedTargets: msg.recordScriptedTargets,
        daggerBeta: msg.daggerBeta,
      });

      const response: RolloutWorkerResponse = {
        type: 'rollout_result',
        requestId: msg.requestId,
        ...summary,
      };
      workerScope.postMessage(response, getTrajectoryTransferables(summary.trajectory));
      return;
    }

    if (msg.type === 'rl2_probe') {
      const world = await getReusableWorld(msg.simEnv, 'visual_high');
      const result = runDefensiveProbeSuite(world, msg.policyJson, msg.fullBodyUnlock);
      const response: RolloutWorkerResponse = {
        type: 'rl2_probe_result',
        requestId: msg.requestId,
        result,
      };
      workerScope.postMessage(response);
      return;
    }

    if (msg.type === 'rl2_robustness') {
      const world = await getReusableWorld(msg.simEnv, 'visual_high');
      const result = await runPerturbationStressTest(
        world,
        msg.policyJson,
        msg.simEnv,
        msg.fullBodyUnlock,
      );
      const response: RolloutWorkerResponse = {
        type: 'rl2_robustness_result',
        requestId: msg.requestId,
        result,
      };
      workerScope.postMessage(response);
      return;
    }

    if (msg.type === 'rl2_tournament_batch') {
      const results = [];
      for (const task of msg.tasks) {
        const world = await getReusableWorld(task.simEnv);
        results.push(runTournamentMatchTask(world, task, msg.maxSimSeconds));
      }
      const response: RolloutWorkerResponse = {
        type: 'rl2_tournament_batch_result',
        requestId: msg.requestId,
        results,
      };
      workerScope.postMessage(response);
      return;
    }
  } catch (err) {
    const response: RolloutWorkerResponse = {
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    };
    workerScope.postMessage(response);
  }
};
