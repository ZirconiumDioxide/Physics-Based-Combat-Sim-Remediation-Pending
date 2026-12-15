// Native Bun Headless Rollout Worker for the CLI Cast Baker (`bun run train:cast`)
// Zero React/DOM/Three/Next imports. Reuses 1 CombatWorld instance via reset()/reconfigure().

import { morphologyFullSignature } from '../src/sim/morphology';
import type { PhysicsProfileId } from '../src/sim/types';
import { CombatWorld } from '../src/sim/world';
import type { TrainerSimEnv } from '../src/rl/trainer/types';
import { RunningMeanStd } from '../src/rl/v2/normalizer';
import { getTrajectoryTransferables } from '../src/rl/v2/ppo';
import { collectRL2RolloutBatch } from '../src/rl/v2/rolloutCollector';
import type {
  RolloutCollectRequest,
  RolloutCollectResponse,
  WorkerErrorMsg,
} from '../src/rl/v2/workerTypes';

type BunWorkerRequest =
  | RolloutCollectRequest
  | { type: 'shutdown'; requestId: number };

type BunWorkerResponse =
  | RolloutCollectResponse
  | { type: 'shutdown_ack'; requestId: number }
  | WorkerErrorMsg;

let cachedWorld: CombatWorld | null = null;
let cachedEnvKey = '';
let cachedProfile: PhysicsProfileId = 'train_fast';

function envKey(env: TrainerSimEnv, profile: PhysicsProfileId): string {
  return `${profile}|${env.rulesetId}|${env.arenaId}|${env.redLoadout}|${env.blueLoadout}|${morphologyFullSignature(env.redMorphology)}|${morphologyFullSignature(env.blueMorphology)}|${env.redConflictLevel ?? ''}|${env.blueConflictLevel ?? ''}`;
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
      redConflictLevel: env.redConflictLevel,
      blueConflictLevel: env.blueConflictLevel,
      allowEscalation: env.allowEscalation,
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
        redConflictLevel: env.redConflictLevel,
        blueConflictLevel: env.blueConflictLevel,
        allowEscalation: env.allowEscalation,
      },
      true,
    );
    cachedEnvKey = key;
  }
  return cachedWorld;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<BunWorkerRequest>) => void | Promise<void>) | null;
  postMessage: (msg: BunWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = async (event: MessageEvent<BunWorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'shutdown') {
      if (cachedWorld) {
        cachedWorld.dispose();
        cachedWorld = null;
      }
      workerScope.postMessage({ type: 'shutdown_ack', requestId: msg.requestId });
      return;
    }

    if (msg.type === 'collect_rollout') {
      const world = await getReusableWorld(msg.simEnv, msg.physicsProfile ?? 'train_fast');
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
        captureHighlight: false,
        collectGuardSamples: false,
        numLoops: msg.numLoops,
        recordScriptedTargets: msg.recordScriptedTargets,
        daggerBeta: msg.daggerBeta,
      });

      const response: RolloutCollectResponse = {
        type: 'rollout_result',
        requestId: msg.requestId,
        ...summary,
      };
      workerScope.postMessage(response, getTrajectoryTransferables(summary.trajectory));
    }
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
