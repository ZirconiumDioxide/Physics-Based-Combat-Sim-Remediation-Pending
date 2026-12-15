/// <reference lib="webworker" />
// Dedicated Off-Main-Thread RL 2.0 Learner Web Worker
// Holds persistent per-agent PPOUpdater instances (preserving AdamW first/second moments & adaptive klCoef)
// so 60 FPS Three.js rendering on the main thread is NEVER blocked by Truncated-BPTT backprop!

import { DEFAULT_RL2_ARCH, RL2ActorCritic } from './network';
import { PPOUpdater } from './ppo';
import type {
  LearnerWorkerRequest,
  LearnerWorkerResponse,
} from './workerTypes';

const updaters = new Map<number, PPOUpdater>();
let cachedTeacherId: string | null = null;
let cachedTeacherNet: RL2ActorCritic | null = null;

function getOrCreateUpdater(agentId: number, initialParams?: Float32Array): PPOUpdater {
  let updater = updaters.get(agentId);
  if (!updater) {
    const net = new RL2ActorCritic(DEFAULT_RL2_ARCH, 700 + agentId * 53, initialParams);
    updater = new PPOUpdater(net, 900 + agentId * 37, 0.2);
    updaters.set(agentId, updater);
  } else if (initialParams) {
    updater.network.setParams(initialParams);
  }
  return updater;
}

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

workerScope.onmessage = (event: MessageEvent<LearnerWorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'reset_all') {
      updaters.clear();
      cachedTeacherId = null;
      cachedTeacherNet = null;
      const resp: LearnerWorkerResponse = {
        type: 'ack',
        requestId: msg.requestId,
      };
      workerScope.postMessage(resp);
      return;
    }

    if (msg.type === 'clone_agent') {
      const src = updaters.get(msg.sourceAgentId);
      const dst = getOrCreateUpdater(msg.targetAgentId, msg.params);
      dst.klCoef = msg.klCoef;
      if (src) {
        dst.optimizer.m.set(src.optimizer.m);
        dst.optimizer.v.set(src.optimizer.v);
        dst.optimizer.stepCount = src.optimizer.stepCount;
      } else {
        dst.optimizer.reset();
      }
      const resp: LearnerWorkerResponse = {
        type: 'ack',
        requestId: msg.requestId,
      };
      workerScope.postMessage(resp);
      return;
    }

    if (msg.type === 'ppo_update') {
      const updater = getOrCreateUpdater(msg.agentId, msg.params);
      if (msg.klCoef !== undefined) {
        updater.klCoef = msg.klCoef;
      }

      // Resolve cached frozen kickstarting teacher if provided
      let teacherNet: RL2ActorCritic | null = null;
      if (msg.teacherId) {
        if (cachedTeacherId === msg.teacherId && cachedTeacherNet) {
          teacherNet = cachedTeacherNet;
        } else if (msg.teacherPolicyJson) {
          const loaded = RL2ActorCritic.fromJSON(msg.teacherPolicyJson);
          const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
            loaded.network,
            loaded.proprioRms,
            loaded.contextRms,
            updater.network.arch,
          );
          cachedTeacherId = msg.teacherId;
          cachedTeacherNet = upgraded.network;
          teacherNet = cachedTeacherNet;
        }
      } else if (msg.teacherPolicyJson) {
        const loaded = RL2ActorCritic.fromJSON(msg.teacherPolicyJson);
        const upgraded = RL2ActorCritic.upgradeCheckpointToArch(
          loaded.network,
          loaded.proprioRms,
          loaded.contextRms,
          updater.network.arch,
        );
        teacherNet = upgraded.network;
      } else {
        cachedTeacherId = null;
        cachedTeacherNet = null;
      }

      const stats = updater.update(
        msg.trajectory,
        msg.rewardWeights,
        {
          ...msg.hyperparams,
          teacherPolicy: teacherNet,
          distillCoef: msg.distillCoef,
          distillDecayIters: msg.distillDecayIters,
          currentIteration: msg.currentIteration,
          scriptedKickstartIters: msg.scriptedKickstartIters,
          kickstartWeight: msg.kickstartWeight,
        },
        msg.freezeMotorDecoder,
      );
      const updatedParams = updater.network.cloneParams();
      const resp: LearnerWorkerResponse = {
        type: 'ppo_update_result',
        requestId: msg.requestId,
        agentId: msg.agentId,
        updatedParams,
        stats,
      };
      workerScope.postMessage(resp, [updatedParams.buffer as ArrayBuffer]);
      return;
    }
  } catch (err) {
    const resp: LearnerWorkerResponse = {
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    };
    workerScope.postMessage(resp);
  }
};
