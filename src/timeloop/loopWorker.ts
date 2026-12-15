// Milestone 4.6: Next.js Module Web Worker for Parallel "Burn N Loops" Search
// Initializes Rapier3D WASM once and reuses a leak-free CombatWorld per encounter/profile.
// 100% headless TypeScript (zero React/DOM/Three.js imports).

import type { CombatWorld } from '../sim/world';
import { resolveEncounterSim } from './encounters';
import { createEncounterWorld, isWorldCompatibleWithPlan, runSingleLoop } from './loopRunner';
import type {
  LoopWorkerRequest,
  LoopWorkerResponse,
} from './loopSearcher';
import type {
  EncounterCharacterOverrides,
  EncounterConfig,
  LoopResult,
  TimelinePlan,
} from './types';

let cachedWorld: CombatWorld | null = null;
let cachedKey = '';

function buildWorldCacheKey(
  encounter: EncounterConfig,
  plan: TimelinePlan,
  overrides?: EncounterCharacterOverrides,
): string {
  const overrideIds = overrides
    ? Object.entries(overrides)
        .map(([k, v]) => `${k}:${v?.id ?? ''}:${v?.iterationsTrained ?? 0}`)
        .sort()
        .join(',')
    : '';
  return `${encounter.id}|${plan.physicsProfile}|${overrideIds}`;
}

function hydratePlan(plan: TimelinePlan): TimelinePlan {
  return {
    ...plan,
    lockedPrefixActions: plan.lockedPrefixActions
      ? plan.lockedPrefixActions.map((a) =>
          a instanceof Float32Array ? a : new Float32Array(a),
        )
      : undefined,
    latentBiasKnots: plan.latentBiasKnots
      ? plan.latentBiasKnots instanceof Float32Array
        ? plan.latentBiasKnots
        : new Float32Array(plan.latentBiasKnots)
      : undefined,
  };
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<LoopWorkerRequest>) => void | Promise<void>) | null;
  postMessage: (msg: LoopWorkerResponse) => void;
};

workerScope.onmessage = async (event: MessageEvent<LoopWorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'shutdown') {
      if (cachedWorld) {
        cachedWorld.dispose();
        cachedWorld = null;
        cachedKey = '';
      }
      workerScope.postMessage({ type: 'shutdown_ack', requestId: msg.requestId });
      return;
    }

    if (msg.type === 'evaluate_batch') {
      const results: Array<{ candidateIndex: number; result: LoopResult }> = [];
      const resolved = resolveEncounterSim(msg.encounter, msg.characterOverrides);

      for (const item of msg.plans) {
        const plan = hydratePlan(item.plan);
        const key = buildWorldCacheKey(msg.encounter, plan, msg.characterOverrides);
        if (!cachedWorld || cachedKey !== key || !isWorldCompatibleWithPlan(cachedWorld, plan)) {
          if (cachedWorld) {
            cachedWorld.dispose();
          }
          cachedWorld = await createEncounterWorld(resolved, plan);
          cachedKey = key;
        }

        const result = await runSingleLoop({
          encounter: msg.encounter,
          plan,
          loopNumber: item.loopNumber,
          world: cachedWorld,
          characterOverrides: msg.characterOverrides,
          mentalStrain: item.mentalStrain,
          enableMentalStrain: item.enableMentalStrain,
        });
        results.push({ candidateIndex: item.candidateIndex, result });
      }

      workerScope.postMessage({
        type: 'batch_result',
        requestId: msg.requestId,
        results,
      });
    }
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
