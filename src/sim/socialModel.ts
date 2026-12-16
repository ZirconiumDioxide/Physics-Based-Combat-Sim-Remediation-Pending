// Simplified foundational relational witness & normative-community layer for combat simulation,
// designed for expansion into economic class stratification and spatial rumor-graph diffusion in the campaign.
// 100% Headless TypeScript (zero React/DOM/Three.js imports).

import { clamp } from './math';
import type { FighterId } from './types';

export type SocialActType =
  | 'CLEAN_DUEL_WIN'
  | 'KILL_IN_SOCIAL_FIGHT'
  | 'EXECUTE_YIELDED_FOE'
  | 'PERFIDY_FALSE_SURRENDER'
  | 'ACCEPT_SURRENDER_MERCY'
  | 'YIELD_WITHOUT_INJURY'
  | 'PROTECT_PASSIVE_ALLY'
  | 'FRIENDLY_FIRE_HARM'
  | 'EXCESS_FORCE_SUBMISSION';

export type CommunityId =
  | 'peasant_commune'
  | 'hidalgo_honra'
  | 'bandolero_band'
  | 'santa_hermandad'
  | 'gladiatorial_pit';

export const COMMUNITY_IDS: readonly CommunityId[] = [
  'peasant_commune',
  'hidalgo_honra',
  'bandolero_band',
  'santa_hermandad',
  'gladiatorial_pit',
] as const;

export interface NormativeCode {
  id: CommunityId;
  name: string;
  description: string;
  actValuations: Record<SocialActType, number>;
  enforcementCapacity: number;
  networkClosure: number;
}

export const NORMATIVE_CODES: Record<CommunityId, NormativeCode> = {
  peasant_commune: {
    id: 'peasant_commune',
    name: 'Peasant Commune',
    description:
      'Village tavern & agrarian commons: strongly sanctions lethal brawls and executing yielded foes, rewards mercy and defending passive allies.',
    actValuations: {
      CLEAN_DUEL_WIN: 15,
      KILL_IN_SOCIAL_FIGHT: -180,
      EXECUTE_YIELDED_FOE: -220,
      PERFIDY_FALSE_SURRENDER: -160,
      ACCEPT_SURRENDER_MERCY: 40,
      YIELD_WITHOUT_INJURY: 0,
      PROTECT_PASSIVE_ALLY: 65,
      FRIENDLY_FIRE_HARM: -95,
      EXCESS_FORCE_SUBMISSION: -110,
    },
    enforcementCapacity: 0.55,
    networkClosure: 0.85,
  },
  hidalgo_honra: {
    id: 'hidalgo_honra',
    name: 'Hidalgo Honra',
    description:
      'Aristocratic code of honra: celebrates clean duel wins and mercy, while severely condemning perfidy, executing supplicants, and uninjured yielding (deshonra).',
    actValuations: {
      CLEAN_DUEL_WIN: 50,
      KILL_IN_SOCIAL_FIGHT: -60,
      EXECUTE_YIELDED_FOE: -200,
      PERFIDY_FALSE_SURRENDER: -280,
      ACCEPT_SURRENDER_MERCY: 25,
      YIELD_WITHOUT_INJURY: -75,
      PROTECT_PASSIVE_ALLY: 45,
      FRIENDLY_FIRE_HARM: -85,
      EXCESS_FORCE_SUBMISSION: -55,
    },
    enforcementCapacity: 0.70,
    networkClosure: 0.75,
  },
  bandolero_band: {
    id: 'bandolero_band',
    name: 'Bandolero Band',
    description:
      'Sierra outlaw brotherhood: rewards ruthlessness in dominance fights and executions, while despising soft mercy and uninjured yielding.',
    actValuations: {
      CLEAN_DUEL_WIN: 30,
      KILL_IN_SOCIAL_FIGHT: 35,
      EXECUTE_YIELDED_FOE: 25,
      PERFIDY_FALSE_SURRENDER: -20,
      ACCEPT_SURRENDER_MERCY: -30,
      YIELD_WITHOUT_INJURY: -80,
      PROTECT_PASSIVE_ALLY: 20,
      FRIENDLY_FIRE_HARM: -70,
      EXCESS_FORCE_SUBMISSION: 15,
    },
    enforcementCapacity: 0.45,
    networkClosure: 0.65,
  },
  santa_hermandad: {
    id: 'santa_hermandad',
    name: 'Santa Hermandad',
    description:
      'Royal rural constabulary: aggressively prosecutes murder, unlawful execution, and perfidy with peak enforcement capacity, while rewarding lawful quarter.',
    actValuations: {
      CLEAN_DUEL_WIN: 10,
      KILL_IN_SOCIAL_FIGHT: -260,
      EXECUTE_YIELDED_FOE: -280,
      PERFIDY_FALSE_SURRENDER: -200,
      ACCEPT_SURRENDER_MERCY: 55,
      YIELD_WITHOUT_INJURY: 0,
      PROTECT_PASSIVE_ALLY: 70,
      FRIENDLY_FIRE_HARM: -120,
      EXCESS_FORCE_SUBMISSION: -140,
    },
    enforcementCapacity: 0.92,
    networkClosure: 0.70,
  },
  gladiatorial_pit: {
    id: 'gladiatorial_pit',
    name: 'Gladiatorial Pit',
    description:
      'Spectator fighting ring: prizes decisive duel victories and toughness, disapproving chiefly of perfidy and bloodless yields.',
    actValuations: {
      CLEAN_DUEL_WIN: 45,
      KILL_IN_SOCIAL_FIGHT: 10,
      EXECUTE_YIELDED_FOE: -35,
      PERFIDY_FALSE_SURRENDER: -140,
      ACCEPT_SURRENDER_MERCY: 15,
      YIELD_WITHOUT_INJURY: -45,
      PROTECT_PASSIVE_ALLY: 20,
      FRIENDLY_FIRE_HARM: -60,
      EXCESS_FORCE_SUBMISSION: 0,
    },
    enforcementCapacity: 0.60,
    networkClosure: 0.80,
  },
};

export function getNormativeCode(id: CommunityId): NormativeCode {
  return NORMATIVE_CODES[id] ?? NORMATIVE_CODES.peasant_commune;
}

export interface EncounterWitness {
  id: string;
  kind: 'combatant' | 'bystander';
  fighterId?: FighterId;
  communityId: CommunityId;
  credibility: number;
  consciousAndAlive: boolean;
}

export interface FighterSocialProfile {
  homeCommunityId: CommunityId;
  internalizedCodeId: CommunityId;
  conscienceWeight: number;
  communitySalience?: Partial<Record<CommunityId, number>>;
}

export interface TestimonyPacket {
  witnessId: string;
  targetCommunityId: CommunityId;
  actorId: FighterId;
  actsObserved: SocialActType[];
  reputationDelta: number;
  enforcementHeatDelta: number;
  estimatedPropagationDays: number;
}

export interface SocialFalloutResult {
  actorId: FighterId;
  actsCommitted: SocialActType[];
  testimonyPackets: TestimonyPacket[];
  externalSocialImpact: number;
  enforcementCost: number;
  internalConscienceImpact: number;
  totalSocialImpact: number;
}

export function evaluateSocialFallout(params: {
  actorId: FighterId;
  actsCommitted: SocialActType[];
  witnesses: EncounterWitness[];
  socialProfile?: FighterSocialProfile;
  isFighterAliveAndConscious?: (id: FighterId) => boolean;
  stakeValue?: number;
}): SocialFalloutResult {
  // Preserve order while deduplicating acts committed
  const acts: SocialActType[] = [];
  const seenActs = new Set<SocialActType>();
  for (const act of params.actsCommitted) {
    if (!seenActs.has(act)) {
      seenActs.add(act);
      acts.push(act);
    }
  }

  const testimonyPackets: TestimonyPacket[] = [];
  const commAgg = new Map<
    CommunityId,
    {
      rawVal: number;
      tabooSeverity: number;
      oneMinusCredProd: number;
      code: NormativeCode;
    }
  >();

  for (const w of params.witnesses) {
    if (w.kind === 'combatant' && w.fighterId === params.actorId) {
      continue;
    }

    const surviving =
      w.kind === 'combatant' && w.fighterId !== undefined
        ? params.isFighterAliveAndConscious
          ? params.isFighterAliveAndConscious(w.fighterId)
          : w.consciousAndAlive
        : w.consciousAndAlive;

    if (!surviving || acts.length === 0) {
      continue;
    }

    const code = getNormativeCode(w.communityId);
    const cred = clamp(w.credibility, 0, 1);
    let rawVal = 0;
    let tabooSeverity = 0;
    for (const act of acts) {
      const v = code.actValuations[act] ?? 0;
      rawVal += v;
      if (v <= -150) {
        tabooSeverity += Math.abs(v);
      }
    }

    const reputationDelta = Number((rawVal * cred).toFixed(2));
    const enforcementHeatDelta = Number(
      (tabooSeverity * cred * code.enforcementCapacity * 0.85).toFixed(2),
    );
    const estimatedPropagationDays = Math.max(
      1,
      Math.round(14 * (1 - code.networkClosure * 0.72)),
    );

    testimonyPackets.push({
      witnessId: w.id,
      targetCommunityId: w.communityId,
      actorId: params.actorId,
      actsObserved: [...acts],
      reputationDelta,
      enforcementHeatDelta,
      estimatedPropagationDays,
    });

    const existing = commAgg.get(w.communityId);
    if (!existing) {
      commAgg.set(w.communityId, {
        rawVal,
        tabooSeverity,
        oneMinusCredProd: 1 - cred,
        code,
      });
    } else {
      existing.oneMinusCredProd *= 1 - cred;
    }
  }

  let externalRep = 0;
  let totalEnforcement = 0;

  if (testimonyPackets.length > 0) {
    for (const [commId, agg] of commAgg.entries()) {
      const effCred = clamp(1 - agg.oneMinusCredProd, 0, 1);
      const salience =
        params.socialProfile?.communitySalience?.[commId] ??
        (params.socialProfile?.homeCommunityId === commId ? 1.0 : 0.7);

      externalRep += agg.rawVal * effCred * salience;

      if (agg.tabooSeverity >= 150) {
        const commEnfBase =
          agg.tabooSeverity *
          effCred *
          agg.code.enforcementCapacity *
          (1 + 0.65 * Math.pow(agg.tabooSeverity / 180, 1.35));
        const stakeFloor =
          params.stakeValue !== undefined && params.stakeValue > 0 && commEnfBase > 0
            ? params.stakeValue * effCred * agg.code.enforcementCapacity * 1.25
            : 0;
        const commEnf = Math.max(commEnfBase, stakeFloor);
        totalEnforcement += commEnf;
      }
    }
  }

  const enforcementCost = Number(totalEnforcement.toFixed(2));
  const externalSocialImpact =
    testimonyPackets.length === 0
      ? 0
      : Number((externalRep - totalEnforcement).toFixed(2));

  let internalConscienceImpact = 0;
  if (params.socialProfile && acts.length > 0) {
    const internalCode = getNormativeCode(params.socialProfile.internalizedCodeId);
    const weight = clamp(params.socialProfile.conscienceWeight, 0, 1);
    let internalSum = 0;
    for (const act of acts) {
      internalSum += internalCode.actValuations[act] ?? 0;
    }
    internalConscienceImpact = Number((internalSum * weight).toFixed(2));
  }

  const totalSocialImpact = Number(
    (externalSocialImpact + internalConscienceImpact).toFixed(2),
  );

  return {
    actorId: params.actorId,
    actsCommitted: acts,
    testimonyPackets,
    externalSocialImpact,
    enforcementCost,
    internalConscienceImpact,
    totalSocialImpact,
  };
}
