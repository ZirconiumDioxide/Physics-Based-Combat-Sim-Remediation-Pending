// Plain-English UI labels, tooltips, curated Showcase Presets, Cast grouping helpers,
// and high-impact floating callout filtering.
// 100% pure TypeScript (zero React/DOM/Three.js imports) so it stays headless-testable.

import type { ConflictLevelSelection } from '../src/sim/bioEconomics';
import {
  cloneMorphology,
  MORPHOLOGY_PRESETS,
  type MorphologyProfile,
} from '../src/sim/morphology';
import type {
  ArenaId,
  CombatEvent,
  MatchFormat,
  RulesetId,
  WeaponPresetId,
} from '../src/sim/types';
import {
  conservativeRating,
  ensureGlicko2,
} from '../src/rl/glicko2';
import { SKILL_TIERS, type CharacterProfile, type SkillTier } from '../src/storage/db';

export interface PlainLabelMeta {
  label: string;
  shortLabel: string;
  description: string;
}

export const RULESET_UI_LABELS: Record<RulesetId, PlainLabelMeta> = {
  hema_tournament: {
    label: 'HEMA Tournament (Federschwert)',
    shortLabel: 'Tournament',
    description:
      'Blunted steel feder scoring with 0.8s afterblow & referee clinch breaks',
  },
  earnest_duel: {
    label: 'Earnest Sword Duel (Sharp)',
    shortLabel: 'Earnest Duel',
    description:
      'Sharp steel in earnest: zero point stoppages, zero bells, zero clinch breaks',
  },
  hema_blossfechten: {
    label: 'Unarmored Sword Duel',
    shortLabel: 'Sword Duel',
    description:
      'Sharp steel duel; mutual double hits punish both fighters',
  },
  hema_harnischfechten: {
    label: 'Armored Plate Combat',
    shortLabel: 'Plate Combat',
    description:
      'Plate deflects slashes — win via maces, gap thrusts, or knockdowns',
  },
  unarmed_boxing: {
    label: 'Boxing',
    shortLabel: 'Boxing',
    description: 'Gloves only; upper-body impact scoring & knockdowns',
  },
  ring_out: {
    label: 'Ring-Out',
    shortLabel: 'Ring-Out',
    description: 'Knock your opponent off the elevated platform',
  },
  bio_economic: {
    label: 'Survival Stakes',
    shortLabel: 'Survival',
    description:
      'Real calories, multi-week healing costs & emergent surrender',
  },
};

export const CONFLICT_UI_LABELS: Record<ConflictLevelSelection, PlainLabelMeta> = {
  hidden_random: {
    label: 'Hidden Random',
    shortLabel: 'Hidden',
    description: "Each fighter's mindset stays secret until revealed in combat",
  },
  bloodlust: {
    label: 'Berserker',
    shortLabel: 'Berserker',
    description: 'Kills with zero fear of injury',
  },
  no_quarter: {
    label: 'No Mercy',
    shortLabel: 'No Mercy',
    description: 'Fights to kill; ignores surrender',
  },
  lethal: {
    label: 'Self-Defense',
    shortLabel: 'Self-Defense',
    description: 'Lethal if needed; stops if foe yields',
  },
  submission: {
    label: 'Non-Lethal',
    shortLabel: 'Non-Lethal',
    description: 'Subdue or disarm without killing',
  },
  social_fight: {
    label: 'Bar Fight',
    shortLabel: 'Bar Fight',
    description: 'Dominance shove; avoids serious injury',
  },
  combat_sport: {
    label: 'Sport Sparring',
    shortLabel: 'Sparring',
    description: 'Scores ruleset points',
  },
  evasion_flight: {
    label: 'Flee / Survive',
    shortLabel: 'Flee',
    description: 'Escape without fighting',
  },
  passive_compliance: {
    label: 'Non-Violent',
    shortLabel: 'Non-Violent',
    description: 'Yields & shields vitals without striking',
  },
};

export const WEAPON_UI_LABELS: Record<WeaponPresetId, { label: string; shortLabel: string }> = {
  arming_sword: { label: 'Arming Sword', shortLabel: 'Sword' },
  longsword: { label: 'Longsword (2H)', shortLabel: 'Longsword' },
  federschwert: { label: 'Federschwert (Blunt Training)', shortLabel: 'Feder' },
  spear: { label: 'Spear (2H)', shortLabel: 'Spear' },
  sword_buckler: { label: 'Sword & Buckler', shortLabel: 'Sword & Buckler' },
  mace: { label: 'War Mace', shortLabel: 'War Mace' },
  unarmed: { label: 'Bare-Knuckle (Alias)', shortLabel: 'Bare Fists' },
  unarmed_bare: { label: 'Bare-Knuckle Fists', shortLabel: 'Bare Fists' },
  boxing_gloves: { label: 'Boxing Gloves (12 oz)', shortLabel: 'Gloves' },
};

export const ARENA_UI_LABELS: Record<ArenaId, string> = {
  flat_duel: 'Flat Arena',
  pillars_obstacles: 'Pillars & Cover',
  elevated_ring: 'Ring-Out Platform',
  interactive_props: 'Props & Furniture',
  courtyard_ambush: 'Courtyard Ambush',
};

export function getRulesetUiMeta(id: RulesetId): PlainLabelMeta {
  return RULESET_UI_LABELS[id] ?? RULESET_UI_LABELS.hema_blossfechten;
}

export function getConflictUiMeta(id: ConflictLevelSelection): PlainLabelMeta {
  return CONFLICT_UI_LABELS[id] ?? CONFLICT_UI_LABELS.lethal;
}

export function getWeaponShortLabel(id: WeaponPresetId): string {
  return WEAPON_UI_LABELS[id]?.shortLabel ?? id.replace(/_/g, ' ');
}

export type ShowcasePresetId =
  | 'sword_duel'
  | 'david_vs_goliath'
  | 'courtyard_ambush'
  | 'misjudged_brawl'
  | 'heavyweight_boxing';

export interface ShowcasePreset {
  id: ShowcasePresetId;
  title: string;
  subtitle: string;
  matchFormat: MatchFormat;
  rulesetId: RulesetId;
  arenaId: ArenaId;
  friendlyFire: boolean;
  allowEscalation: boolean;
  redLoadout: WeaponPresetId;
  blueLoadout: WeaponPresetId;
  redMorphology: MorphologyProfile;
  blueMorphology: MorphologyProfile;
  redConflictLevel: ConflictLevelSelection;
  blueConflictLevel: ConflictLevelSelection;
  redName: string;
  blueName: string;
}

export const SHOWCASE_PRESETS: readonly ShowcasePreset[] = [
  {
    id: 'sword_duel',
    title: 'Sword Duel',
    subtitle: '1v1 Unarmored Arming Swords · Clean cuts & double-hit rules',
    matchFormat: '1v1',
    rulesetId: 'hema_blossfechten',
    arenaId: 'flat_duel',
    friendlyFire: true,
    allowEscalation: true,
    redLoadout: 'arming_sword',
    blueLoadout: 'arming_sword',
    redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
    blueMorphology: cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
    redConflictLevel: 'lethal',
    blueConflictLevel: 'lethal',
    redName: 'Red Duelist',
    blueName: 'Blue Duelist',
  },
  {
    id: 'david_vs_goliath',
    title: 'David vs. Goliath',
    subtitle: 'Agile 165 ms Prodigy vs. 249 kg Armored Ogre with Mace',
    matchFormat: '1v1',
    rulesetId: 'hema_harnischfechten',
    arenaId: 'flat_duel',
    friendlyFire: true,
    allowEscalation: true,
    redLoadout: 'sword_buckler',
    blueLoadout: 'mace',
    redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.glass_prodigy.profile),
    blueMorphology: cloneMorphology(MORPHOLOGY_PRESETS.ogre.profile),
    redConflictLevel: 'lethal',
    blueConflictLevel: 'no_quarter',
    redName: 'Prodigy',
    blueName: 'Armored Ogre',
  },
  {
    id: 'courtyard_ambush',
    title: 'Courtyard Ambush (1v3)',
    subtitle: 'Outnumbered 1v3 · Friendly Fire ON & trippable cobblestones',
    matchFormat: '1v3',
    rulesetId: 'hema_blossfechten',
    arenaId: 'courtyard_ambush',
    friendlyFire: true,
    allowEscalation: true,
    redLoadout: 'longsword',
    blueLoadout: 'arming_sword',
    redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.tall_outfighter.profile),
    blueMorphology: cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
    redConflictLevel: 'lethal',
    blueConflictLevel: 'lethal',
    redName: 'Lone Defender',
    blueName: 'Raider',
  },
  {
    id: 'misjudged_brawl',
    title: 'Misjudged Brawl',
    subtitle: 'Bar-Fight Brawler vs. Ruthless Killer · Escalation enabled',
    matchFormat: '1v1',
    rulesetId: 'bio_economic',
    arenaId: 'interactive_props',
    friendlyFire: true,
    allowEscalation: true,
    redLoadout: 'arming_sword',
    blueLoadout: 'arming_sword',
    redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.stocky_brawler.profile),
    blueMorphology: cloneMorphology(MORPHOLOGY_PRESETS.standard_human.profile),
    redConflictLevel: 'social_fight',
    blueConflictLevel: 'no_quarter',
    redName: 'Brawler',
    blueName: 'Ruthless Killer',
  },
  {
    id: 'heavyweight_boxing',
    title: 'Heavyweight Boxing',
    subtitle: '1v1 Unarmed Gloves · Staggers & knockdowns',
    matchFormat: '1v1',
    rulesetId: 'unarmed_boxing',
    arenaId: 'flat_duel',
    friendlyFire: false,
    allowEscalation: false,
    redLoadout: 'boxing_gloves',
    blueLoadout: 'boxing_gloves',
    redMorphology: cloneMorphology(MORPHOLOGY_PRESETS.stocky_brawler.profile),
    blueMorphology: cloneMorphology(MORPHOLOGY_PRESETS.stocky_brawler.profile),
    redConflictLevel: 'combat_sport',
    blueConflictLevel: 'combat_sport',
    redName: 'Red Boxer',
    blueName: 'Blue Boxer',
  },
];

// --- Grouped Cast Roster Helpers ---

const TIER_SUFFIX_RE = /\s*\((Novice|Adept|Veteran|Grandmaster)\)\s*$/i;

export function extractCharacterBaseName(name: string): string {
  const cleaned = name.replace(TIER_SUFFIX_RE, '').trim();
  return cleaned || name.trim() || 'Unnamed Fighter';
}

export interface CharacterRosterGroup {
  baseKey: string;
  baseName: string;
  highestElo: number;
  highestConservativeRating: number;
  latestCreatedAt: number;
  /** Map of SkillTier -> best (highest conservative rating / most trained) profile for that tier */
  byTier: Partial<Record<SkillTier, CharacterProfile>>;
  /** Available tiers ordered Novice -> Adept -> Veteran -> Grandmaster */
  tiers: SkillTier[];
  /** All raw profiles in this group */
  members: CharacterProfile[];
  /** Default representative profile (highest tier / highest conservative rating) */
  defaultProfile: CharacterProfile;
}

export function groupCharactersByBaseName(
  characters: CharacterProfile[],
): CharacterRosterGroup[] {
  const map = new Map<string, CharacterRosterGroup>();

  for (const profile of characters) {
    const baseName = extractCharacterBaseName(profile.name);
    const baseKey = baseName.toLowerCase();
    const score = conservativeRating(ensureGlicko2(profile.glicko, profile.elo));
    let grp = map.get(baseKey);
    if (!grp) {
      grp = {
        baseKey,
        baseName,
        highestElo: profile.elo,
        highestConservativeRating: score,
        latestCreatedAt: profile.createdAt,
        byTier: {},
        tiers: [],
        members: [],
        defaultProfile: profile,
      };
      map.set(baseKey, grp);
    }

    grp.members.push(profile);
    if (profile.elo > grp.highestElo) grp.highestElo = profile.elo;
    if (score > grp.highestConservativeRating) {
      grp.highestConservativeRating = score;
    }
    if (profile.createdAt > grp.latestCreatedAt) {
      grp.latestCreatedAt = profile.createdAt;
    }

    const existingForTier = grp.byTier[profile.skillTier];
    const existingScore = existingForTier
      ? conservativeRating(
          ensureGlicko2(existingForTier.glicko, existingForTier.elo),
        )
      : -Infinity;
    if (
      !existingForTier ||
      score > existingScore ||
      (score === existingScore &&
        profile.iterationsTrained > existingForTier.iterationsTrained)
    ) {
      grp.byTier[profile.skillTier] = profile;
    }
  }

  const groups = Array.from(map.values());
  for (const grp of groups) {
    grp.tiers = SKILL_TIERS.filter((tier) => Boolean(grp.byTier[tier]));
    const highestTier = grp.tiers[grp.tiers.length - 1];
    grp.defaultProfile =
      (highestTier ? grp.byTier[highestTier] : undefined) ?? grp.members[0];
  }

  groups.sort(
    (a, b) =>
      b.highestConservativeRating - a.highestConservativeRating ||
      b.highestElo - a.highestElo ||
      b.latestCreatedAt - a.latestCreatedAt,
  );
  return groups;
}

// --- High-Impact Floating 3D Callout Filtering ---

const HIGH_IMPACT_ALWAYS_SHOW = new Set<CombatEvent['type']>([
  'FRACTURE',
  'CRITICAL_BLEED',
  'DISARM',
  'FRIENDLY_FIRE',
  'TRIPPED',
  'YIELD',
  'SURRENDER_ACCEPTED',
  'SURRENDER_EXECUTED',
  'ESCALATION',
  'ESCAPED',
  'PERFIDY',
]);

/**
 * Suppresses noisy low-impact popups like `FLAT SLAP (0 dmg)`, routine parries,
 * and grazing light taps by default so only meaningful high-impact moments appear
 * above fighters' heads. Set `verbose = true` in the Debug drawer to see every event.
 */
export function shouldDisplayFloatingCallout(
  ev: Pick<CombatEvent, 'type' | 'damage' | 'heavy' | 'label'>,
  verbose = false,
): boolean {
  if (verbose) return true;

  if (ev.type === 'FLAT_SLAP') return false;
  if (HIGH_IMPACT_ALWAYS_SHOW.has(ev.type)) return true;

  const upperLabel = (ev.label ?? '').toUpperCase();
  if (upperLabel.includes('RING OUT') || upperLabel.includes('RING-OUT')) {
    return true;
  }

  // Only surface cuts, thrusts, and blunt blows when they are clean / heavy hits
  if (ev.type === 'CUT' || ev.type === 'THRUST' || ev.type === 'BLUNT') {
    return ev.heavy || ev.damage >= 10;
  }

  return false;
}

export function formatFloatingCalloutLabel(
  ev: Pick<CombatEvent, 'type' | 'damage' | 'heavy' | 'label'>,
  verbose = false,
): string {
  if (verbose) return ev.label;

  switch (ev.type) {
    case 'CUT':
      return `CLEAN CUT (${Math.round(ev.damage)})`;
    case 'THRUST':
      return `CLEAN THRUST (${Math.round(ev.damage)})`;
    case 'BLUNT':
      return ev.heavy
        ? `HEAVY IMPACT (${Math.round(ev.damage)})`
        : `SOLID HIT (${Math.round(ev.damage)})`;
    case 'FRACTURE':
      return ev.label.toUpperCase().includes('FRACTURE')
        ? ev.label
        : 'FRACTURE';
    case 'CRITICAL_BLEED':
      return 'CRITICAL BLEED';
    case 'DISARM':
      return 'DISARM';
    case 'FRIENDLY_FIRE':
      return 'FRIENDLY FIRE';
    case 'TRIPPED':
      return 'TRIPPED';
    case 'YIELD':
    case 'SURRENDER_ACCEPTED':
      return 'SURRENDER';
    case 'SURRENDER_EXECUTED':
      return 'NO MERCY';
    case 'PERFIDY':
      return 'PERFIDY!';
    case 'ESCALATION':
      return 'ESCALATED';
    case 'ESCAPED':
      return 'ESCAPED';
    default:
      return ev.label;
  }
}

export type TrainingSessionPresetId = 'quick' | 'standard' | 'master';

export const TRAINING_SESSION_PRESETS: ReadonlyArray<{
  id: TrainingSessionPresetId;
  label: string;
  targetIterations: number;
  hint: string;
}> = [
  {
    id: 'quick',
    label: 'Quick Session',
    targetIterations: 250,
    hint: '250 iters · Fast fundamentals',
  },
  {
    id: 'standard',
    label: 'Standard',
    targetIterations: 1000,
    hint: '1,000 iters · Balanced fighter',
  },
  {
    id: 'master',
    label: 'Overnight Master',
    targetIterations: 5000,
    hint: '5,000 iters · Grandmaster league',
  },
];

// --- Comprehensive Plain-English Technical Glossary (Tooltips) ---

export interface TechnicalTooltipEntry {
  title: string;
  body: string;
}

export type TechnicalTooltipKey =
  | 'glicko2'
  | 'rating_rd'
  | 'rating_volatility'
  | 'conservative_rating'
  | 'rl2_dppo'
  | 'legacy_es'
  | 'scripted_kickstart'
  | 'plr'
  | 'psi'
  | 'pbt_population'
  | 'meta_rl_loops'
  | 'kickstart_teacher'
  | 'freeze_motor_decoder'
  | 'domain_randomize'
  | 'co_evolve_morphology'
  | 'kl_divergence'
  | 'policy_entropy'
  | 'moe_experts'
  | 'met_intensity'
  | 'vo2_max'
  | 'atp_pcr'
  | 'epoc_o2_debt'
  | 'mechanical_metabolic_watts'
  | 'head_g_force'
  | 'consciousness_perfusion'
  | 'bone_fragility'
  | 'reaction_delay'
  | 'bio_economic_roi'
  | 'dynamic_escalation'
  | 'afterblow_window';

export const TECHNICAL_TOOLTIPS: Record<
  TechnicalTooltipKey,
  TechnicalTooltipEntry
> = {
  glicko2: {
    title: 'Glicko-2 Skill Rating',
    body: 'Tracks both estimated skill (centered at 1000) and confidence (± RD). Unlike classic Elo, Glicko-2 knows when a fighter has only played a few bouts versus being battle-tested.',
  },
  rating_rd: {
    title: 'Rating Deviation (± RD)',
    body: 'Measures uncertainty in a fighter’s skill rating. New fighters start with high RD (Provisional); playing more bouts shrinks RD until the rating is Verified (± 75 or lower).',
  },
  rating_volatility: {
    title: 'Rating Volatility (σ)',
    body: 'Tracks how consistently a fighter performs. Surprising upsets raise volatility so the rating adapts faster to sudden skill breakthroughs or slumps.',
  },
  conservative_rating: {
    title: 'Conservative Rank (Rating − 2×RD)',
    body: 'Standings rank fighters by the bottom of their 95% confidence band (Rating minus 2×RD). This stops lucky low-sample rookies from leapfrogging proven veterans.',
  },
  rl2_dppo: {
    title: 'RL 2.0 (DPPO + GRU + MoE + PBT)',
    body: 'Deep reinforcement learning engine. Fighters learn combat through trial and error using short-term memory (GRU), specialized movement experts (MoE), and a parallel league (PBT).',
  },
  legacy_es: {
    title: 'Legacy ES (Evolution Strategies)',
    body: 'Older gradient-free evolutionary trainer that mutates small neural networks in pairs and keeps mutations that win more bouts.',
  },
  scripted_kickstart: {
    title: 'Scripted Kickstart (BC)',
    body: 'Behavioral Cloning warm-up: early iterations imitate a competent scripted swordsman so the AI learns stance, range, and clean strikes fast instead of flailing randomly.',
  },
  plr: {
    title: 'PLR (Prioritized Level Replay)',
    body: 'Automatically replays arenas and matchups where the fighter struggled or made surprising mistakes, focusing practice where it yields the biggest skill jump.',
  },
  psi: {
    title: 'PSI (Adversarial Hard Starts)',
    body: 'Occasionally spawns fighters mid-attack, off-balance, or cornered so they learn emergency defense, footwork recovery, and parries under pressure.',
  },
  pbt_population: {
    title: 'PBT League Population',
    body: 'Population-Based Training trains multiple fighters in parallel. Periodically, the lowest-ranked fighter copies the best fighter’s weights and explores slightly mutated training settings.',
  },
  meta_rl_loops: {
    title: 'Meta-RL Multi-Loop Trials',
    body: 'Runs consecutive rounds against the same opponent without wiping episodic memory, teaching the AI to read habits and adapt mid-match.',
  },
  kickstart_teacher: {
    title: 'Kickstart Distillation Teacher',
    body: 'Steers a brand-new student toward an existing Cast fighter’s style during early training, then fades away so the student can surpass its mentor.',
  },
  freeze_motor_decoder: {
    title: 'Freeze Motor Decoder',
    body: 'Locks the low-level muscle coordination layer while letting high-level tactics re-learn—useful for adapting an existing fighter to a new weapon or ruleset.',
  },
  domain_randomize: {
    title: 'Domain Randomization',
    body: 'Randomizes weapons, body builds, and opponent mindsets each bout so the trained AI becomes a versatile generalist rather than overfitting to one matchup.',
  },
  co_evolve_morphology: {
    title: 'Co-Evolve Body Build',
    body: 'Lets the training league mutate physical traits (height, mass, reach, speed) alongside combat tactics to discover effective body-and-style combinations.',
  },
  kl_divergence: {
    title: 'KL Divergence',
    body: 'Measures how much the fighter’s decision habits changed in a single training step. Keeping KL small prevents sudden skill collapse.',
  },
  policy_entropy: {
    title: 'Action Entropy',
    body: 'Measures how exploratory or unpredictable the AI’s moves are. High entropy early helps discover new techniques; lower entropy later sharpens execution.',
  },
  moe_experts: {
    title: 'Mixture of Experts (MoE)',
    body: 'Four specialized neural sub-skills (Footwork, Guard, Strike, Recover) blended in real time based on range, balance, and opponent threat.',
  },
  met_intensity: {
    title: 'MET (Metabolic Equivalent)',
    body: 'Real-time exertion multiple of resting metabolism. 1 MET = resting quietly, 4–12 MET = sustained aerobic fighting, >12 MET = all-out anaerobic surge.',
  },
  vo2_max: {
    title: 'VO2 Max (mL/kg/min)',
    body: 'Peak aerobic oxygen uptake—how much sustained power the lungs and heart can deliver continuously. Blood loss lowers effective VO2 Max in real time.',
  },
  atp_pcr: {
    title: 'ATP-PCr Burst Reserve',
    body: 'Immediate explosive muscle fuel powering lunges, sprints, and heavy swings for ~6–10 seconds. Recharges quickly during brief pauses in action.',
  },
  epoc_o2_debt: {
    title: 'O2 Debt / EPOC (kJ)',
    body: 'Accumulated anaerobic oxygen debt from fighting above VO2 Max. High debt drives lactic acidosis, slowing swings and forcing recovery breathing.',
  },
  mechanical_metabolic_watts: {
    title: 'Mechanical vs. Metabolic Watts',
    body: 'Mechanical Watts is physical torque power applied to joints and weapons. Because human muscles are ~24% efficient, Metabolic Watts is ~4× higher plus resting basal burn.',
  },
  head_g_force: {
    title: 'Head G-Force & CNS Shock',
    body: 'Measures linear and rotational head acceleration from impacts. Heavy concussive jolts spike CNS shock, impairing balance or causing an instant knockout.',
  },
  consciousness_perfusion: {
    title: 'Consciousness & Blood Perfusion',
    body: 'Combines blood volume perfusion and central nervous system clarity. Severe hemorrhage or a concussive head impact drops consciousness to 0% (incapacitation).',
  },
  bone_fragility: {
    title: 'Bone Fragility',
    body: 'Scales structural impact tolerance. Higher fragility makes heavy blunt impacts and clean cuts fracture limbs or ribs sooner.',
  },
  reaction_delay: {
    title: 'Neural Reaction Delay (ms)',
    body: 'Human visual-motor latency before reacting to an incoming strike (160–320 ms human: ~165 ms elite prodigy, ~210 ms average, ~285 ms heavy juggernaut; enable Superhuman Override for <160 ms).',
  },
  bio_economic_roi: {
    title: 'Bio-Economic Net ROI',
    body: 'Weighs victory reward against real calories burned and multi-week injury healing costs. A costly win can still be a net loss for survival.',
  },
  dynamic_escalation: {
    title: 'Dynamic Escalation',
    body: 'Allows a fighter in a restrained mindset (like Bar Fight) to escalate to Lethal Self-Defense if the opponent draws blood or uses deadly force.',
  },
  afterblow_window: {
    title: 'Afterblow Window',
    body: 'Brief post-hit window in historical swordsmanship: if a struck fighter lands a simultaneous counter-cut before falling, both sides suffer a Double Hit penalty.',
  },
};

