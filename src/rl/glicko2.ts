// Pure TypeScript Mark Glickman Glicko-2 Rating System
// Centered cleanly at defaultRating = 1000 (RD = 350, volatility = 0.06, tau = 0.5, scale = 173.7178)
// 100% headless TypeScript — zero React/DOM/external dependencies.

export const DEFAULT_GLICKO2_RATING = 1000;
export const DEFAULT_GLICKO2_RD = 350;
export const DEFAULT_GLICKO2_VOLATILITY = 0.06;
export const GLICKO2_TAU = 0.5;
export const GLICKO2_SCALE = 173.7178;
export const GLICKO2_EPSILON = 1e-6;
export const MIN_GLICKO2_RD = 30;
export const MAX_GLICKO2_RD = 350;
export const MIN_GLICKO2_RATING = 300;
export const MAX_GLICKO2_RATING = 3000;

export type RatingConfidenceBadge = 'Provisional' | 'Establishing' | 'Verified';

export interface Glicko2Rating {
  rating: number;
  rd: number;
  volatility: number;
  matchesPlayed: number;
}

export interface Glicko2Match {
  opponent: Glicko2Rating;
  score: 0 | 0.5 | 1 | number;
}

function clampVal(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function toMu(rating: number): number {
  return (rating - DEFAULT_GLICKO2_RATING) / GLICKO2_SCALE;
}

function toPhi(rd: number): number {
  return rd / GLICKO2_SCALE;
}

function gPhi(phi: number): number {
  return 1 / Math.sqrt(1 + (3 * phi * phi) / (Math.PI * Math.PI));
}

function expectedScore(mu: number, muJ: number, phiJ: number): number {
  const exponent = clampVal(-gPhi(phiJ) * (mu - muJ), -40, 40);
  return 1 / (1 + Math.exp(exponent));
}

export function createDefaultGlicko2(
  rating = DEFAULT_GLICKO2_RATING,
  rd = DEFAULT_GLICKO2_RD,
  volatility = DEFAULT_GLICKO2_VOLATILITY,
  matchesPlayed = 0,
): Glicko2Rating {
  return {
    rating: clampVal(rating, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING),
    rd: clampVal(rd, MIN_GLICKO2_RD, MAX_GLICKO2_RD),
    volatility: clampVal(volatility, 0.01, 0.5),
    matchesPlayed: Math.max(0, Math.floor(Number.isFinite(matchesPlayed) ? matchesPlayed : 0)),
  };
}

/**
 * Backward-compatible migration helper for older saved Elo-only records.
 * Preserves the numeric Elo rating on our 1000-centered scale with provisional uncertainty.
 */
export function fromLegacyElo(elo?: number, matchesPlayed = 0): Glicko2Rating {
  const hasExplicit = typeof elo === 'number' && Number.isFinite(elo);
  const rating = hasExplicit
    ? clampVal(elo, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING)
    : DEFAULT_GLICKO2_RATING;
  const safeMatches = Math.max(
    0,
    Math.floor(Number.isFinite(matchesPlayed) ? matchesPlayed : 0),
  );
  const rd =
    safeMatches > 0
      ? clampVal(DEFAULT_GLICKO2_RD / Math.sqrt(1 + safeMatches * 0.25), 55, DEFAULT_GLICKO2_RD)
      : hasExplicit
        ? 200
        : DEFAULT_GLICKO2_RD;

  return {
    rating,
    rd,
    volatility: DEFAULT_GLICKO2_VOLATILITY,
    matchesPlayed: safeMatches,
  };
}

/**
 * Normalizes an optional/partial Glicko2Rating or falls back cleanly to fromLegacyElo().
 */
export function ensureGlicko2(
  glicko?: Partial<Glicko2Rating> | null,
  legacyElo?: number,
  fallbackMatches = 0,
): Glicko2Rating {
  if (
    glicko &&
    typeof glicko.rating === 'number' &&
    Number.isFinite(glicko.rating) &&
    typeof glicko.rd === 'number' &&
    Number.isFinite(glicko.rd)
  ) {
    return createDefaultGlicko2(
      glicko.rating,
      glicko.rd,
      typeof glicko.volatility === 'number' && Number.isFinite(glicko.volatility)
        ? glicko.volatility
        : DEFAULT_GLICKO2_VOLATILITY,
      typeof glicko.matchesPlayed === 'number' && Number.isFinite(glicko.matchesPlayed)
        ? glicko.matchesPlayed
        : fallbackMatches,
    );
  }
  return fromLegacyElo(legacyElo, fallbackMatches);
}

/**
 * Conservative lower-bound skill estimate (rating - 2 * RD, ~95% confidence floor).
 * Prevents lucky low-sample provisional flukes from outranking proven veterans.
 */
export function conservativeRating(g: Glicko2Rating): number {
  return g.rating - 2 * g.rd;
}

/**
 * Human-readable confidence tier based on Rating Deviation (RD).
 */
export function ratingConfidenceBadge(rd: number): RatingConfidenceBadge {
  if (!Number.isFinite(rd) || rd > 120) return 'Provisional';
  if (rd > 75) return 'Establishing';
  return 'Verified';
}

export function formatGlicko2(g: Glicko2Rating): string {
  return `${Math.round(g.rating)} ± ${Math.round(g.rd)}`;
}

/**
 * Mark Glickman's full Glicko-2 update over a rating period of 0 or more matches,
 * using the Illinois root-finding algorithm for volatility (sigma') convergence.
 */
export function updateGlicko2(
  player: Glicko2Rating,
  matches: ReadonlyArray<Glicko2Match>,
  tau = GLICKO2_TAU,
): Glicko2Rating {
  const safeTau = Math.max(0.05, Number.isFinite(tau) ? tau : GLICKO2_TAU);
  const mu = toMu(clampVal(player.rating, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING));
  const phi = toPhi(clampVal(player.rd, MIN_GLICKO2_RD, MAX_GLICKO2_RD));
  const sigma = clampVal(player.volatility, 0.01, 0.5);
  const matchesPlayed = Math.max(0, Math.floor(player.matchesPlayed || 0));

  // If no matches were played in this rating period, RD expands slightly by volatility
  if (!matches || matches.length === 0) {
    const phiStar = Math.sqrt(phi * phi + sigma * sigma);
    return {
      rating: clampVal(player.rating, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING),
      rd: clampVal(phiStar * GLICKO2_SCALE, MIN_GLICKO2_RD, MAX_GLICKO2_RD),
      volatility: sigma,
      matchesPlayed,
    };
  }

  // Step 3 & 4: Compute estimated variance v and improvement delta
  let vInv = 0;
  let sumGrad = 0;

  for (let i = 0; i < matches.length; i++) {
    const m = matches[i];
    const oppMu = toMu(clampVal(m.opponent.rating, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING));
    const oppPhi = toPhi(clampVal(m.opponent.rd, MIN_GLICKO2_RD, MAX_GLICKO2_RD));
    const g = gPhi(oppPhi);
    const e = expectedScore(mu, oppMu, oppPhi);
    const s = clampVal(m.score, 0, 1);

    vInv += g * g * e * (1 - e);
    sumGrad += g * (s - e);
  }

  if (vInv <= 1e-12) {
    return {
      rating: clampVal(player.rating, MIN_GLICKO2_RATING, MAX_GLICKO2_RATING),
      rd: clampVal(player.rd, MIN_GLICKO2_RD, MAX_GLICKO2_RD),
      volatility: sigma,
      matchesPlayed: matchesPlayed + matches.length,
    };
  }

  const v = 1 / vInv;
  const delta = v * sumGrad;
  const deltaSq = delta * delta;
  const phiSq = phi * phi;

  // Step 5: Compute new volatility sigma' via Illinois algorithm
  const a = Math.log(sigma * sigma);
  const tauSq = safeTau * safeTau;

  const f = (x: number): number => {
    const ex = Math.exp(clampVal(x, -30, 30));
    const denom = phiSq + v + ex;
    const term1 = (ex * (deltaSq - phiSq - v - ex)) / (2 * denom * denom);
    const term2 = (x - a) / tauSq;
    return term1 - term2;
  };

  let A = a;
  let B: number;
  if (deltaSq > phiSq + v) {
    B = Math.log(deltaSq - phiSq - v);
  } else {
    let k = 1;
    while (f(a - k * safeTau) < 0 && k < 100) {
      k += 1;
    }
    B = a - k * safeTau;
  }

  let fA = f(A);
  let fB = f(B);

  let iter = 0;
  while (Math.abs(B - A) > GLICKO2_EPSILON && iter < 100) {
    iter += 1;
    const denom = fB - fA;
    if (Math.abs(denom) < 1e-14) break;
    const C = A + ((A - B) * fA) / denom;
    const fC = f(C);

    if (fC * fB <= 0) {
      A = B;
      fA = fB;
    } else {
      fA *= 0.5;
    }
    B = C;
    fB = fC;
  }

  const sigmaPrime = clampVal(Math.exp(A / 2), 0.01, 0.5);

  // Step 6: Update rating deviation to pre-rating period value phi*
  const phiStar = Math.sqrt(phiSq + sigmaPrime * sigmaPrime);

  // Step 7: Update rating and RD
  const phiPrime = 1 / Math.sqrt(1 / (phiStar * phiStar) + 1 / v);
  const muPrime = mu + phiPrime * phiPrime * sumGrad;

  // Step 8: Convert back to 1000-centered scale
  const nextRating = clampVal(
    muPrime * GLICKO2_SCALE + DEFAULT_GLICKO2_RATING,
    MIN_GLICKO2_RATING,
    MAX_GLICKO2_RATING,
  );
  const nextRd = clampVal(
    phiPrime * GLICKO2_SCALE,
    MIN_GLICKO2_RD,
    MAX_GLICKO2_RD,
  );

  return {
    rating: nextRating,
    rd: nextRd,
    volatility: sigmaPrime,
    matchesPlayed: matchesPlayed + matches.length,
  };
}
