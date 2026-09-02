/**
 * Card primitives for the free-play poker engine.
 *
 * Cards use the same compact notation as game.yaml scenarios: rank char
 * (2-9, T, J, Q, K, A) + suit char (h, d, c, s), e.g. "Ah", "Td".
 * Pure, dependency-free, safe to import anywhere (client or server).
 */

export type Card = string;

export const RANK_CHARS = '23456789TJQKA';
export const SUIT_CHARS = ['h', 'd', 'c', 's'] as const;

/** Numeric rank 2–14 (ace high). */
export function rankOf(card: Card): number {
  return RANK_CHARS.indexOf(card[0].toUpperCase()) + 2;
}

export function suitOf(card: Card): string {
  return card[1].toLowerCase();
}

export function freshDeck(): Card[] {
  const deck: Card[] = [];
  for (const r of RANK_CHARS) for (const s of SUIT_CHARS) deck.push(r + s);
  return deck;
}

/** Fisher–Yates in place. */
export function shuffle<T>(items: T[]): T[] {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

/** A shuffled deck with the given cards removed. */
export function deckWithout(known: Card[]): Card[] {
  const gone = new Set(known);
  return shuffle(freshDeck().filter((c) => !gone.has(c)));
}

/**
 * Chen formula: a compact, well-known preflop hand-strength score.
 * Used for bot preflop decisions and for approximating "top X%" ranges.
 * Range roughly −1.5 (72o) to 20 (AA).
 */
export function chenScore(a: Card, b: Card): number {
  const ra = rankOf(a);
  const rb = rankOf(b);
  const hi = Math.max(ra, rb);
  const lo = Math.min(ra, rb);

  const HIGH_POINTS: Record<number, number> = { 14: 10, 13: 8, 12: 7, 11: 6 };
  let score = HIGH_POINTS[hi] ?? hi / 2;

  if (ra === rb) return Math.max(5, score * 2);

  if (suitOf(a) === suitOf(b)) score += 2;

  const gap = hi - lo - 1;
  if (gap === 1) score -= 1;
  else if (gap === 2) score -= 2;
  else if (gap === 3) score -= 4;
  else if (gap >= 4) score -= 5;

  // Connector bonus for low straight-makers.
  if (gap <= 1 && hi < 12) score += 1;

  return score;
}

/**
 * Chen-score cutoff such that hands scoring >= the cutoff make up roughly
 * the top `fraction` of all 1,326 starting combos. Precomputed once from the
 * full enumeration, so "top 30% range" is a one-comparison filter.
 */
const chenCutoffs: Array<{ score: number; cumulative: number }> = (() => {
  const combos: Array<{ score: number }> = [];
  const deck = freshDeck();
  for (let i = 0; i < deck.length; i++) {
    for (let j = i + 1; j < deck.length; j++) {
      combos.push({ score: chenScore(deck[i], deck[j]) });
    }
  }
  combos.sort((x, y) => y.score - x.score);
  const out: Array<{ score: number; cumulative: number }> = [];
  combos.forEach((c, idx) => out.push({ score: c.score, cumulative: (idx + 1) / combos.length }));
  return out;
})();

export function chenCutoffForTopFraction(fraction: number): number {
  if (fraction >= 1) return -Infinity;
  for (const entry of chenCutoffs) {
    if (entry.cumulative >= fraction) return entry.score;
  }
  return -Infinity;
}
