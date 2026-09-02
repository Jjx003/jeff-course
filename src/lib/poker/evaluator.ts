/**
 * Poker hand evaluation for the free-play engine.
 *
 * `evaluateBest` takes 5–7 cards and returns a single comparable score
 * (bigger wins) plus a human-readable name. Scores encode the category and
 * up to five tiebreak ranks in base 15, so two hands compare with `>`.
 */

import { rankOf, suitOf, type Card } from './cards.js';

export const CATEGORY_NAMES = [
  'High Card',
  'Pair',
  'Two Pair',
  'Three of a Kind',
  'Straight',
  'Flush',
  'Full House',
  'Four of a Kind',
  'Straight Flush'
] as const;

const RANK_NAMES: Record<number, string> = {
  2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight',
  9: 'Nine', 10: 'Ten', 11: 'Jack', 12: 'Queen', 13: 'King', 14: 'Ace'
};

const PLURALS: Record<number, string> = {
  2: 'Twos', 3: 'Threes', 4: 'Fours', 5: 'Fives', 6: 'Sixes', 7: 'Sevens', 8: 'Eights',
  9: 'Nines', 10: 'Tens', 11: 'Jacks', 12: 'Queens', 13: 'Kings', 14: 'Aces'
};

export interface HandValue {
  score: number;
  category: number;
  name: string;
}

function encode(category: number, tiebreaks: number[]): number {
  let score = category;
  for (let i = 0; i < 5; i++) score = score * 15 + (tiebreaks[i] ?? 0);
  return score;
}

/** Highest straight top-rank in a set of distinct ranks, or 0. Handles the wheel. */
function straightTop(distinct: number[]): number {
  const set = new Set(distinct);
  if (set.has(14)) set.add(1); // wheel ace
  for (let top = 14; top >= 5; top--) {
    let run = true;
    for (let r = top; r > top - 5; r--) {
      if (!set.has(r)) { run = false; break; }
    }
    if (run) return top;
  }
  return 0;
}

/** Evaluate exactly five cards. */
export function evaluate5(cards: Card[]): HandValue {
  const ranks = cards.map(rankOf).sort((a, b) => b - a);
  const suits = cards.map(suitOf);
  const isFlush = suits.every((s) => s === suits[0]);

  const counts = new Map<number, number>();
  for (const r of ranks) counts.set(r, (counts.get(r) ?? 0) + 1);
  // Sort by count desc, then rank desc: [[rank, count], …]
  const groups = [...counts.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0]);
  const distinct = groups.map(([r]) => r);
  const sTop = straightTop(distinct);

  if (isFlush && sTop) {
    return { score: encode(8, [sTop]), category: 8, name: sTop === 14 ? 'Royal Flush' : `Straight Flush, ${RANK_NAMES[sTop]} high` };
  }
  if (groups[0][1] === 4) {
    return { score: encode(7, [groups[0][0], groups[1][0]]), category: 7, name: `Four of a Kind, ${PLURALS[groups[0][0]]}` };
  }
  if (groups[0][1] === 3 && groups[1][1] === 2) {
    return { score: encode(6, [groups[0][0], groups[1][0]]), category: 6, name: `Full House, ${PLURALS[groups[0][0]]} over ${PLURALS[groups[1][0]]}` };
  }
  if (isFlush) {
    return { score: encode(5, ranks), category: 5, name: `Flush, ${RANK_NAMES[ranks[0]]} high` };
  }
  if (sTop) {
    return { score: encode(4, [sTop]), category: 4, name: `Straight, ${RANK_NAMES[sTop]} high` };
  }
  if (groups[0][1] === 3) {
    const kickers = distinct.slice(1);
    return { score: encode(3, [groups[0][0], ...kickers]), category: 3, name: `Three of a Kind, ${PLURALS[groups[0][0]]}` };
  }
  if (groups[0][1] === 2 && groups[1][1] === 2) {
    return {
      score: encode(2, [groups[0][0], groups[1][0], groups[2][0]]),
      category: 2,
      name: `Two Pair, ${PLURALS[groups[0][0]]} and ${PLURALS[groups[1][0]]}`
    };
  }
  if (groups[0][1] === 2) {
    return { score: encode(1, [groups[0][0], ...distinct.slice(1)]), category: 1, name: `Pair of ${PLURALS[groups[0][0]]}` };
  }
  return { score: encode(0, ranks), category: 0, name: `${RANK_NAMES[ranks[0]]} High` };
}

/** Best five-card hand from 5, 6, or 7 cards. */
export function evaluateBest(cards: Card[]): HandValue {
  if (cards.length === 5) return evaluate5(cards);
  let best: HandValue | null = null;
  const n = cards.length;
  // Choose 5 of n by excluding (n - 5) indices.
  if (n === 6) {
    for (let skip = 0; skip < 6; skip++) {
      const hand = cards.filter((_, i) => i !== skip);
      const v = evaluate5(hand);
      if (!best || v.score > best.score) best = v;
    }
    return best!;
  }
  for (let a = 0; a < n - 1; a++) {
    for (let b = a + 1; b < n; b++) {
      const hand = cards.filter((_, i) => i !== a && i !== b);
      const v = evaluate5(hand);
      if (!best || v.score > best.score) best = v;
    }
  }
  return best!;
}
