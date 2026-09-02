/**
 * Monte Carlo equity estimation — the only way bots "see" hand strength.
 *
 * A bot hands in its own cards and the public board; the estimator deals the
 * opponent random hole cards (optionally filtered to a modeled range),
 * completes the board, and tallies wins over many trials. Nothing here ever
 * touches the real opponent's cards or the live deck — the information set
 * is exactly what a human in that seat could compute.
 */

import { freshDeck, type Card } from './cards.js';
import { evaluateBest } from './evaluator.js';

export interface EquityOptions {
  trials: number;
  /** Accept/reject filter modeling the opponent's range. */
  opponentFilter?: (holeCards: [Card, Card]) => boolean;
}

export function estimateEquity(myCards: Card[], board: Card[], opts: EquityOptions): number {
  const { trials, opponentFilter } = opts;
  const known = [...myCards, ...board];
  const knownSet = new Set(known);
  const base = freshDeck().filter((c) => !knownSet.has(c));
  const need = 5 - board.length;

  let score = 0;
  for (let t = 0; t < trials; t++) {
    // Partial Fisher–Yates: shuffle enough positions to cover the trial's
    // draws plus the rejection sampler's furthest possible read (index 19).
    const deck = base.slice();
    const shuffleCount = Math.min(deck.length - 1, 24);
    for (let i = 0; i < shuffleCount; i++) {
      const j = i + Math.floor(Math.random() * (deck.length - i));
      [deck[i], deck[j]] = [deck[j], deck[i]];
    }

    let opp: [Card, Card] = [deck[0], deck[1]];
    if (opponentFilter) {
      // Rejection-sample a hand inside the modeled range; give up after a
      // few tries so an over-tight filter degrades to random, not a hang.
      let found = opponentFilter(opp);
      for (let attempt = 2; !found && attempt < 10; attempt++) {
        const i = attempt * 2;
        if (i + 1 >= deck.length) break;
        opp = [deck[i], deck[i + 1]];
        found = opponentFilter(opp);
      }
      if (!found) opp = [deck[0], deck[1]];
    }

    const oppSet = new Set(opp);
    const runout: Card[] = [];
    for (let i = 0; runout.length < need && i < deck.length; i++) {
      if (!oppSet.has(deck[i]) && deck[i] !== myCards[0] && deck[i] !== myCards[1]) {
        if (opp[0] !== deck[i] && opp[1] !== deck[i]) runout.push(deck[i]);
      }
    }

    const fullBoard = [...board, ...runout];
    const mine = evaluateBest([...myCards, ...fullBoard]).score;
    const theirs = evaluateBest([...opp, ...fullBoard]).score;
    if (mine > theirs) score += 1;
    else if (mine === theirs) score += 0.5;
  }
  return score / trials;
}

/** Category of the bot's current best made hand (0 = high card … 8). */
export function madeCategory(myCards: Card[], board: Card[]): number {
  if (board.length === 0) return 0;
  return evaluateBest([...myCards, ...board]).category;
}
