/**
 * Bot opponents for free play.
 *
 * Every bot runs the same loop the course teaches a human to run:
 *
 *   1. Estimate equity (Monte Carlo over the opponent's possible hands —
 *      random hands for the simple bots, a modeled range for the shark).
 *   2. Price the decision (needed equity, break-even bluff math).
 *   3. Pick a line from a personality-specific policy, with mixed
 *      frequencies so no bot is a deterministic chart.
 *
 * Bots receive only a `BotView` (see engine.ts): own cards, board, pot,
 * stacks, action history, and observable session tendencies. Your hole
 * cards and the deck are not in the type, so no difficulty level can cheat.
 *
 * Each difficulty has a designed, learnable leak:
 *   easy   — "Callie": loose-passive calling station. Calls far too wide,
 *            almost never bluffs, only raises monsters. Beat her by value
 *            betting relentlessly and never bluffing.
 *   medium — "Rocky": by-the-book TAG. Correct prices, honest c-bets,
 *            semi-bluffs draws… and folds a touch too often to big bets.
 *            Beat him with well-priced aggression.
 *   hard   — "Vera": models your range from your actions, defends toward
 *            MDF, balances bluffs by size, and adapts to how often you
 *            fold. Beat her by staying balanced yourself.
 */

import { chenCutoffForTopFraction, chenScore, type Card } from './cards.js';
import { estimateEquity, madeCategory } from './equity.js';
import type { BotView } from './engine.js';

export type Difficulty = 'easy' | 'medium' | 'hard';

export interface BotProfile {
  id: Difficulty;
  name: string;
  emoji: string;
  tagline: string;
  leak: string;
}

export const BOT_PROFILES: BotProfile[] = [
  {
    id: 'easy',
    name: 'Callie',
    emoji: '🐟',
    tagline: 'Loose-passive calling station. Peels almost anything, raises only monsters, never bluffs.',
    leak: 'Calls way too wide — value bet her relentlessly and never bluff.'
  },
  {
    id: 'medium',
    name: 'Rocky',
    emoji: '🧱',
    tagline: 'By-the-book TAG. Correct pot-odds calls, honest c-bets, semi-bluffs his draws.',
    leak: 'Respects big bets a little too much — well-priced aggression moves him.'
  },
  {
    id: 'hard',
    name: 'Vera',
    emoji: '🦈',
    tagline: 'Reads your range from your actions, defends toward MDF, balances her bluffs — and adapts to you.',
    leak: 'No built-in leak. If you fold too much she bluffs more; if you call too much she value bets thinner.'
  }
];

export interface BotDecision {
  action: 'fold' | 'check' | 'call' | 'bet' | 'raise';
  /** Total committed this street for bet/raise. */
  toTotal?: number;
  /** Step-by-step reasoning, revealed after the hand as a training aid. */
  reasoning: string[];
}

const TRIALS: Record<Difficulty, number> = { easy: 90, medium: 320, hard: 520 };

const pct = (x: number) => `${Math.round(x * 100)}%`;
const roll = (p: number) => Math.random() < p;

// ── Range modeling (hard bot only) ───────────────────────────────────────

/**
 * Approximate the opponent's range from their own public actions. Preflop
 * aggression narrows the range band (via Chen-score percentile cutoffs);
 * each postflop bet/raise narrows it further. This is exactly the "assign a
 * range, then tighten it street by street" habit the course teaches.
 */
function modelOpponentRange(view: BotView): { fraction: number; label: string } {
  const oppPre = view.actions.filter((a) => a.street === 'preflop' && a.actor !== actorOf(view) && a.kind !== 'blind');
  let fraction = 1;
  let label = 'any two cards';
  const raises = oppPre.filter((a) => a.kind === 'raise' || a.kind === 'bet').length;
  if (raises >= 2) {
    fraction = 0.12;
    label = 'a three-bet range (top ~12%)';
  } else if (raises === 1) {
    fraction = 0.35;
    label = 'an opening range (top ~35%)';
  } else if (oppPre.some((a) => a.kind === 'call')) {
    fraction = 0.6;
    label = 'a calling range (top ~60%)';
  }
  const postAggro = view.actions.filter(
    (a) => a.street !== 'preflop' && a.actor !== actorOf(view) && (a.kind === 'bet' || a.kind === 'raise')
  ).length;
  if (postAggro > 0) {
    fraction = Math.max(0.08, fraction * Math.pow(0.7, postAggro));
    label += `, tightened by ${postAggro} postflop bet${postAggro > 1 ? 's' : ''}`;
  }
  return { fraction, label };
}

/** Which seat name the viewer occupies in the action log ('villain' for bots). */
function actorOf(_view: BotView): 'villain' {
  return 'villain';
}

// ── Shared arithmetic ────────────────────────────────────────────────────

function potNow(view: BotView): number {
  return view.pot + view.myCommitted + view.oppCommitted;
}

function neededEquity(view: BotView): number {
  return view.toCall / (potNow(view) + view.toCall);
}

/** Clamp a target total-commit to the legal window. */
function sizeTo(view: BotView, target: number): number {
  const min = view.minRaiseTo ?? 0;
  const max = view.maxRaiseTo ?? 0;
  return Math.max(min, Math.min(max, Math.round(target)));
}

function openBetTo(view: BotView, fraction: number): number {
  // No bet outstanding: bet fraction-of-pot on top of current committed.
  return sizeTo(view, view.myCommitted + Math.round(fraction * Math.max(potNow(view), view.blinds[1] * 2)));
}

function raiseTo(view: BotView, fraction: number): number {
  // Facing a bet: call it, then raise fraction of the resulting pot.
  const potAfterCall = potNow(view) + view.toCall;
  return sizeTo(view, view.oppCommitted + Math.round(fraction * potAfterCall));
}

// ── Preflop ──────────────────────────────────────────────────────────────

function decidePreflop(d: Difficulty, view: BotView): BotDecision {
  const [c1, c2] = view.myCards as [Card, Card];
  const chen = chenScore(c1, c2);
  const reasoning: string[] = [
    `Preflop hand strength (Chen score): ${chen.toFixed(1)} — roughly ${describeChen(chen)} of starting hands.`
  ];
  const bb = view.blinds[1];
  const facingRaise = view.toCall > 0 && view.toCall > (view.position === 'dealer' ? bb / 2 : 0);

  if (d === 'easy') {
    if (facingRaise) {
      const bigRaise = view.toCall > bb * 4;
      if (chen >= 9 && roll(0.6)) {
        reasoning.push('Big hand — Callie finally raises.');
        return { action: 'raise', toTotal: raiseTo(view, 0.8), reasoning };
      }
      if (bigRaise && chen < 4.5) {
        reasoning.push('Even Callie folds pure trash to a big raise.');
        return { action: 'fold', reasoning };
      }
      reasoning.push('Callie likes to see flops — she calls.');
      return { action: 'call', reasoning };
    }
    if (chen >= 10 && roll(0.5)) {
      reasoning.push('Monster in the hole — min-raise to "build the pot".');
      return { action: 'raise', toTotal: sizeTo(view, view.oppCommitted + bb), reasoning };
    }
    reasoning.push('Any two can win — limp/check and see a flop.');
    return view.toCall > 0 ? { action: 'call', reasoning } : { action: 'check', reasoning };
  }

  if (d === 'medium') {
    if (facingRaise) {
      if (chen >= 11) {
        reasoning.push('Premium — three-bet for value.');
        return { action: 'raise', toTotal: raiseTo(view, 0.9), reasoning };
      }
      const price = neededEquity(view);
      // Chen ≥ ~6 hands defend a normal raise; tighter vs big sizings.
      const defendCutoff = view.toCall > bb * 5 ? 8 : 6;
      if (chen >= defendCutoff) {
        reasoning.push(`Playable hand getting ${pct(price)} pot odds — call and play a flop.`);
        return { action: 'call', reasoning };
      }
      reasoning.push('Not strong enough against a raise — disciplined fold.');
      return { action: 'fold', reasoning };
    }
    if (view.position === 'dealer') {
      if (chen >= 5.5) {
        reasoning.push('Top-half hand on the button — standard open to 2.5bb.');
        return { action: 'raise', toTotal: sizeTo(view, Math.round(bb * 2.5)), reasoning };
      }
      reasoning.push('Bottom-half hand — fold the button, wait for a better spot.');
      return { action: 'fold', reasoning };
    }
    // BB facing a limp: raise good hands, check the rest.
    if (chen >= 8 && roll(0.8)) {
      reasoning.push('Strong hand in the big blind vs a limp — raise for value.');
      return { action: 'raise', toTotal: sizeTo(view, bb * 3), reasoning };
    }
    reasoning.push('Check the option and see a flop.');
    return view.toCall > 0 ? { action: 'call', reasoning } : { action: 'check', reasoning };
  }

  // hard — Vera
  if (facingRaise) {
    const price = neededEquity(view);
    if (chen >= 10 || (chen <= 4 && chen >= 3 && roll(0.1))) {
      const isBluff = chen < 10;
      reasoning.push(
        isBluff
          ? 'Occasional light three-bet to stay unpredictable.'
          : 'Premium — three-bet for value.'
      );
      return { action: 'raise', toTotal: raiseTo(view, 1.0), reasoning };
    }
    // Heads-up BB defense is wide: price-driven, MDF-aware.
    const defendCutoff = view.toCall > bb * 5 ? 6.5 : 4.5;
    if (chen >= defendCutoff) {
      reasoning.push(`Getting ${pct(price)} — heads-up you defend wide, MDF says don't over-fold.`);
      return { action: 'call', reasoning };
    }
    reasoning.push('Bottom of the range even for a wide defense — fold.');
    return { action: 'fold', reasoning };
  }
  if (view.position === 'dealer') {
    if (chen >= 4 || roll(0.25)) {
      const size = roll(0.7) ? 2.2 : 3;
      reasoning.push('Heads-up button opens are wide (~80%) — raise.');
      return { action: 'raise', toTotal: sizeTo(view, Math.round(bb * size)), reasoning };
    }
    reasoning.push('True bottom of the deck — fold and lose the minimum.');
    return { action: 'fold', reasoning };
  }
  if (chen >= 7.5 && roll(0.7)) {
    reasoning.push('Punish the limp — raise the big blind.');
    return { action: 'raise', toTotal: sizeTo(view, bb * 3.5), reasoning };
  }
  reasoning.push('Take the free flop.');
  return view.toCall > 0 ? { action: 'call', reasoning } : { action: 'check', reasoning };
}

function describeChen(chen: number): string {
  if (chen >= 10) return 'the top 5%';
  if (chen >= 8) return 'the top 15%';
  if (chen >= 6) return 'the top 35%';
  if (chen >= 4.5) return 'the top 55%';
  return 'the bottom half';
}

// ── Postflop ─────────────────────────────────────────────────────────────

function decidePostflop(d: Difficulty, view: BotView): BotDecision {
  const reasoning: string[] = [];

  // 1. Equity — vs random hands, or vs a modeled range for Vera.
  let filter: ((cards: [Card, Card]) => boolean) | undefined;
  if (d === 'hard') {
    const range = modelOpponentRange(view);
    if (range.fraction < 1) {
      const cutoff = chenCutoffForTopFraction(range.fraction);
      filter = ([a, b]) => chenScore(a, b) >= cutoff;
      reasoning.push(`Your line looks like ${range.label} — equity is measured against that, not random cards.`);
    }
  }
  const eq = estimateEquity(view.myCards, view.board, { trials: TRIALS[d], opponentFilter: filter });
  const made = madeCategory(view.myCards, view.board);
  const drawish = made <= 1 && view.street !== 'river' && eq >= 0.3;
  reasoning.push(
    `Estimated equity: ${pct(eq)} (${TRIALS[d]} simulated runouts${filter ? ' vs your modeled range' : ' vs a random hand'}).`
  );

  const session = view.session;
  const adapt = d === 'hard' && session.handsPlayed >= 6;

  if (view.toCall > 0) return facingBet(d, view, eq, drawish, adapt, reasoning);
  return noBetYet(d, view, eq, made, drawish, adapt, reasoning);
}

function facingBet(
  d: Difficulty,
  view: BotView,
  eq: number,
  drawish: boolean,
  adapt: boolean,
  reasoning: string[]
): BotDecision {
  const price = neededEquity(view);
  reasoning.push(`Facing ${money(view.toCall)} into ${money(potNow(view))} — needed equity ${pct(price)}.`);

  if (d === 'easy') {
    if (eq >= 0.82 && roll(0.5)) {
      reasoning.push('Huge hand — Callie raises when she finally has it.');
      return { action: 'raise', toTotal: raiseTo(view, 0.6), reasoning };
    }
    // The signature leak: she compares equity against a discounted price.
    if (eq >= price * 0.55) {
      reasoning.push(`Callie calls if she has "about half the price" (${pct(price * 0.55)}) — she does. Call.`);
      return { action: 'call', reasoning };
    }
    reasoning.push('Even a station has limits — fold.');
    return { action: 'fold', reasoning };
  }

  if (d === 'medium') {
    if (eq >= 0.74) {
      reasoning.push('Well ahead of the price — raise for value.');
      return { action: 'raise', toTotal: raiseTo(view, 0.75), reasoning };
    }
    if (drawish && eq >= price && roll(0.3)) {
      reasoning.push('Draw with the right price — mix in a semi-bluff raise.');
      return { action: 'raise', toTotal: raiseTo(view, 0.7), reasoning };
    }
    // Rocky's leak: an extra 4-point tax on calling, so he over-folds a bit —
    // and the tax grows against pot-plus sizings.
    const overfold = view.toCall >= potNow(view) ? 0.07 : 0.04;
    if (eq >= price + overfold) {
      reasoning.push(`Equity ${pct(eq)} beats the price plus Rocky's caution margin — call.`);
      return { action: 'call', reasoning };
    }
    reasoning.push(`Equity ${pct(eq)} doesn't clear the price plus margin (${pct(price + overfold)}) — fold.`);
    return { action: 'fold', reasoning };
  }

  // hard — Vera
  let callEdge = 0;
  if (adapt) {
    // If you barrel a lot, more of your bets are bluffs — call wider.
    const aggro = view.session.oppAggression;
    callEdge = Math.max(-0.04, Math.min(0.05, (aggro - 0.4) * 0.15));
    if (Math.abs(callEdge) >= 0.02) {
      reasoning.push(
        aggro > 0.4
          ? `You've been aggressive (${pct(aggro)} of your actions are bets/raises) — calling a bit wider.`
          : `You've been passive — your bets are honest, calling a bit tighter.`
      );
    }
  }
  if (eq >= 0.7) {
    const size = roll(0.5) ? 0.7 : 1.0;
    reasoning.push('Strong enough to raise for value.');
    return { action: 'raise', toTotal: raiseTo(view, size), reasoning };
  }
  if (drawish && eq >= price + 0.05 && roll(0.35)) {
    reasoning.push('Big draw — semi-bluff raise: folds now, equity when called.');
    return { action: 'raise', toTotal: raiseTo(view, 0.8), reasoning };
  }
  if (eq >= price - callEdge) {
    reasoning.push(`Equity ${pct(eq)} vs price ${pct(price)} — call. MDF says don't hand over free folds.`);
    return { action: 'call', reasoning };
  }
  // Mixed-frequency sticky calls right below the price keep her unexploitable.
  if (eq >= price - 0.06 && roll(0.35)) {
    reasoning.push('Marginally below the price — mixed-strategy call to protect against bluffs.');
    return { action: 'call', reasoning };
  }
  if (adapt && view.session.oppFoldToBet > 0.55 && view.myStack > view.toCall * 3 && roll(0.15)) {
    reasoning.push(`You fold to bets ${pct(view.session.oppFoldToBet)} of the time — occasional bluff-raise prints against that.`);
    return { action: 'raise', toTotal: raiseTo(view, 0.9), reasoning };
  }
  reasoning.push(`Equity ${pct(eq)} can't pay ${pct(price)} — fold.`);
  return { action: 'fold', reasoning };
}

function noBetYet(
  d: Difficulty,
  view: BotView,
  eq: number,
  made: number,
  drawish: boolean,
  adapt: boolean,
  reasoning: string[]
): BotDecision {
  if (d === 'easy') {
    if (eq >= 0.72 && made >= 1) {
      reasoning.push('Made hand and feeling good — half-pot bet.');
      return { action: 'bet', toTotal: openBetTo(view, 0.5), reasoning };
    }
    reasoning.push('Nothing worth betting — check and hope to hit.');
    return { action: 'check', reasoning };
  }

  const wasAggressor = view.actions.some(
    (a) => a.street === 'preflop' && a.actor === 'villain' && (a.kind === 'raise' || a.kind === 'bet')
  );

  if (d === 'medium') {
    if (eq >= 0.62 && made >= 1) {
      reasoning.push('Value bet — charge worse hands and draws.');
      return { action: 'bet', toTotal: openBetTo(view, 0.66), reasoning };
    }
    if (view.street === 'flop' && wasAggressor && roll(0.65)) {
      reasoning.push('Standard c-bet as the preflop raiser — half pot, honest frequency.');
      return { action: 'bet', toTotal: openBetTo(view, 0.5), reasoning };
    }
    if (drawish && roll(0.45)) {
      reasoning.push('Semi-bluff the draw — two ways to win.');
      return { action: 'bet', toTotal: openBetTo(view, 0.6), reasoning };
    }
    if (view.street === 'river' && eq < 0.3 && roll(0.22)) {
      reasoning.push('Missed everything — river bluff at an honest frequency.');
      return { action: 'bet', toTotal: openBetTo(view, 0.6), reasoning };
    }
    reasoning.push('No value, no draw, no story — check.');
    return { action: 'check', reasoning };
  }

  // hard — Vera
  let bluffBoost = 0;
  if (adapt && view.session.oppFoldToBet > 0.5) {
    bluffBoost = Math.min(0.25, (view.session.oppFoldToBet - 0.5) * 0.8);
    reasoning.push(`You've folded to ${pct(view.session.oppFoldToBet)} of bets — bluffing more until that stops.`);
  }
  let thinEdge = 0;
  if (adapt && view.session.oppFoldToBet < 0.35) {
    thinEdge = 0.06;
    reasoning.push(`You call a lot — value betting thinner.`);
  }
  if (eq >= 0.75) {
    const size = roll(0.4) ? 1.0 : 0.7;
    reasoning.push('Big hand, big pot — sized to charge your whole continuing range.');
    return { action: 'bet', toTotal: openBetTo(view, size), reasoning };
  }
  if (eq >= 0.58 - thinEdge && made >= 1) {
    reasoning.push('Clear value bet against the hands that call.');
    return { action: 'bet', toTotal: openBetTo(view, 0.6), reasoning };
  }
  if (drawish && roll(0.55)) {
    reasoning.push('Semi-bluff — this hand wants the pot now and has outs when called.');
    return { action: 'bet', toTotal: openBetTo(view, 0.66), reasoning };
  }
  if (view.street === 'flop' && wasAggressor && roll(0.55 + bluffBoost)) {
    reasoning.push('C-bet with range advantage from the preflop raise.');
    return { action: 'bet', toTotal: openBetTo(view, roll(0.5) ? 0.33 : 0.6), reasoning };
  }
  if (view.street === 'river' && eq < 0.35 && roll(0.3 + bluffBoost)) {
    reasoning.push('No showdown value — bluff at a frequency sized to the bet (bet ÷ (bet + pot)).');
    return { action: 'bet', toTotal: openBetTo(view, 0.66), reasoning };
  }
  reasoning.push('Check — this combo does better as a call/check than a bet.');
  return { action: 'check', reasoning };
}

function money(n: number): string {
  return `$${Math.round(n)}`;
}

// ── Entry point ──────────────────────────────────────────────────────────

export function decide(difficulty: Difficulty, view: BotView): BotDecision {
  const decision =
    view.street === 'preflop' ? decidePreflop(difficulty, view) : decidePostflop(difficulty, view);

  // Never fold when checking is free.
  if (decision.action === 'fold' && view.toCall === 0) {
    return { action: 'check', reasoning: [...decision.reasoning, '(Checking instead — folding when a check is free burns equity.)'] };
  }
  // Downgrade impossible raises (opponent all-in, or stack too short) to calls.
  if ((decision.action === 'raise' || decision.action === 'bet') && view.minRaiseTo === null) {
    return {
      action: view.toCall > 0 ? 'call' : 'check',
      reasoning: [...decision.reasoning, '(No raise available — flat instead.)']
    };
  }
  return decision;
}
