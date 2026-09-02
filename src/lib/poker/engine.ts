/**
 * Heads-up no-limit hold'em hand engine for free play.
 *
 * A `HandState` is the full truth of one hand: deck, both hole cards, board,
 * stacks, street, betting state, and an action log. The UI shows the hero
 * everything a player would see; bots receive a `BotView` built by
 * `viewFor()`, which deliberately omits the opponent's cards and the deck —
 * the bot's information set is exactly the human's.
 *
 * Heads-up rules: the dealer posts the small blind, acts first preflop, and
 * acts last postflop. Min-raise = the size of the previous bet/raise. An
 * all-in for less than a min-raise can only be called. When both players are
 * all-in (or one is all-in and matched), the remaining board runs out.
 */

import { deckWithout, freshDeck, shuffle, type Card } from './cards.js';
import { evaluateBest } from './evaluator.js';

export type Seat = 'hero' | 'villain';
export type Street = 'preflop' | 'flop' | 'turn' | 'river';

export interface ActionEntry {
  street: Street;
  actor: Seat;
  /** 'blind' covers both forced posts. */
  kind: 'blind' | 'fold' | 'check' | 'call' | 'bet' | 'raise';
  /** Chips added to the pot by this action (for blinds/calls/bets/raises). */
  amount: number;
  /** Total committed this street after the action (bets/raises). */
  toTotal?: number;
}

export interface HandResult {
  winner: Seat | 'split';
  reason: 'fold' | 'showdown';
  /** Total pot awarded. */
  pot: number;
  /** Net chips won/lost by hero over the hand. */
  heroNet: number;
  heroHandName?: string;
  villainHandName?: string;
}

export interface HandState {
  handNo: number;
  dealer: Seat;
  blinds: [number, number];
  cards: Record<Seat, Card[]>;
  board: Card[];
  deck: Card[];
  /** Chips behind (not counting committed). */
  stacks: Record<Seat, number>;
  /** Committed this street. */
  committed: Record<Seat, number>;
  /** Pot carried from earlier streets. */
  pot: number;
  street: Street;
  toAct: Seat | null;
  /** Size of the last bet/raise increment — the min-raise. */
  lastRaise: number;
  /** Who has acted since the last bet/raise this street. */
  acted: Record<Seat, boolean>;
  allIn: Record<Seat, boolean>;
  actions: ActionEntry[];
  result: HandResult | null;
  /** Hero chips committed over the whole hand (for net accounting). */
  heroInvested: number;
}

export function other(seat: Seat): Seat {
  return seat === 'hero' ? 'villain' : 'hero';
}

export function startHand(
  handNo: number,
  dealer: Seat,
  stacks: Record<Seat, number>,
  blinds: [number, number]
): HandState {
  const deck = shuffle(freshDeck());
  const cards: Record<Seat, Card[]> = { hero: [], villain: [] };
  cards[other(dealer)].push(deck.pop()!);
  cards[dealer].push(deck.pop()!);
  cards[other(dealer)].push(deck.pop()!);
  cards[dealer].push(deck.pop()!);

  const state: HandState = {
    handNo,
    dealer,
    blinds,
    cards,
    board: [],
    deck,
    stacks: { ...stacks },
    committed: { hero: 0, villain: 0 },
    pot: 0,
    street: 'preflop',
    toAct: dealer, // dealer/SB acts first preflop heads-up
    lastRaise: blinds[1],
    acted: { hero: false, villain: false },
    allIn: { hero: false, villain: false },
    actions: [],
    result: null,
    heroInvested: 0
  };

  postBlind(state, dealer, blinds[0]);
  postBlind(state, other(dealer), blinds[1]);
  // Someone all-in from the blinds: nothing to decide, run it out.
  if (state.allIn.hero || state.allIn.villain) {
    settleBlindAllIn(state);
  }
  return state;
}

function postBlind(state: HandState, seat: Seat, amount: number) {
  const put = Math.min(amount, state.stacks[seat]);
  state.stacks[seat] -= put;
  state.committed[seat] += put;
  if (state.stacks[seat] === 0) state.allIn[seat] = true;
  if (seat === 'hero') state.heroInvested += put;
  state.actions.push({ street: 'preflop', actor: seat, kind: 'blind', amount: put });
}

function settleBlindAllIn(state: HandState) {
  // Match committed amounts (refund the un-callable excess), then run out.
  const diff = state.committed.hero - state.committed.villain;
  if (diff > 0 && state.allIn.villain) refund(state, 'hero', diff);
  if (diff < 0 && state.allIn.hero) refund(state, 'villain', -diff);
  if (!state.allIn.hero && state.committed.hero < state.committed.villain) return; // hero still has a decision
  if (!state.allIn.villain && state.committed.villain < state.committed.hero) return;
  runOut(state);
}

function refund(state: HandState, seat: Seat, amount: number) {
  state.committed[seat] -= amount;
  state.stacks[seat] += amount;
  if (seat === 'hero') state.heroInvested -= amount;
}

export interface LegalActions {
  toCall: number;
  canCheck: boolean;
  canCall: boolean;
  /** Minimum/maximum total-committed-this-street for a bet or raise; null if unavailable. */
  betRange: { min: number; max: number } | null;
  isRaise: boolean;
}

export function legalActions(state: HandState): LegalActions {
  const me = state.toAct!;
  const opp = other(me);
  const toCall = Math.max(0, state.committed[opp] - state.committed[me]);
  const stack = state.stacks[me];
  const maxTo = state.committed[me] + stack;

  let betRange: { min: number; max: number } | null = null;
  const isRaise = toCall > 0;
  if (!state.allIn[opp] && stack > toCall) {
    const minTo = isRaise
      ? state.committed[opp] + Math.max(state.lastRaise, state.blinds[1])
      : state.committed[me] + state.blinds[1];
    betRange = { min: Math.min(minTo, maxTo), max: maxTo };
  }

  return {
    toCall,
    canCheck: toCall === 0,
    canCall: toCall > 0,
    betRange,
    isRaise
  };
}

export type PlayerAction =
  | { type: 'fold' }
  | { type: 'check' }
  | { type: 'call' }
  | { type: 'bet'; toTotal: number };

/** Apply one action for `state.toAct`. Mutates and returns the state. */
export function applyAction(state: HandState, action: PlayerAction): HandState {
  const me = state.toAct;
  if (!me || state.result) return state;
  const opp = other(me);
  const legal = legalActions(state);

  if (action.type === 'fold') {
    state.actions.push({ street: state.street, actor: me, kind: 'fold', amount: 0 });
    finishByFold(state, opp);
    return state;
  }

  if (action.type === 'check') {
    if (!legal.canCheck) return state;
    state.actions.push({ street: state.street, actor: me, kind: 'check', amount: 0 });
    state.acted[me] = true;
    advanceTurn(state, me);
    return state;
  }

  if (action.type === 'call') {
    const pay = Math.min(legal.toCall, state.stacks[me]);
    state.stacks[me] -= pay;
    state.committed[me] += pay;
    if (me === 'hero') state.heroInvested += pay;
    if (state.stacks[me] === 0) state.allIn[me] = true;
    // Caller all-in for less: refund the opponent's un-callable excess.
    const short = state.committed[opp] - state.committed[me];
    if (short > 0 && state.allIn[me]) refund(state, opp, short);
    state.actions.push({ street: state.street, actor: me, kind: 'call', amount: pay });
    state.acted[me] = true;
    advanceTurn(state, me);
    return state;
  }

  // bet / raise
  if (!legal.betRange) return state;
  const toTotal = Math.max(
    legal.betRange.min,
    Math.min(legal.betRange.max, Math.round(action.toTotal))
  );
  const put = toTotal - state.committed[me];
  const increment = toTotal - state.committed[opp];
  state.stacks[me] -= put;
  state.committed[me] = toTotal;
  if (me === 'hero') state.heroInvested += put;
  if (state.stacks[me] === 0) state.allIn[me] = true;
  // A full bet/raise resets the min-raise; an all-in shove for less does not.
  if (increment >= state.lastRaise || !state.allIn[me]) {
    state.lastRaise = Math.max(increment, state.blinds[1]);
  }
  state.actions.push({
    street: state.street,
    actor: me,
    kind: legal.isRaise ? 'raise' : 'bet',
    amount: put,
    toTotal
  });
  state.acted[me] = true;
  state.acted[opp] = false; // opponent must respond
  state.toAct = state.allIn[opp] ? null : opp;
  if (state.toAct === null) {
    // Opponent already all-in and can't respond — settle and run out.
    const short = state.committed[me] - state.committed[opp];
    if (short > 0) refund(state, me, short);
    closeStreetIntoRunout(state);
  }
  return state;
}

function advanceTurn(state: HandState, justActed: Seat) {
  const opp = other(justActed);
  const matched = state.committed.hero === state.committed.villain;

  if (matched && (state.acted[opp] || state.allIn[opp])) {
    closeStreet(state);
    return;
  }
  if (state.allIn[opp]) {
    // Opponent can't act; if we've matched them we run out above, otherwise
    // (can't happen after call/check) nothing to do.
    closeStreetIntoRunout(state);
    return;
  }
  state.toAct = opp;
}

function closeStreet(state: HandState) {
  state.pot += state.committed.hero + state.committed.villain;
  state.committed = { hero: 0, villain: 0 };
  state.acted = { hero: false, villain: false };
  state.lastRaise = state.blinds[1];

  if (state.allIn.hero || state.allIn.villain) {
    runOut(state);
    return;
  }
  if (state.street === 'river') {
    showdown(state);
    return;
  }
  dealNextStreet(state);
  // Postflop the non-dealer (BB) acts first heads-up.
  state.toAct = other(state.dealer);
}

function closeStreetIntoRunout(state: HandState) {
  state.pot += state.committed.hero + state.committed.villain;
  state.committed = { hero: 0, villain: 0 };
  runOut(state);
}

function dealNextStreet(state: HandState) {
  if (state.street === 'preflop') {
    state.board.push(state.deck.pop()!, state.deck.pop()!, state.deck.pop()!);
    state.street = 'flop';
  } else if (state.street === 'flop') {
    state.board.push(state.deck.pop()!);
    state.street = 'turn';
  } else if (state.street === 'turn') {
    state.board.push(state.deck.pop()!);
    state.street = 'river';
  }
}

function runOut(state: HandState) {
  state.toAct = null;
  while (state.board.length < 5) dealNextStreet(state);
  state.street = 'river';
  showdown(state);
}

function finishByFold(state: HandState, winner: Seat) {
  const pot = state.pot + state.committed.hero + state.committed.villain;
  state.stacks[winner] += pot;
  state.toAct = null;
  state.result = {
    winner,
    reason: 'fold',
    pot,
    heroNet: (winner === 'hero' ? pot : 0) - state.heroInvested
  };
}

function showdown(state: HandState) {
  const pot = state.pot + state.committed.hero + state.committed.villain;
  const heroVal = evaluateBest([...state.cards.hero, ...state.board]);
  const villainVal = evaluateBest([...state.cards.villain, ...state.board]);

  let winner: Seat | 'split';
  if (heroVal.score > villainVal.score) winner = 'hero';
  else if (villainVal.score > heroVal.score) winner = 'villain';
  else winner = 'split';

  if (winner === 'split') {
    const half = Math.floor(pot / 2);
    const odd = pot - half * 2;
    // Odd chip to the out-of-position player (the big blind), per convention.
    const bb = other(state.dealer);
    state.stacks.hero += half + (bb === 'hero' ? odd : 0);
    state.stacks.villain += half + (bb === 'villain' ? odd : 0);
  } else {
    state.stacks[winner] += pot;
  }

  state.toAct = null;
  state.result = {
    winner,
    reason: 'showdown',
    pot,
    heroNet:
      (winner === 'hero' ? pot : winner === 'split' ? pot / 2 : 0) - state.heroInvested,
    heroHandName: heroVal.name,
    villainHandName: villainVal.name
  };
}

// ── The bot's information set ────────────────────────────────────────────

/** Observable opponent tendencies either player could track across a session. */
export interface SessionRead {
  handsPlayed: number;
  /** Times the opponent folded when facing a bet/raise ÷ times they faced one. */
  oppFoldToBet: number;
  /** Bets+raises ÷ all voluntary actions by the opponent. */
  oppAggression: number;
}

/**
 * Everything a bot is allowed to know — the same information a human sitting
 * in that seat would have. Built here, in one place, so "the bot never sees
 * your cards" is a structural guarantee: the opponent's hole cards and the
 * deck are simply never copied in.
 */
export interface BotView {
  myCards: Card[];
  board: Card[];
  street: Street;
  /** Pot carried from earlier streets. */
  pot: number;
  /** Both players' chips committed this street. */
  myCommitted: number;
  oppCommitted: number;
  toCall: number;
  myStack: number;
  oppStack: number;
  blinds: [number, number];
  position: 'dealer' | 'bb';
  minRaiseTo: number | null;
  maxRaiseTo: number | null;
  /** Full public action history of the hand. */
  actions: ActionEntry[];
  session: SessionRead;
}

export function viewFor(state: HandState, seat: Seat, session: SessionRead): BotView {
  const opp = other(seat);
  const legal = state.toAct === seat ? legalActions(state) : null;
  return {
    myCards: [...state.cards[seat]],
    board: [...state.board],
    street: state.street,
    pot: state.pot,
    myCommitted: state.committed[seat],
    oppCommitted: state.committed[opp],
    toCall: Math.max(0, state.committed[opp] - state.committed[seat]),
    myStack: state.stacks[seat],
    oppStack: state.stacks[opp],
    blinds: [...state.blinds] as [number, number],
    position: state.dealer === seat ? 'dealer' : 'bb',
    minRaiseTo: legal?.betRange?.min ?? null,
    maxRaiseTo: legal?.betRange?.max ?? null,
    // Action entries contain no private info; map actor to me/opp view.
    actions: state.actions.map((a) => ({ ...a })),
    session
  };
}

export { deckWithout };
