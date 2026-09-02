/**
 * bots.ts — difficulty-tiered chess opponents for free play.
 *
 * Client-side only, synchronous. The tiers are deliberately human-shaped for
 * a learner around 400–900 rating: the weakest wanders, the middle tiers
 * grab material and miss deeper ideas, the top tier looks a few plies ahead.
 *
 *   pawn    — random legal moves. Punishes nothing.
 *   knight  — one-ply greed: takes free material, avoids obvious hangs,
 *             otherwise plays toward the center. Occasionally blunders.
 *   rook    — 2-ply alpha-beta with material + piece-square evaluation.
 *   queen   — 3-ply alpha-beta with a capture-only quiescence search.
 */

import {
  legalMoves,
  applyMove,
  inCheck,
  gameStatus,
  pieceKind,
  fileOf,
  rankOf,
  PIECE_VALUES,
  type Move,
  type Position
} from './engine.js';

export type BotLevel = 'pawn' | 'knight' | 'rook' | 'queen';

export interface BotProfile {
  level: BotLevel;
  name: string;
  icon: string;
  description: string;
}

export const BOT_PROFILES: BotProfile[] = [
  {
    level: 'pawn',
    name: 'Percy the Pawn',
    icon: '♙',
    description: 'Moves at random. Great for trying ideas without punishment.'
  },
  {
    level: 'knight',
    name: 'Nadia the Knight',
    icon: '♘',
    description: 'Grabs free pieces and dodges obvious hangs, but never looks ahead.'
  },
  {
    level: 'rook',
    name: 'Rocco the Rook',
    icon: '♖',
    description: 'Thinks one move ahead of yours. Loose pieces will drop off.'
  },
  {
    level: 'queen',
    name: 'Vera the Queen',
    icon: '♕',
    description: 'Calculates a few moves deep and finishes games. Bring a plan.'
  }
];

// ── Evaluation ───────────────────────────────────────────────────────────

const CP: Record<string, number> = { p: 100, n: 320, b: 330, r: 500, q: 900, k: 0 };

// Piece-square tables from White's perspective, indexed [rank][file],
// rank 0 = rank 1. Values in centipawns.
const PST: Record<string, number[][]> = {
  p: [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [5, 10, 10, -20, -20, 10, 10, 5],
    [5, -5, -10, 0, 0, -10, -5, 5],
    [0, 0, 0, 20, 20, 0, 0, 0],
    [5, 5, 10, 25, 25, 10, 5, 5],
    [10, 10, 20, 30, 30, 20, 10, 10],
    [50, 50, 50, 50, 50, 50, 50, 50],
    [0, 0, 0, 0, 0, 0, 0, 0]
  ],
  n: [
    [-50, -40, -30, -30, -30, -30, -40, -50],
    [-40, -20, 0, 5, 5, 0, -20, -40],
    [-30, 5, 10, 15, 15, 10, 5, -30],
    [-30, 0, 15, 20, 20, 15, 0, -30],
    [-30, 5, 15, 20, 20, 15, 5, -30],
    [-30, 0, 10, 15, 15, 10, 0, -30],
    [-40, -20, 0, 0, 0, 0, -20, -40],
    [-50, -40, -30, -30, -30, -30, -40, -50]
  ],
  b: [
    [-20, -10, -10, -10, -10, -10, -10, -20],
    [-10, 5, 0, 0, 0, 0, 5, -10],
    [-10, 10, 10, 10, 10, 10, 10, -10],
    [-10, 0, 10, 10, 10, 10, 0, -10],
    [-10, 5, 5, 10, 10, 5, 5, -10],
    [-10, 0, 5, 10, 10, 5, 0, -10],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-20, -10, -10, -10, -10, -10, -10, -20]
  ],
  r: [
    [0, 0, 0, 5, 5, 0, 0, 0],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [5, 10, 10, 10, 10, 10, 10, 5],
    [0, 0, 0, 0, 0, 0, 0, 0]
  ],
  q: [
    [-20, -10, -10, -5, -5, -10, -10, -20],
    [-10, 0, 5, 0, 0, 0, 0, -10],
    [-10, 5, 5, 5, 5, 5, 0, -10],
    [0, 0, 5, 5, 5, 5, 0, -5],
    [-5, 0, 5, 5, 5, 5, 0, -5],
    [-10, 0, 5, 5, 5, 5, 0, -10],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-20, -10, -10, -5, -5, -10, -10, -20]
  ],
  k: [
    [20, 30, 10, 0, 0, 10, 30, 20],
    [20, 20, 0, 0, 0, 0, 20, 20],
    [-10, -20, -20, -20, -20, -20, -20, -10],
    [-20, -30, -30, -40, -40, -30, -30, -20],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30]
  ]
};

/** Static evaluation in centipawns from the side-to-move's perspective. */
function evaluate(pos: Position): number {
  let score = 0; // from White's perspective first
  for (let rank = 0; rank < 8; rank++) {
    for (let file = 0; file < 8; file++) {
      const cell = pos.board[rank * 16 + file];
      if (cell === 0) continue;
      const kind = pieceKind(cell);
      if (cell > 0) score += CP[kind] + PST[kind][rank][file];
      else score -= CP[kind] + PST[kind][7 - rank][file];
    }
  }
  return pos.turn === 'w' ? score : -score;
}

const MATE = 100000;

function orderedMoves(pos: Position): Move[] {
  return legalMoves(pos).sort((a, b) => moveOrderScore(b) - moveOrderScore(a));
}

function moveOrderScore(move: Move): number {
  let score = 0;
  if (move.captured !== 0) {
    score += 10 * CP[pieceKind(move.captured)] - CP[pieceKind(move.piece)];
  }
  if (move.promo) score += 800;
  return score;
}

/** Capture-only search so the leaf evaluation isn't mid-exchange. */
function quiesce(pos: Position, alpha: number, beta: number, depth: number): number {
  const stand = evaluate(pos);
  if (stand >= beta) return beta;
  if (stand > alpha) alpha = stand;
  if (depth === 0) return alpha;

  for (const move of orderedMoves(pos)) {
    if (move.captured === 0 && !move.promo) continue;
    const score = -quiesce(applyMove(pos, move), -beta, -alpha, depth - 1);
    if (score >= beta) return beta;
    if (score > alpha) alpha = score;
  }
  return alpha;
}

function search(pos: Position, depth: number, alpha: number, beta: number, useQuiescence: boolean): number {
  const moves = orderedMoves(pos);
  if (moves.length === 0) {
    return inCheck(pos) ? -MATE - depth : 0; // prefer faster mates
  }
  if (depth === 0) {
    return useQuiescence ? quiesce(pos, alpha, beta, 4) : evaluate(pos);
  }
  let best = -Infinity;
  for (const move of moves) {
    const score = -search(applyMove(pos, move), depth - 1, -beta, -alpha, useQuiescence);
    if (score > best) best = score;
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }
  return best;
}

function bestMoves(pos: Position, depth: number, useQuiescence: boolean): Move[] {
  const moves = orderedMoves(pos);
  let bestScore = -Infinity;
  const scored: Array<{ move: Move; score: number }> = [];
  for (const move of moves) {
    const score = -search(applyMove(pos, move), depth - 1, -Infinity, Infinity, useQuiescence);
    scored.push({ move, score });
    if (score > bestScore) bestScore = score;
  }
  // Keep everything within a whisker of the best so games vary run to run.
  return scored.filter((s) => s.score >= bestScore - 15).map((s) => s.move);
}

function randomOf<T>(items: T[]): T {
  return items[Math.floor(Math.random() * items.length)];
}

// ── Tier policies ────────────────────────────────────────────────────────

function pawnTier(pos: Position): Move | null {
  const moves = legalMoves(pos);
  return moves.length > 0 ? randomOf(moves) : null;
}

function knightTier(pos: Position): Move | null {
  const moves = legalMoves(pos);
  if (moves.length === 0) return null;
  if (Math.random() < 0.1) return randomOf(moves); // the occasional blunder

  // Mate in one? Take it.
  for (const move of moves) {
    if (gameStatus(applyMove(pos, move)) === 'checkmate') return move;
  }

  // Winning or equal captures, best victim first; skip captures where a
  // one-ply reply just wins the capturing piece back for more.
  const captures = moves
    .filter((m) => m.captured !== 0)
    .filter((m) => {
      const after = applyMove(pos, m);
      const recaptures = legalMoves(after).filter((r) => r.to === m.to && r.captured !== 0);
      if (recaptures.length === 0) return true;
      return CP[pieceKind(m.captured)] >= CP[pieceKind(m.piece)];
    })
    .sort((a, b) => CP[pieceKind(b.captured)] - CP[pieceKind(a.captured)]);
  if (captures.length > 0) return captures[0];

  // Otherwise: avoid moving onto attacked squares, mild center preference.
  const safe = moves.filter((m) => {
    const after = applyMove(pos, m);
    const attacked = legalMoves(after).some((r) => r.to === m.to && r.captured !== 0);
    return !attacked;
  });
  const pool = safe.length > 0 ? safe : moves;
  const center = pool.filter((m) => {
    const f = fileOf(m.to), r = rankOf(m.to);
    return f >= 2 && f <= 5 && r >= 2 && r <= 5;
  });
  return randomOf(center.length > 0 && Math.random() < 0.7 ? center : pool);
}

/** Choose the bot's move. Returns null when the game is over. */
export function pickBotMove(pos: Position, level: BotLevel): Move | null {
  if (level === 'pawn') return pawnTier(pos);
  if (level === 'knight') return knightTier(pos);
  const depth = level === 'rook' ? 2 : 3;
  const candidates = bestMoves(pos, depth, level === 'queen');
  return candidates.length > 0 ? randomOf(candidates) : null;
}
