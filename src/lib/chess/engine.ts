/**
 * engine.ts — a small, dependency-free chess engine for the chess course
 * system. 0x88 board representation, full legal move generation (castling,
 * en passant, promotion), SAN generation and parsing, FEN round-tripping,
 * and game-status detection.
 *
 * Runs in the browser (board component, drills, bots) and on the server
 * (AI-coach scenario descriptions, content validation tooling). Keep it free
 * of imports and free of non-erasable TypeScript syntax (no enums) so plain
 * Node can execute it for self-checks via type stripping.
 */

// ── Piece / color encoding ───────────────────────────────────────────────

/** Piece kinds, also used as material codes. */
export type PieceKind = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';
export type Color = 'w' | 'b';

/** Board cell: 0 = empty, positive = white, negative = black. */
export const P = 1, N = 2, B = 3, R = 4, Q = 5, K = 6;

const KIND_TO_CODE: Record<PieceKind, number> = { p: P, n: N, b: B, r: R, q: Q, k: K };
const CODE_TO_KIND: PieceKind[] = ['p', 'p', 'n', 'b', 'r', 'q', 'k']; // index by |code|

export function pieceKind(cell: number): PieceKind {
  return CODE_TO_KIND[Math.abs(cell)];
}

export function pieceColor(cell: number): Color {
  return cell > 0 ? 'w' : 'b';
}

export const PIECE_VALUES: Record<PieceKind, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

export const PIECE_NAMES: Record<PieceKind, string> = {
  p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king'
};

// ── Squares (0x88) ───────────────────────────────────────────────────────

/** 0x88 index for file 0-7, rank 0-7 (rank 0 = rank 1). */
export function sq(file: number, rank: number): number {
  return rank * 16 + file;
}

export function fileOf(index: number): number {
  return index & 0x0f;
}

export function rankOf(index: number): number {
  return index >> 4;
}

export function isOnBoard(index: number): boolean {
  return (index & 0x88) === 0;
}

/** "e4" → 0x88 index, or -1 when malformed. */
export function parseSquare(name: string): number {
  if (typeof name !== 'string' || name.length !== 2) return -1;
  const file = name.charCodeAt(0) - 97; // 'a'
  const rank = name.charCodeAt(1) - 49; // '1'
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return sq(file, rank);
}

/** 0x88 index → "e4". */
export function squareName(index: number): string {
  return String.fromCharCode(97 + fileOf(index)) + String(rankOf(index) + 1);
}

/** True when the named square is a light square. */
export function isLightSquare(index: number): boolean {
  return (fileOf(index) + rankOf(index)) % 2 === 1;
}

/** All 64 legal square names, a1..h8. */
export function allSquares(): number[] {
  const out: number[] = [];
  for (let rank = 0; rank < 8; rank++) {
    for (let file = 0; file < 8; file++) out.push(sq(file, rank));
  }
  return out;
}

// ── Position ─────────────────────────────────────────────────────────────

export interface CastlingRights {
  K: boolean; // white O-O
  Q: boolean; // white O-O-O
  k: boolean; // black O-O
  q: boolean; // black O-O-O
}

export interface Position {
  /** 128-cell 0x88 board. */
  board: number[];
  turn: Color;
  castling: CastlingRights;
  /** En-passant target square (0x88 index) or -1. */
  ep: number;
  halfmove: number;
  fullmove: number;
}

export const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

export function emptyPosition(): Position {
  return {
    board: new Array(128).fill(0),
    turn: 'w',
    castling: { K: false, Q: false, k: false, q: false },
    ep: -1,
    halfmove: 0,
    fullmove: 1
  };
}

export function clonePosition(pos: Position): Position {
  return {
    board: pos.board.slice(),
    turn: pos.turn,
    castling: { ...pos.castling },
    ep: pos.ep,
    halfmove: pos.halfmove,
    fullmove: pos.fullmove
  };
}

// ── FEN ──────────────────────────────────────────────────────────────────

const FEN_PIECE: Record<string, number> = {
  P: P, N: N, B: B, R: R, Q: Q, K: K,
  p: -P, n: -N, b: -B, r: -R, q: -Q, k: -K
};

/**
 * Parse a FEN string. Returns null on malformed input. Pass
 * `{ requireKings: false }` for display-only fragments (drill boards with a
 * single piece, empty boards); game logic should keep the default.
 */
export function parseFen(fen: string, opts?: { requireKings?: boolean }): Position | null {
  if (typeof fen !== 'string') return null;
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 1 || parts.length > 6) return null;
  const [placement, turnPart = 'w', castlingPart = '-', epPart = '-', halfPart = '0', fullPart = '1'] = parts;

  const pos = emptyPosition();
  const ranks = placement.split('/');
  if (ranks.length !== 8) return null;

  for (let r = 0; r < 8; r++) {
    const rank = 7 - r; // FEN starts at rank 8
    let file = 0;
    for (const ch of ranks[r]) {
      if (ch >= '1' && ch <= '8') {
        file += ch.charCodeAt(0) - 48;
      } else {
        const piece = FEN_PIECE[ch];
        if (piece === undefined || file > 7) return null;
        pos.board[sq(file, rank)] = piece;
        file += 1;
      }
    }
    if (file !== 8) return null;
  }

  if (turnPart !== 'w' && turnPart !== 'b') return null;
  pos.turn = turnPart;

  if (castlingPart !== '-') {
    for (const ch of castlingPart) {
      if (ch === 'K') pos.castling.K = true;
      else if (ch === 'Q') pos.castling.Q = true;
      else if (ch === 'k') pos.castling.k = true;
      else if (ch === 'q') pos.castling.q = true;
      else return null;
    }
  }

  if (epPart !== '-') {
    const ep = parseSquare(epPart);
    if (ep === -1) return null;
    pos.ep = ep;
  }

  const half = Number(halfPart);
  const full = Number(fullPart);
  if (!Number.isInteger(half) || half < 0 || !Number.isInteger(full) || full < 1) return null;
  pos.halfmove = half;
  pos.fullmove = full;

  // Sanity: exactly one king per side (unless the caller opted out).
  if (opts?.requireKings !== false) {
    let wk = 0, bk = 0;
    for (const i of allSquares()) {
      if (pos.board[i] === K) wk++;
      else if (pos.board[i] === -K) bk++;
    }
    if (wk !== 1 || bk !== 1) return null;
  }

  return pos;
}

const CODE_TO_FEN = ['', 'P', 'N', 'B', 'R', 'Q', 'K'];

export function toFen(pos: Position): string {
  const rows: string[] = [];
  for (let rank = 7; rank >= 0; rank--) {
    let row = '';
    let empties = 0;
    for (let file = 0; file < 8; file++) {
      const cell = pos.board[sq(file, rank)];
      if (cell === 0) {
        empties += 1;
        continue;
      }
      if (empties > 0) {
        row += String(empties);
        empties = 0;
      }
      const letter = CODE_TO_FEN[Math.abs(cell)];
      row += cell > 0 ? letter : letter.toLowerCase();
    }
    if (empties > 0) row += String(empties);
    rows.push(row);
  }
  const castle =
    (pos.castling.K ? 'K' : '') +
    (pos.castling.Q ? 'Q' : '') +
    (pos.castling.k ? 'k' : '') +
    (pos.castling.q ? 'q' : '');
  return [
    rows.join('/'),
    pos.turn,
    castle || '-',
    pos.ep === -1 ? '-' : squareName(pos.ep),
    String(pos.halfmove),
    String(pos.fullmove)
  ].join(' ');
}

// ── Attack detection ─────────────────────────────────────────────────────

const KNIGHT_OFFSETS = [-33, -31, -18, -14, 14, 18, 31, 33];
const KING_OFFSETS = [-17, -16, -15, -1, 1, 15, 16, 17];
const BISHOP_OFFSETS = [-17, -15, 15, 17];
const ROOK_OFFSETS = [-16, -1, 1, 16];

/** Is `square` attacked by any piece of `by`? */
export function isAttacked(pos: Position, square: number, by: Color): boolean {
  const sign = by === 'w' ? 1 : -1;

  // Pawns: a white pawn on square-15/-17 attacks this square.
  const pawnDir = by === 'w' ? -16 : 16;
  for (const side of [-1, 1]) {
    const from = square + pawnDir + side;
    if (isOnBoard(from) && pos.board[from] === sign * P) return true;
  }

  for (const offset of KNIGHT_OFFSETS) {
    const from = square + offset;
    if (isOnBoard(from) && pos.board[from] === sign * N) return true;
  }

  for (const offset of KING_OFFSETS) {
    const from = square + offset;
    if (isOnBoard(from) && pos.board[from] === sign * K) return true;
  }

  for (const offset of BISHOP_OFFSETS) {
    let from = square + offset;
    while (isOnBoard(from)) {
      const cell = pos.board[from];
      if (cell !== 0) {
        if (cell === sign * B || cell === sign * Q) return true;
        break;
      }
      from += offset;
    }
  }

  for (const offset of ROOK_OFFSETS) {
    let from = square + offset;
    while (isOnBoard(from)) {
      const cell = pos.board[from];
      if (cell !== 0) {
        if (cell === sign * R || cell === sign * Q) return true;
        break;
      }
      from += offset;
    }
  }

  return false;
}

/** 0x88 indices of all `by`-colored pieces attacking `square`. */
export function attackersOf(pos: Position, square: number, by: Color): number[] {
  const sign = by === 'w' ? 1 : -1;
  const out: number[] = [];

  const pawnDir = by === 'w' ? -16 : 16;
  for (const side of [-1, 1]) {
    const from = square + pawnDir + side;
    if (isOnBoard(from) && pos.board[from] === sign * P) out.push(from);
  }
  for (const offset of KNIGHT_OFFSETS) {
    const from = square + offset;
    if (isOnBoard(from) && pos.board[from] === sign * N) out.push(from);
  }
  for (const offset of KING_OFFSETS) {
    const from = square + offset;
    if (isOnBoard(from) && pos.board[from] === sign * K) out.push(from);
  }
  for (const offset of BISHOP_OFFSETS) {
    let from = square + offset;
    while (isOnBoard(from)) {
      const cell = pos.board[from];
      if (cell !== 0) {
        if (cell === sign * B || cell === sign * Q) out.push(from);
        break;
      }
      from += offset;
    }
  }
  for (const offset of ROOK_OFFSETS) {
    let from = square + offset;
    while (isOnBoard(from)) {
      const cell = pos.board[from];
      if (cell !== 0) {
        if (cell === sign * R || cell === sign * Q) out.push(from);
        break;
      }
      from += offset;
    }
  }
  return out;
}

export function kingSquare(pos: Position, color: Color): number {
  const target = color === 'w' ? K : -K;
  for (const i of allSquares()) {
    if (pos.board[i] === target) return i;
  }
  return -1; // unreachable for positions built via parseFen
}

export function inCheck(pos: Position, color: Color = pos.turn): boolean {
  const king = kingSquare(pos, color);
  return king !== -1 && isAttacked(pos, king, color === 'w' ? 'b' : 'w');
}

// ── Moves ────────────────────────────────────────────────────────────────

export type MoveFlag = 'normal' | 'double' | 'ep' | 'castle-k' | 'castle-q';

export interface Move {
  from: number;
  to: number;
  /** Board code of the moving piece (signed). */
  piece: number;
  /** Board code of the captured piece (signed), 0 when quiet. */
  captured: number;
  /** Promotion kind, when the move promotes. */
  promo?: Exclude<PieceKind, 'p' | 'k'>;
  flag: MoveFlag;
}

const PROMO_KINDS: Array<Exclude<PieceKind, 'p' | 'k'>> = ['q', 'r', 'b', 'n'];

/** Pseudo-legal move generation (may leave own king in check). */
function pseudoMoves(pos: Position): Move[] {
  const moves: Move[] = [];
  const sign = pos.turn === 'w' ? 1 : -1;

  const push = (from: number, to: number, piece: number, captured: number, flag: MoveFlag = 'normal') => {
    const isPawn = Math.abs(piece) === P;
    const lastRank = pos.turn === 'w' ? 7 : 0;
    if (isPawn && rankOf(to) === lastRank) {
      for (const promo of PROMO_KINDS) {
        moves.push({ from, to, piece, captured, promo, flag });
      }
    } else {
      moves.push({ from, to, piece, captured, flag });
    }
  };

  for (const from of allSquares()) {
    const piece = pos.board[from];
    if (piece === 0 || pieceColor(piece) !== pos.turn) continue;
    const kind = pieceKind(piece);

    if (kind === 'p') {
      const dir = sign * 16;
      const startRank = pos.turn === 'w' ? 1 : 6;
      const one = from + dir;
      if (isOnBoard(one) && pos.board[one] === 0) {
        push(from, one, piece, 0);
        const two = from + 2 * dir;
        if (rankOf(from) === startRank && pos.board[two] === 0) {
          push(from, two, piece, 0, 'double');
        }
      }
      for (const side of [-1, 1]) {
        const to = from + dir + side;
        if (!isOnBoard(to)) continue;
        const target = pos.board[to];
        if (target !== 0 && pieceColor(target) !== pos.turn) {
          push(from, to, piece, target);
        } else if (to === pos.ep && target === 0) {
          push(from, to, piece, -sign * P, 'ep');
        }
      }
      continue;
    }

    if (kind === 'n' || kind === 'k') {
      const offsets = kind === 'n' ? KNIGHT_OFFSETS : KING_OFFSETS;
      for (const offset of offsets) {
        const to = from + offset;
        if (!isOnBoard(to)) continue;
        const target = pos.board[to];
        if (target === 0 || pieceColor(target) !== pos.turn) {
          push(from, to, piece, target);
        }
      }
      continue;
    }

    const offsets =
      kind === 'b' ? BISHOP_OFFSETS : kind === 'r' ? ROOK_OFFSETS : KING_OFFSETS; // queen slides all 8
    for (const offset of offsets) {
      let to = from + offset;
      while (isOnBoard(to)) {
        const target = pos.board[to];
        if (target === 0) {
          push(from, to, piece, 0);
        } else {
          if (pieceColor(target) !== pos.turn) push(from, to, piece, target);
          break;
        }
        to += offset;
      }
    }
  }

  // Castling. Squares between king and rook must be empty; the king's start,
  // transit, and landing squares must not be attacked.
  const enemy: Color = pos.turn === 'w' ? 'b' : 'w';
  const home = pos.turn === 'w' ? 0 : 7;
  const e = sq(4, home);
  if (pos.board[e] === sign * K && !isAttacked(pos, e, enemy)) {
    const kingside = pos.turn === 'w' ? pos.castling.K : pos.castling.k;
    const queenside = pos.turn === 'w' ? pos.castling.Q : pos.castling.q;
    if (
      kingside &&
      pos.board[sq(7, home)] === sign * R &&
      pos.board[sq(5, home)] === 0 &&
      pos.board[sq(6, home)] === 0 &&
      !isAttacked(pos, sq(5, home), enemy) &&
      !isAttacked(pos, sq(6, home), enemy)
    ) {
      moves.push({ from: e, to: sq(6, home), piece: sign * K, captured: 0, flag: 'castle-k' });
    }
    if (
      queenside &&
      pos.board[sq(0, home)] === sign * R &&
      pos.board[sq(1, home)] === 0 &&
      pos.board[sq(2, home)] === 0 &&
      pos.board[sq(3, home)] === 0 &&
      !isAttacked(pos, sq(3, home), enemy) &&
      !isAttacked(pos, sq(2, home), enemy)
    ) {
      moves.push({ from: e, to: sq(2, home), piece: sign * K, captured: 0, flag: 'castle-q' });
    }
  }

  return moves;
}

/** Apply a move, returning a NEW position (the input is untouched). */
export function applyMove(pos: Position, move: Move): Position {
  const next = clonePosition(pos);
  const sign = pos.turn === 'w' ? 1 : -1;

  next.board[move.from] = 0;
  next.board[move.to] = move.promo ? sign * KIND_TO_CODE[move.promo] : move.piece;

  if (move.flag === 'ep') {
    next.board[move.to - sign * 16] = 0;
  } else if (move.flag === 'castle-k') {
    const home = pos.turn === 'w' ? 0 : 7;
    next.board[sq(7, home)] = 0;
    next.board[sq(5, home)] = sign * R;
  } else if (move.flag === 'castle-q') {
    const home = pos.turn === 'w' ? 0 : 7;
    next.board[sq(0, home)] = 0;
    next.board[sq(3, home)] = sign * R;
  }

  // En passant availability.
  next.ep = move.flag === 'double' ? move.from + sign * 16 : -1;

  // Castling rights: king moves clear both; rook moves/captures clear one.
  const clearRight = (square: number) => {
    if (square === sq(4, 0)) { next.castling.K = false; next.castling.Q = false; }
    else if (square === sq(7, 0)) next.castling.K = false;
    else if (square === sq(0, 0)) next.castling.Q = false;
    else if (square === sq(4, 7)) { next.castling.k = false; next.castling.q = false; }
    else if (square === sq(7, 7)) next.castling.k = false;
    else if (square === sq(0, 7)) next.castling.q = false;
  };
  clearRight(move.from);
  clearRight(move.to);

  next.halfmove = Math.abs(move.piece) === P || move.captured !== 0 ? 0 : pos.halfmove + 1;
  if (pos.turn === 'b') next.fullmove = pos.fullmove + 1;
  next.turn = pos.turn === 'w' ? 'b' : 'w';
  return next;
}

/** All fully legal moves in the position. */
export function legalMoves(pos: Position): Move[] {
  const out: Move[] = [];
  for (const move of pseudoMoves(pos)) {
    const after = applyMove(pos, move);
    if (!inCheck(after, pos.turn)) out.push(move);
  }
  return out;
}

/** Legal moves from one square (for tap-to-move UIs). */
export function legalMovesFrom(pos: Position, from: number): Move[] {
  return legalMoves(pos).filter((m) => m.from === from);
}

// ── Game status ──────────────────────────────────────────────────────────

export type GameStatus =
  | 'playing'
  | 'checkmate'
  | 'stalemate'
  | 'insufficient'
  | 'fifty-move';

export function gameStatus(pos: Position): GameStatus {
  if (legalMoves(pos).length === 0) {
    return inCheck(pos) ? 'checkmate' : 'stalemate';
  }
  if (pos.halfmove >= 100) return 'fifty-move';

  // Insufficient material: K vs K, K+N vs K, K+B vs K.
  const minors: number[] = [];
  for (const i of allSquares()) {
    const cell = pos.board[i];
    if (cell === 0 || Math.abs(cell) === K) continue;
    const kind = pieceKind(cell);
    if (kind === 'n' || kind === 'b') minors.push(cell);
    else return 'playing';
  }
  if (minors.length <= 1) return 'insufficient';
  return 'playing';
}

/** Repetition key: piece placement + turn + castling + ep. */
export function positionKey(pos: Position): string {
  return toFen(pos).split(' ').slice(0, 4).join(' ');
}

// ── SAN ──────────────────────────────────────────────────────────────────

/** SAN for a legal move in `pos` (with + / # suffix). */
export function toSan(pos: Position, move: Move): string {
  let san: string;

  if (move.flag === 'castle-k') {
    san = 'O-O';
  } else if (move.flag === 'castle-q') {
    san = 'O-O-O';
  } else {
    const kind = pieceKind(move.piece);
    const capture = move.captured !== 0;
    if (kind === 'p') {
      san = capture ? String.fromCharCode(97 + fileOf(move.from)) + 'x' : '';
      san += squareName(move.to);
      if (move.promo) san += '=' + move.promo.toUpperCase();
    } else {
      const letter = kind.toUpperCase();
      // Disambiguate among same-kind pieces that can also legally reach `to`.
      const rivals = legalMoves(pos).filter(
        (m) =>
          m.to === move.to &&
          m.from !== move.from &&
          Math.abs(m.piece) === Math.abs(move.piece)
      );
      let disambig = '';
      if (rivals.length > 0) {
        const sameFile = rivals.some((m) => fileOf(m.from) === fileOf(move.from));
        const sameRank = rivals.some((m) => rankOf(m.from) === rankOf(move.from));
        if (!sameFile) disambig = String.fromCharCode(97 + fileOf(move.from));
        else if (!sameRank) disambig = String(rankOf(move.from) + 1);
        else disambig = squareName(move.from);
      }
      san = letter + disambig + (capture ? 'x' : '') + squareName(move.to);
    }
  }

  const after = applyMove(pos, move);
  if (inCheck(after, after.turn)) {
    san += legalMoves(after).length === 0 ? '#' : '+';
  }
  return san;
}

function normalizeSan(text: string): string {
  return text
    .replace(/[+#?!]+$/g, '')
    .replace(/0/g, 'O') // 0-0 → O-O
    .replace(/[×:]/g, 'x')
    .trim();
}

/**
 * Parse SAN (or UCI like "e2e4"/"e7e8q") against a position. Returns the
 * matching legal move, or null when no legal move matches.
 */
export function parseSan(pos: Position, text: string): Move | null {
  if (typeof text !== 'string' || !text.trim()) return null;
  const wanted = normalizeSan(text);
  const moves = legalMoves(pos);

  for (const move of moves) {
    if (normalizeSan(toSan(pos, move)) === wanted) return move;
  }

  // UCI fallback: e2e4, e7e8q
  const uci = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/.exec(text.trim().toLowerCase());
  if (uci) {
    const from = parseSquare(uci[1]);
    const to = parseSquare(uci[2]);
    for (const move of moves) {
      if (move.from === from && move.to === to && (move.promo ?? '') === (uci[3] ?? '')) {
        return move;
      }
    }
  }
  return null;
}

/**
 * Apply a sequence of SAN moves to a FEN (defaults to the starting position).
 * Returns the resulting position plus per-move details, or an error message
 * naming the first illegal move.
 */
export function playLine(
  moves: string[],
  fen: string = START_FEN
): { pos: Position; played: Array<{ san: string; move: Move }> } | { error: string } {
  const start = parseFen(fen);
  if (!start) return { error: `invalid FEN: ${fen}` };
  let pos = start;
  const played: Array<{ san: string; move: Move }> = [];
  for (const san of moves) {
    const move = parseSan(pos, san);
    if (!move) return { error: `illegal or unparsable move "${san}" after ${played.map((p) => p.san).join(' ') || '(start)'}` };
    played.push({ san: toSan(pos, move), move });
    pos = applyMove(pos, move);
  }
  return { pos, played };
}

// ── Drill / analysis helpers ─────────────────────────────────────────────

/** Minimum knight moves between two squares on an empty board (BFS). */
export function knightDistance(from: number, to: number): number {
  if (from === to) return 0;
  const seen = new Set<number>([from]);
  let frontier = [from];
  let depth = 0;
  while (frontier.length > 0 && depth < 7) {
    depth += 1;
    const next: number[] = [];
    for (const square of frontier) {
      for (const offset of KNIGHT_OFFSETS) {
        const landing = square + offset;
        if (!isOnBoard(landing) || seen.has(landing)) continue;
        if (landing === to) return depth;
        seen.add(landing);
        next.push(landing);
      }
    }
    frontier = next;
  }
  return depth; // unreachable in practice (max is 6)
}

/**
 * Squares a lone piece of `kind` placed on `from` would attack, given the
 * occupancy in `pos` (pass an empty position for empty-board vision drills).
 * Pawn attacks depend on `color`.
 */
export function pieceVision(pos: Position, from: number, kind: PieceKind, color: Color): number[] {
  const out: number[] = [];
  if (kind === 'p') {
    const dir = color === 'w' ? 16 : -16;
    for (const side of [-1, 1]) {
      const to = from + dir + side;
      if (isOnBoard(to)) out.push(to);
    }
    return out;
  }
  if (kind === 'n' || kind === 'k') {
    for (const offset of kind === 'n' ? KNIGHT_OFFSETS : KING_OFFSETS) {
      const to = from + offset;
      if (isOnBoard(to)) out.push(to);
    }
    return out;
  }
  const offsets = kind === 'b' ? BISHOP_OFFSETS : kind === 'r' ? ROOK_OFFSETS : KING_OFFSETS;
  for (const offset of offsets) {
    let to = from + offset;
    while (isOnBoard(to)) {
      out.push(to);
      if (pos.board[to] !== 0) break;
      to += offset;
    }
  }
  return out;
}

/** Material balance in pawns, positive = white ahead. */
export function materialBalance(pos: Position): number {
  let total = 0;
  for (const i of allSquares()) {
    const cell = pos.board[i];
    if (cell === 0) continue;
    const value = PIECE_VALUES[pieceKind(cell)];
    total += cell > 0 ? value : -value;
  }
  return total;
}

/** Perft node count, for engine self-checks. */
export function perft(pos: Position, depth: number): number {
  if (depth === 0) return 1;
  let nodes = 0;
  for (const move of legalMoves(pos)) {
    nodes += perft(applyMove(pos, move), depth - 1);
  }
  return nodes;
}
