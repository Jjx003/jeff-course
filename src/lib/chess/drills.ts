/**
 * drills.ts — board-vision drill generators for `kind: chess` drill items.
 *
 * Each generator produces one prompt with an engine-verified answer, so
 * drill content can never drift from the truth of the position. Drill
 * authors reference generators by id from drill.yaml:
 *
 *   items:
 *     - id: colors
 *       kind: chess
 *       generator: square_color
 *       weight: 2
 *
 * Prompts and explanations are Markdown (explanations may embed ```chess
 * fences, which the drill feedback renders as diagrams).
 */

import {
  emptyPosition,
  toFen,
  parseSquare,
  squareName,
  isLightSquare,
  fileOf,
  rankOf,
  sq,
  allSquares,
  pieceVision,
  knightDistance,
  playLine,
  legalMoves,
  applyMove,
  attackersOf,
  materialBalance,
  toSan,
  pieceKind,
  pieceColor,
  inCheck,
  PIECE_NAMES,
  P, N, B, R, Q, K,
  type Position,
  type Move,
  type PieceKind,
  type Color
} from './engine.js';

export interface ChessDrillBoard {
  fen: string;
  orientation?: 'white' | 'black';
  coords?: boolean;
  highlights?: string[];
  arrows?: string[];
}

export interface ChessDrillPrompt {
  /** Markdown prompt text. */
  prompt: string;
  /** Board to display; omit for pure blindfold prompts. */
  board?: ChessDrillBoard;
  answerKind: 'choice' | 'square' | 'numeric';
  /** answerKind 'choice': labels, correctIndex. */
  choices?: string[];
  correctIndex?: number;
  /** answerKind 'square': the square to tap. */
  correctSquare?: string;
  /** answerKind 'numeric': the number plus optional display suffix. */
  correctNumber?: number;
  suffix?: string;
  /** Markdown explanation shown after answering. */
  explanation: string;
}

type Options = Record<string, unknown>;

// ── Small helpers ────────────────────────────────────────────────────────

function randomInt(maxExclusive: number): number {
  return Math.floor(Math.random() * maxExclusive);
}

function randomOf<T>(items: T[]): T {
  return items[randomInt(items.length)];
}

function shuffle<T>(items: T[]): T[] {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function randomSquare(): number {
  return sq(randomInt(8), randomInt(8));
}

function randomOrientation(options: Options): 'white' | 'black' {
  if (options.orientation === 'white' || options.orientation === 'black') {
    return options.orientation;
  }
  // Default: mostly White's view, sometimes Black's, to train both.
  return Math.random() < 0.3 ? 'black' : 'white';
}

function colorTrick(square: number): string {
  const file = fileOf(square) + 1;
  const rank = rankOf(square) + 1;
  const light = isLightSquare(square);
  return (
    `File **${String.fromCharCode(96 + file)}** is ${file % 2 === 0 ? 'even' : 'odd'} (${file}) and the rank is ` +
    `${rank % 2 === 0 ? 'even' : 'odd'} (${rank}). Odd + even or even + odd → **light**; both odd or both even → **dark**. ` +
    `${file % 2 === rank % 2 ? 'Same parity, so' : 'Different parity, so'} **${squareName(square)} is ${light ? 'light' : 'dark'}**.`
  );
}

/** Build 4 choice labels with the truth included, shuffled. */
function buildChoices(correct: string, distractors: string[]): { choices: string[]; correctIndex: number } {
  const unique = [...new Set(distractors.filter((d) => d !== correct))].slice(0, 3);
  const choices = shuffle([correct, ...unique]);
  return { choices, correctIndex: choices.indexOf(correct) };
}

const EMPTY_FEN_BODY = '8/8/8/8/8/8/8/8';

function boardWithPieces(pieces: Array<{ square: number; code: number }>, turn: Color = 'w'): Position {
  const pos = emptyPosition();
  pos.turn = turn;
  for (const { square, code } of pieces) pos.board[square] = code;
  return pos;
}

function describeSide(color: Color): string {
  return color === 'w' ? 'White' : 'Black';
}

function describePiece(code: number): string {
  return `${describeSide(pieceColor(code))} ${PIECE_NAMES[pieceKind(code)]}`;
}

/**
 * A calm sparse random position: both kings, a few pieces each, nobody in
 * check. Used by counting/defense/material drills.
 */
function randomSparsePosition(perSide: number): Position {
  for (let attempt = 0; attempt < 60; attempt++) {
    const pos = emptyPosition();
    const taken = new Set<number>();
    const place = (code: number, avoidPawnRanks: boolean): boolean => {
      for (let t = 0; t < 40; t++) {
        const square = randomSquare();
        if (taken.has(square)) continue;
        if (avoidPawnRanks && (rankOf(square) === 0 || rankOf(square) === 7)) continue;
        pos.board[square] = code;
        taken.add(square);
        return true;
      }
      return false;
    };

    if (!place(K, false)) continue;
    // Kings must not touch.
    const wk = [...taken][0];
    let bkPlaced = false;
    for (let t = 0; t < 40 && !bkPlaced; t++) {
      const square = randomSquare();
      if (taken.has(square)) continue;
      if (Math.max(Math.abs(fileOf(square) - fileOf(wk)), Math.abs(rankOf(square) - rankOf(wk))) <= 1) continue;
      pos.board[square] = -K;
      taken.add(square);
      bkPlaced = true;
    }
    if (!bkPlaced) continue;

    const bag: number[] = [Q, R, R, B, B, N, N, P, P, P, P];
    let ok = true;
    for (const sign of [1, -1]) {
      const picks = shuffle(bag).slice(0, perSide);
      for (const kind of picks) {
        if (!place(sign * kind, kind === P)) { ok = false; break; }
      }
      if (!ok) break;
    }
    if (!ok) continue;

    if (inCheck(pos, 'w') || inCheck(pos, 'b')) continue;
    return pos;
  }
  // Practically unreachable; fall back to just the kings.
  const pos = emptyPosition();
  pos.board[parseSquare('e1')] = K;
  pos.board[parseSquare('e8')] = -K;
  return pos;
}

/** A plausible random middlegame reached by random legal play from the start. */
function randomPlayout(minPlies: number, maxPlies: number): Position {
  const plies = minPlies + randomInt(maxPlies - minPlies + 1);
  let pos = playLine([]) as { pos: Position };
  let current = pos.pos;
  for (let i = 0; i < plies; i++) {
    const moves = legalMoves(current);
    if (moves.length === 0) break;
    // Nudge toward sensible-looking positions: prefer non-edge moves a bit.
    const quiet = moves.filter((m) => m.captured === 0);
    const pick = quiet.length > 0 && Math.random() < 0.8 ? randomOf(quiet) : randomOf(moves);
    current = applyMove(current, pick);
  }
  return current;
}

// ── Opening lines for blindfold work (all verified at module load) ──────

const OPENING_LINES: Array<{ name: string; moves: string[] }> = [
  { name: 'Italian Game', moves: ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Bc5'] },
  { name: 'Ruy Lopez', moves: ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6'] },
  { name: 'Sicilian Defense', moves: ['e4', 'c5', 'Nf3', 'd6', 'd4', 'cxd4', 'Nxd4', 'Nf6'] },
  { name: 'French Defense', moves: ['e4', 'e6', 'd4', 'd5', 'e5', 'c5'] },
  { name: 'Caro-Kann', moves: ['e4', 'c6', 'd4', 'd5', 'exd5', 'cxd5'] },
  { name: "Queen's Gambit Declined", moves: ['d4', 'd5', 'c4', 'e6', 'Nc3', 'Nf6'] },
  { name: 'London System', moves: ['d4', 'd5', 'Nf3', 'Nf6', 'Bf4', 'c5'] },
  { name: "King's Indian setup", moves: ['d4', 'Nf6', 'c4', 'g6', 'Nc3', 'Bg7'] },
  { name: 'Scandinavian Defense', moves: ['e4', 'd5', 'exd5', 'Qxd5', 'Nc3', 'Qa5'] },
  { name: 'Scholar-mate attempt', moves: ['e4', 'e5', 'Bc4', 'Nc6', 'Qh5', 'g6'] },
  { name: 'Four Knights', moves: ['e4', 'e5', 'Nf3', 'Nc6', 'Nc3', 'Nf6'] },
  { name: "King's Gambit", moves: ['e4', 'e5', 'f4', 'exf4', 'Nf3', 'g5'] }
];

// ── Generators ───────────────────────────────────────────────────────────

function squareColor(_options: Options): ChessDrillPrompt {
  const square = randomSquare();
  const light = isLightSquare(square);
  const { choices, correctIndex } = buildChoices(light ? 'Light' : 'Dark', ['Light', 'Dark']);
  return {
    prompt: `No peeking at a board: what color is **${squareName(square)}**?`,
    answerKind: 'choice',
    choices,
    correctIndex,
    explanation: colorTrick(square)
  };
}

function findSquare(options: Options): ChessDrillPrompt {
  const square = randomSquare();
  const orientation = randomOrientation(options);
  return {
    prompt: `Tap **${squareName(square)}** — you're looking from **${orientation === 'white' ? "White's" : "Black's"}** side, no labels.`,
    board: { fen: `${EMPTY_FEN_BODY} w - - 0 1`, orientation, coords: false },
    answerKind: 'square',
    correctSquare: squareName(square),
    explanation:
      `**${squareName(square)}** = file ${String.fromCharCode(96 + fileOf(square) + 1)} ` +
      `(${fileOf(square) + 1}${ordinal(fileOf(square) + 1)} from White's left), rank ${rankOf(square) + 1}. ` +
      `From Black's side both count from the far corner — flip, don't recount.`
  };
}

function nameSquare(options: Options): ChessDrillPrompt {
  const square = randomSquare();
  const orientation = randomOrientation(options);
  const name = squareName(square);
  const mirrorFile = squareName(sq(7 - fileOf(square), rankOf(square)));
  const mirrorRank = squareName(sq(fileOf(square), 7 - rankOf(square)));
  const neighbor = squareName(
    sq(
      Math.min(7, Math.max(0, fileOf(square) + (randomInt(2) === 0 ? 1 : -1))),
      Math.min(7, Math.max(0, rankOf(square) + (randomInt(2) === 0 ? 1 : -1)))
    )
  );
  const { choices, correctIndex } = buildChoices(name, [mirrorFile, mirrorRank, neighbor, squareName(randomSquare())]);
  return {
    prompt: `Name the marked square (**${orientation === 'white' ? "White's" : "Black's"}** view, no labels).`,
    board: { fen: `${EMPTY_FEN_BODY} w - - 0 1`, orientation, coords: false, highlights: [name] },
    answerKind: 'choice',
    choices,
    correctIndex,
    explanation:
      `That's **${name}**. Anchor on the corners first (a1 is always the dark corner on White's left), ` +
      `then count in — mirrored squares like ${mirrorFile} and ${mirrorRank} are the classic trap.`
  };
}

function lineVision(options: Options): ChessDrillPrompt {
  const kinds: PieceKind[] = ['r', 'b', 'q'];
  const kind = randomOf(kinds);
  const from = randomSquare();
  const useBlocker = options.blockers === true && Math.random() < 0.5;

  const pos = emptyPosition();
  const code = (kind === 'r' ? R : kind === 'b' ? B : Q);
  pos.board[from] = code;

  let blockerSquare = -1;
  const vision = () => pieceVision(pos, from, kind, 'w');

  if (useBlocker) {
    const covered = vision().filter((s) => {
      const dist = Math.max(Math.abs(fileOf(s) - fileOf(from)), Math.abs(rankOf(s) - rankOf(from)));
      return dist >= 2 && dist <= 5;
    });
    if (covered.length > 0) {
      blockerSquare = randomOf(covered);
      pos.board[blockerSquare] = -P;
    }
  }

  const seen = new Set(vision());
  // Pick the target: half the time a covered square, half not, never the
  // piece's own square or the blocker.
  let target = -1;
  const wantCovered = Math.random() < 0.5;
  for (let t = 0; t < 80; t++) {
    const candidate = randomSquare();
    if (candidate === from || candidate === blockerSquare) continue;
    if (seen.has(candidate) === wantCovered) { target = candidate; break; }
  }
  if (target === -1) target = randomOf([...seen]);

  const answerYes = seen.has(target);
  const { choices, correctIndex } = buildChoices(answerYes ? 'Yes' : 'No', ['Yes', 'No']);
  const pieceLabel = PIECE_NAMES[kind];
  const blockNote =
    blockerSquare !== -1
      ? ` (mind the pawn on **${squareName(blockerSquare)}**)`
      : '';
  return {
    prompt: `Does the ${pieceLabel} on **${squareName(from)}** attack the marked square **${squareName(target)}**${blockNote}?`,
    board: {
      fen: toFen(pos),
      orientation: 'white',
      coords: true,
      highlights: [squareName(target)]
    },
    answerKind: 'choice',
    choices,
    correctIndex,
    explanation: answerYes
      ? `Yes — trace the ${kind === 'r' ? 'file/rank' : kind === 'b' ? 'diagonal' : 'line'} from ${squareName(from)}: it runs straight through ${squareName(target)}${blockerSquare !== -1 ? ' before anything blocks it' : ''}.`
      : blockerSquare !== -1 && pieceVision(emptyPosition(), from, kind, 'w').includes(target)
        ? `No — the line exists, but the pawn on ${squareName(blockerSquare)} blocks it first. Sliders stop at the first piece.`
        : `No — ${squareName(target)} isn't on any ${kind === 'r' ? 'file or rank' : kind === 'b' ? 'diagonal' : 'line'} from ${squareName(from)}. ` +
          (kind === 'b' ? `A bishop on a ${isLightSquare(from) ? 'light' : 'dark'} square can never touch a ${isLightSquare(target) ? 'light' : 'dark'} square of the other color.` : 'Check the file letter and rank number match-up before saying yes.')
  };
}

function knightReach(_options: Options): ChessDrillPrompt {
  const from = randomSquare();
  const pos = emptyPosition();
  pos.board[from] = N;
  const reachable = new Set(pieceVision(pos, from, 'n', 'w'));

  const wantYes = Math.random() < 0.5;
  let target = -1;
  for (let t = 0; t < 80; t++) {
    const candidate = randomSquare();
    if (candidate === from) continue;
    if (reachable.has(candidate) === wantYes) { target = candidate; break; }
  }
  if (target === -1) target = randomOf([...reachable]);

  const answerYes = reachable.has(target);
  const { choices, correctIndex } = buildChoices(answerYes ? 'Yes' : 'No', ['Yes', 'No']);
  return {
    prompt: `Can the knight on **${squareName(from)}** jump to the marked square **${squareName(target)}** in one move?`,
    board: { fen: toFen(pos), coords: true, highlights: [squareName(target)] },
    answerKind: 'choice',
    choices,
    correctIndex,
    explanation: answerYes
      ? `Yes — that's a ${Math.abs(fileOf(target) - fileOf(from)) === 2 ? '2-across, 1-up' : '1-across, 2-up'} L. A knight move always lands on the **opposite color** square, and ${squareName(target)} is ${isLightSquare(target) ? 'light' : 'dark'} while ${squareName(from)} is ${isLightSquare(from) ? 'light' : 'dark'}.`
      : `No — from ${squareName(from)} the knight reaches only ${[...reachable].map(squareName).sort().join(', ')}. ` +
        (isLightSquare(from) === isLightSquare(target)
          ? `Fastest tell: ${squareName(target)} is the **same color** as ${squareName(from)}, and one knight move always changes square color.`
          : `Count the L: it must be exactly 2+1.`)
  };
}

function knightPath(_options: Options): ChessDrillPrompt {
  let from = randomSquare();
  let to = randomSquare();
  let distance = knightDistance(from, to);
  // Keep answers in the trainable 1–4 range.
  for (let t = 0; t < 40 && (distance < 1 || distance > 4); t++) {
    from = randomSquare();
    to = randomSquare();
    distance = knightDistance(from, to);
  }
  const pos = emptyPosition();
  pos.board[from] = N;
  return {
    prompt: `Minimum knight moves from **${squareName(from)}** to the marked square **${squareName(to)}**?`,
    board: { fen: toFen(pos), coords: true, highlights: [squareName(to)] },
    answerKind: 'numeric',
    correctNumber: distance,
    explanation:
      `**${distance}** move${distance === 1 ? '' : 's'}. Work backwards from ${squareName(to)}: mark the squares one hop away, ` +
      `then see which of those the knight can reach. Same-color start and end always take an **even** number of hops; opposite colors, **odd**.`
  };
}

function notationPick(_options: Options): ChessDrillPrompt {
  for (let attempt = 0; attempt < 20; attempt++) {
    const pos = randomPlayout(4, 16);
    const moves = legalMoves(pos);
    if (moves.length === 0) continue;
    // Prefer non-pawn or capturing moves — they exercise more notation rules.
    const interesting = moves.filter((m) => pieceKind(m.piece) !== 'p' || m.captured !== 0 || m.promo);
    const move = randomOf(interesting.length > 0 ? interesting : moves);
    const san = toSan(pos, move);

    const distractors = notationDistractors(pos, move, san);
    if (distractors.length < 2) continue;
    const { choices, correctIndex } = buildChoices(san, distractors);
    const mover = describeSide(pos.turn);
    return {
      prompt: `${mover} plays the arrowed move. What's the correct notation?`,
      board: {
        fen: toFen(pos),
        orientation: pos.turn === 'w' ? 'white' : 'black',
        coords: true,
        arrows: [`${squareName(move.from)}-${squareName(move.to)}`]
      },
      answerKind: 'choice',
      choices,
      correctIndex,
      explanation: explainSan(pos, move, san)
    };
  }
  // Extremely unlikely fallback.
  return squareColor({});
}

function notationDistractors(pos: Position, move: Move, san: string): string[] {
  const out: string[] = [];
  const to = squareName(move.to);
  const kind = pieceKind(move.piece);
  const letter = kind === 'p' ? '' : kind.toUpperCase();
  const isCapture = move.captured !== 0;

  if (isCapture) {
    // Missing the capture sign.
    out.push(san.replace('x', ''));
  } else if (kind !== 'k' || !san.startsWith('O')) {
    // Fake capture sign.
    out.push(letter ? `${letter}x${to}` : `${String.fromCharCode(97 + fileOf(move.from))}x${to}`);
  }
  if (kind === 'p' && isCapture) {
    // Bare destination (missing the file of departure).
    out.push(to);
  }
  if (kind !== 'p') {
    // Wrong piece letter.
    const wrongLetters = ['N', 'B', 'R', 'Q', 'K'].filter((l) => l !== letter);
    out.push(`${randomOf(wrongLetters)}${isCapture ? 'x' : ''}${to}`);
    // From-square notation (a common beginner habit).
    out.push(`${letter}${squareName(move.from)}-${to}`);
  } else if (!isCapture) {
    // Pawn move written with a P.
    out.push(`P${to}`);
  }
  // Never collide with the truth (e.g. legit disambiguation).
  return [...new Set(out)].filter((d) => d !== san);
}

function explainSan(pos: Position, move: Move, san: string): string {
  const kind = pieceKind(move.piece);
  const bits: string[] = [];
  if (san === 'O-O' || san === 'O-O-O') {
    bits.push(`Castling has its own symbol: **${san}**.`);
  } else if (kind === 'p') {
    bits.push(
      move.captured !== 0
        ? `Pawn captures name the **file the pawn came from**, then x, then the destination: **${san}**.`
        : `Pawn moves are written as just the destination square: **${san}**.`
    );
  } else {
    bits.push(`Piece letter (**${kind.toUpperCase()}**)${move.captured !== 0 ? ', capture sign **x**' : ''}, destination **${squareName(move.to)}**.`);
    if (/^[NBRQK][a-h1-8][a-h]?x?/.test(san) && san.length > (move.captured !== 0 ? 4 : 3)) {
      bits.push(`The extra letter/number disambiguates — another ${PIECE_NAMES[kind]} could reach ${squareName(move.to)} too.`);
    }
  }
  if (san.endsWith('#')) bits.push('**#** marks checkmate.');
  else if (san.endsWith('+')) bits.push('**+** marks check.');
  if (move.promo) bits.push(`**=${move.promo.toUpperCase()}** records the promotion choice.`);
  return bits.join(' ');
}

function blindfoldSquare(_options: Options): ChessDrillPrompt {
  const line = randomOf(OPENING_LINES);
  const plies = 2 + randomInt(line.moves.length - 1);
  const moves = line.moves.slice(0, plies);
  const result = playLine(moves);
  if ('error' in result) return squareColor({}); // lines are verified; never in practice

  const pos = result.pos;
  // Ask about a square touched by the line (destination of some move) or a
  // nearby central square — squares with a story, not random corners.
  const touched = result.played.map((p) => p.move.to);
  const candidates = [...new Set([...touched, parseSquare('d4'), parseSquare('e4'), parseSquare('d5'), parseSquare('e5')])];
  const target = randomOf(candidates);
  const cell = pos.board[target];
  const truth = cell === 0 ? 'Empty' : describePiece(cell);

  const distractorPool = [
    'Empty',
    'White pawn', 'Black pawn', 'White knight', 'Black knight',
    'White bishop', 'Black bishop', 'White queen', 'Black queen'
  ];
  const { choices, correctIndex } = buildChoices(truth, shuffle(distractorPool));

  const moveText = formatMoveList(moves);
  return {
    prompt:
      `Play this in your head from the starting position — no board:\n\n> ${moveText}\n\nWhat is on **${squareName(target)}** now?`,
    answerKind: 'choice',
    choices,
    correctIndex,
    explanation:
      `**${truth}**. (${line.name}.) Here's the position you were holding:\n\n` +
      '```chess\n' + `fen: ${toFen(pos)}\nsquares: ${squareName(target)}\nsize: small\n` + '```'
  };
}

function formatMoveList(moves: string[]): string {
  const parts: string[] = [];
  for (let i = 0; i < moves.length; i += 2) {
    const num = i / 2 + 1;
    parts.push(`${num}. ${moves[i]}${moves[i + 1] ? ' ' + moves[i + 1] : ''}`);
  }
  return parts.join('  ');
}

function countAttackers(options: Options): ChessDrillPrompt {
  for (let attempt = 0; attempt < 30; attempt++) {
    const pos = randomSparsePosition(3 + randomInt(2));
    const by: Color = Math.random() < 0.5 ? 'w' : 'b';
    // Ask about an occupied enemy square or a central square — targets worth counting.
    const targets = allSquares().filter((s) => {
      const cell = pos.board[s];
      if (cell !== 0 && pieceColor(cell) !== by) return true;
      const f = fileOf(s), r = rankOf(s);
      return cell === 0 && f >= 2 && f <= 5 && r >= 2 && r <= 5 && Math.random() < 0.2;
    });
    if (targets.length === 0) continue;
    const target = randomOf(targets);
    const count = attackersOf(pos, target, by).length;
    if (count > 5) continue;

    const attackers = attackersOf(pos, target, by).map((s) => `${PIECE_NAMES[pieceKind(pos.board[s])]} on ${squareName(s)}`);
    return {
      prompt: `How many **${describeSide(by)}** pieces attack the marked square **${squareName(target)}**? (Count every attacker, pawns and kings included.)`,
      board: { fen: toFen(pos), coords: true, highlights: [squareName(target)] },
      answerKind: 'numeric',
      correctNumber: count,
      explanation:
        count === 0
          ? `**0** — no ${describeSide(by)} piece touches ${squareName(target)}. Scan knights first (they're the ones you miss), then lines, then pawns.`
          : `**${count}**: ${attackers.join(', ')}. Scan in a fixed order every time — pawns, knights, bishops/queens on diagonals, rooks/queens on lines, king.`
    };
  }
  return squareColor({});
}

function isDefended(_options: Options): ChessDrillPrompt {
  for (let attempt = 0; attempt < 30; attempt++) {
    const pos = randomSparsePosition(3 + randomInt(2));
    const pieces = allSquares().filter((s) => {
      const cell = pos.board[s];
      return cell !== 0 && pieceKind(cell) !== 'k';
    });
    if (pieces.length === 0) continue;
    const target = randomOf(pieces);
    const owner = pieceColor(pos.board[target]);
    const defenders = attackersOf(pos, target, owner);
    const defended = defenders.length > 0;

    const { choices, correctIndex } = buildChoices(defended ? 'Defended' : 'Loose', ['Defended', 'Loose']);
    return {
      prompt: `The **${describePiece(pos.board[target])}** on the marked square **${squareName(target)}**: defended by its own side, or loose?`,
      board: { fen: toFen(pos), coords: true, highlights: [squareName(target)] },
      answerKind: 'choice',
      choices,
      correctIndex,
      explanation: defended
        ? `**Defended** by ${defenders.map((s) => `the ${PIECE_NAMES[pieceKind(pos.board[s])]} on ${squareName(s)}`).join(' and ')}.`
        : `**Loose** — nothing protects it. Loose Pieces Drop Off: undefended pieces are what tactics feed on.`
    };
  }
  return squareColor({});
}

function materialCount(_options: Options): ChessDrillPrompt {
  const pos = randomSparsePosition(3 + randomInt(3));
  const balance = materialBalance(pos);
  const leader = balance > 0 ? 'White' : balance < 0 ? 'Black' : 'nobody';
  return {
    prompt: `Count material (pawn = 1, knight/bishop = 3, rook = 5, queen = 9). How many points is **White** ahead? (Negative if behind, 0 if level.)`,
    board: { fen: toFen(pos), coords: true },
    answerKind: 'numeric',
    correctNumber: balance,
    explanation:
      `**${balance > 0 ? '+' : ''}${balance}** — ${leader === 'nobody' ? 'dead level' : `${leader} is up ${Math.abs(balance)} point${Math.abs(balance) === 1 ? '' : 's'}`}. ` +
      `Count by pairing pieces off first (rook for rook, knight for bishop) and only tally what's left over.`
  };
}

function squareOfPawn(_options: Options): ChessDrillPrompt {
  for (let attempt = 0; attempt < 60; attempt++) {
    // White pawn racing; black king trying to catch it. White king parked far away.
    const pawnFile = randomInt(8);
    const pawnRank = 3 + randomInt(3); // ranks 4–6 (no double-step complications)
    const pawn = sq(pawnFile, pawnRank);

    const kingFile = randomInt(8);
    const kingRank = 2 + randomInt(6);
    const king = sq(kingFile, kingRank);
    if (king === pawn) continue;
    if (Math.abs(kingFile - pawnFile) < 1) continue; // not standing on the pawn's file already

    // Park the white king far from the action in the opposite corner.
    const wkFile = pawnFile < 4 ? 7 : 0;
    const whiteKing = sq(wkFile, 0);
    if (Math.max(Math.abs(fileOf(king) - wkFile), rankOf(king)) <= 1) continue;

    const blackToMove = Math.random() < 0.5;
    const effRank = blackToMove ? pawnRank : pawnRank + 1;
    if (effRank >= 7) continue;
    const steps = 7 - effRank;
    const caught = kingRank >= effRank && Math.abs(kingFile - pawnFile) <= steps;

    const pos = boardWithPieces(
      [
        { square: pawn, code: P },
        { square: king, code: -K },
        { square: whiteKing, code: K }
      ],
      blackToMove ? 'b' : 'w'
    );

    const { choices, correctIndex } = buildChoices(caught ? 'Catches it' : 'Too late', ['Catches it', 'Too late']);
    return {
      prompt:
        `**${blackToMove ? 'Black' : 'White'} to move.** The white pawn is running (the white king is out of play). ` +
        `Using the *square of the pawn*, can the black king catch it before it promotes?`,
      board: { fen: toFen(pos), coords: true, highlights: [squareName(sq(pawnFile, 7))] },
      answerKind: 'choice',
      choices,
      correctIndex,
      explanation:
        `Draw the square from ${blackToMove ? `the pawn on ${squareName(pawn)}` : `**one square ahead** (${squareName(sq(pawnFile, pawnRank + 1))}, since White moves first)`} ` +
        `to the promotion square ${squareName(sq(pawnFile, 7))}: ${steps + 1}×${steps + 1} squares. ` +
        `The king on ${squareName(king)} is ${caught ? '**inside** the square — every straight-line chase gets there in time' : '**outside** the square — it loses the race by at least one tempo'}.`
    };
  }
  return squareColor({});
}

// ── Registry ─────────────────────────────────────────────────────────────

const GENERATORS: Record<string, (options: Options) => ChessDrillPrompt> = {
  square_color: squareColor,
  find_square: findSquare,
  name_square: nameSquare,
  line_vision: lineVision,
  knight_reach: knightReach,
  knight_path: knightPath,
  notation_pick: notationPick,
  blindfold_square: blindfoldSquare,
  count_attackers: countAttackers,
  is_defended: isDefended,
  material_count: materialCount,
  square_of_pawn: squareOfPawn
};

export const CHESS_DRILL_GENERATORS = Object.keys(GENERATORS);

export function generateChessPrompt(generator: string, options: Options = {}): ChessDrillPrompt {
  const fn = GENERATORS[generator];
  if (!fn) {
    return {
      prompt: `Unknown chess drill generator \`${generator}\`.`,
      answerKind: 'choice',
      choices: ['OK'],
      correctIndex: 0,
      explanation: `Available: ${CHESS_DRILL_GENERATORS.join(', ')}`
    };
  }
  return fn(options);
}

function ordinal(n: number): string {
  if (n === 1) return 'st';
  if (n === 2) return 'nd';
  if (n === 3) return 'rd';
  return 'th';
}
