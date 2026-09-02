/**
 * Self-check for the chess engine: perft node counts against known-good
 * values, SAN round-trips, FEN round-trips, and status detection.
 *
 * Run directly with Node 23+ (type stripping):
 *   node tools/chess-selfcheck.ts
 */

import {
  parseFen,
  toFen,
  perft,
  legalMoves,
  toSan,
  parseSan,
  playLine,
  gameStatus,
  knightDistance,
  parseSquare,
  isLightSquare,
  START_FEN
} from '../src/lib/chess/engine.ts';

let failures = 0;

function check(label: string, actual: unknown, expected: unknown) {
  const ok = JSON.stringify(actual) === JSON.stringify(expected);
  if (!ok) {
    failures += 1;
    console.error(`FAIL ${label}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  } else {
    console.log(`ok   ${label}`);
  }
}

// ── Perft ────────────────────────────────────────────────────────────────
const PERFT_CASES: Array<{ name: string; fen: string; depths: number[] }> = [
  { name: 'startpos', fen: START_FEN, depths: [20, 400, 8902, 197281] },
  {
    name: 'kiwipete',
    fen: 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    depths: [48, 2039, 97862]
  },
  {
    name: 'position3 (ep pins)',
    fen: '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',
    depths: [14, 191, 2812, 43238]
  },
  {
    name: 'position4 (promotions)',
    fen: 'r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1',
    depths: [6, 264, 9467]
  },
  {
    name: 'position5',
    fen: 'rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',
    depths: [44, 1486, 62379]
  }
];

for (const { name, fen, depths } of PERFT_CASES) {
  const pos = parseFen(fen);
  if (!pos) {
    failures += 1;
    console.error(`FAIL perft ${name}: FEN did not parse`);
    continue;
  }
  depths.forEach((expected, i) => {
    check(`perft ${name} d${i + 1}`, perft(pos, i + 1), expected);
  });
}

// ── FEN round-trip ───────────────────────────────────────────────────────
for (const fen of [
  START_FEN,
  'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
  '8/8/8/8/8/4k3/8/4K2Q w - - 12 71'
]) {
  check(`fen round-trip ${fen.slice(0, 20)}`, toFen(parseFen(fen)!), fen);
}

// ── SAN ──────────────────────────────────────────────────────────────────
{
  const pos = parseFen(START_FEN)!;
  const sans = legalMoves(pos).map((m) => toSan(pos, m)).sort();
  check('startpos SAN count', sans.length, 20);
  check('startpos has e4/Nf3', sans.includes('e4') && sans.includes('Nf3'), true);

  // Round-trip: every legal move's SAN parses back to the same move.
  for (const fen of PERFT_CASES.map((c) => c.fen)) {
    const p = parseFen(fen)!;
    let good = true;
    for (const move of legalMoves(p)) {
      const back = parseSan(p, toSan(p, move));
      if (!back || back.from !== move.from || back.to !== move.to || back.promo !== move.promo) {
        good = false;
        console.error(`  SAN round-trip failed in ${fen}: ${toSan(p, move)}`);
      }
    }
    check(`SAN round-trip ${fen.slice(0, 20)}`, good, true);
  }

  // Disambiguation: two knights able to reach d2.
  const two = parseFen('4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1')!;
  const sanSet = legalMoves(two).map((m) => toSan(two, m));
  check('disambiguation Nbd2/Nfd2', sanSet.includes('Nbd2') && sanSet.includes('Nfd2'), true);
}

// ── Lines and status ─────────────────────────────────────────────────────
{
  const scholars = playLine(['e4', 'e5', 'Bc4', 'Nc6', 'Qh5', 'Nf6', 'Qxf7#']);
  if ('error' in scholars) {
    failures += 1;
    console.error(`FAIL scholars mate line: ${scholars.error}`);
  } else {
    check('scholars mate status', gameStatus(scholars.pos), 'checkmate');
    check('scholars mate SAN', scholars.played[6].san, 'Qxf7#');
  }

  const stalemate = parseFen('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')!;
  check('stalemate detection', gameStatus(stalemate), 'stalemate');

  const castled = playLine(['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Bc5', 'O-O']);
  if ('error' in castled) {
    failures += 1;
    console.error(`FAIL castling line: ${castled.error}`);
  } else {
    check('castling lands king on g1', toFen(castled.pos).includes('RNBQ1RK1'), true);
  }

  const ep = playLine(['e4', 'a6', 'e5', 'd5', 'exd6']);
  check('en passant legal', 'error' in ep, false);
}

// ── Helpers ──────────────────────────────────────────────────────────────
check('e4 is light', isLightSquare(parseSquare('e4')), true);
check('a1 is dark', isLightSquare(parseSquare('a1')), false);
check('h5 is light', isLightSquare(parseSquare('h5')), true);
check('knight g1→f3 = 1', knightDistance(parseSquare('g1'), parseSquare('f3')), 1);
check('knight a1→h8 = 6', knightDistance(parseSquare('a1'), parseSquare('h8')), 6);
check('knight a1→b2 = 4', knightDistance(parseSquare('a1'), parseSquare('b2')), 4);

if (failures > 0) {
  console.error(`\n${failures} check(s) FAILED`);
  process.exit(1);
}
console.log('\nAll engine self-checks passed.');
