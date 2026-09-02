/**
 * diagram.ts — static chess-position rendering for Markdown.
 *
 * Course Markdown can embed a position with a fenced code block:
 *
 * ```chess
 * fen: r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4
 * arrows: f3-g5, c4-f7
 * squares: f7
 * orientation: white
 * caption: The f7 weak point
 * ```
 *
 * The first bare (non `key: value`) line is also accepted as the FEN, so a
 * fence containing only a FEN string works. MarkdownRenderer upgrades these
 * fences to inline SVG in the DOM, mirroring how mermaid fences work.
 */

import { parseFen, parseSquare, squareName, fileOf, rankOf, pieceKind, pieceColor, sq, type Position } from './engine.js';
import { pieceMarkup } from './pieces.js';

export interface DiagramOptions {
  fen: string;
  orientation?: 'white' | 'black';
  /** Show file/rank labels. Default true. */
  coords?: boolean;
  /** Highlighted squares, e.g. ["e4", "f7"]. */
  squares?: string[];
  /** Arrows "from-to", e.g. ["e2-e4"]. */
  arrows?: string[];
  /** A move to mark as just-played: "e2-e4" (tints both squares). */
  lastMove?: string;
  caption?: string;
  /** Board pixel width bucket. Default 'medium'. */
  size?: 'small' | 'medium' | 'large';
}

export const BOARD_THEME = {
  light: '#e8d5b0',
  dark: '#a97e58',
  coordOnLight: '#8a6b47',
  coordOnDark: '#e8d5b0',
  highlight: 'rgba(234, 179, 8, 0.55)',
  lastMove: 'rgba(96, 165, 250, 0.42)',
  arrow: 'rgba(21, 128, 61, 0.85)',
  frame: '#1c1610'
};

const SIZE_PX: Record<NonNullable<DiagramOptions['size']>, number> = {
  small: 300,
  medium: 440,
  large: 560
};

function esc(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

/** Parse the body of a ```chess fence into DiagramOptions. */
export function parseChessFence(source: string): DiagramOptions | { error: string } {
  const opts: DiagramOptions = { fen: '' };
  const list = (value: string) => value.split(',').map((s) => s.trim()).filter(Boolean);

  for (const rawLine of source.split('\n')) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const match = /^([A-Za-z]+):\s*(.*)$/.exec(line);
    if (!match || !['fen', 'orientation', 'coords', 'squares', 'arrows', 'lastmove', 'caption', 'size'].includes(match[1].toLowerCase())) {
      // Bare line: treat as the FEN if we don't have one yet.
      if (!opts.fen) opts.fen = line;
      continue;
    }
    const key = match[1].toLowerCase();
    const value = match[2].trim();
    if (key === 'fen') opts.fen = value;
    else if (key === 'orientation') opts.orientation = value === 'black' ? 'black' : 'white';
    else if (key === 'coords') opts.coords = value !== 'false' && value !== 'no';
    else if (key === 'squares') opts.squares = list(value);
    else if (key === 'arrows') opts.arrows = list(value);
    else if (key === 'lastmove') opts.lastMove = value;
    else if (key === 'caption') opts.caption = value;
    else if (key === 'size') opts.size = value === 'small' || value === 'large' ? value : 'medium';
  }

  if (!opts.fen) return { error: 'chess block needs a FEN (bare line or "fen: ...")' };
  if (!parseFen(opts.fen, { requireKings: false })) return { error: `invalid FEN: ${opts.fen}` };
  return opts;
}

/**
 * Render a position to a standalone SVG string. Pure string building — safe
 * on the server and in the browser.
 */
export function renderBoardSvg(options: DiagramOptions): string {
  const pos = parseFen(options.fen, { requireKings: false });
  if (!pos) return `<svg viewBox="0 0 10 10"></svg>`;

  const flipped = options.orientation === 'black';
  const coords = options.coords !== false;
  const square = 45;
  const margin = coords ? 17 : 4;
  const boardSize = square * 8;
  const total = boardSize + margin * 2;

  const xOf = (file: number) => margin + (flipped ? 7 - file : file) * square;
  const yOf = (rank: number) => margin + (flipped ? rank : 7 - rank) * square;

  const parts: string[] = [];
  parts.push(`<rect x="0" y="0" width="${total}" height="${total}" rx="6" fill="${BOARD_THEME.frame}"/>`);

  // Squares
  for (let rank = 0; rank < 8; rank++) {
    for (let file = 0; file < 8; file++) {
      const light = (file + rank) % 2 === 1;
      parts.push(
        `<rect x="${xOf(file)}" y="${yOf(rank)}" width="${square}" height="${square}" ` +
          `fill="${light ? BOARD_THEME.light : BOARD_THEME.dark}"/>`
      );
    }
  }

  // Last-move tint
  if (options.lastMove) {
    const [fromName, toName] = options.lastMove.split('-').map((s) => s.trim());
    for (const name of [fromName, toName]) {
      const index = parseSquare(name ?? '');
      if (index !== -1) {
        parts.push(
          `<rect x="${xOf(fileOf(index))}" y="${yOf(rankOf(index))}" width="${square}" height="${square}" fill="${BOARD_THEME.lastMove}"/>`
        );
      }
    }
  }

  // Highlighted squares
  for (const name of options.squares ?? []) {
    const index = parseSquare(name);
    if (index === -1) continue;
    parts.push(
      `<rect x="${xOf(fileOf(index)) + 2}" y="${yOf(rankOf(index)) + 2}" width="${square - 4}" height="${square - 4}" ` +
        `fill="none" stroke="${BOARD_THEME.highlight}" stroke-width="4" rx="4"/>`
    );
  }

  // Coordinates
  if (coords) {
    for (let file = 0; file < 8; file++) {
      const label = String.fromCharCode(97 + file);
      const x = xOf(file) + square / 2;
      parts.push(
        `<text x="${x}" y="${total - 4.5}" text-anchor="middle" font-size="11" font-family="ui-monospace, monospace" fill="${BOARD_THEME.light}">${label}</text>`
      );
    }
    for (let rank = 0; rank < 8; rank++) {
      const y = yOf(rank) + square / 2 + 4;
      parts.push(
        `<text x="${margin - 8}" y="${y}" text-anchor="middle" font-size="11" font-family="ui-monospace, monospace" fill="${BOARD_THEME.light}">${rank + 1}</text>`
      );
    }
  }

  // Pieces
  for (let rank = 0; rank < 8; rank++) {
    for (let file = 0; file < 8; file++) {
      const cell = pos.board[sq(file, rank)];
      if (cell === 0) continue;
      parts.push(pieceMarkup(pieceKind(cell), pieceColor(cell), xOf(file), yOf(rank), square));
    }
  }

  // Arrows (drawn above pieces)
  const arrows = options.arrows ?? [];
  if (arrows.length > 0) {
    parts.push(
      `<defs><marker id="chess-arrowhead" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">` +
        `<path d="M 0 0 L 10 5 L 0 10 z" fill="${BOARD_THEME.arrow}"/></marker></defs>`
    );
    for (const arrow of arrows) {
      const [fromName, toName] = arrow.split('-').map((s) => s.trim());
      const from = parseSquare(fromName ?? '');
      const to = parseSquare(toName ?? '');
      if (from === -1 || to === -1) continue;
      const x1 = xOf(fileOf(from)) + square / 2;
      const y1 = yOf(rankOf(from)) + square / 2;
      const x2 = xOf(fileOf(to)) + square / 2;
      const y2 = yOf(rankOf(to)) + square / 2;
      // Shorten so the head doesn't cover the destination piece's center.
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const tx = x2 - (dx / len) * (square * 0.28);
      const ty = y2 - (dy / len) * (square * 0.28);
      parts.push(
        `<line x1="${x1}" y1="${y1}" x2="${tx}" y2="${ty}" stroke="${BOARD_THEME.arrow}" stroke-width="7" ` +
          `stroke-linecap="round" marker-end="url(#chess-arrowhead)" opacity="0.9"/>`
      );
    }
  }

  const width = SIZE_PX[options.size ?? 'medium'];
  return (
    `<svg viewBox="0 0 ${total} ${total}" width="${width}" role="img" ` +
    `aria-label="${esc(describePosition(pos))}" xmlns="http://www.w3.org/2000/svg" ` +
    `style="max-width:100%;height:auto;display:block">${parts.join('')}</svg>`
  );
}

/** Wrap the SVG (plus optional caption) for the markdown pipeline. */
export function renderChessFenceHtml(source: string): { html: string } | { error: string } {
  const opts = parseChessFence(source);
  if ('error' in opts) return opts;
  const caption = opts.caption
    ? `<figcaption class="chess-diagram-caption">${esc(opts.caption)}</figcaption>`
    : '';
  return {
    html: `<figure class="chess-diagram">${renderBoardSvg(opts)}${caption}</figure>`
  };
}

/** Short accessible/text description: "White to move. White: Ke1, Qd1 …" */
export function describePosition(pos: Position): string {
  const white: string[] = [];
  const black: string[] = [];
  for (let rank = 7; rank >= 0; rank--) {
    for (let file = 0; file < 8; file++) {
      const cell = pos.board[sq(file, rank)];
      if (cell === 0) continue;
      const label = pieceKind(cell).toUpperCase() + squareName(sq(file, rank));
      (cell > 0 ? white : black).push(label);
    }
  }
  const mover = pos.turn === 'w' ? 'White' : 'Black';
  return `${mover} to move. White: ${white.join(', ')}. Black: ${black.join(', ')}.`;
}
