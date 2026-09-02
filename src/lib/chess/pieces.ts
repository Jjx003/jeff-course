/**
 * pieces.ts — flat SVG chess piece glyphs shared by the interactive board
 * component and the static diagram renderer.
 *
 * Each glyph is inner-SVG markup for a 45×45 viewBox, colored through two
 * CSS custom properties so one set of shapes serves both sides:
 *   --piece-fill    body color
 *   --piece-stroke  outline / detail color
 *
 * Original artwork: simple geometric silhouettes designed for legibility at
 * small sizes on both light and dark squares.
 */

import type { PieceKind, Color } from './engine.js';

const BASE = `<rect x="11.5" y="35" width="22" height="4.5" rx="2"/>`;

export const PIECE_GLYPHS: Record<PieceKind, string> = {
  p: `
    <circle cx="22.5" cy="13" r="5.2"/>
    <path d="M 22.5 16.5 C 18.8 18.2 17.2 21.5 18.2 25.5 L 26.8 25.5 C 27.8 21.5 26.2 18.2 22.5 16.5 Z"/>
    <path d="M 15.8 34 Q 15.8 27.5 18.6 25.4 L 26.4 25.4 Q 29.2 27.5 29.2 34 Z"/>
    ${BASE}`,

  n: `
    <path d="M 31.8 34
             L 14.8 34
             C 14.8 31.2 16.4 29.6 18.5 28
             C 20.9 26.2 21.9 24.6 21.9 22.4
             C 19.8 24 16.7 25.1 14.2 25.1
             C 11.9 25.1 10.5 23.6 10.5 21.8
             C 10.5 20.7 11.1 19.7 12 19.2
             L 16.6 16.3
             C 18.7 15 20.2 13.1 21.6 11.2
             L 22.9 6.5
             L 25.3 9.4
             C 30.4 10.9 33.7 15.9 33.7 21.7
             C 33.7 26.6 32.7 30.4 31.8 34 Z"/>
    <circle cx="16.4" cy="20.6" r="1" fill="var(--piece-stroke)" stroke="none"/>
    ${BASE}`,

  b: `
    <circle cx="22.5" cy="8.3" r="2.1"/>
    <path d="M 22.5 11.2
             C 17.4 14.6 15.7 18.9 16.6 22.9
             Q 17.2 26.2 19.1 27.4
             L 25.9 27.4
             Q 27.8 26.2 28.4 22.9
             C 29.3 18.9 27.6 14.6 22.5 11.2 Z"/>
    <line x1="20.2" y1="17.2" x2="25.6" y2="21.4" stroke="var(--piece-stroke)" stroke-width="1.6"/>
    <rect x="17.3" y="28.4" width="10.4" height="2.4" rx="1.2"/>
    <path d="M 15.8 34 Q 16.8 31.6 18.8 31 L 26.2 31 Q 28.2 31.6 29.2 34 Z"/>
    ${BASE}`,

  r: `
    <path d="M 13.5 9.5 L 17.8 9.5 L 17.8 12.8 L 20.6 12.8 L 20.6 9.5 L 24.4 9.5 L 24.4 12.8 L 27.2 12.8 L 27.2 9.5 L 31.5 9.5 L 31.5 16 L 29.2 18.3 L 15.8 18.3 L 13.5 16 Z"/>
    <path d="M 16.6 19.3 L 28.4 19.3 L 28.4 29.7 L 16.6 29.7 Z"/>
    <path d="M 14.6 30.7 L 30.4 30.7 L 31.8 34 L 13.2 34 Z"/>
    ${BASE}`,

  q: `
    <circle cx="14.7" cy="9.6" r="1.7"/>
    <circle cx="22.5" cy="7.6" r="1.7"/>
    <circle cx="30.3" cy="9.6" r="1.7"/>
    <path d="M 12.9 21.5 L 14.7 12 L 19.4 19.2 L 22.5 9.9 L 25.6 19.2 L 30.3 12 L 32.1 21.5 L 30.6 27.3 L 14.4 27.3 Z"/>
    <path d="M 14.4 28.3 L 13.4 34 L 31.6 34 L 30.6 28.3 Z"/>
    ${BASE}`,

  k: `
    <path d="M 21.4 5.8 L 23.6 5.8 L 23.6 8.6 L 26.4 8.6 L 26.4 10.8 L 23.6 10.8 L 23.6 13.6 L 21.4 13.6 L 21.4 10.8 L 18.6 10.8 L 18.6 8.6 L 21.4 8.6 Z"/>
    <path d="M 15.2 21.8 Q 15.2 15.6 22.5 15 Q 29.8 15.6 29.8 21.8 L 29.1 27.3 L 15.9 27.3 Z"/>
    <path d="M 14.9 28.3 L 13.9 34 L 31.1 34 L 30.1 28.3 Z"/>
    <line x1="17" y1="23.4" x2="28" y2="23.4" stroke="var(--piece-stroke)" stroke-width="1.4"/>
    ${BASE}`
};

/** Fill / stroke pairs per side, tuned for the wood board tones. */
export const PIECE_COLORS: Record<Color, { fill: string; stroke: string }> = {
  w: { fill: '#f5f1e6', stroke: '#3b3226' },
  b: { fill: '#2b2620', stroke: '#d8cfc0' }
};

/**
 * A complete standalone piece as an SVG <g>, positioned by translate.
 * `scale` maps the 45×45 glyph space onto the target square size.
 */
export function pieceMarkup(kind: PieceKind, color: Color, x: number, y: number, squareSize: number): string {
  const { fill, stroke } = PIECE_COLORS[color];
  const scale = squareSize / 45;
  return (
    `<g transform="translate(${x} ${y}) scale(${scale})" ` +
    `style="--piece-fill:${fill};--piece-stroke:${stroke}" ` +
    `fill="var(--piece-fill)" stroke="var(--piece-stroke)" ` +
    `stroke-width="1.1" stroke-linejoin="round">${PIECE_GLYPHS[kind]}</g>`
  );
}
