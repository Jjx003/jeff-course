<script lang="ts">
  /**
   * ChessBoard — the interactive chess board used by scenario stages, free
   * play, and chess drills.
   *
   * Pure view over a FEN: the parent owns the position and passes a new
   * `fen` after every accepted move. Tap-to-move (tap a piece, tap a
   * destination) keeps it usable on tablets; drag is intentionally not
   * required. `interactive` modes:
   *   'none' — display only
   *   'move' — legal-move input for the side to move (fires onMove)
   *   'pick' — tap any square (fires onPick; used by coordinate drills)
   */
  import {
    parseFen,
    legalMovesFrom,
    applyMove,
    toSan,
    inCheck,
    kingSquare,
    parseSquare,
    squareName,
    fileOf,
    rankOf,
    pieceKind,
    pieceColor,
    sq,
    type Move,
    type PieceKind
  } from '$lib/chess/engine.js';
  import { PIECE_GLYPHS, PIECE_COLORS } from '$lib/chess/pieces.js';
  import { BOARD_THEME } from '$lib/chess/diagram.js';

  interface Props {
    fen: string;
    orientation?: 'white' | 'black';
    coords?: boolean;
    interactive?: 'none' | 'move' | 'pick';
    /** Hide the pieces (blindfold training). Coordinates stay. */
    blindfold?: boolean;
    /** Square names to outline (author highlights / drill marks). */
    highlights?: string[];
    /** Arrows as "e2-e4" strings. */
    arrows?: string[];
    /** Tint the from/to of the previous move. */
    lastMove?: { from: string; to: string } | null;
    /** Max rendered width in px. */
    size?: number;
    onMove?: (payload: { from: string; to: string; san: string; promo?: string }) => void;
    onPick?: (square: string) => void;
  }

  let {
    fen,
    orientation = 'white',
    coords = true,
    interactive = 'none',
    blindfold = false,
    highlights = [],
    arrows = [],
    lastMove = null,
    size = 420,
    onMove,
    onPick
  }: Props = $props();

  const SQ = 45;
  let margin = $derived(coords ? 17 : 4);
  let total = $derived(SQ * 8 + margin * 2);

  // Lenient parse for display (drill boards may lack kings); 'move' mode is
  // only meaningful for real positions, which always parse strictly too.
  let pos = $derived(parseFen(fen, { requireKings: false }));
  let flipped = $derived(orientation === 'black');

  let selected = $state<number>(-1);
  let pendingPromotion = $state<{ from: number; to: number; moves: Move[] } | null>(null);

  // Any position change invalidates in-flight selection state.
  $effect(() => {
    void fen;
    selected = -1;
    pendingPromotion = null;
  });

  let selectedTargets = $derived.by<Move[]>(() => {
    if (!pos || selected === -1 || interactive !== 'move') return [];
    return legalMovesFrom(pos, selected);
  });

  let checkedKing = $derived.by<number>(() => {
    if (!pos || !inCheck(pos)) return -1;
    return kingSquare(pos, pos.turn);
  });

  function xOf(file: number): number {
    return margin + (flipped ? 7 - file : file) * SQ;
  }
  function yOf(rank: number): number {
    return margin + (flipped ? rank : 7 - rank) * SQ;
  }

  let cells = $derived.by(() => {
    const out: Array<{ index: number; x: number; y: number; light: boolean; piece: number }> = [];
    for (let rank = 0; rank < 8; rank++) {
      for (let file = 0; file < 8; file++) {
        const index = sq(file, rank);
        out.push({
          index,
          x: xOf(file),
          y: yOf(rank),
          light: (file + rank) % 2 === 1,
          piece: pos ? pos.board[index] : 0
        });
      }
    }
    return out;
  });

  let highlightIndexes = $derived(highlights.map(parseSquare).filter((i) => i !== -1));
  let lastMoveIndexes = $derived.by<number[]>(() => {
    if (!lastMove) return [];
    return [parseSquare(lastMove.from), parseSquare(lastMove.to)].filter((i) => i !== -1);
  });

  let arrowSegments = $derived.by(() => {
    const out: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    for (const arrow of arrows) {
      const [a, b] = arrow.split('-').map((s) => s.trim());
      const from = parseSquare(a ?? '');
      const to = parseSquare(b ?? '');
      if (from === -1 || to === -1) continue;
      const x1 = xOf(fileOf(from)) + SQ / 2;
      const y1 = yOf(rankOf(from)) + SQ / 2;
      const x2 = xOf(fileOf(to)) + SQ / 2;
      const y2 = yOf(rankOf(to)) + SQ / 2;
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      out.push({ x1, y1, x2: x2 - (dx / len) * SQ * 0.28, y2: y2 - (dy / len) * SQ * 0.28 });
    }
    return out;
  });

  function commitMove(move: Move) {
    if (!pos) return;
    const san = toSan(pos, move);
    onMove?.({
      from: squareName(move.from),
      to: squareName(move.to),
      san,
      ...(move.promo ? { promo: move.promo } : {})
    });
    selected = -1;
    pendingPromotion = null;
  }

  function tapSquare(index: number) {
    if (interactive === 'pick') {
      onPick?.(squareName(index));
      return;
    }
    if (interactive !== 'move' || !pos || pendingPromotion) return;

    const cell = pos.board[index];
    const owns = cell !== 0 && pieceColor(cell) === pos.turn;

    if (selected === -1) {
      if (owns) selected = index;
      return;
    }
    if (index === selected) {
      selected = -1;
      return;
    }

    const candidates = selectedTargets.filter((m) => m.to === index);
    if (candidates.length === 0) {
      selected = owns ? index : -1;
      return;
    }
    if (candidates.length > 1) {
      // Promotion: same from/to with four piece choices.
      pendingPromotion = { from: selected, to: index, moves: candidates };
      return;
    }
    commitMove(candidates[0]);
  }

  function choosePromotion(kind: PieceKind) {
    const move = pendingPromotion?.moves.find((m) => m.promo === kind);
    if (move) commitMove(move);
    else pendingPromotion = null;
  }

  const PROMO_CHOICES: PieceKind[] = ['q', 'r', 'b', 'n'];
  let sideToMove = $derived(pos?.turn ?? 'w');
</script>

<div class="board-wrap" style="max-width: {size}px">
  <svg viewBox="0 0 {total} {total}" role={interactive === 'none' ? 'img' : 'group'} aria-label="Chess board">
    <rect x="0" y="0" width={total} height={total} rx="6" fill={BOARD_THEME.frame} />

    {#each cells as cell (cell.index)}
      <rect
        x={cell.x}
        y={cell.y}
        width={SQ}
        height={SQ}
        fill={cell.light ? BOARD_THEME.light : BOARD_THEME.dark}
      />
    {/each}

    {#each lastMoveIndexes as index}
      <rect x={xOf(fileOf(index))} y={yOf(rankOf(index))} width={SQ} height={SQ} fill={BOARD_THEME.lastMove} />
    {/each}

    {#if checkedKing !== -1 && !blindfold}
      <rect
        x={xOf(fileOf(checkedKing))}
        y={yOf(rankOf(checkedKing))}
        width={SQ}
        height={SQ}
        fill="rgba(239, 68, 68, 0.45)"
      />
    {/if}

    {#if selected !== -1}
      <rect
        x={xOf(fileOf(selected))}
        y={yOf(rankOf(selected))}
        width={SQ}
        height={SQ}
        fill="rgba(234, 179, 8, 0.4)"
      />
    {/if}

    {#each highlightIndexes as index}
      <rect
        x={xOf(fileOf(index)) + 2}
        y={yOf(rankOf(index)) + 2}
        width={SQ - 4}
        height={SQ - 4}
        fill="none"
        stroke={BOARD_THEME.highlight}
        stroke-width="4"
        rx="4"
      />
    {/each}

    {#if coords}
      {#each Array.from({ length: 8 }, (_, i) => i) as file}
        <text
          x={xOf(file) + SQ / 2}
          y={total - 4.5}
          text-anchor="middle"
          font-size="11"
          class="coord"
        >{String.fromCharCode(97 + file)}</text>
      {/each}
      {#each Array.from({ length: 8 }, (_, i) => i) as rank}
        <text x={margin - 8} y={yOf(rank) + SQ / 2 + 4} text-anchor="middle" font-size="11" class="coord">
          {rank + 1}
        </text>
      {/each}
    {/if}

    {#if !blindfold}
      {#each cells as cell (cell.index)}
        {#if cell.piece !== 0}
          {@const kind = pieceKind(cell.piece)}
          {@const color = pieceColor(cell.piece)}
          <g
            transform="translate({cell.x} {cell.y})"
            style="--piece-fill:{PIECE_COLORS[color].fill};--piece-stroke:{PIECE_COLORS[color].stroke}"
            fill="var(--piece-fill)"
            stroke="var(--piece-stroke)"
            stroke-width="1.1"
            stroke-linejoin="round"
            pointer-events="none"
          >
            <!-- eslint-disable-next-line svelte/no-at-html-tags — trusted local glyph data -->
            {@html PIECE_GLYPHS[kind]}
          </g>
        {/if}
      {/each}
    {/if}

    {#each selectedTargets as move (move.to + ':' + (move.promo ?? ''))}
      {#if move.captured === 0}
        <circle
          cx={xOf(fileOf(move.to)) + SQ / 2}
          cy={yOf(rankOf(move.to)) + SQ / 2}
          r="7"
          fill="rgba(21, 128, 61, 0.65)"
          pointer-events="none"
        />
      {:else}
        <rect
          x={xOf(fileOf(move.to)) + 2}
          y={yOf(rankOf(move.to)) + 2}
          width={SQ - 4}
          height={SQ - 4}
          fill="none"
          stroke="rgba(21, 128, 61, 0.8)"
          stroke-width="4"
          rx="4"
          pointer-events="none"
        />
      {/if}
    {/each}

    {#if arrowSegments.length > 0}
      <defs>
        <marker
          id="board-arrowhead"
          viewBox="0 0 10 10"
          refX="7.5"
          refY="5"
          markerWidth="4"
          markerHeight="4"
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill={BOARD_THEME.arrow} />
        </marker>
      </defs>
      {#each arrowSegments as seg}
        <line
          x1={seg.x1}
          y1={seg.y1}
          x2={seg.x2}
          y2={seg.y2}
          stroke={BOARD_THEME.arrow}
          stroke-width="7"
          stroke-linecap="round"
          marker-end="url(#board-arrowhead)"
          opacity="0.9"
          pointer-events="none"
        />
      {/each}
    {/if}

    <!-- Tap layer -->
    {#if interactive !== 'none'}
      {#each cells as cell (cell.index)}
        <rect
          x={cell.x}
          y={cell.y}
          width={SQ}
          height={SQ}
          fill="transparent"
          class="tap-target"
          role="button"
          tabindex="-1"
          aria-label={squareName(cell.index)}
          onclick={() => tapSquare(cell.index)}
          onkeydown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              tapSquare(cell.index);
            }
          }}
        />
      {/each}
    {/if}
  </svg>

  {#if pendingPromotion && pos}
    <div class="promo-overlay" role="dialog" aria-label="Choose promotion piece">
      <span class="promo-label">Promote to</span>
      <div class="promo-row">
        {#each PROMO_CHOICES as kind}
          <button class="promo-btn" onclick={() => choosePromotion(kind)} aria-label={kind}>
            <svg viewBox="0 0 45 45" width="42" height="42">
              <g
                style="--piece-fill:{PIECE_COLORS[sideToMove].fill};--piece-stroke:{PIECE_COLORS[sideToMove].stroke}"
                fill="var(--piece-fill)"
                stroke="var(--piece-stroke)"
                stroke-width="1.1"
                stroke-linejoin="round"
              >
                <!-- eslint-disable-next-line svelte/no-at-html-tags -->
                {@html PIECE_GLYPHS[kind]}
              </g>
            </svg>
          </button>
        {/each}
      </div>
      <button class="promo-cancel" onclick={() => (pendingPromotion = null)}>Cancel</button>
    </div>
  {/if}
</div>

<style>
  .board-wrap {
    position: relative;
    width: 100%;
    margin: 0 auto;
    user-select: none;
    -webkit-user-select: none;
  }
  svg {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 8px;
    box-shadow: 0 8px 24px rgb(0 0 0 / 0.4);
  }
  .coord {
    fill: #e8d5b0;
    font-family: ui-monospace, 'JetBrains Mono', monospace;
  }
  .tap-target {
    cursor: pointer;
    outline: none;
  }
  .promo-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    background: rgb(var(--jc-slate-950) / 0.72);
    border-radius: 8px;
    backdrop-filter: blur(2px);
  }
  .promo-label {
    color: rgb(var(--jc-slate-200));
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .promo-row {
    display: flex;
    gap: 0.5rem;
  }
  .promo-btn {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 10px;
    padding: 0.35rem;
    cursor: pointer;
    transition: border-color 120ms ease, transform 120ms ease;
  }
  .promo-btn:hover {
    border-color: rgb(var(--jc-yellow-500));
    transform: translateY(-2px);
  }
  .promo-cancel {
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-400));
    font-size: 0.75rem;
    cursor: pointer;
    text-decoration: underline dotted;
  }
  .promo-cancel:hover {
    color: rgb(var(--jc-slate-200));
  }
</style>
