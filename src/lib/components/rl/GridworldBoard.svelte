<script lang="ts">
  /**
   * GridworldBoard — the SVG board every gridworld lab renders on.
   *
   * Layers, bottom to top:
   *   1. cells colored by state value (red = costly, green = valuable)
   *   2. terrain: walls, cliff hatching, start/goal markers
   *   3. greedy-policy arrows
   *   4. an episode trail (polyline through visited cells) + agent dot
   *
   * Cells are clickable when `oncellclick` is provided (the playground uses
   * this to drop the trained agent anywhere).
   */
  import type { GridSpec } from '$lib/rl/gridworld.js';
  import { GRID_ARROWS, isCliff, isGoal, isWall } from '$lib/rl/gridworld.js';

  interface Props {
    spec: GridSpec;
    /** Per-cell state values (row-major), or null to skip the heatmap. */
    values?: number[] | null;
    /** Per-cell greedy action (0..3), or null to skip arrows. */
    policy?: number[] | null;
    /** Visited cells of the episode being replayed. */
    trail?: [number, number][];
    /** Current agent cell. */
    agent?: [number, number] | null;
    oncellclick?: (r: number, c: number) => void;
  }

  let { spec, values = null, policy = null, trail = [], agent = null, oncellclick }: Props = $props();

  const CELL = 44;
  let width = $derived(spec.cols * CELL);
  let height = $derived(spec.rows * CELL);

  /** Show numeric values only when the board is small enough to stay legible. */
  let showNumbers = $derived(spec.cols <= 8 && spec.rows <= 8);

  let valueRange = $derived.by<[number, number]>(() => {
    if (!values) return [0, 1];
    let min = Infinity;
    let max = -Infinity;
    for (let r = 0; r < spec.rows; r++) {
      for (let c = 0; c < spec.cols; c++) {
        if (isWall(spec, r, c) || isGoal(spec, r, c) || isCliff(spec, r, c)) continue;
        const v = values[r * spec.cols + c];
        if (v === undefined) continue;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (!Number.isFinite(min) || min === max) return [min - 1, (max ?? 0) + 1];
    return [min, max];
  });

  function cellFill(r: number, c: number): string {
    if (isWall(spec, r, c)) return '#1e293b';
    if (isCliff(spec, r, c)) return '#3f1215';
    if (isGoal(spec, r, c)) return '#0c2f1c';
    if (!values) return '#131720';
    const v = values[r * spec.cols + c];
    if (v === undefined) return '#131720';
    const [lo, hi] = valueRange;
    const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    // red (costly) → slate → green (valuable), kept dark so overlays read.
    const hue = t * 145;
    const sat = 30 + Math.abs(t - 0.5) * 50;
    const light = 13 + t * 9;
    return `hsl(${hue.toFixed(0)} ${sat.toFixed(0)}% ${light.toFixed(0)}%)`;
  }

  function fmtValue(v: number): string {
    const abs = Math.abs(v);
    if (abs >= 100) return v.toFixed(0);
    if (abs >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  let trailPath = $derived.by(() => {
    if (trail.length < 2) return '';
    return trail
      .map(([r, c], i) => `${i === 0 ? 'M' : 'L'}${c * CELL + CELL / 2},${r * CELL + CELL / 2}`)
      .join('');
  });
</script>

<svg
  viewBox="0 0 {width} {height}"
  class="board"
  style="aspect-ratio: {width} / {height}; max-width: {Math.min(width * 1.4, 640)}px"
  role="img"
  aria-label="Gridworld board"
>
  <defs>
    <pattern id="cliff-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="7" stroke="#7f1d1d" stroke-width="2.5" />
    </pattern>
  </defs>

  {#each Array(spec.rows) as _, r (r)}
    {#each Array(spec.cols) as _, c (c)}
      {@const wall = isWall(spec, r, c)}
      {@const cliff = isCliff(spec, r, c)}
      {@const goal = isGoal(spec, r, c)}
      {@const v = values?.[r * spec.cols + c]}
      {@const a = policy?.[r * spec.cols + c]}
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <g
        role={oncellclick && !wall ? 'button' : undefined}
        style={oncellclick && !wall ? 'cursor: pointer' : undefined}
        onclick={() => { if (!wall) oncellclick?.(r, c); }}
        onkeydown={(e) => { if ((e.key === 'Enter' || e.key === ' ') && !wall) oncellclick?.(r, c); }}
        tabindex={oncellclick && !wall ? 0 : undefined}
      >
        <rect x={c * CELL} y={r * CELL} width={CELL} height={CELL} fill={cellFill(r, c)} stroke="#0d0f10" stroke-width="1.5" />
        {#if cliff}
          <rect x={c * CELL} y={r * CELL} width={CELL} height={CELL} fill="url(#cliff-hatch)" opacity="0.55" />
        {/if}
        {#if goal}
          <text x={c * CELL + CELL / 2} y={r * CELL + CELL / 2 + 1} class="marker marker-goal">★</text>
        {:else if spec.start[0] === r && spec.start[1] === c}
          <text x={c * CELL + CELL / 2} y={r * CELL + (showNumbers && values ? CELL - 6 : CELL / 2 + 4)} class="marker marker-start">S</text>
        {/if}
        {#if !wall && !cliff && !goal}
          {#if showNumbers && v !== undefined && values}
            <text x={c * CELL + CELL / 2} y={r * CELL + 13} class="cell-value">{fmtValue(v)}</text>
          {/if}
          {#if a !== undefined && a !== null && policy}
            <text
              x={c * CELL + CELL / 2}
              y={r * CELL + (showNumbers && values ? CELL / 2 + 10 : CELL / 2 + 6)}
              class="arrow"
            >{GRID_ARROWS[a] ?? ''}</text>
          {/if}
        {/if}
      </g>
    {/each}
  {/each}

  {#if trailPath}
    <path d={trailPath} fill="none" stroke="#fbbf24" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" opacity="0.75" />
  {/if}
  {#if agent}
    <circle cx={agent[1] * CELL + CELL / 2} cy={agent[0] * CELL + CELL / 2} r={CELL * 0.26} class="agent" />
  {/if}
</svg>

<style>
  .board {
    display: block;
    width: 100%;
    height: auto;
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg0));
  }
  .marker {
    text-anchor: middle;
    dominant-baseline: middle;
    font-size: 15px;
    font-weight: 700;
  }
  .marker-goal { fill: rgb(var(--jc-green-400)); }
  .marker-start { fill: rgb(var(--jc-blue-300)); font-size: 12px; }
  .cell-value {
    text-anchor: middle;
    fill: rgb(var(--jc-slate-300));
    font-size: 9.5px;
    font-family: 'JetBrains Mono', monospace;
  }
  .arrow {
    text-anchor: middle;
    fill: rgb(var(--jc-slate-200));
    font-size: 14px;
    opacity: 0.85;
  }
  .agent {
    fill: rgb(var(--jc-amber-400));
    stroke: rgb(var(--jc-bg0));
    stroke-width: 2;
  }
  g:focus { outline: none; }
  g:focus rect { stroke: rgb(var(--jc-blue-400)); stroke-width: 2; }
</style>
