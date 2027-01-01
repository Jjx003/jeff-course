<script lang="ts">
  import { dist, type Pt } from '$lib/geometry/kernel';

  const id = $props.id();
  const width = 400;
  const height = 180;
  const center = { x: width / 2, y: height / 2 };
  const starts = [20, 90, 160];
  const moves: Record<string, number[]> = {
    ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]
  };

  // Keep the first plate identical on the server and during hydration.
  let target = $state<Pt>({ x: 320, y: 64 });
  let mark = $state<Pt | null>(null);
  let revealed = $state(false);
  let edges = $derived(starts.map((y, i) => {
    const t = [0.55, 0.46, 0.6][i];
    return { y, endX: 24 + (target.x - 24) * t, endY: y + (target.y - y) * t };
  }));

  function place(event: MouseEvent & { currentTarget: HTMLButtonElement }) {
    if (revealed) return;
    if (event.detail === 0) {
      if (mark) revealed = true;
      else mark = center;
      return;
    }
    const box = event.currentTarget.getBoundingClientRect();
    mark = {
      x: Math.round((event.clientX - box.left) * width / box.width),
      y: Math.round((event.clientY - box.top) * height / box.height)
    };
  }

  function move(event: KeyboardEvent) {
    if (revealed || !Object.hasOwn(moves, event.key)) return;
    event.preventDefault();
    const [dx, dy] = moves[event.key];
    const step = event.shiftKey ? 1 : 5;
    const p = mark ?? center;
    mark = {
      x: Math.max(0, Math.min(width, p.x + dx * step)),
      y: Math.max(0, Math.min(height, p.y + dy * step))
    };
  }

  function next() {
    target = {
      x: 250 + Math.round(Math.random() * 110),
      y: (target.y < 90 ? 108 : 32) + Math.round(Math.random() * 40)
    };
    mark = null;
    revealed = false;
  }
</script>

<section class="rounded-xl border border-slate-700/70 bg-[rgb(var(--jc-panel))] p-4 sm:p-5" aria-labelledby="{id}-title">
  <h2 id="{id}-title" class="font-serif text-xl font-semibold text-slate-100">Find the vanishing point</h2>
  <p id="{id}-hint" class="mt-1 text-sm text-slate-300">
    Tap where the three lines would meet, or use the arrow keys to place a mark.
  </p>

  <button
    type="button"
    class="plate my-3 block w-full overflow-hidden rounded-md bg-[rgb(var(--jc-bg1))] text-slate-200 ring-1 ring-inset ring-slate-700/60"
    class:open={!revealed}
    aria-label="Vanishing point diagram"
    aria-describedby="{id}-hint {id}-description"
    aria-disabled={revealed}
    onclick={place}
    onkeydown={move}
  >
    <svg viewBox="0 0 {width} {height}" class="block w-full" fill="none" stroke="currentColor" aria-hidden="true">
      <defs>
        <pattern id="{id}-grid" width="20" height="20" patternUnits="userSpaceOnUse">
          <path d="M0 20V0H20" stroke-opacity="0.17" />
        </pattern>
      </defs>
      <rect width={width} height={height} fill="url(#{id}-grid)" stroke="none" />
      {#each edges as edge}
        <line x1="24" y1={edge.y} x2={edge.endX} y2={edge.endY} stroke-width="2" />
        <circle cx="24" cy={edge.y} r="2.5" fill="currentColor" />
        {#if revealed}
          <line class="text-teal-300" x1={edge.endX} y1={edge.endY} x2={target.x} y2={target.y}
            stroke-width="1.5" stroke-dasharray="5 4" />
        {/if}
      {/each}
      {#if revealed}
        <g class="text-teal-300" transform="translate({target.x} {target.y})">
          <circle r="4" fill="currentColor" />
          <text x={target.x > 300 ? -9 : 9} y="-8" text-anchor={target.x > 300 ? 'end' : 'start'}
            font-size="12" stroke="none" fill="currentColor" class="font-mono">VP</text>
        </g>
      {/if}
      {#if mark}
        <g class="text-amber-300" transform="translate({mark.x} {mark.y})" stroke-width="1.8">
          <circle r="8" />
          <path d="M-13 0h8M5 0h8M0 -13v8M0 5v8" />
        </g>
      {/if}
    </svg>
  </button>
  <span class="sr-only" id="{id}-description">
    Grid 400 by 180, origin top left. {#each edges as edge}Line from 24, {edge.y} to
      {Math.round(edge.endX)}, {Math.round(edge.endY)}. {/each}
    Arrows move five units, Shift plus arrows move one. Enter sets a center mark or reveals the answer.
  </span>

  <div class="flex flex-wrap items-center justify-between gap-2 text-sm">
    <button type="button" class="rounded-md bg-teal-300 px-4 py-2 font-semibold text-slate-950 disabled:opacity-50"
      disabled={revealed} onclick={() => revealed = true}>{revealed ? 'Revealed' : 'Reveal lines'}</button>
    <button type="button" class="rounded-md px-2 py-2 text-slate-300 hover:bg-slate-700/40" onclick={next}>New puzzle</button>
  </div>
  <p role="status" class="text-sm text-slate-300" class:mt-3={revealed}>
    {#if revealed}
      {#if mark}<strong>{dist(mark, target) <= 12 ? 'On target!' : `Your mark is ${Math.round(dist(mark, target))} units away.`}</strong>{/if}
      Two extended lines locate the vanishing point (VP). The third checks it.
      <span class="sr-only">VP at {target.x}, {target.y}.</span>
    {:else if mark}
      <span class="sr-only">Mark at {mark.x}, {mark.y}.</span>
    {/if}
  </p>
</section>

<style>
  .plate { touch-action: manipulation; }
  .plate.open { cursor: crosshair; }
  button:focus-visible { outline: 2px solid rgb(var(--jc-teal-300)); outline-offset: 3px; }
</style>
