<script lang="ts">
  /**
   * GeomFigure
   *
   * Renders a generated geometry drill figure, and - when the item asks for
   * a tapped point - turns clicks into figure-space coordinates. After the
   * answer it draws both marks: where the learner tapped and where the truth
   * was, because the gap between the two is the entire lesson.
   *
   * The tap target is a transparent button laid over the figure rather than
   * an interactive role on the <svg> itself. Two reasons: `<svelte:element>`
   * with a dynamic tag builds an HTML element rather than an SVG-namespaced
   * one, so the figure renders blank; and an interactive role on a graphic
   * trips the accessibility rules. An overlay solves both.
   */
  import type { GeomFigure as Figure } from '$lib/geometry/drills.ts';

  interface Props {
    figure: Figure;
    /** Extra markup revealed with the explanation. */
    reveal?: string;
    interactive?: boolean;
    /** The learner's tap, in figure space. */
    picked?: { x: number; y: number } | null;
    /** The correct point, shown once answered. */
    target?: { x: number; y: number } | null;
    tolerance?: number;
    onPick?: (p: { x: number; y: number }) => void;
    width?: number;
  }

  let {
    figure,
    reveal = '',
    interactive = false,
    picked = null,
    target = null,
    tolerance = 0,
    onPick,
    width = 460
  }: Props = $props();

  let svgEl = $state<SVGSVGElement | null>(null);
  let vx = $derived(figure.view[0]);
  let vy = $derived(figure.view[1]);
  let vw = $derived(figure.view[2]);
  let vh = $derived(figure.view[3]);

  function pickFrom(clientX: number, clientY: number) {
    if (!interactive || !svgEl || !onPick) return;
    const rect = svgEl.getBoundingClientRect();
    onPick({
      x: vx + ((clientX - rect.left) / rect.width) * vw,
      y: vy + ((clientY - rect.top) / rect.height) * vh
    });
  }

  /**
   * Ignore the synthetic click a <button> fires on Enter or Space: it carries
   * clientX = clientY = 0, which maps to the figure's top-left corner and
   * would be recorded as a (wrong) answer the learner never gave.
   */
  function handleClick(ev: MouseEvent) {
    if (ev.detail === 0) return;
    pickFrom(ev.clientX, ev.clientY);
  }
</script>

<div class="fig-wrap" style="width:{width}px; aspect-ratio: {vw} / {vh}">
  <svg
    bind:this={svgEl}
    class="geom-fig"
    viewBox="{vx} {vy} {vw} {vh}"
    role="img"
    aria-label="Geometry drill figure"
  >
    <rect x={vx} y={vy} width={vw} height={vh} class="fig-bg" />
    <!-- eslint-disable-next-line svelte/no-at-html-tags -- generator-authored markup, never user input -->
    {@html figure.svg}
    {#if reveal}
      {@html reveal}
    {/if}
    {#if target}
      <circle cx={target.x} cy={target.y} r={tolerance} class="tol-ring" />
    {/if}
    {#if picked}
      <g class="pick-mark">
        <line x1={picked.x - 7} y1={picked.y - 7} x2={picked.x + 7} y2={picked.y + 7} />
        <line x1={picked.x - 7} y1={picked.y + 7} x2={picked.x + 7} y2={picked.y - 7} />
      </g>
    {/if}
  </svg>

  {#if interactive}
    <button
      type="button"
      class="tap-layer"
      aria-label="Tap the figure to answer"
      onclick={handleClick}
    ></button>
  {/if}
</div>

<style>
  .fig-wrap {
    position: relative;
    margin: 0 auto;
    max-width: 100%;
  }
  .geom-fig {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 0.55rem;
    border: 1px solid rgb(var(--jc-line2));
  }
  .fig-bg {
    fill: rgb(var(--jc-bg2));
  }
  .tap-layer {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    background: transparent;
    border: 0;
    padding: 0;
    cursor: crosshair;
    border-radius: 0.55rem;
  }
  .tol-ring {
    fill: none;
    stroke: rgb(var(--jc-emerald-400) / 0.45);
    stroke-width: 1.2;
    stroke-dasharray: 4 4;
  }
  .pick-mark line {
    stroke: rgb(var(--jc-rose-400));
    stroke-width: 2.4;
    stroke-linecap: round;
  }
</style>
