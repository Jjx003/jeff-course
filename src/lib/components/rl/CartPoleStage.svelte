<script lang="ts">
  /**
   * CartPoleStage — draws one cart-pole state. Pure view: the parent owns
   * the physics (replayed frames or the live in-browser simulation).
   */
  interface Props {
    /** Cart position in metres (env coordinates, ±xThreshold). */
    x: number;
    /** Pole angle in radians (0 = upright). */
    theta: number;
    xThreshold?: number;
    /** Caption drawn in the corner (e.g. "step 214"). */
    caption?: string;
    /** Whether the episode has terminated (tints the stage red). */
    dead?: boolean;
  }

  let { x, theta, xThreshold = 2.4, caption = '', dead = false }: Props = $props();

  const W = 420;
  const H = 200;
  const GROUND_Y = 158;
  const CART_W = 46;
  const CART_H = 22;
  const POLE_LEN = 84;

  let cx = $derived(W / 2 + (x / xThreshold) * (W / 2 - CART_W / 2 - 12));
  let cartTop = GROUND_Y - CART_H;
  let pivotY = $derived(cartTop + 4);
  let tipX = $derived(cx + POLE_LEN * Math.sin(theta));
  let tipY = $derived(pivotY - POLE_LEN * Math.cos(theta));
</script>

<svg viewBox="0 0 {W} {H}" class="stage" class:stage-dead={dead} role="img" aria-label="Cart-pole state">
  <!-- track + bounds -->
  <line x1="10" y1={GROUND_Y} x2={W - 10} y2={GROUND_Y} class="track" />
  <line x1="12" y1={GROUND_Y - 14} x2="12" y2={GROUND_Y + 6} class="bound" />
  <line x1={W - 12} y1={GROUND_Y - 14} x2={W - 12} y2={GROUND_Y + 6} class="bound" />
  <!-- centre tick -->
  <line x1={W / 2} y1={GROUND_Y} x2={W / 2} y2={GROUND_Y + 6} class="centre-tick" />

  <!-- cart -->
  <rect x={cx - CART_W / 2} y={cartTop} width={CART_W} height={CART_H} rx="4" class="cart" />
  <circle cx={cx - CART_W / 4} cy={GROUND_Y} r="5" class="wheel" />
  <circle cx={cx + CART_W / 4} cy={GROUND_Y} r="5" class="wheel" />

  <!-- pole -->
  <line x1={cx} y1={pivotY} x2={tipX} y2={tipY} class="pole" />
  <circle cx={tipX} cy={tipY} r="6" class="pole-tip" />
  <circle cx={cx} cy={pivotY} r="3.5" class="pivot" />

  {#if caption}
    <text x="14" y="20" class="caption">{caption}</text>
  {/if}
</svg>

<style>
  .stage {
    display: block;
    width: 100%;
    max-width: 560px;
    height: auto;
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg0));
    transition: border-color 0.2s;
  }
  .stage-dead { border-color: rgb(var(--jc-red-900)); }
  .track { stroke: rgb(var(--jc-slate-700)); stroke-width: 2; }
  .bound { stroke: rgb(var(--jc-red-900)); stroke-width: 2.5; }
  .centre-tick { stroke: rgb(var(--jc-slate-700)); stroke-width: 1.5; }
  .cart { fill: rgb(var(--jc-blue-700)); }
  .wheel { fill: rgb(var(--jc-slate-700)); }
  .pole { stroke: rgb(var(--jc-amber-400)); stroke-width: 5; stroke-linecap: round; }
  .pole-tip { fill: rgb(var(--jc-amber-500)); }
  .pivot { fill: rgb(var(--jc-bg0)); stroke: rgb(var(--jc-slate-400)); stroke-width: 1.5; }
  .caption {
    fill: rgb(var(--jc-slate-400));
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
  }
</style>
