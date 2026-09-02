<script lang="ts">
  /**
   * RlBandit — the multi-armed bandit Lab renderer.
   *
   * Bars are the agent's current value estimates, one per arm; the amber
   * ticks are the true arm means (which the agent never sees). Watching the
   * bars converge onto the ticks while the pull counts concentrate on the
   * best arm IS the bandit problem. Curves (regret, reward) render below
   * via the shared metrics section.
   */
  import type { VizState } from '$lib/rl/protocol.js';

  interface Props {
    viz: VizState;
  }

  let { viz }: Props = $props();

  let trueMeans = $derived.by<number[] | null>(() => {
    const m = viz.run?.means;
    return Array.isArray(m) && m.every((v) => typeof v === 'number') ? (m as number[]) : null;
  });

  let arms = $derived(viz.bandit?.est.length ?? trueMeans?.length ?? 0);

  const BAR_W = 34;
  const GAP = 12;
  const H = 190;
  const PAD = { l: 34, r: 8, t: 12, b: 34 };
  let width = $derived(PAD.l + PAD.r + arms * (BAR_W + GAP));

  let range = $derived.by<[number, number]>(() => {
    const vals = [...(viz.bandit?.est ?? []), ...(trueMeans ?? []), 0];
    let min = Math.min(...vals);
    let max = Math.max(...vals);
    if (min === max) { min -= 1; max += 1; }
    const pad = (max - min) * 0.12;
    return [min - pad, max + pad];
  });

  function sy(v: number): number {
    const [a, b] = range;
    return H - PAD.b - ((v - a) / (b - a)) * (H - PAD.t - PAD.b);
  }

  let bestArm = $derived.by(() => {
    if (!trueMeans) return -1;
    return trueMeans.indexOf(Math.max(...trueMeans));
  });

  let totalPulls = $derived((viz.bandit?.pulls ?? []).reduce((a, b) => a + b, 0));
</script>

{#if arms > 0}
  <div class="bandit-card">
    <div class="bandit-head">
      <span class="bandit-title">Arm value estimates</span>
      {#if viz.bandit?.step !== undefined}
        <span class="bandit-step">step {viz.bandit.step}</span>
      {/if}
    </div>
    <svg viewBox="0 0 {width} {H}" class="bandit-svg" style="max-width: {width * 1.6}px" role="img" aria-label="Bandit arm estimates">
      <!-- zero line -->
      <line x1={PAD.l} y1={sy(0)} x2={width - PAD.r} y2={sy(0)} class="zero-line" />
      <text x={PAD.l - 5} y={sy(0) + 3} class="tick">0</text>
      {#each Array(arms) as _, i (i)}
        {@const x = PAD.l + i * (BAR_W + GAP) + GAP / 2}
        {@const est = viz.bandit?.est[i]}
        {@const pulls = viz.bandit?.pulls[i] ?? 0}
        <!-- estimate bar -->
        {#if est !== undefined}
          {@const y0 = sy(Math.max(0, est))}
          {@const y1 = sy(Math.min(0, est))}
          <rect
            {x}
            y={y0}
            width={BAR_W}
            height={Math.max(1, y1 - y0)}
            rx="2"
            class="bar"
            class:bar-best={i === bestArm}
          />
        {/if}
        <!-- true mean tick -->
        {#if trueMeans}
          <line x1={x - 3} y1={sy(trueMeans[i])} x2={x + BAR_W + 3} y2={sy(trueMeans[i])} class="true-tick" />
        {/if}
        <!-- labels -->
        <text x={x + BAR_W / 2} y={H - 20} class="arm-label">{i}</text>
        <text x={x + BAR_W / 2} y={H - 8} class="pull-label">{pulls}×</text>
      {/each}
    </svg>
    <div class="bandit-legend">
      <span><span class="swatch swatch-bar"></span> estimate</span>
      {#if trueMeans}<span><span class="swatch swatch-true"></span> true mean (hidden from the agent)</span>{/if}
      {#if bestArm >= 0}<span><span class="swatch swatch-best"></span> best arm</span>{/if}
      {#if totalPulls > 0}<span class="pull-total">{totalPulls} pulls</span>{/if}
    </div>
  </div>
{/if}

<style>
  .bandit-card {
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg2));
    padding: 0.5rem 0.75rem 0.625rem;
  }
  .bandit-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 0.25rem;
  }
  .bandit-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
  }
  .bandit-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: rgb(var(--jc-slate-500));
  }
  .bandit-svg {
    display: block;
    width: 100%;
    height: auto;
  }
  .zero-line { stroke: rgb(var(--jc-slate-700)); stroke-width: 1; }
  .tick {
    fill: rgb(var(--jc-slate-600));
    font-size: 9px;
    font-family: 'JetBrains Mono', monospace;
    text-anchor: end;
  }
  .bar { fill: rgb(var(--jc-blue-500)); opacity: 0.75; }
  .bar-best { fill: rgb(var(--jc-green-500)); }
  .true-tick { stroke: rgb(var(--jc-amber-400)); stroke-width: 2; }
  .arm-label {
    fill: rgb(var(--jc-slate-400));
    font-size: 10px;
    text-anchor: middle;
    font-family: 'JetBrains Mono', monospace;
  }
  .pull-label {
    fill: rgb(var(--jc-slate-600));
    font-size: 8.5px;
    text-anchor: middle;
    font-family: 'JetBrains Mono', monospace;
  }
  .bandit-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.375rem 1rem;
    font-size: 0.68rem;
    color: rgb(var(--jc-slate-500));
    padding-top: 0.25rem;
  }
  .swatch {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 0.125rem;
    margin-right: 0.25rem;
  }
  .swatch-bar { background: rgb(var(--jc-blue-500)); }
  .swatch-true { background: rgb(var(--jc-amber-400)); height: 0.15rem; vertical-align: middle; }
  .swatch-best { background: rgb(var(--jc-green-500)); }
  .pull-total { margin-left: auto; font-family: 'JetBrains Mono', monospace; }
</style>
