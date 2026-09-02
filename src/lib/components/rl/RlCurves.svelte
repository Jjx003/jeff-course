<script lang="ts">
  /**
   * RlCurves — the universal metrics section: one VizChart per telemetry
   * series, in the order the series first appeared.
   */
  import VizChart from './VizChart.svelte';
  import type { VizState } from '$lib/rl/protocol.js';

  interface Props {
    viz: VizState;
  }

  let { viz }: Props = $props();

  const PALETTE = ['#60a5fa', '#4ade80', '#fbbf24', '#f472b6', '#a78bfa', '#f87171', '#2dd4bf'];
</script>

{#if viz.seriesOrder.length}
  <div class="curves-grid">
    {#each viz.seriesOrder as name, i (name)}
      <VizChart title={name} points={viz.series[name] ?? []} color={PALETTE[i % PALETTE.length]} />
    {/each}
  </div>
{/if}

<style>
  .curves-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 0.625rem;
  }
</style>
