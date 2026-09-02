<script lang="ts">
  /**
   * RlLmSamples — the language-model Lab renderer.
   *
   * Shows what the policy actually writes as it trains: the first few
   * generations stay pinned as the "before" picture, the live tail shows
   * the newest ones, and every sample carries its reward. Once the run
   * emits its trained bigram table, the playground samples fresh
   * generations client-side at an adjustable temperature.
   */
  import type { VizState } from '$lib/rl/protocol.js';
  import { parseBigramPolicy, sampleBigram } from '$lib/rl/charlm.js';

  interface Props {
    viz: VizState;
    running: boolean;
  }

  let { viz }: Props = $props();

  const PINNED = 4;
  const TAIL = 14;

  let pinned = $derived(viz.samples.slice(0, PINNED));
  let tail = $derived.by(() => {
    const rest = viz.samples.slice(PINNED);
    return rest.slice(-TAIL).reverse();
  });

  let rewardRange = $derived.by<[number, number]>(() => {
    if (!viz.samples.length) return [0, 1];
    let min = Infinity;
    let max = -Infinity;
    for (const s of viz.samples) {
      if (s.reward < min) min = s.reward;
      if (s.reward > max) max = s.reward;
    }
    if (min === max) return [min - 1, max + 1];
    return [min, max];
  });

  function rewardColor(r: number): string {
    const [lo, hi] = rewardRange;
    const t = Math.max(0, Math.min(1, (r - lo) / (hi - lo)));
    const hue = t * 145;
    return `hsl(${hue.toFixed(0)} 60% 55%)`;
  }

  function fmtReward(r: number): string {
    return Math.abs(r) >= 100 ? r.toFixed(0) : r.toFixed(2);
  }

  // ── Playground ──────────────────────────────────────────────────────
  let policy = $derived.by(() => (viz.policy ? parseBigramPolicy(viz.policy) : null));
  let temperature = $state(1.0);
  let generated = $state<string[]>([]);

  function generate() {
    if (!policy) return;
    generated = Array.from({ length: 6 }, () => sampleBigram(policy!, temperature));
  }

  let lastRunRef: unknown = null;
  $effect(() => {
    if (viz.run !== lastRunRef) {
      lastRunRef = viz.run;
      generated = [];
      temperature = 1.0;
    }
  });
</script>

{#if viz.samples.length}
  <div class="lm-wrap">
    <div class="sample-block">
      {#if pinned.length}
        <div class="sample-label">First samples — before training took hold</div>
        {#each pinned as s, i (i)}
          <div class="sample-row">
            <span class="sample-step">{s.step}</span>
            <code class="sample-text">{s.text}</code>
            <span class="sample-reward" style="color: {rewardColor(s.reward)}">{fmtReward(s.reward)}</span>
          </div>
        {/each}
      {/if}
      {#if tail.length}
        <div class="sample-label sample-label-live">Latest samples</div>
        {#each tail as s, i (s.step + '-' + i)}
          <div class="sample-row">
            <span class="sample-step">{s.step}</span>
            <code class="sample-text">{s.text}</code>
            <span class="sample-reward" style="color: {rewardColor(s.reward)}">{fmtReward(s.reward)}</span>
          </div>
        {/each}
      {/if}
    </div>

    {#if policy}
      <div class="playground-block">
        <div class="sample-label">Playground — sample from your trained policy</div>
        <div class="playground-controls">
          <button class="gen-btn" onclick={generate}>Generate</button>
          <label class="temp-label">
            temperature {temperature.toFixed(1)}
            <input type="range" min="0.1" max="2" step="0.1" bind:value={temperature} />
          </label>
        </div>
        {#if generated.length}
          <div class="gen-list">
            {#each generated as g, i (i)}
              <code class="sample-text gen-text">{g}</code>
            {/each}
          </div>
        {/if}
      </div>
    {/if}
  </div>
{/if}

<style>
  .lm-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }
  .sample-block,
  .playground-block {
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg2));
    padding: 0.5rem 0.75rem 0.625rem;
  }
  .sample-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-500));
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.25rem 0;
  }
  .sample-label-live {
    color: rgb(var(--jc-blue-300));
    border-top: 1px dashed rgb(var(--jc-slate-800));
    margin-top: 0.375rem;
    padding-top: 0.5rem;
  }
  .sample-row {
    display: flex;
    align-items: center;
    gap: 0.625rem;
    padding: 0.125rem 0;
  }
  .sample-step {
    flex: 0 0 3.25rem;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    color: rgb(var(--jc-slate-600));
  }
  .sample-text {
    flex: 1;
    min-width: 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: rgb(var(--jc-slate-200));
    letter-spacing: 0.06em;
    overflow-wrap: anywhere;
  }
  .sample-reward {
    flex: 0 0 auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
  }
  .playground-controls {
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
    padding: 0.25rem 0 0.375rem;
  }
  .gen-btn {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.3rem 0.75rem;
    border-radius: 0.375rem;
    border: 1px solid rgb(var(--jc-green-900));
    background: rgb(var(--jc-green-900) / 0.25);
    color: rgb(var(--jc-green-300));
    transition: all 0.15s;
  }
  .gen-btn:hover { background: rgb(var(--jc-green-900) / 0.45); }
  .temp-label {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.7rem;
    color: rgb(var(--jc-slate-400));
    font-family: 'JetBrains Mono', monospace;
  }
  .temp-label input[type='range'] {
    accent-color: rgb(var(--jc-blue-400));
    width: 8rem;
  }
  .gen-list {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
  }
  .gen-text {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.25rem;
    padding: 0.2rem 0.5rem;
  }
</style>
