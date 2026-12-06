<script lang="ts">
  /**
   * RlVizPanel — the "Lab" tab for coding modules with a `viz:` block.
   *
   * The problem page already accumulates the run's stdout live (SSE tail);
   * this panel re-reads that growing string incrementally, folds `@viz `
   * telemetry lines into a VizState, and hands the state to the renderer
   * the module declared. Everything renders client-side — no extra
   * network traffic, no server changes, works identically on replayed
   * (finished) runs because the full stdout is still there.
   */
  import RlBandit from './RlBandit.svelte';
  import RlCartpole from './RlCartpole.svelte';
  import RlCurves from './RlCurves.svelte';
  import RlGridworld from './RlGridworld.svelte';
  import RlLmSamples from './RlLmSamples.svelte';
  import type { VizRenderer } from '$lib/types/course.js';
  import { createVizState, VizStream } from '$lib/rl/protocol.js';

  interface Props {
    renderer: VizRenderer;
    /** The run's full stdout so far (grows while the session streams). */
    stdout: string;
    /** True while a run or submission is in flight. */
    running: boolean;
    /** Changes when a new run starts (the run's timestamp works well). */
    runKey: number;
  }

  let { renderer, stdout, running, runKey }: Props = $props();

  let viz = $state(createVizState());

  // Non-reactive plumbing: the stream cursor survives re-renders but is
  // replaced wholesale when a new run starts.
  let stream = new VizStream();
  let lastKey: number | null = null;

  $effect(() => {
    if (runKey !== lastKey) {
      lastKey = runKey;
      stream = new VizStream();
      Object.assign(viz, createVizState());
    }
    stream.feed(stdout, viz);
  });

  let lastNote = $derived(viz.notes.length ? viz.notes[viz.notes.length - 1] : null);

  // `curves` alone is used by measurement labs (GPU benchmarks) as well as
  // training labs, so its wording avoids talking about agents and training.
  let measuring = $derived(renderer === 'curves');
</script>

<div class="viz-panel">
  {#if !viz.run}
    <div class="viz-empty">
      <div class="viz-empty-icon">⚗</div>
      <p class="viz-empty-title">
        {running
          ? 'Waiting for telemetry…'
          : measuring
            ? 'This lab charts its measurements live.'
            : 'This lab visualizes training live.'}
      </p>
      <p class="viz-empty-body">
        {#if running}
          The visualization appears as soon as your program announces its environment.
        {:else if measuring}
          Press <kbd>Ctrl</kbd>+<kbd>Enter</kbd> (or Run) and come back to this tab — each series
          your program measures is charted here as the points arrive.
        {:else}
          Press <kbd>Ctrl</kbd>+<kbd>Enter</kbd> (or Run) and come back to this tab — learning curves,
          the environment, and your agent's behaviour render here while the code trains.
        {/if}
      </p>
    </div>
  {:else}
    <div class="viz-head">
      <span class="viz-env">{String(viz.run.env)}</span>
      {#if running}
        <span class="viz-live"><span class="viz-live-dot"></span> {measuring ? 'running' : 'training'}</span>
      {/if}
      {#if lastNote}
        <span class="viz-note">{lastNote}</span>
      {/if}
    </div>

    {#if renderer === 'gridworld'}
      <RlGridworld {viz} {running} />
    {:else if renderer === 'cartpole'}
      <RlCartpole {viz} {running} />
    {:else if renderer === 'bandit'}
      <RlBandit {viz} />
    {:else if renderer === 'lm-samples'}
      <RlLmSamples {viz} {running} />
    {/if}

    <RlCurves {viz} />

    {#if viz.parseErrors > 0}
      <p class="viz-errors">
        {viz.parseErrors} telemetry line{viz.parseErrors === 1 ? '' : 's'} could not be parsed —
        check your <code>viz(...)</code> calls if the picture looks incomplete.
      </p>
    {/if}
  {/if}
</div>

<style>
  .viz-panel {
    display: flex;
    flex-direction: column;
    gap: 0.875rem;
    padding-bottom: 1rem;
  }

  .viz-empty {
    border: 1px dashed rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    padding: 2.25rem 1.5rem;
    text-align: center;
    color: rgb(var(--jc-slate-500));
  }
  .viz-empty-icon {
    font-size: 1.6rem;
    margin-bottom: 0.5rem;
  }
  .viz-empty-title {
    font-size: 0.875rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
  }
  .viz-empty-body {
    margin-top: 0.375rem;
    font-size: 0.78rem;
    line-height: 1.6;
    max-width: 26rem;
    margin-inline: auto;
  }
  .viz-empty-body kbd {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    padding: 0.05rem 0.3rem;
    border: 1px solid rgb(var(--jc-slate-700));
    border-bottom-width: 2px;
    border-radius: 0.25rem;
    color: rgb(var(--jc-slate-400));
    background: rgb(var(--jc-panel));
  }

  .viz-head {
    display: flex;
    align-items: center;
    gap: 0.625rem;
    flex-wrap: wrap;
  }
  .viz-env {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: rgb(var(--jc-blue-300));
    border: 1px solid rgb(var(--jc-blue-900));
    border-radius: 9999px;
    padding: 0.1rem 0.55rem;
  }
  .viz-live {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.7rem;
    color: rgb(var(--jc-green-300));
  }
  .viz-live-dot {
    width: 0.4rem;
    height: 0.4rem;
    border-radius: 9999px;
    background: rgb(var(--jc-green-400));
    animation: pulse 1.2s ease-in-out infinite;
  }
  @keyframes pulse { 50% { opacity: 0.3; } }
  .viz-note {
    font-size: 0.72rem;
    color: rgb(var(--jc-slate-400));
    font-style: italic;
  }
  .viz-errors {
    font-size: 0.7rem;
    color: rgb(var(--jc-amber-400));
    border-top: 1px dashed rgb(var(--jc-slate-800));
    padding-top: 0.5rem;
  }
  .viz-errors code {
    font-family: 'JetBrains Mono', monospace;
  }
</style>
