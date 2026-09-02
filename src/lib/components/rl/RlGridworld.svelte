<script lang="ts">
  /**
   * RlGridworld — the gridworld Lab renderer.
   *
   * Three ways of looking at the same training run:
   *   - Value & policy view: the board colored by the latest (or any
   *     scrubbed-to) value snapshot, with greedy-policy arrows. Follows the
   *     newest snapshot live while training streams.
   *   - Episode replay: recorded rollouts (early / mid / final greedy
   *     episodes) animated on the board.
   *   - Playground: once the run emits its trained Q-table, click any square
   *     to drop the agent there and watch the trained policy drive.
   */
  import GridworldBoard from './GridworldBoard.svelte';
  import type { VizState } from '$lib/rl/protocol.js';
  import { cellIndex, greedyAction, parseGridSpec, rolloutGreedy, type GridSpec } from '$lib/rl/gridworld.js';

  interface Props {
    viz: VizState;
    running: boolean;
  }

  let { viz, running }: Props = $props();

  let spec = $derived.by<GridSpec | null>(() => (viz.run ? parseGridSpec(viz.run) : null));

  // ── Snapshot scrubbing ──────────────────────────────────────────────
  // -1 = follow the newest snapshot (live mode).
  let snapIdx = $state(-1);
  let shownSnapIdx = $derived(snapIdx === -1 ? viz.grids.length - 1 : Math.min(snapIdx, viz.grids.length - 1));
  let snapshot = $derived(shownSnapIdx >= 0 ? viz.grids[shownSnapIdx] : null);

  let values = $derived.by<number[] | null>(() => {
    if (!snapshot) return null;
    if (snapshot.v) return snapshot.v;
    if (snapshot.q) return snapshot.q.map((qs) => Math.max(...qs));
    return null;
  });

  let policyArrows = $derived.by<number[] | null>(() => {
    if (!snapshot) return null;
    if (snapshot.pi) return snapshot.pi;
    if (snapshot.q) return snapshot.q.map((_, i) => greedyAction(snapshot.q!, i));
    return null;
  });

  // ── Episode animation (shared by replay and playground) ─────────────
  let animFrames = $state<[number, number][]>([]);
  let animIdx = $state(0);
  let animPlaying = $state(false);
  let animCaption = $state('');

  let agent = $derived<[number, number] | null>(animFrames.length ? animFrames[Math.min(animIdx, animFrames.length - 1)] : null);
  let trail = $derived<[number, number][]>(animFrames.slice(0, Math.min(animIdx + 1, animFrames.length)));

  $effect(() => {
    if (!animPlaying) return;
    const t = setInterval(() => {
      if (animIdx >= animFrames.length - 1) {
        animPlaying = false;
      } else {
        animIdx += 1;
      }
    }, 120);
    return () => clearInterval(t);
  });

  function startAnimation(frames: [number, number][], caption: string) {
    animFrames = frames;
    animIdx = 0;
    animCaption = caption;
    animPlaying = frames.length > 1;
  }

  function clearAnimation() {
    animFrames = [];
    animIdx = 0;
    animPlaying = false;
    animCaption = '';
  }

  // ── Recorded rollout replay ─────────────────────────────────────────
  let selectedRollout = $state(-1);

  function playRollout(i: number) {
    const roll = viz.rollouts[i];
    if (!roll) return;
    selectedRollout = i;
    startAnimation(
      roll.frames.map((f) => [f[0], f[1]] as [number, number]),
      roll.label + (roll.ret !== undefined ? ` · return ${roll.ret}` : '')
    );
  }

  // ── Playground ──────────────────────────────────────────────────────
  let playgroundQ = $derived.by<number[][] | null>(() => {
    const p = viz.policy;
    if (!p || p.kind !== 'qtable') return null;
    const q = p.q;
    if (!Array.isArray(q) || !q.every((row) => Array.isArray(row) && row.every((v) => typeof v === 'number'))) {
      return null;
    }
    return q as number[][];
  });

  function dropAgent(r: number, c: number) {
    if (!spec || !playgroundQ) return;
    if (playgroundQ.length < spec.rows * spec.cols) return;
    const res = rolloutGreedy(spec, playgroundQ, r, c);
    const outcome = res.reachedGoal
      ? `reached the goal, return ${res.totalReward}`
      : res.fellInCliff
        ? `fell off the cliff, return ${res.totalReward}`
        : `ran out of steps, return ${res.totalReward}`;
    selectedRollout = -1;
    startAnimation(res.frames, `from (${r}, ${c}) — ${outcome}`);
  }

  // Reset local view state when a new run replaces the telemetry.
  let lastRunRef: unknown = null;
  $effect(() => {
    if (viz.run !== lastRunRef) {
      lastRunRef = viz.run;
      snapIdx = -1;
      selectedRollout = -1;
      clearAnimation();
    }
  });
</script>

{#if spec}
  <div class="gw-wrap">
    <GridworldBoard
      {spec}
      {values}
      policy={policyArrows}
      {trail}
      {agent}
      oncellclick={playgroundQ ? dropAgent : undefined}
    />

    <div class="gw-side">
      {#if viz.grids.length > 1}
        <div class="control-block">
          <div class="control-label">
            Value snapshot
            <span class="control-note">{snapshot?.label ?? ''}</span>
          </div>
          <div class="control-row">
            <input
              type="range"
              min="0"
              max={viz.grids.length - 1}
              value={shownSnapIdx}
              oninput={(e) => {
                const v = parseInt((e.currentTarget as HTMLInputElement).value, 10);
                snapIdx = v >= viz.grids.length - 1 ? -1 : v;
              }}
            />
            {#if snapIdx !== -1}
              <button class="mini-btn" onclick={() => { snapIdx = -1; }}>Latest</button>
            {:else if running}
              <span class="live-chip">live</span>
            {/if}
          </div>
        </div>
      {:else if snapshot}
        <div class="control-block">
          <div class="control-label">Value snapshot <span class="control-note">{snapshot.label}</span></div>
        </div>
      {/if}

      {#if viz.rollouts.length}
        <div class="control-block">
          <div class="control-label">Recorded episodes</div>
          <div class="rollout-list">
            {#each viz.rollouts as roll, i (i)}
              <button
                class="rollout-btn"
                class:rollout-active={selectedRollout === i}
                onclick={() => playRollout(i)}
              >
                ▶ {roll.label}
                {#if roll.ret !== undefined}<span class="rollout-ret">{roll.ret}</span>{/if}
              </button>
            {/each}
          </div>
        </div>
      {/if}

      {#if playgroundQ}
        <div class="control-block playground-hint">
          <div class="control-label">Playground</div>
          <p>Training finished — click any square to drop the trained agent there and watch it drive.</p>
        </div>
      {/if}

      {#if animCaption}
        <div class="anim-caption">
          {animCaption}
          {#if animFrames.length > 1}
            <div class="control-row">
              <button class="mini-btn" onclick={() => { animPlaying = !animPlaying; if (animPlaying && animIdx >= animFrames.length - 1) animIdx = 0; }}>
                {animPlaying ? 'Pause' : 'Replay'}
              </button>
              <input
                type="range"
                min="0"
                max={animFrames.length - 1}
                bind:value={animIdx}
                oninput={() => { animPlaying = false; }}
              />
              <span class="frame-count">{Math.min(animIdx + 1, animFrames.length)}/{animFrames.length}</span>
            </div>
          {/if}
        </div>
      {/if}
    </div>
  </div>
{/if}

<style>
  .gw-wrap {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    flex-wrap: wrap;
  }
  .gw-wrap > :global(svg) {
    flex: 1 1 300px;
    min-width: 260px;
  }
  .gw-side {
    flex: 1 1 220px;
    min-width: 210px;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }
  .control-block {
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg2));
    padding: 0.5rem 0.625rem;
  }
  .control-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    align-items: baseline;
  }
  .control-note {
    font-weight: 400;
    color: rgb(var(--jc-slate-500));
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
  }
  .control-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-top: 0.375rem;
  }
  .control-row input[type='range'] {
    flex: 1;
    accent-color: rgb(var(--jc-blue-400));
    min-width: 0;
  }
  .mini-btn {
    font-size: 0.68rem;
    padding: 0.1rem 0.45rem;
    border-radius: 0.25rem;
    border: 1px solid rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-400));
    white-space: nowrap;
    transition: all 0.15s;
  }
  .mini-btn:hover { color: rgb(var(--jc-slate-200)); border-color: rgb(var(--jc-slate-700)); }
  .live-chip {
    font-size: 0.65rem;
    color: rgb(var(--jc-blue-300));
    border: 1px solid rgb(var(--jc-blue-900));
    border-radius: 9999px;
    padding: 0 0.4rem;
    animation: pulse 1.2s ease-in-out infinite;
  }
  @keyframes pulse { 50% { opacity: 0.4; } }
  .rollout-list {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    margin-top: 0.375rem;
    max-height: 11rem;
    overflow-y: auto;
  }
  .rollout-btn {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    text-align: left;
    font-size: 0.72rem;
    color: rgb(var(--jc-slate-300));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.375rem;
    padding: 0.25rem 0.5rem;
    transition: all 0.15s;
  }
  .rollout-btn:hover { border-color: rgb(var(--jc-slate-700)); background: rgb(var(--jc-panel)); }
  .rollout-active { border-color: rgb(var(--jc-blue-900)); background: rgb(var(--jc-blue-900) / 0.25); }
  .rollout-ret {
    font-family: 'JetBrains Mono', monospace;
    color: rgb(var(--jc-slate-400));
  }
  .playground-hint p {
    margin-top: 0.25rem;
    font-size: 0.72rem;
    line-height: 1.5;
    color: rgb(var(--jc-green-300));
  }
  .anim-caption {
    font-size: 0.72rem;
    color: rgb(var(--jc-amber-400));
    border: 1px dashed rgb(var(--jc-yellow-900));
    border-radius: 0.5rem;
    padding: 0.5rem 0.625rem;
    line-height: 1.5;
  }
  .frame-count {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: rgb(var(--jc-slate-500));
    white-space: nowrap;
  }
</style>
