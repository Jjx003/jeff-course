<script lang="ts">
  /**
   * RlCartpole — the cart-pole Lab renderer.
   *
   * Replay: recorded rollouts stream in as `rollout` events with frames of
   * [x, theta]; pick one and watch it at real speed (the env's 20 ms tick).
   *
   * Playground: once the run emits its trained linear-softmax weights, the
   * browser runs the actual physics locally — the trained policy balances
   * live, and the nudge buttons whack the pole so you can watch it recover.
   */
  import CartPoleStage from './CartPoleStage.svelte';
  import type { VizState } from '$lib/rl/protocol.js';
  import {
    cartPoleDone,
    linearPolicyAction,
    parseCartPoleSpec,
    resetCartPole,
    stepCartPole,
    type CartPoleSpec,
    type CartPoleState
  } from '$lib/rl/cartpole.js';

  interface Props {
    viz: VizState;
    running: boolean;
  }

  let { viz }: Props = $props();

  let spec = $derived.by<CartPoleSpec>(() => (viz.run ? parseCartPoleSpec(viz.run) : parseCartPoleSpec({ env: 'cartpole' })));

  type Mode = 'idle' | 'replay' | 'live';
  let mode = $state<Mode>('idle');

  // ── Replay ──────────────────────────────────────────────────────────
  let replayIdx = $state(-1);
  let frameIdx = $state(0);
  let replayPlaying = $state(false);

  let replayRollout = $derived(replayIdx >= 0 ? (viz.rollouts[replayIdx] ?? null) : null);

  function playRollout(i: number) {
    replayIdx = i;
    frameIdx = 0;
    mode = 'replay';
    replayPlaying = true;
    liveActive = false;
  }

  $effect(() => {
    if (!replayPlaying || mode !== 'replay') return;
    const frames = replayRollout?.frames ?? [];
    const t = setInterval(() => {
      if (frameIdx >= frames.length - 1) {
        replayPlaying = false;
      } else {
        frameIdx += 1;
      }
    }, 20);
    return () => clearInterval(t);
  });

  // ── Live playground ─────────────────────────────────────────────────
  let policyW = $derived.by<number[][] | null>(() => {
    const p = viz.policy;
    if (!p || p.kind !== 'linear-softmax') return null;
    const w = p.w;
    if (
      !Array.isArray(w) ||
      w.length !== 2 ||
      !w.every((row) => Array.isArray(row) && row.length === 4 && row.every((v) => typeof v === 'number'))
    ) {
      return null;
    }
    return w as number[][];
  });

  let liveActive = $state(false);
  let liveState = $state<CartPoleState>({ x: 0, xDot: 0, theta: 0, thetaDot: 0 });
  let liveSteps = $state(0);
  let liveDead = $state(false);

  function startLive() {
    liveState = resetCartPole();
    liveSteps = 0;
    liveDead = false;
    liveActive = true;
    mode = 'live';
    replayPlaying = false;
  }

  function nudge(direction: -1 | 1) {
    if (mode !== 'live' || !liveActive) return;
    liveState = { ...liveState, thetaDot: liveState.thetaDot + direction * 1.2 };
  }

  $effect(() => {
    if (!liveActive || mode !== 'live' || !policyW) return;
    const w = policyW;
    const t = setInterval(() => {
      const action = linearPolicyAction(w, liveState);
      const next = stepCartPole(spec, liveState, action);
      liveState = next;
      liveSteps += 1;
      if (cartPoleDone(spec, next)) {
        liveDead = true;
        liveActive = false;
      }
    }, 20);
    return () => clearInterval(t);
  });

  // ── What the stage shows ────────────────────────────────────────────
  let stage = $derived.by<{ x: number; theta: number; caption: string; dead: boolean }>(() => {
    if (mode === 'replay' && replayRollout) {
      const frames = replayRollout.frames;
      const f = frames[Math.min(frameIdx, frames.length - 1)] ?? [0, 0];
      const atEnd = frameIdx >= frames.length - 1;
      return {
        x: f[0],
        theta: f[1],
        caption: `${replayRollout.label} · step ${Math.min(frameIdx + 1, frames.length)}/${frames.length}`,
        dead: atEnd && frames.length < spec.maxSteps
      };
    }
    if (mode === 'live') {
      return {
        x: liveState.x,
        theta: liveState.theta,
        caption: liveDead ? `fell after ${liveSteps} steps` : `trained policy · step ${liveSteps}`,
        dead: liveDead
      };
    }
    return { x: 0, theta: 0, caption: 'waiting for an episode…', dead: false };
  });

  // Reset local view state when a new run replaces the telemetry.
  let lastRunRef: unknown = null;
  $effect(() => {
    if (viz.run !== lastRunRef) {
      lastRunRef = viz.run;
      mode = 'idle';
      replayIdx = -1;
      frameIdx = 0;
      replayPlaying = false;
      liveActive = false;
      liveDead = false;
    }
  });
</script>

<div class="cp-wrap">
  <CartPoleStage x={stage.x} theta={stage.theta} xThreshold={spec.xThreshold} caption={stage.caption} dead={stage.dead} />

  <div class="cp-side">
    {#if viz.rollouts.length}
      <div class="control-block">
        <div class="control-label">Recorded episodes</div>
        <div class="rollout-list">
          {#each viz.rollouts as roll, i (i)}
            <button class="rollout-btn" class:rollout-active={mode === 'replay' && replayIdx === i} onclick={() => playRollout(i)}>
              ▶ {roll.label}
              {#if roll.ret !== undefined}<span class="rollout-ret">{roll.ret}</span>{/if}
            </button>
          {/each}
        </div>
        {#if mode === 'replay' && replayRollout && replayRollout.frames.length > 1}
          <div class="control-row">
            <button class="mini-btn" onclick={() => { replayPlaying = !replayPlaying; if (replayPlaying && frameIdx >= replayRollout!.frames.length - 1) frameIdx = 0; }}>
              {replayPlaying ? 'Pause' : 'Replay'}
            </button>
            <input
              type="range"
              min="0"
              max={replayRollout.frames.length - 1}
              bind:value={frameIdx}
              oninput={() => { replayPlaying = false; }}
            />
          </div>
        {/if}
      </div>
    {/if}

    {#if policyW}
      <div class="control-block">
        <div class="control-label">Playground — trained policy, live physics</div>
        <div class="control-row">
          <button class="play-btn" onclick={startLive}>
            {mode === 'live' && liveActive ? 'Restart' : 'Run the trained policy'}
          </button>
        </div>
        <div class="control-row">
          <button class="mini-btn" disabled={mode !== 'live' || !liveActive} onclick={() => nudge(-1)}>⟲ Nudge left</button>
          <button class="mini-btn" disabled={mode !== 'live' || !liveActive} onclick={() => nudge(1)}>Nudge right ⟳</button>
        </div>
        <p class="playground-note">
          The pole runs on the same physics your agent trained on, simulated right here in the browser.
          Nudge it and watch the policy recover.
        </p>
      </div>
    {/if}
  </div>
</div>

<style>
  .cp-wrap {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    flex-wrap: wrap;
  }
  .cp-wrap > :global(svg) {
    flex: 1 1 300px;
    min-width: 280px;
  }
  .cp-side {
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
    padding: 0.15rem 0.5rem;
    border-radius: 0.25rem;
    border: 1px solid rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-400));
    white-space: nowrap;
    transition: all 0.15s;
  }
  .mini-btn:hover:not(:disabled) { color: rgb(var(--jc-slate-200)); border-color: rgb(var(--jc-slate-700)); }
  .mini-btn:disabled { opacity: 0.35; }
  .play-btn {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.3rem 0.75rem;
    border-radius: 0.375rem;
    border: 1px solid rgb(var(--jc-green-900));
    background: rgb(var(--jc-green-900) / 0.25);
    color: rgb(var(--jc-green-300));
    transition: all 0.15s;
  }
  .play-btn:hover { background: rgb(var(--jc-green-900) / 0.45); }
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
  .playground-note {
    margin-top: 0.375rem;
    font-size: 0.7rem;
    line-height: 1.5;
    color: rgb(var(--jc-slate-500));
  }
</style>
