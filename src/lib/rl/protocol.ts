/**
 * RL lab telemetry protocol — CLIENT-SAFE (no Node imports).
 *
 * Coding modules with a `viz:` block stream training telemetry to the
 * browser by printing lines of the form
 *
 *     @viz {"t":"metric","s":"return","x":12,"y":-104}
 *
 * on stdout, interleaved with their normal output. The problem page already
 * tails stdout live over SSE, so the Lab tab simply filters these lines out
 * of the stream and folds them into a `VizState` that the renderer
 * components read. The grader strips `@viz ` lines before comparing against
 * expected_output (see `src/lib/server/grading.ts`), so telemetry never
 * affects grading.
 *
 * Event vocabulary (the `t` field):
 *
 *   run     — declares the environment and its layout/physics. Resets all
 *             accumulated state; every lab emits it once at startup.
 *   metric  — one point on a named learning-curve series.
 *   grid    — a value/Q/policy snapshot for grid environments (scrubbable).
 *   rollout — one recorded episode as a frame list (replayable).
 *   policy  — the final trained artifact, in a renderer-understood format,
 *             so the browser can run the trained agent interactively.
 *   sample  — one sampled text generation (language-model labs).
 *   bandit  — a bandit arm-estimate snapshot.
 *   note    — a freeform status line shown in the Lab header.
 *
 * The matching Python emitter is a five-line helper that course starters
 * embed verbatim:
 *
 *     def viz(**event):
 *         print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)
 *
 * Keep this file in sync with the emitters in
 * `courses/reinforcement-learning/` and the renderers in
 * `src/lib/components/rl/`.
 */

export const VIZ_PREFIX = '@viz ';

// ── Event payload shapes ─────────────────────────────────────────────────

/** `{"t":"run","env":"gridworld",...}` — env metadata, renderer-specific. */
export interface VizRunMeta {
  env: string;
  [key: string]: unknown;
}

export interface VizMetricPoint {
  x: number;
  y: number;
}

/**
 * A value-function snapshot over a grid. Cells are row-major. Either `q`
 * (per-cell action values) or `v` (per-cell state values) must be present;
 * `pi` (per-cell greedy action index) is optional and derived from `q` when
 * absent.
 */
export interface VizGridSnapshot {
  label: string;
  v?: number[];
  q?: number[][];
  pi?: number[];
}

/**
 * One recorded episode. Frame shape is renderer-specific:
 *   gridworld — [row, col]
 *   cartpole  — [x, theta]
 */
export interface VizRollout {
  label: string;
  frames: number[][];
  /** Episode return, when the lab reports it. */
  ret?: number;
}

/** One sampled generation from a language-model lab. */
export interface VizSample {
  step: number;
  text: string;
  reward: number;
}

/** Bandit arm-estimate snapshot (index-aligned arrays). */
export interface VizBanditSnapshot {
  /** Pull counts per arm. */
  pulls: number[];
  /** Current value estimates per arm. */
  est: number[];
  /** Timestep of this snapshot. */
  step?: number;
}

/** The final trained artifact, for in-browser interactive playback. */
export interface VizPolicy {
  kind: string;
  [key: string]: unknown;
}

// ── Accumulated state ────────────────────────────────────────────────────

export interface VizState {
  run: VizRunMeta | null;
  /** Learning-curve points per named series, in arrival order. */
  series: Record<string, VizMetricPoint[]>;
  /** Series names in first-seen order (Record iteration is insertion-ordered, but be explicit). */
  seriesOrder: string[];
  grids: VizGridSnapshot[];
  rollouts: VizRollout[];
  samples: VizSample[];
  bandit: VizBanditSnapshot | null;
  policy: VizPolicy | null;
  notes: string[];
  /** Total telemetry events applied. */
  eventCount: number;
  /** Lines that started with the prefix but failed to parse or validate. */
  parseErrors: number;
}

export function createVizState(): VizState {
  return {
    run: null,
    series: {},
    seriesOrder: [],
    grids: [],
    rollouts: [],
    samples: [],
    bandit: null,
    policy: null,
    notes: [],
    eventCount: 0,
    parseErrors: 0
  };
}

// ── Caps — a runaway emitter must not freeze the tab ─────────────────────

/** Above this many points a series is decimated 2:1 (keeps the shape). */
const MAX_SERIES_POINTS = 2400;
const MAX_GRIDS = 120;
const MAX_ROLLOUTS = 40;
const MAX_SAMPLES = 240;
const MAX_NOTES = 50;

// ── Stream parsing ───────────────────────────────────────────────────────

function isNum(x: unknown): x is number {
  return typeof x === 'number' && Number.isFinite(x);
}

function isNumArray(x: unknown): x is number[] {
  return Array.isArray(x) && x.every(isNum);
}

function isFrameList(x: unknown): x is number[][] {
  return Array.isArray(x) && x.every(isNumArray);
}

/** Apply one parsed event object to the state. Returns false on shape errors. */
function applyEvent(ev: Record<string, unknown>, state: VizState): boolean {
  switch (ev.t) {
    case 'run': {
      if (typeof ev.env !== 'string') return false;
      // A new run event resets everything downstream of it, so a process
      // that trains twice (or is re-run) starts from a clean slate.
      const fresh = createVizState();
      Object.assign(state, fresh, { eventCount: state.eventCount, parseErrors: state.parseErrors });
      state.run = ev as VizRunMeta;
      return true;
    }
    case 'metric': {
      if (typeof ev.s !== 'string' || !isNum(ev.x) || !isNum(ev.y)) return false;
      let points = state.series[ev.s];
      if (!points) {
        points = [];
        state.series[ev.s] = points;
        state.seriesOrder.push(ev.s);
      }
      points.push({ x: ev.x, y: ev.y });
      if (points.length > MAX_SERIES_POINTS) {
        // Decimate: keep every other point except the newest quarter, so
        // recent detail survives while the tail stays bounded.
        const keepFrom = Math.floor(points.length * 0.75);
        const thinned = points.filter((_, i) => i >= keepFrom || i % 2 === 0);
        state.series[ev.s] = thinned;
      }
      return true;
    }
    case 'grid': {
      const label = typeof ev.label === 'string' ? ev.label : `snapshot ${state.grids.length + 1}`;
      const snap: VizGridSnapshot = { label };
      if (isNumArray(ev.v)) snap.v = ev.v;
      if (isFrameList(ev.q)) snap.q = ev.q;
      if (isNumArray(ev.pi)) snap.pi = ev.pi;
      if (!snap.v && !snap.q) return false;
      state.grids.push(snap);
      if (state.grids.length > MAX_GRIDS) {
        // Keep the first and the newest; thin the middle.
        state.grids = state.grids.filter((_, i) => i === 0 || i >= state.grids.length - MAX_GRIDS / 2 || i % 2 === 0);
      }
      return true;
    }
    case 'rollout': {
      if (typeof ev.label !== 'string' || !isFrameList(ev.frames)) return false;
      const roll: VizRollout = { label: ev.label, frames: ev.frames };
      if (isNum(ev.ret)) roll.ret = ev.ret;
      state.rollouts.push(roll);
      if (state.rollouts.length > MAX_ROLLOUTS) state.rollouts.shift();
      return true;
    }
    case 'policy': {
      if (typeof ev.kind !== 'string') return false;
      state.policy = ev as VizPolicy;
      return true;
    }
    case 'sample': {
      if (typeof ev.text !== 'string' || !isNum(ev.reward)) return false;
      state.samples.push({ step: isNum(ev.step) ? ev.step : state.samples.length, text: ev.text, reward: ev.reward });
      if (state.samples.length > MAX_SAMPLES) {
        // Keep the earliest few (the "before" picture) plus the newest tail.
        state.samples = [...state.samples.slice(0, 24), ...state.samples.slice(-(MAX_SAMPLES - 24))];
      }
      return true;
    }
    case 'bandit': {
      if (!isNumArray(ev.pulls) || !isNumArray(ev.est)) return false;
      state.bandit = { pulls: ev.pulls, est: ev.est, ...(isNum(ev.step) ? { step: ev.step } : {}) };
      return true;
    }
    case 'note': {
      if (typeof ev.text !== 'string') return false;
      state.notes.push(ev.text);
      if (state.notes.length > MAX_NOTES) state.notes.shift();
      return true;
    }
    default:
      return false;
  }
}

/**
 * Incremental reader over the run's accumulated stdout string.
 *
 * The page owns one growing stdout string per run; each time it grows, call
 * `feed(stdout, state)` with the FULL string — the stream remembers how far
 * it has read and only processes the new tail, holding any partial trailing
 * line until its newline arrives. Create a fresh VizStream (and VizState)
 * per run.
 */
export class VizStream {
  private consumed = 0;
  private remainder = '';

  /** Returns true when at least one event was applied. */
  feed(stdout: string, state: VizState): boolean {
    if (stdout.length < this.consumed) {
      // The buffer shrank — a new run replaced it. Start over.
      this.consumed = 0;
      this.remainder = '';
    }
    const fresh = stdout.slice(this.consumed);
    this.consumed = stdout.length;
    if (!fresh) return false;

    const text = this.remainder + fresh;
    const lines = text.split('\n');
    this.remainder = lines.pop() ?? '';

    let applied = false;
    for (const rawLine of lines) {
      const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
      if (!line.startsWith(VIZ_PREFIX)) continue;
      try {
        const ev = JSON.parse(line.slice(VIZ_PREFIX.length)) as Record<string, unknown>;
        if (ev && typeof ev === 'object' && applyEvent(ev, state)) {
          state.eventCount++;
          applied = true;
        } else {
          state.parseErrors++;
        }
      } catch {
        state.parseErrors++;
      }
    }
    return applied;
  }
}
