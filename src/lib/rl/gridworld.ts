/**
 * Gridworld dynamics — CLIENT-SAFE TypeScript mirror of the Python
 * environment embedded in the reinforcement-learning course starters.
 *
 * The Lab tab uses this to run the learner's TRAINED policy interactively
 * in the browser: drop the agent on any square and watch it follow the
 * greedy policy under the exact dynamics it was trained on.
 *
 * Contract (keep identical to the Python `GridWorld` class):
 *   - Actions: 0=up, 1=right, 2=down, 3=left.
 *   - With probability `slip`, the action is replaced by one of its two
 *     perpendicular neighbours (50/50).
 *   - Moving off-grid or into a wall leaves the agent in place.
 *   - Entering a cliff cell yields `cliffReward` and ends the episode.
 *   - Entering a goal cell yields `goalReward` and ends the episode.
 *   - Every step additionally costs `stepReward`.
 *   - Episodes are capped at `maxSteps`.
 */

import type { VizRunMeta } from './protocol.js';

export interface GridSpec {
  rows: number;
  cols: number;
  start: [number, number];
  goals: [number, number][];
  walls: [number, number][];
  cliff: [number, number][];
  /** Probability the chosen action slips to a perpendicular one. */
  slip: number;
  stepReward: number;
  goalReward: number;
  cliffReward: number;
  maxSteps: number;
}

/** Row/col deltas per action: up, right, down, left. */
export const GRID_ACTIONS: ReadonlyArray<readonly [number, number]> = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1]
];

/** Unicode arrows per action, for policy rendering. */
export const GRID_ARROWS = ['↑', '→', '↓', '←'] as const;

function isCellArray(x: unknown): x is [number, number][] {
  return (
    Array.isArray(x) &&
    x.every((c) => Array.isArray(c) && c.length === 2 && c.every((n) => Number.isInteger(n)))
  );
}

/** Parse and validate the `run` event's metadata into a GridSpec. */
export function parseGridSpec(meta: VizRunMeta): GridSpec | null {
  const rows = meta.rows;
  const cols = meta.cols;
  if (!Number.isInteger(rows) || !Number.isInteger(cols)) return null;
  if ((rows as number) < 1 || (cols as number) < 1 || (rows as number) * (cols as number) > 4096) return null;
  const start = meta.start;
  if (!isCellArray([start])) return null;
  return {
    rows: rows as number,
    cols: cols as number,
    start: start as [number, number],
    goals: isCellArray(meta.goals) ? meta.goals : [],
    walls: isCellArray(meta.walls) ? meta.walls : [],
    cliff: isCellArray(meta.cliff) ? meta.cliff : [],
    slip: typeof meta.slip === 'number' ? meta.slip : 0,
    stepReward: typeof meta.stepReward === 'number' ? meta.stepReward : -1,
    goalReward: typeof meta.goalReward === 'number' ? meta.goalReward : 0,
    cliffReward: typeof meta.cliffReward === 'number' ? meta.cliffReward : -100,
    maxSteps: typeof meta.maxSteps === 'number' ? meta.maxSteps : 200
  };
}

export function cellIndex(spec: GridSpec, r: number, c: number): number {
  return r * spec.cols + c;
}

function hasCell(cells: [number, number][], r: number, c: number): boolean {
  return cells.some(([cr, cc]) => cr === r && cc === c);
}

export function isWall(spec: GridSpec, r: number, c: number): boolean {
  return hasCell(spec.walls, r, c);
}

export function isGoal(spec: GridSpec, r: number, c: number): boolean {
  return hasCell(spec.goals, r, c);
}

export function isCliff(spec: GridSpec, r: number, c: number): boolean {
  return hasCell(spec.cliff, r, c);
}

export interface GridStepResult {
  r: number;
  c: number;
  reward: number;
  done: boolean;
}

/**
 * One environment step. `rand` supplies uniform [0,1) draws so callers can
 * seed replays; pass `Math.random` for live play.
 */
export function stepGrid(
  spec: GridSpec,
  r: number,
  c: number,
  action: number,
  rand: () => number = Math.random
): GridStepResult {
  let a = action;
  if (spec.slip > 0 && rand() < spec.slip) {
    a = rand() < 0.5 ? (action + 1) % 4 : (action + 3) % 4;
  }
  const [dr, dc] = GRID_ACTIONS[a];
  let nr = r + dr;
  let nc = c + dc;
  if (nr < 0 || nr >= spec.rows || nc < 0 || nc >= spec.cols || isWall(spec, nr, nc)) {
    nr = r;
    nc = c;
  }
  if (isCliff(spec, nr, nc)) {
    return { r: nr, c: nc, reward: spec.stepReward + spec.cliffReward, done: true };
  }
  if (isGoal(spec, nr, nc)) {
    return { r: nr, c: nc, reward: spec.stepReward + spec.goalReward, done: true };
  }
  return { r: nr, c: nc, reward: spec.stepReward, done: false };
}

/** Greedy action from a per-cell action-value table (ties → lowest index). */
export function greedyAction(q: number[][], stateIndex: number): number {
  const values = q[stateIndex];
  if (!values || values.length === 0) return 0;
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

export interface GridRolloutResult {
  frames: [number, number][];
  totalReward: number;
  reachedGoal: boolean;
  fellInCliff: boolean;
}

/**
 * Roll out the greedy policy of a Q-table from an arbitrary start cell.
 * Used by the Lab playground after training finishes.
 */
export function rolloutGreedy(
  spec: GridSpec,
  q: number[][],
  startR: number,
  startC: number,
  rand: () => number = Math.random
): GridRolloutResult {
  let r = startR;
  let c = startC;
  const frames: [number, number][] = [[r, c]];
  let totalReward = 0;
  let reachedGoal = false;
  let fellInCliff = false;
  // Goal and cliff cells are terminal: an episode never continues from one
  // (the Python env's `transitions()` treats them as absorbing, value 0), so
  // a drop there is an episode that has already ended.
  if (isGoal(spec, r, c) || isCliff(spec, r, c)) {
    return { frames, totalReward, reachedGoal: isGoal(spec, r, c), fellInCliff: isCliff(spec, r, c) };
  }
  // The loop is capped at maxSteps, so a policy that paces in place (e.g. a
  // greedy agent bumping a wall with slip = 0) simply runs out of steps.
  for (let t = 0; t < spec.maxSteps; t++) {
    const a = greedyAction(q, cellIndex(spec, r, c));
    const res = stepGrid(spec, r, c, a, rand);
    frames.push([res.r, res.c]);
    totalReward += res.reward;
    r = res.r;
    c = res.c;
    if (res.done) {
      reachedGoal = isGoal(spec, r, c);
      fellInCliff = isCliff(spec, r, c);
      break;
    }
  }
  return { frames, totalReward, reachedGoal, fellInCliff };
}
