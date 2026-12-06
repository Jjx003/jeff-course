/**
 * The straightedge-and-compass kernel.
 *
 * A construction is a *dependency graph of steps*, never a bag of pixels.
 * Free points carry coordinates; every other object is defined purely by
 * what it is built from. That single decision buys three things the course
 * depends on:
 *
 *   1. **Replay.** A construction can be re-evaluated from any starting
 *      configuration, which is what the drafting table's draggable givens do.
 *   2. **Verification.** Goals are geometric predicates over evaluated
 *      objects, so grading never compares drawings.
 *   3. **Perturbation grading.** Re-evaluating the same graph on jittered
 *      free points exposes constructions that only worked because the
 *      learner nudged a point until it looked right. See `grader.ts`.
 *
 * The kernel is dependency-free and runs under plain Node so tooling
 * (`tools/geometry-course-check.ts`) can verify every authored solution.
 */

// -- Geometric objects ---------------------------------------------------

export interface Pt {
  x: number;
  y: number;
}

/** A full (infinite) line, stored in normalized implicit form ax + by = c. */
export interface Line {
  kind: 'line';
  /** Unit normal. */
  a: number;
  b: number;
  c: number;
  /** The two defining points, kept for drawing and for predicates that talk
   *  about "the line through A and B". */
  p: Pt;
  q: Pt;
  /** How far the drawn object extends. Geometry ignores this; drawing does not. */
  span: 'line' | 'ray' | 'segment';
}

export interface Circle {
  kind: 'circle';
  center: Pt;
  r: number;
}

export interface PointObj extends Pt {
  kind: 'point';
}

export type GeomObj = PointObj | Line | Circle;

export function isPoint(o: GeomObj | undefined): o is PointObj {
  return !!o && o.kind === 'point';
}
export function isLine(o: GeomObj | undefined): o is Line {
  return !!o && o.kind === 'line';
}
export function isCircle(o: GeomObj | undefined): o is Circle {
  return !!o && o.kind === 'circle';
}

// -- Steps ---------------------------------------------------------------

/**
 * `free` points are the givens: the configuration the task hands the
 * learner. They are the only objects carrying literal coordinates, and the
 * only ones the perturbation grader is allowed to move.
 */
export interface FreePointStep {
  kind: 'free';
  id: string;
  x: number;
  y: number;
  label?: string;
  /** A point the learner picked at will ("take any point not on l"). Still
   *  perturbed, but never drawn as one of the task's givens. */
  chosen?: boolean;
}

/** The straightedge. `span` only affects drawing, never the geometry. */
export interface LineStep {
  kind: 'line';
  id: string;
  a: string;
  b: string;
  span?: 'line' | 'ray' | 'segment';
  label?: string;
}

/** The compass: centre plus a point the circumference passes through. */
export interface CircleStep {
  kind: 'circle';
  id: string;
  center: string;
  through: string;
  label?: string;
}

/**
 * A rigid ("modern") compass: centre plus a radius copied from an existing
 * pair of points. Euclid's compass collapses when lifted and cannot do this
 * directly - Elements I.2 proves the two are equivalent in reach, so tasks
 * unlock this tool only after the learner has built I.2 themselves.
 */
export interface CompassStep {
  kind: 'compass';
  id: string;
  center: string;
  from: string;
  to: string;
  label?: string;
}

/**
 * Intersection of two previously constructed objects. `branch` selects
 * between the two solutions of line-circle and circle-circle meets. The
 * branch ordering is *continuous* in the inputs (see `intersect`), which is
 * what lets the perturbation grader re-evaluate the same graph without the
 * two solutions swapping identities mid-flight.
 */
export interface IntersectStep {
  kind: 'intersect';
  id: string;
  of: [string, string];
  branch?: 0 | 1;
  label?: string;
}

export type Step = FreePointStep | LineStep | CircleStep | CompassStep | IntersectStep;

/** The tools a task permits. Every task states its own restriction. */
export type Tool = 'line' | 'circle' | 'compass' | 'intersect' | 'point';

export interface Construction {
  steps: Step[];
}

// -- Numeric tolerances --------------------------------------------------

/**
 * Comparisons are scale-relative. `SCENE` is the nominal canvas extent, so
 * an absolute slack of EPS * SCENE is about a ten-millionth of the drawing:
 * far below anything a mouse can express, far above float noise from a
 * dozen chained square roots.
 */
export const SCENE = 100;
export const EPS = 1e-7;
const ABS = EPS * SCENE;

export function near(u: number, v: number, tol = ABS): boolean {
  return Math.abs(u - v) <= tol;
}

export function dist(p: Pt, q: Pt): number {
  return Math.hypot(p.x - q.x, p.y - q.y);
}

export function samePoint(p: Pt, q: Pt, tol = ABS): boolean {
  return dist(p, q) <= tol;
}

// -- Construction of primitives ------------------------------------------

export function lineThrough(p: Pt, q: Pt, span: Line['span'] = 'line'): Line | null {
  const dx = q.x - p.x;
  const dy = q.y - p.y;
  const len = Math.hypot(dx, dy);
  if (len <= ABS) return null; // coincident defining points: no line exists
  // Normal (a, b) is the unit vector perpendicular to pq.
  const a = -dy / len;
  const b = dx / len;
  return { kind: 'line', a, b, c: a * p.x + b * p.y, p: { ...p }, q: { ...q }, span };
}

export function circleFrom(center: Pt, r: number): Circle | null {
  if (!(r > ABS)) return null;
  return { kind: 'circle', center: { ...center }, r };
}

/** Signed distance from a point to a line (positive on the normal side). */
export function signedDistance(l: Line, p: Pt): number {
  return l.a * p.x + l.b * p.y - l.c;
}

/** Parameter of a point projected along the line's own p -> q direction. */
export function paramAlong(l: Line, p: Pt): number {
  const dx = l.q.x - l.p.x;
  const dy = l.q.y - l.p.y;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return 0;
  return ((p.x - l.p.x) * dx + (p.y - l.p.y) * dy) / len2;
}

// -- Intersections -------------------------------------------------------

/**
 * All intersections of two objects, in a *stable, continuous* order.
 *
 * Stability is the whole game. If branch 0 and branch 1 could swap when a
 * free point moves by a hair, replaying a construction on perturbed inputs
 * would scramble it and every correct answer would fail. So:
 *
 *   - line x circle: ordered by parameter along the line's p -> q direction.
 *   - circle x circle: ordered by side of the centre-to-centre direction
 *     (branch 0 is the "left" solution).
 *
 * Both orderings are continuous in the inputs away from tangency, and
 * tangency is exactly where a construction is degenerate anyway.
 */
export function intersect(u: GeomObj, v: GeomObj): Pt[] {
  if (isLine(u) && isLine(v)) return lineLine(u, v);
  if (isLine(u) && isCircle(v)) return lineCircle(u, v);
  if (isCircle(u) && isLine(v)) return lineCircle(v, u);
  if (isCircle(u) && isCircle(v)) return circleCircle(u, v);
  return [];
}

function lineLine(u: Line, v: Line): Pt[] {
  const det = u.a * v.b - v.a * u.b;
  // With unit normals |det| is |sin(angle)|, so this is an angle test rather
  // than a magnitude-dependent one.
  if (Math.abs(det) <= EPS) return [];
  return [{ x: (u.c * v.b - v.c * u.b) / det, y: (u.a * v.c - v.a * u.c) / det }];
}

function lineCircle(l: Line, c: Circle): Pt[] {
  const d = signedDistance(l, c.center);
  const disc = c.r * c.r - d * d;
  if (disc < 0) return [];
  // Foot of the perpendicular from the centre, then step along the line.
  const foot = { x: c.center.x - l.a * d, y: c.center.y - l.b * d };
  if (disc <= ABS * ABS) return [foot];
  const h = Math.sqrt(disc);
  const dirX = l.b; // unit direction along the line
  const dirY = -l.a;
  // (dirX, dirY) is the direction paramAlong measures against, so the
  // minus-h solution is always the earlier one. Returning them in that order
  // is what makes branch 0 mean "the first crossing along p -> q" and keeps
  // it meaning that as the givens move.
  const earlier = { x: foot.x - dirX * h, y: foot.y - dirY * h };
  const later = { x: foot.x + dirX * h, y: foot.y + dirY * h };
  return [earlier, later];
}

function circleCircle(u: Circle, v: Circle): Pt[] {
  const dx = v.center.x - u.center.x;
  const dy = v.center.y - u.center.y;
  const d = Math.hypot(dx, dy);
  if (d <= ABS) return []; // concentric (or identical) circles
  if (d > u.r + v.r + ABS) return [];
  if (d < Math.abs(u.r - v.r) - ABS) return [];
  const a = (u.r * u.r - v.r * v.r + d * d) / (2 * d);
  const h2 = u.r * u.r - a * a;
  const ux = dx / d;
  const uy = dy / d;
  const mid = { x: u.center.x + ux * a, y: u.center.y + uy * a };
  if (h2 <= ABS * ABS) return [mid];
  const h = Math.sqrt(h2);
  // Branch 0 sits to the left of the centre-to-centre direction.
  const left = { x: mid.x - uy * h, y: mid.y + ux * h };
  const right = { x: mid.x + uy * h, y: mid.y - ux * h };
  return [left, right];
}

// -- Evaluation ----------------------------------------------------------

export interface EvalResult {
  /** Objects by step id. A step that degenerated is simply absent. */
  objects: Map<string, GeomObj>;
  /** Step ids that could not be built in this configuration. */
  degenerate: string[];
  ok: boolean;
}

/**
 * Evaluate a construction graph. `overrides` replaces the coordinates of
 * free points, which is how the perturbation grader and the draggable
 * givens both work.
 *
 * Evaluation never throws: a step whose inputs are missing or degenerate is
 * recorded in `degenerate` and skipped, and its dependents degrade with it.
 * The caller decides whether that sample counts.
 */
export function evaluate(
  construction: Construction,
  overrides?: Map<string, Pt> | Record<string, Pt>
): EvalResult {
  const over =
    overrides instanceof Map ? overrides : new Map(Object.entries(overrides ?? {}));
  const objects = new Map<string, GeomObj>();
  const degenerate: string[] = [];

  const pointAt = (id: string): Pt | null => {
    const o = objects.get(id);
    return isPoint(o) ? o : null;
  };

  for (const step of construction.steps) {
    let built: GeomObj | null = null;

    switch (step.kind) {
      case 'free': {
        const o = over.get(step.id);
        built = { kind: 'point', x: o ? o.x : step.x, y: o ? o.y : step.y };
        break;
      }
      case 'line': {
        const a = pointAt(step.a);
        const b = pointAt(step.b);
        if (a && b) built = lineThrough(a, b, step.span ?? 'line');
        break;
      }
      case 'circle': {
        const c = pointAt(step.center);
        const t = pointAt(step.through);
        if (c && t) built = circleFrom(c, dist(c, t));
        break;
      }
      case 'compass': {
        const c = pointAt(step.center);
        const f = pointAt(step.from);
        const t = pointAt(step.to);
        if (c && f && t) built = circleFrom(c, dist(f, t));
        break;
      }
      case 'intersect': {
        const u = objects.get(step.of[0]);
        const v = objects.get(step.of[1]);
        if (u && v) {
          const hits = intersect(u, v);
          const want = step.branch ?? 0;
          // A tangency collapses the two solutions into one. Either branch
          // should then land on it, or a construction that is exact only at
          // the tangency would degenerate at the very configuration it was
          // built for.
          const hit = hits.length === 1 ? hits[0] : hits[want];
          if (hit) built = { kind: 'point', x: hit.x, y: hit.y };
        }
        break;
      }
    }

    if (built) objects.set(step.id, built);
    else degenerate.push(step.id);
  }

  return { objects, degenerate, ok: degenerate.length === 0 };
}

/** The tool each step uses, for per-task tool restrictions. */
export function toolFor(step: Step): Tool {
  switch (step.kind) {
    case 'free':
      return 'point';
    case 'line':
      return 'line';
    case 'circle':
      return 'circle';
    case 'compass':
      return 'compass';
    case 'intersect':
      return 'intersect';
  }
}

/**
 * Steps that cost the learner a move. Intersections are free: marking where
 * two drawn objects cross is bookkeeping, not an act of drafting, and Euclid
 * does not count it either. Step economy ("Euclid does this in 4") therefore
 * counts lines, circles, and freely chosen points.
 */
export function stepCost(steps: Step[], givenIds: Set<string>): number {
  let n = 0;
  for (const s of steps) {
    if (s.kind === 'intersect') continue;
    if (s.kind === 'free' && givenIds.has(s.id)) continue;
    n += 1;
  }
  return n;
}
