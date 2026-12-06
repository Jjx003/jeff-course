/**
 * Geometric predicates: the language a construction task states its goal in.
 *
 * A task never says "the answer point is at (37.5, 12)". It says "produce a
 * point that is the midpoint of AB", and the grader searches the learner's
 * own constructed objects for a witness. That is what makes a task solvable
 * by any valid method - Euclid's, or a shorter one the learner invented.
 *
 * Every predicate here is a pure function of evaluated objects, and every
 * comparison is scale-relative, so the same predicate holds under the
 * perturbation grader's jittered replays.
 */

import {
  type GeomObj,
  type Line,
  type Pt,
  dist,
  isCircle,
  isLine,
  isPoint,
  paramAlong,
  signedDistance,
  EPS,
  SCENE
} from './kernel.ts';

/** Slack used by every comparison below, as a fraction of scene extent. */
const TOL = EPS * SCENE * 10;

/**
 * A predicate as authored in YAML. `args` are step ids from the task's
 * givens or from the learner's construction; the literal `$` refers to the
 * candidate object currently being tested as a witness.
 */
export interface Predicate {
  is: PredicateName;
  args: string[];
  /** Numeric parameter: the ratio for `ratio`, the count for `regular`. */
  value?: number;
  /** Author-facing label used in feedback ("$ is not the midpoint of AB"). */
  as?: string;
}

export type PredicateName =
  | 'midpoint'
  | 'equalLength'
  | 'ratio'
  | 'perpendicular'
  | 'parallel'
  | 'collinear'
  | 'concurrent'
  | 'onLine'
  | 'onCircle'
  | 'onSegment'
  | 'equalAngle'
  | 'angle'
  | 'bisectsAngle'
  | 'equilateral'
  | 'regular'
  | 'tangent'
  | 'distinct'
  | 'sameSide'
  | 'centerOf'
  | 'through'
  | 'crossRatio'
  | 'equalRatio';

export interface PredicateContext {
  /** Every evaluated object, by id, plus `$` bound to the candidate. */
  objects: Map<string, GeomObj>;
}

function obj(ctx: PredicateContext, id: string): GeomObj | undefined {
  return ctx.objects.get(id);
}
function pt(ctx: PredicateContext, id: string): Pt | null {
  const o = obj(ctx, id);
  return isPoint(o) ? o : null;
}
function ln(ctx: PredicateContext, id: string): Line | null {
  const o = obj(ctx, id);
  return isLine(o) ? o : null;
}

/** Angle ABC in radians, or null if degenerate. */
export function angleAt(a: Pt, b: Pt, c: Pt): number | null {
  const u = { x: a.x - b.x, y: a.y - b.y };
  const v = { x: c.x - b.x, y: c.y - b.y };
  const lu = Math.hypot(u.x, u.y);
  const lv = Math.hypot(v.x, v.y);
  if (lu <= TOL || lv <= TOL) return null;
  const cos = Math.min(1, Math.max(-1, (u.x * v.x + u.y * v.y) / (lu * lv)));
  return Math.acos(cos);
}

/** Relative comparison: equal to within TOL scaled by the larger magnitude. */
function eq(u: number, v: number): boolean {
  return Math.abs(u - v) <= TOL * Math.max(1, Math.abs(u), Math.abs(v));
}

/**
 * How many arguments each predicate needs. Several cases below destructure
 * a mapped array and hand the pieces straight to `angleAt` or `dist`, so a
 * short argument list would be a TypeError inside a request handler rather
 * than a content error. Arguments come from authored YAML, so the honest
 * response is to refuse to judge: every sample is then unusable, the
 * attempt fails as `not-enough-samples`, and `geometry-course-check`
 * reports it against the reference solution.
 */
const ARITY: Record<Predicate['is'], number> = {
  midpoint: 3,
  equalLength: 4,
  ratio: 4,
  perpendicular: 2,
  parallel: 2,
  collinear: 3,
  concurrent: 3,
  onLine: 2,
  onSegment: 3,
  onCircle: 2,
  centerOf: 2,
  through: 2,
  equalAngle: 6,
  equalRatio: 8,
  angle: 3,
  bisectsAngle: 4,
  equilateral: 3,
  regular: 3,
  crossRatio: 4,
  tangent: 2,
  distinct: 2,
  sameSide: 3
};

/** True when a predicate has enough arguments to be evaluated at all. */
export function wellFormed(p: Predicate): boolean {
  const need = ARITY[p.is];
  return need === undefined ? false : p.args.length >= need;
}

/**
 * Evaluate one predicate. Returns `null` when the predicate cannot be
 * judged in this configuration (a referenced object degenerated away) -
 * the caller treats that as an unusable sample rather than a failure, so a
 * single unlucky jitter never fails a sound construction.
 */
export function holds(p: Predicate, ctx: PredicateContext): boolean | null {
  if (!wellFormed(p)) return null;
  switch (p.is) {
    case 'midpoint': {
      const [m, a, b] = [pt(ctx, p.args[0]), pt(ctx, p.args[1]), pt(ctx, p.args[2])];
      if (!m || !a || !b) return null;
      return eq(dist(m, a), dist(m, b)) && collinear3(m, a, b);
    }

    case 'equalLength': {
      const [a, b, c, d] = p.args.map((id) => pt(ctx, id));
      if (!a || !b || !c || !d) return null;
      return eq(dist(a, b), dist(c, d));
    }

    case 'equalRatio': {
      // |ab| / |cd| = |ef| / |gh|. Two ratios compared, with no number
      // named: the value of either depends on where the givens happen to
      // be, so a fixed `ratio` cannot state this and perturbation would
      // break it if it could. Cross-multiplied so a vanishing denominator
      // is a judgement rather than a division.
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const [a, b, c, d, e, f, g, h] = ps as Pt[];
      const cd = dist(c, d);
      const gh = dist(g, h);
      if (cd <= TOL * SCENE || gh <= TOL * SCENE) return null;
      // Scale-free comparison: both sides are lengths times lengths, so the
      // tolerance is applied relative to the product rather than absolutely.
      const lhs = dist(a, b) * gh;
      const rhs = dist(e, f) * cd;
      const scale = Math.max(Math.abs(lhs), Math.abs(rhs), TOL * SCENE * SCENE);
      return Math.abs(lhs - rhs) / scale <= TOL * 10;
    }

    case 'ratio': {
      const [a, b, c, d] = p.args.map((id) => pt(ctx, id));
      if (!a || !b || !c || !d) return null;
      const den = dist(c, d);
      if (den <= TOL) return null;
      return eq(dist(a, b) / den, p.value ?? 1);
    }

    case 'perpendicular': {
      const [u, v] = [ln(ctx, p.args[0]), ln(ctx, p.args[1])];
      if (!u || !v) return null;
      // Unit normals: the dot product is cos of the angle between them.
      return Math.abs(u.a * v.a + u.b * v.b) <= TOL;
    }

    case 'parallel': {
      const [u, v] = [ln(ctx, p.args[0]), ln(ctx, p.args[1])];
      if (!u || !v) return null;
      return Math.abs(u.a * v.b - v.a * u.b) <= TOL;
    }

    case 'collinear': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const list = ps as Pt[];
      for (let i = 2; i < list.length; i++) {
        if (!collinear3(list[0], list[1], list[i])) return false;
      }
      return true;
    }

    case 'concurrent': {
      const ls = p.args.map((id) => ln(ctx, id));
      if (ls.some((l) => !l)) return null;
      const list = ls as Line[];
      // Every line must pass through the meet of the first two.
      const det = list[0].a * list[1].b - list[1].a * list[0].b;
      if (Math.abs(det) <= EPS) return null; // first two are parallel: undecidable here
      const x = (list[0].c * list[1].b - list[1].c * list[0].b) / det;
      const y = (list[0].a * list[1].c - list[1].a * list[0].c) / det;
      return list.every((l) => Math.abs(signedDistance(l, { x, y })) <= TOL * SCENE);
    }

    case 'onLine': {
      const q = pt(ctx, p.args[0]);
      const l = ln(ctx, p.args[1]);
      if (!q || !l) return null;
      return Math.abs(signedDistance(l, q)) <= TOL * SCENE;
    }

    case 'onSegment': {
      const q = pt(ctx, p.args[0]);
      const a = pt(ctx, p.args[1]);
      const b = pt(ctx, p.args[2]);
      if (!q || !a || !b) return null;
      if (!collinear3(q, a, b)) return false;
      const ab = dist(a, b);
      return dist(a, q) <= ab + TOL * SCENE && dist(b, q) <= ab + TOL * SCENE;
    }

    case 'onCircle': {
      const q = pt(ctx, p.args[0]);
      const c = obj(ctx, p.args[1]);
      if (!q || !isCircle(c)) return null;
      return eq(dist(q, c.center), c.r);
    }

    case 'centerOf': {
      const q = pt(ctx, p.args[0]);
      const c = obj(ctx, p.args[1]);
      if (!q || !isCircle(c)) return null;
      return dist(q, c.center) <= TOL * SCENE;
    }

    case 'through': {
      // A line (arg 0) passes through a point (arg 1).
      const l = ln(ctx, p.args[0]);
      const q = pt(ctx, p.args[1]);
      if (!l || !q) return null;
      return Math.abs(signedDistance(l, q)) <= TOL * SCENE;
    }

    case 'equalAngle': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const [a, b, c, d, e, f] = ps as Pt[];
      const u = angleAt(a, b, c);
      const v = angleAt(d, e, f);
      if (u === null || v === null) return null;
      return eq(u, v);
    }

    case 'angle': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const [a, b, c] = ps as Pt[];
      const u = angleAt(a, b, c);
      if (u === null) return null;
      return eq(u, ((p.value ?? 90) * Math.PI) / 180);
    }

    case 'bisectsAngle': {
      // args: line, A, V, B - the line through V splitting angle AVB.
      const l = ln(ctx, p.args[0]);
      const a = pt(ctx, p.args[1]);
      const v = pt(ctx, p.args[2]);
      const b = pt(ctx, p.args[3]);
      if (!l || !a || !v || !b) return null;
      if (Math.abs(signedDistance(l, v)) > TOL * SCENE) return false;
      // Compare the angle each arm makes with the line's direction.
      const dir = { x: l.b, y: -l.a };
      const armA = angleAt(a, v, { x: v.x + dir.x, y: v.y + dir.y });
      const armB = angleAt(b, v, { x: v.x + dir.x, y: v.y + dir.y });
      if (armA === null || armB === null) return null;
      // No supplementary match here, tempting as it looks. Reversing the
      // line's recorded direction maps armA -> pi - armA *and*
      // armB -> pi - armB, so eq(armA, armB) is already invariant to it.
      // Accepting eq(armA, pi - armB) as well would admit the line square
      // to the true bisector - the external bisector - which is a wrong
      // construction that scores full marks.
      return eq(armA, armB);
    }

    case 'equilateral': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const [a, b, c] = ps as Pt[];
      // Three coincident points have three equal sides of length zero. That
      // is not a triangle, and admitting it lets any given stand in as the
      // answer to every "construct an equilateral ..." task.
      if (dist(a, b) <= TOL * SCENE) return false;
      return eq(dist(a, b), dist(b, c)) && eq(dist(b, c), dist(c, a));
    }

    case 'regular': {
      // A regular polygon on the listed vertices, in order.
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const v = ps as Pt[];
      const n = v.length;
      if (n < 3) return false;
      const side = dist(v[0], v[1]);
      // A collapsed polygon is a wrong answer, not an unjudgeable sample:
      // returning null here would make every replay get skipped and the
      // attempt pass on `not-enough-samples` grounds instead of failing.
      if (side <= TOL * SCENE) return false;
      for (let i = 0; i < n; i++) {
        if (!eq(dist(v[i], v[(i + 1) % n]), side)) return false;
        const ang = angleAt(v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
        if (ang === null) return false;
        if (!eq(ang, ((n - 2) * Math.PI) / n)) return false;
      }
      return true;
    }

    /**
     * The one quantity projection cannot change. For four collinear points
     * A, B, C, D with parameters a, b, c, d along their common line,
     *
     *     (A,B;C,D) = ((c-a)(d-b)) / ((c-b)(d-a)).
     *
     * This is how a perspective task states a *scene* measurement as a
     * condition on the *picture*: equal steps in space at 0, 1, 2 with the
     * vanishing point standing in for infinity give a cross-ratio of
     * exactly 2, whatever the viewpoint.
     */
    case 'crossRatio': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const [a, b, c, d] = ps as Pt[];
      // All four must actually be collinear, or the quantity is meaningless.
      if (!collinear3(a, b, c) || !collinear3(a, b, d)) return false;
      const ux = d.x - a.x;
      const uy = d.y - a.y;
      const len2 = ux * ux + uy * uy;
      if (len2 <= TOL) return null;
      const t = (q: Pt) => ((q.x - a.x) * ux + (q.y - a.y) * uy) / len2;
      const ta = 0;
      const tb = t(b);
      const tc = t(c);
      const td = 1;
      const den = (tc - tb) * (td - ta);
      if (Math.abs(den) <= TOL) return null;
      return eq(((tc - ta) * (td - tb)) / den, p.value ?? 1);
    }

    case 'tangent': {
      const l = ln(ctx, p.args[0]);
      const c = obj(ctx, p.args[1]);
      if (!l || !isCircle(c)) return null;
      return eq(Math.abs(signedDistance(l, c.center)), c.r);
    }

    case 'distinct': {
      const ps = p.args.map((id) => pt(ctx, id));
      if (ps.some((q) => !q)) return null;
      const list = ps as Pt[];
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          if (dist(list[i], list[j]) <= TOL * SCENE * 10) return false;
        }
      }
      return true;
    }

    case 'sameSide': {
      // args: line, P, Q - P and Q lie strictly on the same side of the line.
      const l = ln(ctx, p.args[0]);
      const a = pt(ctx, p.args[1]);
      const b = pt(ctx, p.args[2]);
      if (!l || !a || !b) return null;
      const da = signedDistance(l, a);
      const db = signedDistance(l, b);
      if (Math.abs(da) <= TOL * SCENE || Math.abs(db) <= TOL * SCENE) return null;
      return da * db > 0;
    }

    default:
      return null;
  }
}

function collinear3(a: Pt, b: Pt, c: Pt): boolean {
  const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  // Normalize by the longest side so the test is an angular one.
  const scale = Math.max(dist(a, b), dist(b, c), dist(a, c), 1);
  return Math.abs(cross) / scale <= TOL * SCENE;
}

/** Human-readable rendering of a predicate, for grader feedback. */
export function describe(p: Predicate): string {
  if (p.as) return p.as;
  const [a, b, c, d] = p.args;
  switch (p.is) {
    case 'midpoint':
      return `${a} is the midpoint of ${b}${c}`;
    case 'equalLength':
      return `${a}${b} and ${c}${d} are the same length`;
    case 'ratio':
      return `${a}${b} : ${c}${d} is ${p.value}`;
    case 'equalRatio':
      return `${a}${b} : ${c}${d} equals ${p.args[4]}${p.args[5]} : ${p.args[6]}${p.args[7]}`;
    case 'perpendicular':
      return `${a} is perpendicular to ${b}`;
    case 'parallel':
      return `${a} is parallel to ${b}`;
    case 'collinear':
      return `${p.args.join(', ')} lie on one straight line`;
    case 'concurrent':
      return `${p.args.join(', ')} all pass through one point`;
    case 'onLine':
      return `${a} lies on ${b}`;
    case 'onSegment':
      return `${a} lies on segment ${b}${c}`;
    case 'onCircle':
      return `${a} lies on circle ${b}`;
    case 'centerOf':
      return `${a} is the centre of ${b}`;
    case 'through':
      return `${a} passes through ${b}`;
    case 'equalAngle':
      return `angle ${a}${b}${c} equals angle ${d}${p.args[4]}${p.args[5]}`;
    case 'angle':
      return `angle ${a}${b}${c} is ${p.value ?? 90} degrees`;
    case 'bisectsAngle':
      return `${a} bisects angle ${b}${c}${d}`;
    case 'equilateral':
      return `${a}${b}${c} is equilateral`;
    case 'regular':
      return `${p.args.join('')} is a regular polygon`;
    case 'tangent':
      return `${a} is tangent to ${b}`;
    case 'crossRatio':
      return `the cross-ratio (${a},${b};${c},${d}) is ${p.value}`;
    case 'distinct':
      return `${p.args.join(', ')} are distinct points`;
    case 'sameSide':
      return `${b} and ${c} lie on the same side of ${a}`;
    default:
      return p.is;
  }
}
