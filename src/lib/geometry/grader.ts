/**
 * The perturbation grader.
 *
 * The problem this solves: on a drawing canvas, "looks right" and "is right"
 * are indistinguishable. A learner can drag a point until a line passes
 * through it and call the angle bisected. Checking the final picture cannot
 * tell that apart from a real construction.
 *
 * The fix is to grade the *method*, not the picture. A construction is a
 * dependency graph, so we can re-run it from starting configurations the
 * learner never saw: jitter the givens, recompute every step, and ask
 * whether the goal still holds. A real construction survives every jitter
 * because it never depended on the particular numbers. An eyeballed one
 * falls apart on the first replay.
 *
 * This is the geometric analogue of hidden test cases, and it is what makes
 * rigour something the learner feels rather than something we assert.
 */

import {
  type Construction,
  type GeomObj,
  type Pt,
  type Step,
  type Tool,
  SCENE,
  evaluate,
  isCircle,
  isLine,
  isPoint,
  stepCost,
  toolFor
} from './kernel.ts';
import { type Predicate, describe, holds } from './predicates.ts';

// -- Task shape ----------------------------------------------------------

export interface Goal {
  /** What kind of object the learner must produce. */
  find: 'point' | 'line' | 'circle' | 'none';
  /** How many such objects. Counts above 1 must be marked by the learner. */
  count?: number;
  /**
   * Conditions on the produced object(s). `$` refers to the single witness;
   * `$1`, `$2`, ... refer to the marked witnesses when `count` > 1.
   */
  where: Predicate[];
  /** Conditions on the drawing as a whole, with no witness involved. */
  requires?: Predicate[];
}

export interface ConstructionTask {
  id: string;
  title: string;
  /** Markdown shown above the canvas. */
  prompt: string;
  /**
   * The givens, as a construction graph of their own. Only its `free` steps
   * are jittered, so a task may hand over a *structured* configuration - an
   * equilateral triangle, a circle with a marked centre - and perturbation
   * will move it around without ever breaking the structure.
   */
  setup: Step[];
  /** Tools this task permits. Omit for the full set. */
  tools?: Tool[];
  /** Step count of the intended construction, shown as a target. */
  par?: number;
  goal: Goal;
  /** Progressive nudges. The learner opens them one at a time. */
  hints?: string[];
  /** Markdown: why the construction cannot fail. Revealed after solving. */
  proof?: string;
  /** Reference construction, verified by `tools/geometry-course-check.ts`. */
  solution?: Step[];
  /** Which of the solution's step ids stand as its marked answer objects.
   *  Required only when `goal.count` exceeds 1. */
  solutionMarks?: string[];
  /** Jitter radius as a fraction of scene extent. Defaults to 0.07. */
  jitter?: number;
  /** Replays per grading run. Defaults to 24. */
  samples?: number;
}

// -- Grading -------------------------------------------------------------

export interface GradeResult {
  passed: boolean;
  /** Replays that produced a usable configuration. */
  validSamples: number;
  /** Replays attempted. */
  totalSamples: number;
  /** Which step id (if any) served as the witness on the base drawing. */
  witness?: string[];
  /** Steps the learner spent, by the step-economy rule. */
  steps: number;
  par?: number;
  /** Why it failed, in the learner's language. */
  message: string;
  /** Machine-readable failure class, for UI affordances. */
  reason?:
    | 'no-witness'
    | 'unstable'
    | 'illegal-tool'
    | 'degenerate'
    | 'not-enough-samples'
    | 'unmarked'
    | 'malformed';
}

const DEFAULT_JITTER = 0.07;
const DEFAULT_SAMPLES = 24;
/** A construction that survives fewer usable replays than this is not judged. */
const MIN_VALID = 8;
/** Ceiling on candidate answers searched when the learner marked nothing. */
const MAX_WITNESSES = 24;

/** Deterministic PRNG so a given task grades identically everywhere. */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function freeIds(steps: Step[]): string[] {
  return steps.filter((s) => s.kind === 'free').map((s) => s.id);
}

/**
 * Bind `$`-placeholders in a predicate to concrete witness ids, leaving
 * every other argument untouched. Applied to `requires` as well as `where`:
 * a `requires` clause is not *supposed* to mention the witness, but leaving
 * a literal `"$"` to reach `holds()` would silently make the task
 * unpassable rather than say so.
 */
function bind(p: Predicate, witnesses: string[]): Predicate {
  return {
    ...p,
    args: p.args.map((a) => {
      if (a === '$') return witnesses[0] ?? '$';
      const m = /^\$(\d+)$/.exec(a);
      if (m) return witnesses[Number(m[1]) - 1] ?? a;
      return a;
    })
  };
}

function kindOf(o: GeomObj | undefined): 'point' | 'line' | 'circle' | null {
  if (isPoint(o)) return 'point';
  if (isLine(o)) return 'line';
  if (isCircle(o)) return 'circle';
  return null;
}

/**
 * Grade one attempt.
 *
 * `learner` is the learner's own steps, appended to the task's setup.
 * `marks` are the ids the learner explicitly designated as the answer; for
 * single-object goals we fall back to searching every object they built,
 * so simple tasks need no marking ceremony.
 *
 * `salt` chooses which set of perturbed configurations to test against. The
 * default of 0 keeps a task reproducible - the content checker relies on it -
 * but the server passes a fresh salt per attempt, so the configurations are
 * not computable in advance from the task id. Without that, the two skip
 * paths in the perturbation loop (a learner step that degenerated, and a
 * predicate that cannot be judged) are targetable: a construction can be
 * arranged to fall apart on exactly the samples where it would be wrong and
 * hold on the rest. A construction that is genuinely forced passes at every
 * salt, so honest work never notices this parameter.
 */
export function grade(
  task: ConstructionTask,
  learner: Step[],
  marks: string[] = [],
  salt = 0
): GradeResult {
  const want = task.goal.count ?? 1;
  const allowed = new Set<Tool>(task.tools ?? ['line', 'circle', 'compass', 'intersect', 'point']);
  const setupIds = new Set(task.setup.map((s) => s.id));
  const steps = stepCost(learner, setupIds);

  const base: GradeResult = {
    passed: false,
    validSamples: 0,
    totalSamples: 0,
    steps,
    par: task.par,
    message: ''
  };

  // 0. Namespace integrity. Everything below trusts that an identifier
  //    means what the task says it means, and both `learner` and `marks`
  //    arrive from the client. Two attacks close here, and both are passes
  //    with nothing constructed:
  //
  //    - A learner step reusing a setup id redefines that given, because
  //      `evaluate` is last-write-wins. Collapse A, B and your answer onto
  //      one point and `midpoint($, A, B)` is true in every replay.
  //    - A mark naming a given lets the givens satisfy the goal by
  //      themselves - `marks: ["P","P","P"]` with no steps at all.
  const seenIds = new Set<string>();
  for (const s of learner) {
    if (setupIds.has(s.id)) {
      return {
        ...base,
        message: `"${s.id}" is already the name of something you were given. Your own steps need new names.`,
        reason: 'malformed'
      };
    }
    if (seenIds.has(s.id)) {
      return {
        ...base,
        message: `Two of your steps are both called "${s.id}".`,
        reason: 'malformed'
      };
    }
    seenIds.add(s.id);
  }
  for (const m of marks) {
    if (!seenIds.has(m) && !setupIds.has(m)) {
      return { ...base, message: `There is nothing here called "${m}".`, reason: 'malformed' };
    }
  }
  if (new Set(marks).size !== marks.length) {
    return {
      ...base,
      message: 'You have marked the same object more than once.',
      reason: 'malformed'
    };
  }
  // A given may legitimately be one of the answers - a vertex of the
  // hexagon you were handed, say - but if *every* mark is a given then
  // nothing was constructed, and the goal is being satisfied by the setup.
  if (marks.length > 0 && marks.every((m) => setupIds.has(m))) {
    return {
      ...base,
      message: 'All of those were given to you. At least one of your answers has to be constructed.',
      reason: 'malformed'
    };
  }

  // 1. Tool legality. Checked before anything geometric so the learner gets
  //    the real reason rather than a confusing "no witness found".
  for (const s of learner) {
    const tool = toolFor(s);
    if (!allowed.has(tool)) {
      return {
        ...base,
        message: `This task does not allow the ${toolLabel(tool)}.`,
        reason: 'illegal-tool'
      };
    }
  }

  const construction: Construction = { steps: [...task.setup, ...learner] };

  // 2. The base drawing must itself be sound.
  const baseEval = evaluate(construction);
  const baseDegenerate = baseEval.degenerate.filter((id) => seenIds.has(id));
  if (baseDegenerate.length > 0) {
    return {
      ...base,
      message:
        'Some of your steps do not define anything in this position (two circles that miss each other, or two points that coincide). Fix those first.',
      reason: 'degenerate'
    };
  }

  // 3. Find candidate witnesses on the base drawing.
  let witnessSets: string[][];
  if (want > 1) {
    if (marks.length !== want) {
      return {
        ...base,
        message: `Mark exactly ${want} objects as your answer (use the Mark tool), then check again.`,
        reason: 'unmarked'
      };
    }
    witnessSets = [marks];
  } else if (marks.length === 1) {
    witnessSets = [marks];
  } else if (task.goal.find === 'none') {
    witnessSets = [[]];
  } else {
    // Search everything the learner built, newest first: the answer is
    // almost always the last thing drawn, so this usually hits immediately.
    const candidates = learner
      .map((s) => s.id)
      .filter((id) => kindOf(baseEval.objects.get(id)) === task.goal.find)
      .reverse();
    // Capped: each survivor of the cheap filter below costs a full
    //  `samples`-deep replay of the whole graph, so an unbounded candidate
    //  list is an unbounded amount of work for one request.
    witnessSets = candidates.slice(0, MAX_WITNESSES).map((id) => [id]);
    if (witnessSets.length === 0) {
      return {
        ...base,
        message: `You have not constructed a ${task.goal.find} yet.`,
        reason: 'no-witness'
      };
    }
  }

  // 4. Keep only witnesses that satisfy the goal on the base drawing. This
  //    is the cheap filter; perturbation is the expensive, decisive one.
  const viable = witnessSets.filter((w) => {
    const preds = [...task.goal.where.map((p) => bind(p, w)), ...(task.goal.requires ?? []).map((q) => bind(q, w))];
    return preds.every((p) => holds(p, { objects: baseEval.objects }) === true);
  });

  if (viable.length === 0) {
    // Report against the most promising candidate so feedback is specific.
    const probe = witnessSets[0];
    const preds = [
      ...task.goal.where.map((p) => bind(p, probe)),
      ...(task.goal.requires ?? []).map((q) => bind(q, probe))
    ];
    const failed = preds.find((p) => holds(p, { objects: baseEval.objects }) !== true);

    // A point dropped by eye can look perfect and still miss by a thousandth
    // of the drawing, so it fails here rather than under perturbation. Say
    // so, or the learner reasonably concludes the grader is being fussy.
    const eyeballed =
      task.goal.find === 'point' &&
      learner.some((s) => s.kind === 'free' && s.chosen) &&
      witnessSets.some((w) => learner.find((s) => s.id === w[0])?.kind === 'free');

    let message = failed
      ? `Not there yet — this still has to be true: ${describe(failed).replace(/\$\d?/g, 'your answer')}.`
      : 'Not there yet.';
    if (eyeballed) {
      message +=
        ' A point placed by eye will never do it, however right it looks: the answer has to be *forced* by a crossing.';
    }

    return { ...base, message, reason: 'no-witness' };
  }

  // 5. Perturbation. Every viable witness is replayed on the same jittered
  //    configurations; a witness must survive all of them.
  const jitter = (task.jitter ?? DEFAULT_JITTER) * SCENE;
  const total = task.samples ?? DEFAULT_SAMPLES;
  const free = freeIds(task.setup).concat(
    learner.filter((s) => s.kind === 'free').map((s) => s.id)
  );
  const rand = rng(hashString(task.id) ^ (salt >>> 0));

  const configs: Map<string, Pt>[] = [];
  for (let i = 0; i < total; i++) {
    const over = new Map<string, Pt>();
    for (const id of free) {
      const seed = task.setup.find((s) => s.id === id) ?? learner.find((s) => s.id === id);
      if (!seed || seed.kind !== 'free') continue;
      const ang = rand() * Math.PI * 2;
      const rad = jitter * Math.sqrt(rand()); // uniform over the disc
      over.set(id, { x: seed.x + Math.cos(ang) * rad, y: seed.y + Math.sin(ang) * rad });
    }
    configs.push(over);
  }

  for (const w of viable) {
    const preds = [...task.goal.where.map((p) => bind(p, w)), ...(task.goal.requires ?? []).map((q) => bind(q, w))];
    let valid = 0;
    let broke: Predicate | null = null;

    for (const over of configs) {
      const ev = evaluate(construction, over);
      // A replay where the learner's own steps fell apart is not evidence
      // against them - it is a configuration the construction does not
      // cover. We require the goal to be *judgeable* often enough instead.
      if (ev.degenerate.some((id) => seenIds.has(id))) continue;
      const verdicts = preds.map((p) => holds(p, { objects: ev.objects }));
      if (verdicts.some((v) => v === null)) continue;
      valid += 1;
      const bad = preds[verdicts.findIndex((v) => v === false)];
      if (bad) {
        broke = bad;
        break;
      }
    }

    if (broke) {
      return {
        ...base,
        witness: w,
        validSamples: valid,
        totalSamples: total,
        message:
          'That works in this exact position, but not in general. Moving the givens breaks it: ' +
          `${describe(broke).replace(/\$\d?/g, 'your answer')} stops being true. ` +
          'Drag a given point and watch what happens.',
        reason: 'unstable'
      };
    }

    if (valid >= MIN_VALID) {
      return {
        ...base,
        passed: true,
        witness: w,
        validSamples: valid,
        totalSamples: total,
        message:
          steps <= (task.par ?? Infinity)
            ? `Correct, and in ${steps} step${steps === 1 ? '' : 's'} - at par.`
            : `Correct, in ${steps} steps. Par is ${task.par}.`
      };
    }
  }

  return {
    ...base,
    validSamples: 0,
    totalSamples: total,
    message:
      'Your construction holds here, but it collapses as soon as the givens move, so it could not be checked. It probably relies on a circle-circle meeting that is barely there.',
    reason: 'not-enough-samples'
  };
}

function toolLabel(tool: Tool): string {
  switch (tool) {
    case 'line':
      return 'straightedge';
    case 'circle':
      return 'compass';
    case 'compass':
      return 'rigid compass';
    case 'intersect':
      return 'intersection tool';
    case 'point':
      return 'free point tool';
  }
}

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/**
 * Verify an authored reference solution. Used by the content checker so no
 * task ships whose own stated solution does not pass its own grader.
 */
export function verifyTask(task: ConstructionTask): GradeResult {
  if (!task.solution) {
    return {
      passed: false,
      validSamples: 0,
      totalSamples: 0,
      steps: 0,
      message: 'Task has no reference solution.',
      reason: 'no-witness'
    };
  }
  return grade(task, task.solution, task.solutionMarks ?? []);
}
