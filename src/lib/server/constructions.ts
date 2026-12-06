/**
 * Persistence and grading for `construction` (drafting-table) modules.
 *
 * SERVER-SIDE ONLY.
 *
 * Two deliberate reuses:
 *
 *   - **Scheduling** rides on the `game_states` / `game_attempts` tables. A
 *     construction task behaves exactly like a practice-table scenario: a
 *     set of ids per module, SM-2 state per id, module complete once every
 *     id has been solved at least once. Re-deriving a bisector a week later
 *     is precisely the practice that makes it stick, so the spaced-review
 *     queue is the right home for it, and no new table is needed.
 *
 *   - **Grading** happens here, never in the browser. The client sends the
 *     construction graph it built; the server replays it through the
 *     perturbation grader and decides. A hand-edited request cannot claim a
 *     pass, for the same reason the practice table re-derives its own
 *     verdicts from authored content.
 */

import { type GradeResult, type ConstructionTask, grade } from '$lib/geometry/grader.ts';
import { SCENE, type Step } from '$lib/geometry/kernel.ts';
import type { ConstructionTaskYaml, GameVerdict } from '$lib/types/course.js';
import { recordGameAttempt } from './games.js';

export { getGameProgress as getConstructionProgress, resetGame as resetConstruction } from './games.js';

/**
 * Narrow an authored task to the grader's shape. The YAML type keeps
 * geometry payloads as `unknown[]` so the course types do not have to
 * duplicate the geometry schema; this is the single place that crossing
 * happens.
 */
export function toGraderTask(raw: ConstructionTaskYaml): ConstructionTask {
  return {
    id: raw.id,
    title: raw.title,
    prompt: raw.prompt,
    setup: raw.setup as Step[],
    tools: raw.tools as ConstructionTask['tools'],
    par: raw.par,
    goal: raw.goal as ConstructionTask['goal'],
    hints: raw.hints,
    proof: raw.proof,
    solution: raw.solution as Step[] | undefined,
    solutionMarks: raw.solutionMarks,
    jitter: raw.jitter,
    samples: raw.samples
  };
}

/**
 * Map a grading outcome onto the scheduler's verdict vocabulary. Solving at
 * or under par earns the full interval; solving the long way round is
 * correct but comes back sooner, which is the same bargain the practice
 * table strikes for an acceptable-but-not-best line.
 */
export function verdictFor(result: GradeResult, par: number | undefined): GameVerdict {
  if (!result.passed) return 'bad';
  if (par === undefined) return 'best';
  return result.steps <= par ? 'best' : 'ok';
}

/** Grade one attempt and record it. Returns both halves for the client. */
export async function gradeAndRecord(args: {
  userId: string;
  problemId: string;
  task: ConstructionTaskYaml;
  steps: Step[];
  marks: string[];
  taskIds: string[];
  /** 'learn' when the learner had hints open; shortens the interval. */
  mode: 'learn' | 'practice';
}) {
  const task = toGraderTask(args.task);
  // A fresh perturbation set per attempt: the configurations a construction
  // is tested against must not be computable from the task id alone.
  const salt = (Math.random() * 0x100000000) >>> 0;
  const result = grade(task, args.steps, args.marks, salt);
  const verdict = verdictFor(result, task.par);

  const outcome = await recordGameAttempt({
    userId: args.userId,
    problemId: args.problemId,
    scenarioId: args.task.id,
    mode: args.mode === 'learn' ? 'learn' : 'practice',
    action: `${args.steps.length} step graph`,
    verdict,
    note: undefined,
    feedback: JSON.stringify({
      passed: result.passed,
      steps: result.steps,
      par: result.par,
      reason: result.reason,
      validSamples: result.validSamples
    }),
    scenarioIds: args.taskIds
  });

  return { result, ...outcome };
}

/** Reject obviously malformed step graphs before they reach the grader. */
/**
 * A coordinate far outside the scene is not a drawing, it is an attempt to
 * find a divide-by-almost-zero in the kernel. The board is 100 units across.
 */
const COORD_LIMIT = 100 * SCENE;

export function isStepArray(value: unknown): value is Step[] {
  if (!Array.isArray(value)) return false;
  if (value.length > 400) return false; // a drafting table cannot produce this
  const seen = new Set<string>();
  return value.every((s) => {
    if (!s || typeof s !== 'object') return false;
    const o = s as Record<string, unknown>;
    if (typeof o.id !== 'string' || o.id.length === 0 || o.id.length > 64) return false;
    // Duplicate ids make every later reference ambiguous, and the grader
    // resolves references by id.
    if (seen.has(o.id)) return false;
    seen.add(o.id);
    switch (o.kind) {
      case 'free':
        return (
          Number.isFinite(o.x) &&
          Number.isFinite(o.y) &&
          Math.abs(o.x as number) <= COORD_LIMIT &&
          Math.abs(o.y as number) <= COORD_LIMIT &&
          (o.label === undefined || (typeof o.label === 'string' && o.label.length <= 64))
        );
      case 'line':
        return (
          typeof o.a === 'string' &&
          typeof o.b === 'string' &&
          (o.span === undefined || o.span === 'line' || o.span === 'ray' || o.span === 'segment')
        );
      case 'circle':
        return typeof o.center === 'string' && typeof o.through === 'string';
      case 'compass':
        return typeof o.center === 'string' && typeof o.from === 'string' && typeof o.to === 'string';
      case 'intersect':
        return (
          Array.isArray(o.of) &&
          o.of.length === 2 &&
          o.of.every((v) => typeof v === 'string') &&
          (o.branch === undefined || o.branch === 0 || o.branch === 1)
        );
      default:
        return false;
    }
  });
}
