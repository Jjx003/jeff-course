import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { gradeAndRecord, isStepArray } from '$lib/server/constructions';

/**
 * Grade one drafting-table attempt.
 *
 * The client sends the construction *graph* it built, never a verdict. The
 * server replays that graph through the perturbation grader and decides,
 * which is the same stance the practice table takes on its own verdicts: a
 * hand-edited request can submit any construction it likes, and gets the
 * answer that construction actually deserves.
 */
export const POST: RequestHandler = async ({ locals, params, request }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'construction') {
    error(404, 'construction module not found');
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'invalid JSON body' }, { status: 400 });
  }

  const o = (body ?? {}) as Record<string, unknown>;
  if (typeof o.taskId !== 'string' || !isStepArray(o.steps)) {
    return json({ error: 'expected { taskId, steps, marks? }' }, { status: 400 });
  }

  const tasks = problem.construction?.tasks ?? [];
  const task = tasks.find((t) => t.id === o.taskId);
  if (!task) {
    return json({ error: `unknown task "${o.taskId}"` }, { status: 400 });
  }

  const marks = Array.isArray(o.marks) ? o.marks.filter((m): m is string => typeof m === 'string') : [];

  const outcome = await gradeAndRecord({
    userId: locals.user!.id,
    problemId: `${params.trackSlug}/${params.problemSlug}`,
    task,
    steps: o.steps,
    marks,
    taskIds: tasks.map((t) => t.id),
    // Hints opened *or* the reference solution revealed. Both mean the
    // learner did not get there cold, and the scheduler should not hand out
    // a full interval for a construction that was copied off the overlay.
    mode: o.assisted === true ? 'learn' : 'practice'
  });

  return json(outcome);
};
