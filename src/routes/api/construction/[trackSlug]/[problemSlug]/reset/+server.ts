import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { getConstructionProgress, resetConstruction } from '$lib/server/constructions';

/**
 * Wipe scheduling state for one construction module, leaving the attempt log
 * and the module's completion record alone - same contract as the flashcard
 * and practice-table resets.
 */
export const POST: RequestHandler = async ({ locals, params }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'construction') {
    error(404, 'construction module not found');
  }
  const problemId = `${params.trackSlug}/${params.problemSlug}`;
  await resetConstruction(locals.user!.id, problemId);
  const taskIds = (problem.construction?.tasks ?? []).map((t) => t.id);
  return json(await getConstructionProgress(locals.user!.id, problemId, taskIds));
};
