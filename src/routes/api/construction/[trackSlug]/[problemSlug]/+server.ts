import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { getConstructionProgress } from '$lib/server/constructions';

export const GET: RequestHandler = async ({ locals, params }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'construction') {
    error(404, 'construction module not found');
  }
  const problemId = `${params.trackSlug}/${params.problemSlug}`;
  const taskIds = (problem.construction?.tasks ?? []).map((t) => t.id);
  return json(await getConstructionProgress(locals.user!.id, problemId, taskIds));
};
