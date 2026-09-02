import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { getGameProgress, resetGame } from '$lib/server/games';

/**
 * Wipe scheduling state for one practice game. The attempt log and the
 * module's completion record are left alone, mirroring the flashcards reset.
 */
export const POST: RequestHandler = async ({ locals, params }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'game') {
    error(404, 'practice game not found');
  }
  const problemId = `${params.trackSlug}/${params.problemSlug}`;
  await resetGame(locals.user!.id, problemId);
  const scenarioIds = (problem.game?.scenarios ?? []).map((s) => s.id);
  return json(await getGameProgress(locals.user!.id, problemId, scenarioIds));
};
