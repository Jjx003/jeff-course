import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { isGameMode, recordGameAttempt } from '$lib/server/games';

const NOTE_CHAR_LIMIT = 8000;

export const POST: RequestHandler = async ({ locals, params, request }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'game') {
    error(404, 'practice game not found');
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'invalid JSON body' }, { status: 400 });
  }

  const o = (body ?? {}) as Record<string, unknown>;
  if (typeof o.scenarioId !== 'string' || !isGameMode(o.mode) || typeof o.action !== 'string') {
    return json({ error: 'expected { scenarioId, mode, action }' }, { status: 400 });
  }

  const scenarios = problem.game?.scenarios ?? [];
  const scenario = scenarios.find((s) => s.id === o.scenarioId);
  if (!scenario) {
    return json({ error: `unknown scenario "${o.scenarioId}"` }, { status: 400 });
  }

  // The verdict is authored content, not client opinion: re-derive it from the
  // chosen action so a hand-edited request can't mark a losing line "best".
  const option = scenario.decision?.options?.find((opt) => opt.action === o.action);
  if (!option) {
    return json({ error: `unknown action "${o.action}" for scenario "${o.scenarioId}"` }, { status: 400 });
  }

  const outcome = await recordGameAttempt({
    userId: locals.user!.id,
    problemId: `${params.trackSlug}/${params.problemSlug}`,
    scenarioId: o.scenarioId,
    mode: o.mode,
    action: o.action,
    verdict: option.verdict,
    note: typeof o.note === 'string' ? o.note.slice(0, NOTE_CHAR_LIMIT) : undefined,
    feedback: typeof o.feedback === 'string' ? o.feedback.slice(0, NOTE_CHAR_LIMIT) : undefined,
    scenarioIds: scenarios.map((s) => s.id)
  });

  return json(outcome);
};
