/**
 * ApiConstructionService
 *
 * Fetch-backed drafting-table state. Failures are non-fatal in the same way
 * the game and flashcard services are: a call that cannot reach the server
 * resolves to null and the caller keeps the learner's drawing.
 */

import type { GameProgress } from '$lib/types/course.js';
import type { Step } from '$lib/geometry/kernel.ts';
import type {
  ConstructionAttemptOutcome,
  ConstructionService
} from '../constructionService.js';

function emptyProgress(problemId: string): GameProgress {
  return {
    problemId,
    totalScenarios: 0,
    seen: 0,
    learned: 0,
    due: 0,
    fresh: 0,
    attempts: 0,
    nextDueAt: null,
    hasPassed: false,
    passedAt: null,
    states: []
  };
}

export class ApiConstructionService implements ConstructionService {
  async getProgress(problemId: string): Promise<GameProgress> {
    try {
      const res = await fetch(`/api/construction/${problemId}`);
      if (!res.ok) return emptyProgress(problemId);
      return (await res.json()) as GameProgress;
    } catch {
      return emptyProgress(problemId);
    }
  }

  async attempt(
    problemId: string,
    attempt: { taskId: string; steps: Step[]; marks: string[]; assisted: boolean }
  ): Promise<ConstructionAttemptOutcome | null> {
    try {
      const res = await fetch(`/api/construction/${problemId}/attempt`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(attempt)
      });
      if (!res.ok) return null;
      return (await res.json()) as ConstructionAttemptOutcome;
    } catch {
      return null;
    }
  }

  async reset(problemId: string): Promise<GameProgress | null> {
    try {
      const res = await fetch(`/api/construction/${problemId}/reset`, { method: 'POST' });
      if (!res.ok) return null;
      return (await res.json()) as GameProgress;
    } catch {
      return null;
    }
  }
}

export const apiConstructionService = new ApiConstructionService();
