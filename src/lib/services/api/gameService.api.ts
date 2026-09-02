/**
 * ApiGameService
 *
 * Fetch-backed practice-game state. Failures are non-fatal: an attempt that
 * fails to record resolves to null and the table keeps dealing, mirroring the
 * flashcard service's behavior mid-session.
 */

import type { GameAttemptOutcome, GameCoachFeedback, GameProgress } from '$lib/types/course.js';
import type { GameService } from '../gameService.js';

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

export class ApiGameService implements GameService {
  async getProgress(problemId: string): Promise<GameProgress> {
    try {
      const res = await fetch(`/api/game/${problemId}`);
      if (!res.ok) return emptyProgress(problemId);
      return (await res.json()) as GameProgress;
    } catch {
      return emptyProgress(problemId);
    }
  }

  async attempt(
    problemId: string,
    attempt: {
      scenarioId: string;
      mode: 'learn' | 'practice' | 'coach';
      action: string;
      note?: string;
      feedback?: string;
    }
  ): Promise<GameAttemptOutcome | null> {
    try {
      const res = await fetch(`/api/game/${problemId}/attempt`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(attempt)
      });
      if (!res.ok) return null;
      return (await res.json()) as GameAttemptOutcome;
    } catch {
      return null;
    }
  }

  async coach(
    problemId: string,
    ask: { scenarioId: string; action: string; note: string }
  ): Promise<GameCoachFeedback | { error: string } | null> {
    try {
      const res = await fetch(`/api/game/${problemId}/coach`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(ask)
      });
      const data = (await res.json().catch(() => null)) as
        | { feedback?: GameCoachFeedback; error?: string }
        | null;
      if (!res.ok) return { error: data?.error ?? `The coach request failed (${res.status}).` };
      return data?.feedback ?? null;
    } catch {
      return null;
    }
  }

  async reset(problemId: string): Promise<GameProgress | null> {
    try {
      const res = await fetch(`/api/game/${problemId}/reset`, { method: 'POST' });
      if (!res.ok) return null;
      return (await res.json()) as GameProgress;
    } catch {
      return null;
    }
  }
}

export const apiGameService = new ApiGameService();
