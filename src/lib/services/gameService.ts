/**
 * GameService interface — practice-table (module type `game`) progress.
 *
 * A scenario attempt is the unit of work: one decision on one scenario in one
 * mode. Scenario scheduling reuses the flashcard SM-2 state, so `states` in
 * the progress payload carry the same shape as deck cards.
 */

import type { GameAttemptOutcome, GameCoachFeedback, GameProgress } from '$lib/types/course.js';

export interface GameService {
  getProgress(problemId: string): Promise<GameProgress>;
  attempt(
    problemId: string,
    attempt: {
      scenarioId: string;
      mode: 'learn' | 'practice' | 'coach';
      action: string;
      note?: string;
      feedback?: string;
    }
  ): Promise<GameAttemptOutcome | null>;
  /** Ask the AI coach to grade a written decision note. Null when disabled/failed. */
  coach(
    problemId: string,
    ask: { scenarioId: string; action: string; note: string }
  ): Promise<GameCoachFeedback | { error: string } | null>;
  reset(problemId: string): Promise<GameProgress | null>;
}
