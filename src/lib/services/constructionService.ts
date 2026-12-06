/**
 * ConstructionService interface — drafting-table (module type `construction`)
 * progress.
 *
 * A task attempt is the unit of work: one submitted construction graph for
 * one task. Grading happens on the server, so the client sends the graph and
 * receives a verdict it had no hand in computing. Task scheduling reuses the
 * flashcard SM-2 state, so `states` in the progress payload carry the same
 * shape as deck cards — the same arrangement the practice tables use.
 */

import type { GameProgress } from '$lib/types/course.js';
import type { Step } from '$lib/geometry/kernel.ts';

/** What the grader sends back, as the learner-facing subset of `GradeResult`. */
export interface ConstructionVerdict {
  passed: boolean;
  message: string;
  /** Steps spent, by the step-economy rule: intersections are free. */
  steps: number;
  par?: number;
  /** Machine-readable failure class, for UI affordances. */
  reason?: string;
}

export interface ConstructionAttemptOutcome {
  result: ConstructionVerdict;
  progress: GameProgress;
}

export interface ConstructionService {
  getProgress(problemId: string): Promise<GameProgress>;
  attempt(
    problemId: string,
    attempt: {
      taskId: string;
      steps: Step[];
      marks: string[];
      /** Hints opened, or the reference solution revealed: both demote the
       *  scheduling grade, because both mean the learner did not get there
       *  cold. */
      assisted: boolean;
    }
  ): Promise<ConstructionAttemptOutcome | null>;
  reset(problemId: string): Promise<GameProgress | null>;
}
