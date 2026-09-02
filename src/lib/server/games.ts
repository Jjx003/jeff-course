/**
 * Persistence for `game` (practice-table) modules.
 *
 * SERVER-SIDE ONLY. Scenario scheduling reuses the flashcard SM-2 scheduler
 * (`$lib/flashcards/scheduler.ts`) with a scenario standing in for a card:
 * a decision graded `best` behaves like `good`, an acceptable line like
 * `hard`, and a losing line like `again`. A game module counts as complete
 * once every scenario has been answered with the best (or an acceptable)
 * line at least once — mastery lives in the recurring due queue, exactly
 * like decks.
 */

import { randomUUID } from 'node:crypto';
import { dbAll, dbRun, dbReady } from './db.js';
import { freshState, scheduleNext, isFlashcardGrade } from '$lib/flashcards/scheduler.js';
import type {
  FlashcardCardState,
  FlashcardGrade,
  GameAttemptOutcome,
  GameProgress,
  GameVerdict
} from '$lib/types/course.js';

interface StateRow {
  problem_id: string;
  scenario_id: string;
  reps: number;
  lapses: number;
  ease: number;
  interval_days: number;
  due_at: number;
  last_grade: string | null;
  last_reviewed_at: number | null;
  learned: boolean;
}

const STATE_COLUMNS = `problem_id, scenario_id, reps, lapses, ease, interval_days, due_at,
                       last_grade, last_reviewed_at, learned`;

function rowToState(row: StateRow): FlashcardCardState {
  return {
    cardId: row.scenario_id,
    reps: Number(row.reps),
    lapses: Number(row.lapses),
    ease: Number(row.ease),
    intervalDays: Number(row.interval_days),
    dueAt: Number(row.due_at),
    lastGrade: isFlashcardGrade(row.last_grade) ? row.last_grade : null,
    lastReviewedAt: row.last_reviewed_at === null ? null : Number(row.last_reviewed_at),
    learned: Boolean(row.learned)
  };
}

async function loadStates(userId: string, problemId: string): Promise<Map<string, FlashcardCardState>> {
  const rows = await dbAll<StateRow>(
    `SELECT ${STATE_COLUMNS} FROM game_states WHERE user_id = ? AND problem_id = ?`,
    [userId, problemId]
  );
  return new Map(rows.map((row) => [row.scenario_id, rowToState(row)]));
}

/** Map a decision verdict (plus how it was reached) onto a scheduler grade. */
export function gradeForVerdict(verdict: GameVerdict, mode: 'learn' | 'practice' | 'coach'): FlashcardGrade {
  if (verdict === 'bad') return 'again';
  if (verdict === 'ok') return 'hard';
  // A best-line decision in guided Learn mode had its hand held, so it earns
  // a shorter interval than the same decision made cold in Practice/Coach.
  return mode === 'learn' ? 'hard' : 'good';
}

export function isGameVerdict(value: unknown): value is GameVerdict {
  return value === 'best' || value === 'ok' || value === 'bad';
}

export function isGameMode(value: unknown): value is 'learn' | 'practice' | 'coach' {
  return value === 'learn' || value === 'practice' || value === 'coach';
}

export async function getGameProgress(
  userId: string,
  problemId: string,
  scenarioIds: string[],
  now: number = Date.now()
): Promise<GameProgress> {
  await dbReady;
  const stateMap = await loadStates(userId, problemId);
  const states: FlashcardCardState[] = scenarioIds.map((id) => stateMap.get(id) ?? freshState(id));

  let seen = 0;
  let learned = 0;
  let due = 0;
  let fresh = 0;
  let nextDueAt: number | null = null;

  for (const state of states) {
    if (state.lastReviewedAt === null) {
      fresh += 1;
      continue;
    }
    seen += 1;
    if (state.learned) learned += 1;
    if (state.dueAt <= now) due += 1;
    else if (nextDueAt === null || state.dueAt < nextDueAt) nextDueAt = state.dueAt;
  }

  const attemptRows = await dbAll<{ n: number }>(
    'SELECT COUNT(*) AS n FROM game_attempts WHERE user_id = ? AND problem_id = ?',
    [userId, problemId]
  );

  const completionRows = await dbAll<{ completed_at: number }>(
    'SELECT completed_at FROM reading_completions WHERE user_id = ? AND problem_id = ?',
    [userId, problemId]
  );
  const passedAt = completionRows.length > 0 ? Number(completionRows[0].completed_at) : null;

  return {
    problemId,
    totalScenarios: scenarioIds.length,
    seen,
    learned,
    due,
    fresh,
    attempts: Number(attemptRows[0]?.n ?? 0),
    nextDueAt,
    hasPassed: passedAt !== null,
    passedAt,
    states
  };
}

/**
 * Serializes writes per (user, module), mirroring the flashcards deck lock:
 * the client fires attempts without awaiting, so overlapping read-modify-write
 * cycles on the same scenario are the normal case.
 */
const gameWriteChains = new Map<string, Promise<unknown>>();

function withGameLock<T>(key: string, work: () => Promise<T>): Promise<T> {
  const previous = gameWriteChains.get(key) ?? Promise.resolve();
  const result = previous.then(work, work);
  gameWriteChains.set(
    key,
    result.catch(() => undefined).finally(() => {
      if (gameWriteChains.get(key) === chained) gameWriteChains.delete(key);
    })
  );
  const chained = gameWriteChains.get(key)!;
  return result;
}

export function recordGameAttempt(args: {
  userId: string;
  problemId: string;
  scenarioId: string;
  mode: 'learn' | 'practice' | 'coach';
  action: string;
  verdict: GameVerdict;
  note?: string;
  feedback?: string;
  scenarioIds: string[];
}): Promise<GameAttemptOutcome> {
  return withGameLock(`${args.userId}/${args.problemId}`, () => recordAttemptLocked(args));
}

async function recordAttemptLocked(args: {
  userId: string;
  problemId: string;
  scenarioId: string;
  mode: 'learn' | 'practice' | 'coach';
  action: string;
  verdict: GameVerdict;
  note?: string;
  feedback?: string;
  scenarioIds: string[];
}): Promise<GameAttemptOutcome> {
  await dbReady;
  const now = Date.now();

  const stateMap = await loadStates(args.userId, args.problemId);
  const prev = stateMap.get(args.scenarioId) ?? freshState(args.scenarioId);
  const next = scheduleNext(prev, gradeForVerdict(args.verdict, args.mode), now);

  await dbRun(
    `INSERT INTO game_states
       (user_id, problem_id, scenario_id, reps, lapses, ease, interval_days, due_at,
        last_grade, last_reviewed_at, learned)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT (user_id, problem_id, scenario_id) DO UPDATE SET
       reps = EXCLUDED.reps,
       lapses = EXCLUDED.lapses,
       ease = EXCLUDED.ease,
       interval_days = EXCLUDED.interval_days,
       due_at = EXCLUDED.due_at,
       last_grade = EXCLUDED.last_grade,
       last_reviewed_at = EXCLUDED.last_reviewed_at,
       learned = EXCLUDED.learned`,
    [
      args.userId,
      args.problemId,
      args.scenarioId,
      next.reps,
      next.lapses,
      next.ease,
      next.intervalDays,
      Math.round(next.dueAt),
      next.lastGrade,
      Math.round(next.lastReviewedAt ?? now),
      next.learned
    ]
  );

  await dbRun(
    `INSERT INTO game_attempts (id, user_id, problem_id, scenario_id, mode, action, verdict, note, feedback, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      randomUUID(),
      args.userId,
      args.problemId,
      args.scenarioId,
      args.mode,
      args.action,
      args.verdict,
      args.note ?? null,
      args.feedback ?? null,
      now
    ]
  );

  const progress = await getGameProgress(args.userId, args.problemId, args.scenarioIds, now);

  let wasNewCompletion = false;
  const firstPassDone = args.scenarioIds.length > 0 && progress.learned >= args.scenarioIds.length;
  if (firstPassDone && !progress.hasPassed) {
    await dbRun(
      `INSERT INTO reading_completions (user_id, problem_id, completed_at) VALUES (?, ?, ?)
       ON CONFLICT (user_id, problem_id) DO NOTHING`,
      [args.userId, args.problemId, now]
    );
    const inserted = await dbAll<{ completed_at: number }>(
      'SELECT completed_at FROM reading_completions WHERE user_id = ? AND problem_id = ?',
      [args.userId, args.problemId]
    );
    const completedAt = inserted.length > 0 ? Number(inserted[0].completed_at) : now;
    wasNewCompletion = completedAt === now;
    progress.hasPassed = true;
    progress.passedAt = completedAt;
  }

  return { state: next, progress, wasNewCompletion };
}

/** Wipe scheduling state for one game so the learner can start over. The
 *  attempt log and any module completion stay — the work was done. */
export async function resetGame(userId: string, problemId: string): Promise<void> {
  await dbReady;
  await dbRun('DELETE FROM game_states WHERE user_id = ? AND problem_id = ?', [userId, problemId]);
}
