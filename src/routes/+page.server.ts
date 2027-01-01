import type { PageServerLoad } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { getTrackLibrarySummaries } from '$lib/server/stats';
import { getEnrolledTrackSlugs, getHiddenTrackSlugs } from '$lib/server/enrollments';
import { loadEnrolledDecks } from '$lib/server/flashcardDecks';
import { getDueByDeck } from '$lib/server/flashcards';
import type { ModuleType } from '$lib/types/course.js';

/** Same per-sitting caps as /review, so the count here matches its button. */
const NEW_CARD_ALLOWANCE = 20;
const MAX_SESSION_CARDS = 120;

/** Module types that are standalone practice rather than linear progression. */
const PRACTICE_TYPES: ReadonlySet<ModuleType> = new Set([
  'drill',
  'game',
  'construction'
]);

export const load: PageServerLoad = async ({ locals }) => {
  const userId = locals.user!.id;
  const [allTracks, enrolledSlugs, hiddenSlugs] = await Promise.all([
    localCourseRepository.getAllTracks(),
    getEnrolledTrackSlugs(userId),
    getHiddenTrackSlugs(userId)
  ]);
  const tracks = allTracks.filter((t) => !hiddenSlugs.has(t.slug));
  const decks = loadEnrolledDecks(enrolledSlugs);
  const [summaries, deckCounts] = await Promise.all([
    getTrackLibrarySummaries(userId, tracks),
    getDueByDeck(
      userId,
      decks.map((d) => ({ problemId: d.problemId, cardIds: d.cards.map((c) => c.id) }))
    )
  ]);

  const enrolledTracks = tracks.filter((t) => enrolledSlugs.has(t.slug));

  // Enrolled tracks that still have a core module to do, most recently touched
  // first. The top one becomes the primary "continue" target.
  const inProgress = enrolledTracks
    .flatMap((track) => {
      const { next, completed, total, lastActiveAt } = summaries[track.slug];
      return next
        ? [{ slug: track.slug, title: track.title, next, completed, total, at: lastActiveAt ?? 0 }]
        : [];
    })
    .sort((a, b) => b.at - a.at || a.title.localeCompare(b.title))
    .slice(0, 4)
    .map(({ at: _at, ...row }) => row);

  // With nothing enrolled, past activity means the learner paused their
  // courses; that is neither "complete" nor "new here".
  const status: 'active' | 'complete' | 'paused' | 'new' =
    inProgress.length > 0
      ? 'active'
      : enrolledTracks.length > 0
        ? 'complete'
        : tracks.some((t) => summaries[t.slug].lastActiveAt !== null)
          ? 'paused'
          : 'new';
  const firstSteps =
    status === 'new'
      ? tracks.slice(0, 3).map(({ slug, title, description }) => ({ slug, title, description }))
      : [];

  // Practice surfaces: standalone drill/game/construction modules drawn from
  // enrolled tracks (real module links, not a catalog dump).
  const practice: {
    trackSlug: string;
    trackTitle: string;
    slug: string;
    title: string;
    type: ModuleType;
  }[] = [];
  for (const track of enrolledTracks) {
    for (const p of track.problems) {
      if (p.optional) continue;
      if (!PRACTICE_TYPES.has(p.type)) continue;
      practice.push({
        trackSlug: track.slug,
        trackTitle: track.title,
        slug: p.slug,
        title: p.title,
        type: p.type
      });
      if (practice.length >= 4) break;
    }
    if (practice.length >= 4) break;
  }

  let due = 0;
  let fresh = 0;
  for (const count of deckCounts.values()) {
    due += count.due;
    fresh += count.fresh;
  }

  return {
    status,
    resume: inProgress[0] ?? null,
    continueMore: inProgress.slice(1),
    firstSteps,
    practice,
    review: {
      due: Math.min(due, MAX_SESSION_CARDS),
      fresh: Math.min(fresh, NEW_CARD_ALLOWANCE),
      decks: decks.length
    },
    ledger: {
      courses: enrolledTracks.length,
      modulesDone: tracks.reduce((sum, t) => sum + summaries[t.slug].completed, 0)
    }
  };
};
