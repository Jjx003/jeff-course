import { fail } from '@sveltejs/kit';
import type { Actions, PageServerLoad } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { getTrackLibrarySummaries } from '$lib/server/stats';
import {
  enrollInTrack,
  getEnrolledTrackSlugs,
  getHiddenTrackSlugs,
  hideTrack,
  restoreTrack,
  unenrollFromTrack
} from '$lib/server/enrollments';

export const load: PageServerLoad = async ({ locals, url }) => {
  const userId = locals.user!.id;
  const [allTracks, enrolledSlugs, hiddenSlugs] = await Promise.all([
    localCourseRepository.getAllTracks(),
    getEnrolledTrackSlugs(userId),
    getHiddenTrackSlugs(userId)
  ]);
  const tracks = allTracks.filter((track) => !hiddenSlugs.has(track.slug));
  const hidden = allTracks.filter((track) => hiddenSlugs.has(track.slug));
  const summaries = await getTrackLibrarySummaries(userId, tracks);
  return {
    enrolledTracks: tracks.filter((track) => enrolledSlugs.has(track.slug)),
    availableTracks: tracks.filter((track) => !enrolledSlugs.has(track.slug)),
    // Per-track progress, next module and last activity (visible tracks, so paused
    // courses in the catalog can still say "Resume").
    summaries,
    hiddenCount: hidden.length,
    // Names are sent only when the learner asks for the hidden list.
    hiddenTracks:
      url.searchParams.get('hidden') === '1'
        ? hidden.map(({ slug, title }) => ({ slug, title }))
        : []
  };
};

export const actions: Actions = {
  enroll: async ({ locals, request }) => {
    const form = await request.formData();
    const trackSlug = String(form.get('trackSlug') ?? '');
    const track = trackSlug ? await localCourseRepository.getTrack(trackSlug) : null;
    if (!track) return fail(404, { message: 'Course not found.' });
    if ((await getHiddenTrackSlugs(locals.user!.id)).has(trackSlug)) {
      return fail(409, { message: 'Restore this course before enrolling.' });
    }
    await enrollInTrack(locals.user!.id, trackSlug);
    return { enrolled: trackSlug };
  },
  unenroll: async ({ locals, request }) => {
    const form = await request.formData();
    const trackSlug = String(form.get('trackSlug') ?? '');
    const track = trackSlug ? await localCourseRepository.getTrack(trackSlug) : null;
    if (!track) return fail(404, { message: 'Course not found.' });
    await unenrollFromTrack(locals.user!.id, trackSlug);
    return { unenrolled: trackSlug };
  },
  hide: async ({ locals, request }) => {
    const form = await request.formData();
    const trackSlug = String(form.get('trackSlug') ?? '');
    const track = trackSlug ? await localCourseRepository.getTrack(trackSlug) : null;
    if (!track) return fail(404, { message: 'Course not found.' });
    await hideTrack(locals.user!.id, trackSlug);
    return { hidden: trackSlug };
  },
  restore: async ({ locals, request }) => {
    const form = await request.formData();
    const trackSlug = String(form.get('trackSlug') ?? '');
    const track = trackSlug ? await localCourseRepository.getTrack(trackSlug) : null;
    if (!track) return fail(404, { message: 'Course not found.' });
    await restoreTrack(locals.user!.id, trackSlug);
    return { restored: trackSlug };
  }
};
