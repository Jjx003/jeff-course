import { fail } from '@sveltejs/kit';
import type { Actions, PageServerLoad } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { getTrackLibrarySummaries } from '$lib/server/stats';
import {
  enrollInTrack,
  getEnrolledTrackSlugs,
  unenrollFromTrack
} from '$lib/server/enrollments';

export const load: PageServerLoad = async ({ locals }) => {
  const tracks = await localCourseRepository.getAllTracks();
  const [summaries, enrolledSlugs] = await Promise.all([
    getTrackLibrarySummaries(locals.user!.id, tracks),
    getEnrolledTrackSlugs(locals.user!.id)
  ]);
  return {
    enrolledTracks: tracks.filter((track) => enrolledSlugs.has(track.slug)),
    availableTracks: tracks.filter((track) => !enrolledSlugs.has(track.slug)),
    // Per-track progress, next module and last activity (all tracks, so paused
    // courses in the catalog can still say "Resume").
    summaries
  };
};

export const actions: Actions = {
  enroll: async ({ locals, request }) => {
    const form = await request.formData();
    const trackSlug = String(form.get('trackSlug') ?? '');
    const track = trackSlug ? await localCourseRepository.getTrack(trackSlug) : null;
    if (!track) return fail(404, { message: 'Course not found.' });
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
  }
};
