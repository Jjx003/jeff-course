/**
 * courseLoader.ts
 *
 * Thin facade over `courseParser.ts` that resolves visible course roots and
 * exposes the functions used by server load functions.
 *
 * Built-in courses come from `COURSES_DIR` or `<cwd>/courses`. Enabled course
 * packs from `data/course-packs.yaml` are appended after that.
 *
 * SERVER-SIDE ONLY.
 */

import {
  parseAllTracksFromRoots,
  parseCatalog,
  parseTrack,
  parseFullProblem,
  resolveModulePath,
  resolveTrackPath,
  type CourseCatalog
} from './courseParser.js';
import { getCourseRoots } from './coursePackRegistry.js';
import type { Track, Problem } from '$lib/types/course.js';

/**
 * Dev-only metadata catalog. Walking every course folder takes seconds on slow
 * mounts such as WSL's /mnt/c. The Vite dev plugin bumps `__jcCourseRevision`
 * when course files change; the TTL covers changes the watcher misses (WSL
 * events, course packs under data/). Module content is never cached.
 * Cached tracks are shared between callers, so treat them as read-only.
 */
const DEV_CATALOG_TTL_MS = 60_000;
let devCatalog: { key: string; expiresAt: number; catalog: CourseCatalog } | null = null;

export function invalidateDevCatalog(): void {
  devCatalog = null;
}

/** Return the cached catalog in dev, or null when lookups should hit disk. */
function getDevCatalog(): CourseCatalog | null {
  if (!import.meta.env?.DEV) return null;
  const roots = getCourseRoots();
  const revision = (globalThis as { __jcCourseRevision?: number }).__jcCourseRevision ?? 0;
  const key = JSON.stringify([revision, roots]);
  if (!devCatalog || devCatalog.key !== key || Date.now() >= devCatalog.expiresAt) {
    const catalog = parseCatalog(roots);
    devCatalog = { key, expiresAt: Date.now() + DEV_CATALOG_TTL_MS, catalog };
  }
  return devCatalog.catalog;
}

function findRootForTrack(trackSlug: string): string | null {
  for (const root of getCourseRoots()) {
    if (resolveTrackPath(root, trackSlug)) return root;
  }
  return null;
}

/** Return all tracks, sorted by order. */
export function loadAllTracks(): Track[] {
  return getDevCatalog()?.tracks ?? parseAllTracksFromRoots(getCourseRoots());
}

/** Return a single track (with ProblemMeta list) by slug, or null. */
export function loadTrack(trackSlug: string): Track | null {
  const catalog = getDevCatalog();
  if (catalog) return catalog.entries.get(trackSlug)?.track ?? null;

  const coursesDir = findRootForTrack(trackSlug);
  if (!coursesDir) return null;
  const trackPath = resolveTrackPath(coursesDir, trackSlug);
  if (!trackPath) return null;
  return parseTrack(trackPath);
}

/** Return full problem data (including markdown tabs + starter code) or null. */
export function loadProblem(trackSlug: string, problemSlug: string): Problem | null {
  let modulePath: string | null;
  let track: Track | null;

  const catalog = getDevCatalog();
  if (catalog) {
    const entry = catalog.entries.get(trackSlug);
    modulePath = entry?.modulePaths.get(problemSlug) ?? null;
    track = entry?.track ?? null;
  } else {
    const coursesDir = findRootForTrack(trackSlug);
    if (!coursesDir) return null;
    modulePath = resolveModulePath(coursesDir, trackSlug, problemSlug);
    if (!modulePath) return null;
    track = loadTrack(trackSlug);
  }
  if (!modulePath || !track) return null;

  // Determine sibling problem slugs for prev/next navigation.
  const problems = track.problems;
  const idx = problems.findIndex((p) => p.slug === problemSlug);
  const prevSlug = idx > 0 ? problems[idx - 1].slug : null;
  const nextSlug = idx < problems.length - 1 ? problems[idx + 1].slug : null;

  return parseFullProblem(modulePath, trackSlug, idx + 1, prevSlug, nextSlug);
}
