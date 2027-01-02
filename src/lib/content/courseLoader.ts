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

import { parseCatalog, parseFullProblem, type CourseCatalog } from './courseParser.js';
import { getCourseRoots } from './coursePackRegistry.js';
import type { Track, Problem } from '$lib/types/course.js';

/**
 * Shared metadata catalog (tracks, module metadata, module paths), used in both
 * dev and production. Walking every course folder takes seconds on slow mounts
 * such as WSL's /mnt/c, so it is built once and reused until invalidated:
 *
 * - the resolved course roots change (COURSES_DIR or enabled course packs);
 * - a browser hard reload (see hooks.server.ts) calls `invalidateCourseCatalog`;
 * - dev only: the Vite plugin bumps `__jcCourseRevision` on course file changes,
 *   and a 60 s TTL covers events the watcher misses (WSL, packs under data/).
 *
 * Production has no TTL, so no request ever pays for a periodic full rescan;
 * the catalog lives until restart, hard reload or a roots change. Lesson bodies
 * are parsed fresh on every `loadProblem`, and no learner state is cached here.
 * Cached tracks are shared between callers, so treat them as read-only.
 */
const DEV_CATALOG_TTL_MS = 60_000;
let cachedCatalog: { key: string; expiresAt: number; catalog: CourseCatalog } | null = null;

export function invalidateCourseCatalog(): void {
  cachedCatalog = null;
}

function getCatalog(): CourseCatalog {
  const dev = Boolean(import.meta.env?.DEV);
  const roots = getCourseRoots();
  const revision = dev
    ? ((globalThis as { __jcCourseRevision?: number }).__jcCourseRevision ?? 0)
    : 0;
  const key = JSON.stringify([revision, roots]);
  if (!cachedCatalog || cachedCatalog.key !== key || Date.now() >= cachedCatalog.expiresAt) {
    const catalog = parseCatalog(roots);
    const expiresAt = dev ? Date.now() + DEV_CATALOG_TTL_MS : Number.POSITIVE_INFINITY;
    cachedCatalog = { key, expiresAt, catalog };
  }
  return cachedCatalog.catalog;
}

/** Return all tracks, sorted by order. */
export function loadAllTracks(): Track[] {
  return getCatalog().tracks;
}

/** Return a single track (with ProblemMeta list) by slug, or null. */
export function loadTrack(trackSlug: string): Track | null {
  return getCatalog().entries.get(trackSlug)?.track ?? null;
}

/** Return full problem data (including markdown tabs + starter code) or null. */
export function loadProblem(trackSlug: string, problemSlug: string): Problem | null {
  const entry = getCatalog().entries.get(trackSlug);
  const modulePath = entry?.modulePaths.get(problemSlug) ?? null;
  const track = entry?.track ?? null;
  if (!modulePath || !track) return null;

  // Determine sibling problem slugs for prev/next navigation.
  const problems = track.problems;
  const idx = problems.findIndex((p) => p.slug === problemSlug);
  const prevSlug = idx > 0 ? problems[idx - 1].slug : null;
  const nextSlug = idx < problems.length - 1 ? problems[idx + 1].slug : null;

  const problem = parseFullProblem(modulePath, trackSlug, idx + 1, prevSlug, nextSlug);
  // A stale catalog can map the old slug to a module renamed in place; never
  // serve a module under a URL slug it no longer claims.
  if (!problem || problem.slug !== problemSlug) return null;
  return problem;
}
