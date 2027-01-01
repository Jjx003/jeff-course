<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { applyAction, enhance } from '$app/forms';
  import { invalidateAll } from '$app/navigation';
  import { page } from '$app/state';
  import Header from '$lib/components/Header.svelte';
  import CourseCover from '$lib/components/CourseCover.svelte';
  import type { SubmitFunction } from '@sveltejs/kit';
  import type { PageData } from './$types';

  let { data }: { data: PageData } = $props();

  type TrackT = PageData['enrolledTracks'][number];
  type Summary = PageData['summaries'][string];
  type Filter = 'all' | 'active' | 'new' | 'done';
  type Sort = 'recent' | 'progress' | 'remaining' | 'title';

  const DIFFICULTY_BADGE: Record<string, string> = {
    beginner: 'badge-green',
    intermediate: 'badge-yellow',
    advanced: 'badge-red'
  };

  const TYPE_LABEL: Record<string, string> = {
    reading: 'Reading',
    coding: 'Coding',
    quiz: 'Quiz',
    test: 'Test',
    drill: 'Drill',
    flashcards: 'Flashcards',
    game: 'Practice table',
    construction: 'Construction'
  };

  const FILTERS: { id: Filter; label: string }[] = [
    { id: 'all', label: 'All' },
    { id: 'active', label: 'In progress' },
    { id: 'new', label: 'Not started' },
    { id: 'done', label: 'Finished' }
  ];

  const SORTS: { id: Sort; label: string }[] = [
    { id: 'recent', label: 'Recently studied' },
    { id: 'progress', label: 'Most progress' },
    { id: 'remaining', label: 'Least time left' },
    { id: 'title', label: 'A–Z' }
  ];

  const PREFS_KEY = 'jc-library-view';
  let filter = $state<Filter>('all');
  let sort = $state<Sort>('recent');
  let query = $state('');
  let now = $state(Date.now());
  let discoverOpen = $state(false);
  let discoverSummary = $state<HTMLElement>();
  let notice = $state('');
  let noticeTimer: ReturnType<typeof setTimeout> | undefined;

  /** Hidden titles are only sent and shown when the learner asks for them. */
  let showHidden = $derived(page.url.searchParams.get('hidden') === '1');

  function openFromHash(): void {
    if (location.hash === '#discover') discoverOpen = true;
  }

  async function openDiscover(): Promise<void> {
    discoverOpen = true;
    await tick();
    discoverSummary?.focus({ preventScroll: true });
  }

  async function closeDiscover(): Promise<void> {
    discoverOpen = false;
    await tick();
    discoverSummary?.focus({ preventScroll: true });
    discoverSummary?.scrollIntoView({ block: 'nearest' });
  }

  function announce(message: string): void {
    clearTimeout(noticeTimer);
    notice = message;
    noticeTimer = setTimeout(() => (notice = ''), 5000);
  }

  /**
   * Submit a row action in place: scroll position and the open catalog survive,
   * and keyboard focus lands on the neighbouring row instead of the page top.
   */
  function rowAction(message: string, fallbackId: string): SubmitFunction {
    let pending = false;
    return ({ formElement, submitter, cancel }) => {
      if (pending) return cancel();
      pending = true;
      const list = formElement.closest('[data-rows]');
      const buttons = () => [...(list?.querySelectorAll<HTMLElement>('[data-row-action]') ?? [])];
      const index = submitter ? buttons().indexOf(submitter) : 0;
      return async ({ result }) => {
        try {
          if (result.type === 'failure' || result.type === 'error') {
            announce('That did not work. Please try again.');
            return;
          }
          const active = document.activeElement;
          const moveFocus = !active || active === document.body || active === submitter;
          if (result.type === 'redirect') return await applyAction(result);
          // Not update(): its focus reset re-targets #discover and jumps the scroll.
          await invalidateAll();
          announce(message);
          await tick();
          if (!moveFocus) {
            if (active instanceof HTMLElement && active.isConnected) active.focus({ preventScroll: true });
            return;
          }
          const rest = list?.isConnected ? buttons() : [];
          const target =
            rest[Math.min(Math.max(index, 0), rest.length - 1)] ?? document.getElementById(fallbackId);
          target?.focus({ preventScroll: true });
        } finally {
          pending = false;
        }
      };
    };
  }

  onMount(() => {
    openFromHash();
    try {
      const saved = JSON.parse(localStorage.getItem(PREFS_KEY) ?? '{}');
      if (FILTERS.some((f) => f.id === saved.filter)) filter = saved.filter;
      if (SORTS.some((s) => s.id === saved.sort)) sort = saved.sort;
    } catch {
      /* storage unavailable; defaults are fine */
    }
    now = Date.now();
    return () => clearTimeout(noticeTimer);
  });

  function savePrefs(): void {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({ filter, sort }));
    } catch {
      /* ignore */
    }
  }

  const EMPTY: Summary = { completed: 0, total: 0, next: null, remainingMinutes: 0, lastActiveAt: null };
  function summaryOf(slug: string): Summary {
    return data.summaries[slug] ?? EMPTY;
  }

  function statusOf(s: Summary): Exclude<Filter, 'all'> {
    if (s.total > 0 && s.completed === s.total) return 'done';
    // Opening a module logs study time, so only a finished module counts as started.
    if (s.completed > 0) return 'active';
    return 'new';
  }

  function ratioOf(s: Summary): number {
    return s.total === 0 ? 0 : s.completed / s.total;
  }

  function hoursLabel(minutes: number): string {
    if (minutes < 60) return `${Math.max(1, Math.round(minutes))} min`;
    const hours = minutes / 60;
    return `${hours < 10 ? Math.round(hours * 10) / 10 : Math.round(hours)}h`;
  }

  function agoLabel(at: number | null): string {
    if (!at) return 'Not started';
    const mins = Math.max(0, (now - at) / 60000);
    if (mins < 60) return 'Just now';
    const hours = mins / 60;
    if (hours < 24) return `${Math.floor(hours)}h ago`;
    const days = Math.floor(hours / 24);
    if (days === 1) return 'Yesterday';
    if (days < 7) return `${days}d ago`;
    if (days < 60) return `${Math.floor(days / 7)}w ago`;
    return `${Math.floor(days / 30)}mo ago`;
  }

  function continueHref(track: TrackT, s: Summary): string {
    return s.next ? `/tracks/${track.slug}/problems/${s.next.slug}` : `/tracks/${track.slug}`;
  }

  /** Optional modules are counted separately so this agrees with the "x / y" a
   *  track shows once you enrol, which excludes them. */
  function moduleCountLabel(track: { problems: { optional?: boolean }[] }): string {
    const optional = track.problems.filter((p) => p.optional).length;
    const core = track.problems.length - optional;
    return optional === 0 ? `${core} modules` : `${core} modules + ${optional} optional`;
  }

  function totalMinutes(track: TrackT): number {
    return track.problems.reduce((sum, problem) => sum + problem.estimatedMinutes, 0);
  }

  function confirmPause(event: SubmitEvent, title: string): void {
    if (!confirm(`Pause ${title}? It will leave My courses, but your progress and work will be kept.`)) {
      event.preventDefault();
    }
  }

  let counts = $derived.by(() => {
    const c: Record<Filter, number> = { all: 0, active: 0, new: 0, done: 0 };
    for (const t of data.enrolledTracks) {
      c.all++;
      c[statusOf(summaryOf(t.slug))]++;
    }
    return c;
  });

  let totalRemaining = $derived(
    data.enrolledTracks.reduce((sum, t) => sum + summaryOf(t.slug).remainingMinutes, 0)
  );

  /** The most recently touched course that still has a next module. */
  let resume = $derived.by(() => {
    let best: TrackT | null = null;
    let bestAt = 0;
    for (const t of data.enrolledTracks) {
      const s = summaryOf(t.slug);
      if (s.next && s.lastActiveAt && s.lastActiveAt > bestAt) {
        best = t;
        bestAt = s.lastActiveAt;
      }
    }
    return best;
  });

  let visibleTracks = $derived.by(() => {
    const rows = data.enrolledTracks
      .map((track) => ({ track, s: summaryOf(track.slug) }))
      .filter(({ s }) => filter === 'all' || statusOf(s) === filter);
    const byTitle = (a: TrackT, b: TrackT) => a.title.localeCompare(b.title);
    rows.sort((a, b) => {
      // Finished courses sink under every sort except A–Z; they need no attention.
      if (sort !== 'title') {
        const sink = Number(statusOf(a.s) === 'done') - Number(statusOf(b.s) === 'done');
        if (sink !== 0) return sink;
      }
      switch (sort) {
        case 'recent':
          return (b.s.lastActiveAt ?? 0) - (a.s.lastActiveAt ?? 0) || byTitle(a.track, b.track);
        case 'progress':
          return ratioOf(b.s) - ratioOf(a.s) || byTitle(a.track, b.track);
        case 'remaining':
          return a.s.remainingMinutes - b.s.remainingMinutes || byTitle(a.track, b.track);
        default:
          return byTitle(a.track, b.track);
      }
    });
    return rows;
  });

  let filteredCatalog = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!q) return data.availableTracks;
    return data.availableTracks.filter((t) =>
      [t.title, t.description, ...t.tags].some((field) => field.toLowerCase().includes(q))
    );
  });
</script>

<svelte:window onhashchange={openFromHash} />

<Header crumbs={[{ label: 'Courses' }]} />

<main class="tracks-main">
  <section class="library-header">
    <div>
      <p class="kicker">Your learning</p>
      <h1 id="my-courses" tabindex="-1">My courses</h1>
      {#if data.enrolledTracks.length > 0}
        <p>
          {counts.all} enrolled · {counts.active} in progress{totalRemaining > 0
            ? ` · about ${hoursLabel(totalRemaining)} of study left`
            : ''}
        </p>
      {:else}
        <p>Keep the courses you are actively studying close at hand.</p>
      {/if}
    </div>
    <a href="#discover" class="browse-link" onclick={openDiscover}>Discover courses</a>
  </section>

  {#if data.enrolledTracks.length === 0}
    <section class="empty-state">
      <span class="empty-mark" aria-hidden="true">+</span>
      <div>
        <h2>Your course list is empty</h2>
        <p>Enroll in one course to begin. You can preview every syllabus first.</p>
      </div>
      <a href="#discover" class="btn-primary" onclick={openDiscover}>Browse courses</a>
    </section>
  {:else}
    {#if resume}
      {@const s = summaryOf(resume.slug)}
      <a class="resume-card" href={continueHref(resume, s)}>
        <span class="resume-cover" aria-hidden="true"><CourseCover slug={resume.slug} fit="contain" /></span>
        <div class="resume-copy">
          <p class="resume-kicker">Pick up where you left off · {agoLabel(s.lastActiveAt)}</p>
          <p class="resume-course">{resume.title}</p>
          <h2>{s.next?.title}</h2>
          <p class="resume-meta">
            {TYPE_LABEL[s.next?.type ?? ''] ?? s.next?.type} · {s.next?.estimatedMinutes} min
            · module {s.next?.position ?? s.completed + 1} of {s.total}
          </p>
        </div>
        <span class="resume-action">Continue <span aria-hidden="true">&rarr;</span></span>
        <div class="progress-track resume-progress"><span style="width: {ratioOf(s) * 100}%"></span></div>
      </a>
    {/if}

    <div class="toolbar">
      <div class="filters" role="tablist" aria-label="Filter courses">
        {#each FILTERS as f}
          <button
            type="button"
            role="tab"
            aria-selected={filter === f.id}
            class="filter-chip"
            class:active={filter === f.id}
            disabled={f.id !== 'all' && counts[f.id] === 0}
            onclick={() => { filter = f.id; savePrefs(); }}
          >
            {f.label} <span class="chip-count">{counts[f.id]}</span>
          </button>
        {/each}
      </div>
      <label class="sort">
        <span>Sort</span>
        <select bind:value={sort} onchange={savePrefs}>
          {#each SORTS as s}<option value={s.id}>{s.label}</option>{/each}
        </select>
      </label>
    </div>

    <section class="course-list" aria-label="Enrolled courses" data-rows>
      {#each visibleTracks as { track, s } (track.slug)}
        {@const status = statusOf(s)}
        {@const ratio = ratioOf(s)}
        <article class="course-row" class:done={status === 'done'}>
          <a href="/tracks/{track.slug}" class="row-main">
            <span class="row-cover" aria-hidden="true"><CourseCover slug={track.slug} /></span>
            <div class="row-body">
            <div class="row-title">
              <h2>{track.title}</h2>
              <span class="diff-dot {DIFFICULTY_BADGE[track.difficulty] ?? 'badge-blue'}" title={track.difficulty}>
                {track.difficulty}
              </span>
            </div>
            <p class="row-next">
              {#if status === 'done'}
                Finished · all {s.total} core modules complete
              {:else if s.next}
                <span class="next-label">{status === 'new' ? 'Start with' : 'Next'}</span>
                {s.next.title}
              {/if}
            </p>
            <div class="row-progress">
              <div class="progress-track"><span style="width: {ratio * 100}%"></span></div>
              <span class="row-count">{s.completed}/{s.total}</span>
            </div>
            </div>
          </a>
          <div class="row-side">
            <span class="row-when">{agoLabel(s.lastActiveAt)}</span>
            <span class="row-left">
              {status === 'done' ? hoursLabel(totalMinutes(track)) + ' total' : hoursLabel(s.remainingMinutes) + ' left'}
            </span>
          </div>
          <div class="row-actions">
            <a href={continueHref(track, s)} class="row-go" class:quiet={status === 'done'}>
              {status === 'done' ? 'Review' : status === 'new' ? 'Start' : 'Continue'}
            </a>
            <div class="row-quiet">
              <form method="POST" action="?/unenroll" onsubmit={(event) => confirmPause(event, track.title)}>
                <input type="hidden" name="trackSlug" value={track.slug} />
                <button class="quiet-button" type="submit" aria-label="Pause {track.title}" title="Move to Discover, keep progress">
                  Pause
                </button>
              </form>
              <form method="POST" action="?/hide" use:enhance={rowAction('Course hidden. Your progress is kept.', 'my-courses')}>
                <input type="hidden" name="trackSlug" value={track.slug} />
                <button class="quiet-button" type="submit" data-row-action aria-label="Hide {track.title}" title="Take off this page, keep progress">
                  Hide
                </button>
              </form>
            </div>
          </div>
        </article>
      {:else}
        <p class="catalog-empty list-empty">No courses match this filter.</p>
      {/each}
    </section>
    <p class="quiet-note">
      Pause moves a course to Discover. Hide takes it out of My courses and Discover. Both keep your progress.
    </p>
  {/if}

  <details class="discover" id="discover" bind:open={discoverOpen}>
    <summary class="discover-heading" id="discover-summary" bind:this={discoverSummary}>
      <h2>Discover</h2>
      <span class="discover-count">{data.availableTracks.length} available</span>
      <span class="discover-toggle" aria-hidden="true">{discoverOpen ? 'Close' : 'Browse'}</span>
    </summary>

    {#if data.availableTracks.length === 0}
      <p class="catalog-empty">Nothing else to discover right now.</p>
    {:else}
      <p class="quiet-note catalog-note">Hide takes a course off this list. Any progress is kept.</p>
      {#if data.availableTracks.length > 5}
        <input
          class="catalog-search"
          type="search"
          placeholder="Search by title, topic or tag"
          aria-label="Search the catalog"
          bind:value={query}
        />
      {/if}
      <div class="catalog-list" data-rows>
        {#each filteredCatalog as track (track.slug)}
          <article class="catalog-row">
            <a href="/tracks/{track.slug}" class="catalog-copy">
              <span class="catalog-cover" aria-hidden="true"><CourseCover slug={track.slug} /></span>
              <div class="catalog-body">
              <div class="catalog-title">
                <h3>{track.title}</h3>
                <span class="badge {DIFFICULTY_BADGE[track.difficulty] ?? 'badge-blue'}">{track.difficulty}</span>
              </div>
              <p>{track.description}</p>
              <div class="catalog-meta">
                <span>{moduleCountLabel(track)}</span>
                <span>{hoursLabel(totalMinutes(track))}</span>
                {#each track.tags.slice(0, 2) as tag}<span>{tag}</span>{/each}
              </div>
              </div>
            </a>
            <div class="catalog-actions">
              <form method="POST" action="?/enroll">
                <input type="hidden" name="trackSlug" value={track.slug} />
                <button class="enroll-button" type="submit">
                  {summaryOf(track.slug).completed > 0 ? 'Resume' : 'Enroll'}
                </button>
              </form>
              <form method="POST" action="?/hide" use:enhance={rowAction('Course hidden. Your progress is kept.', 'discover-summary')}>
                <input type="hidden" name="trackSlug" value={track.slug} />
                <button class="quiet-button" type="submit" data-row-action aria-label="Hide {track.title}" title="Take off this page, keep progress">
                  Hide
                </button>
              </form>
            </div>
          </article>
        {:else}
          <p class="catalog-empty list-empty">Nothing in the catalog matches “{query}”.</p>
        {/each}
      </div>
      <button class="quiet-button discover-close" type="button" onclick={closeDiscover}>Close Discover</button>
    {/if}
  </details>

  {#if showHidden}
    <section class="hidden-courses" aria-labelledby="hidden-heading">
      <div class="hidden-heading">
        <h2 id="hidden-heading">Hidden courses</h2>
        <a id="hidden-close" class="quiet-link" href="/tracks" data-sveltekit-noscroll>Close</a>
      </div>
      {#if data.hiddenTracks.length > 0}
        <p class="quiet-note">Restoring puts a course back in Discover. It does not enroll you.</p>
        <ul data-rows>
          {#each data.hiddenTracks as track (track.slug)}
            <li>
              <span>{track.title}</span>
              <form method="POST" action="?/restore&hidden=1" use:enhance={rowAction('Course moved back to Discover.', 'hidden-close')}>
                <input type="hidden" name="trackSlug" value={track.slug} />
                <button class="quiet-button" type="submit" data-row-action aria-label="Restore {track.title} to Discover">
                  Restore
                </button>
              </form>
            </li>
          {/each}
        </ul>
      {:else}
        <p class="quiet-note">No hidden courses.</p>
      {/if}
    </section>
  {:else if data.hiddenCount > 0}
    <!-- No preloading: hidden titles are fetched only on an actual click. -->
    <p class="hidden-link">
      <a class="quiet-link" href="/tracks?hidden=1" data-sveltekit-noscroll data-sveltekit-preload-data="false">
        Show hidden courses ({data.hiddenCount})
      </a>
    </p>
  {/if}
</main>

<div class="notice" class:visible={notice !== ''} role="status">{notice}</div>

<style>
  .tracks-main { flex: 1; width: 100%; max-width: 1080px; margin: 0 auto; padding: 3rem 1.5rem 5rem; overflow-y: auto; }
  .library-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 1.5rem; }
  .library-header { margin-bottom: 1.6rem; }
  .kicker { margin: 0 0 0.45rem; color: rgb(var(--jc-blue-400)); font-size: 0.68rem; font-weight: 750; letter-spacing: 0.1em; text-transform: uppercase; }
  h1, .discover-heading h2 { margin: 0; color: rgb(var(--jc-slate-50)); letter-spacing: -0.02em; font-family: Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Times New Roman', serif; font-weight: 600; }
  h1 { font-size: clamp(2rem, 4vw, 2.85rem); }
  .library-header p:last-child { margin: 0.6rem 0 0; color: rgb(var(--jc-slate-400)); font-size: 0.9rem; }
  .browse-link { padding: 0.55rem 0.8rem; border: 1px solid rgb(var(--jc-slate-700)); border-radius: 8px; color: rgb(var(--jc-slate-300)); font-size: 0.78rem; font-weight: 650; text-decoration: none; white-space: nowrap; }
  .empty-state { display: flex; align-items: center; gap: 1rem; padding: 1.4rem; border: 1px dashed rgb(var(--jc-slate-700)); border-radius: 13px; background: rgb(var(--jc-panel) / 0.65); }
  .empty-mark { display: grid; width: 42px; height: 42px; flex-shrink: 0; place-items: center; border-radius: 10px; background: rgb(var(--jc-blue-500) / 0.12); color: rgb(var(--jc-blue-400)); font-size: 1.35rem; }
  .empty-state div { flex: 1; }
  .empty-state h2 { margin: 0 0 0.25rem; color: rgb(var(--jc-slate-200)); font-size: 1rem; }
  .empty-state p { margin: 0; color: rgb(var(--jc-slate-500)); font-size: 0.8rem; }

  .progress-track { height: 4px; overflow: hidden; border-radius: 999px; background: rgb(var(--jc-slate-800)); }
  .progress-track span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, rgb(var(--jc-blue-600)), rgb(var(--jc-blue-400))); }

  /* Resume hero */
  .resume-card { position: relative; display: flex; align-items: center; gap: 1.5rem; margin-bottom: 1.75rem; padding: 1.3rem 1.4rem 1.6rem; overflow: hidden; border: 1px solid rgb(var(--jc-blue-400) / 0.35); border-radius: 13px; background: linear-gradient(135deg, rgb(var(--jc-blue-500) / 0.1), rgb(var(--jc-panel) / 0.85) 60%); color: inherit; text-decoration: none; transition: 150ms ease; }
  .resume-card:hover { border-color: rgb(var(--jc-blue-400) / 0.7); }
  .resume-cover { flex-shrink: 0; width: 180px; align-self: stretch; overflow: hidden; border-radius: 10px; border: 1px solid rgb(var(--jc-slate-700) / 0.5); }
  .resume-copy { min-width: 0; flex: 1; }
  .resume-kicker { margin: 0 0 0.6rem; color: rgb(var(--jc-blue-400)); font-size: 0.68rem; font-weight: 750; letter-spacing: 0.08em; text-transform: uppercase; }
  .resume-course { margin: 0; color: rgb(var(--jc-slate-400)); font-size: 0.8rem; }
  .resume-card h2 { margin: 0.2rem 0 0.35rem; color: rgb(var(--jc-slate-50)); font-size: 1.3rem; letter-spacing: -0.01em; font-family: Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Times New Roman', serif; font-weight: 600; }
  .resume-meta { margin: 0; color: rgb(var(--jc-slate-500)); font-size: 0.75rem; }
  .resume-action { flex-shrink: 0; padding: 0.6rem 1rem; border-radius: 9px; background: rgb(var(--jc-blue-500)); color: rgb(var(--jc-bg0)); font-size: 0.85rem; font-weight: 750; }
  .resume-progress { position: absolute; right: 0; bottom: 0; left: 0; height: 3px; border-radius: 0; background: rgb(var(--jc-slate-800) / 0.6); }

  /* Toolbar */
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin-bottom: 0.75rem; }
  .filters { display: flex; flex-wrap: wrap; gap: 0.4rem; }
  .filter-chip { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.38rem 0.7rem; border: 1px solid rgb(var(--jc-slate-700) / 0.7); border-radius: 999px; background: transparent; color: rgb(var(--jc-slate-400)); font-size: 0.76rem; font-weight: 600; cursor: pointer; }
  .filter-chip:hover:not(:disabled) { color: rgb(var(--jc-slate-200)); border-color: rgb(var(--jc-slate-600)); }
  .filter-chip.active { border-color: rgb(var(--jc-blue-400) / 0.6); background: rgb(var(--jc-blue-500) / 0.12); color: rgb(var(--jc-blue-200)); }
  .filter-chip:disabled { opacity: 0.4; cursor: default; }
  .chip-count { color: rgb(var(--jc-slate-500)); font-variant-numeric: tabular-nums; }
  .filter-chip.active .chip-count { color: rgb(var(--jc-blue-300)); }
  .sort { display: flex; align-items: center; gap: 0.45rem; color: rgb(var(--jc-slate-500)); font-size: 0.74rem; }
  .sort select { padding: 0.35rem 0.5rem; border: 1px solid rgb(var(--jc-slate-700) / 0.7); border-radius: 8px; background: rgb(var(--jc-panel)); color: rgb(var(--jc-slate-200)); font: inherit; font-size: 0.76rem; }

  /* Enrolled list */
  .course-list { overflow: hidden; border: 1px solid rgb(var(--jc-slate-700) / 0.58); border-radius: 13px; background: rgb(var(--jc-panel) / 0.7); }
  .course-row { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; gap: 1.25rem; padding: 0.95rem 1.15rem; border-bottom: 1px solid rgb(var(--jc-slate-700) / 0.42); transition: background 120ms ease; }
  .course-row:last-child { border-bottom: 0; }
  .course-row:hover { background: rgb(var(--jc-bg6) / 0.6); }
  .course-row.done { opacity: 0.72; }
  .row-main { display: flex; align-items: center; gap: 1rem; min-width: 0; color: inherit; text-decoration: none; }
  .row-cover { flex-shrink: 0; width: 68px; height: 50px; overflow: hidden; border-radius: 8px; border: 1px solid rgb(var(--jc-slate-700) / 0.55); }
  .row-body { flex: 1; min-width: 0; }
  .row-title { display: flex; align-items: center; gap: 0.6rem; min-width: 0; }
  .row-title h2 { overflow: hidden; margin: 0; color: rgb(var(--jc-slate-100)); font-size: 0.95rem; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
  .diff-dot { flex-shrink: 0; padding: 0.05rem 0.45rem; border-radius: 999px; font-size: 0.62rem; }
  .row-next { overflow: hidden; margin: 0.25rem 0 0.55rem; color: rgb(var(--jc-slate-400)); font-size: 0.78rem; text-overflow: ellipsis; white-space: nowrap; }
  .next-label { margin-right: 0.35rem; color: rgb(var(--jc-slate-500)); font-size: 0.66rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
  .row-progress { display: flex; align-items: center; gap: 0.6rem; max-width: 420px; }
  .row-progress .progress-track { flex: 1; }
  .row-count { color: rgb(var(--jc-slate-500)); font-size: 0.7rem; font-variant-numeric: tabular-nums; }
  .row-side { display: flex; flex-direction: column; align-items: flex-end; gap: 0.2rem; min-width: 88px; color: rgb(var(--jc-slate-500)); font-size: 0.72rem; white-space: nowrap; }
  .row-when { color: rgb(var(--jc-slate-300)); }
  .row-actions { display: flex; flex-direction: column; align-items: flex-end; gap: 0.15rem; }
  .row-actions form { display: flex; }
  .row-go { min-width: 78px; padding: 0.45rem 0.75rem; border: 1px solid rgb(var(--jc-blue-400) / 0.42); border-radius: 8px; background: rgb(var(--jc-blue-600) / 0.1); color: rgb(var(--jc-blue-200)); font-size: 0.76rem; font-weight: 750; text-align: center; text-decoration: none; }
  .row-go:hover { background: rgb(var(--jc-blue-600)); color: white; }
  .row-go.quiet { border-color: rgb(var(--jc-slate-700)); background: transparent; color: rgb(var(--jc-slate-300)); }
  .row-quiet { display: flex; gap: 0.35rem; }
  .quiet-button { padding: 0.3rem 0.35rem; border: 0; border-radius: 6px; background: transparent; color: rgb(var(--jc-slate-500)); font-size: 0.72rem; cursor: pointer; }
  .quiet-button:hover, .quiet-button:focus-visible { color: rgb(var(--jc-slate-200)); text-decoration: underline; }
  .quiet-note { margin: 0.7rem 0 0; color: rgb(var(--jc-slate-500)); font-size: 0.74rem; }
  .quiet-link { color: rgb(var(--jc-slate-500)); font-size: 0.76rem; text-decoration: none; }
  .quiet-link:hover, .quiet-link:focus-visible { color: rgb(var(--jc-slate-200)); text-decoration: underline; }
  h1:focus { outline: none; }
  .list-empty { margin: 0; padding: 1.2rem; }

  /* Catalog */
  .discover { margin-top: 2.5rem; border-top: 1px solid rgb(var(--jc-slate-700) / 0.48); }
  /* Sticky so the catalog can be closed from anywhere in a long list. */
  .discover-heading { position: sticky; z-index: 2; top: 0; display: flex; align-items: center; gap: 0.8rem; padding: 0.9rem 0; background: rgb(var(--jc-bg0)); cursor: pointer; list-style: none; }
  .discover-heading::-webkit-details-marker { display: none; }
  .discover-heading h2 { font-size: 1.3rem; }
  .discover-count { color: rgb(var(--jc-slate-500)); font-size: 0.75rem; }
  .discover-toggle { margin-left: auto; padding: 0.4rem 0.75rem; border: 1px solid rgb(var(--jc-slate-700)); border-radius: 8px; color: rgb(var(--jc-slate-300)); font-size: 0.76rem; font-weight: 650; }
  .discover-heading:hover .discover-toggle { border-color: rgb(var(--jc-slate-500)); color: rgb(var(--jc-slate-100)); }
  .discover-close { margin-top: 0.75rem; }
  .catalog-note { margin: 0 0 0.75rem; }
  .catalog-search { width: 100%; margin-bottom: 0.75rem; padding: 0.55rem 0.8rem; border: 1px solid rgb(var(--jc-slate-700) / 0.7); border-radius: 9px; background: rgb(var(--jc-panel) / 0.7); color: rgb(var(--jc-slate-100)); font-size: 0.82rem; }
  .catalog-search:focus { outline: none; border-color: rgb(var(--jc-blue-400) / 0.6); }
  .catalog-list { overflow: hidden; border: 1px solid rgb(var(--jc-slate-700) / 0.58); border-radius: 13px; background: rgb(var(--jc-panel) / 0.55); }
  .catalog-row { display: flex; align-items: center; gap: 1.25rem; padding: 1.05rem 1.15rem; border-bottom: 1px solid rgb(var(--jc-slate-700) / 0.42); }
  .catalog-row:last-child { border-bottom: 0; }
  .catalog-copy { display: flex; align-items: center; gap: 1rem; min-width: 0; flex: 1; color: inherit; text-decoration: none; }
  .catalog-cover { flex-shrink: 0; width: 84px; height: 62px; overflow: hidden; border-radius: 9px; border: 1px solid rgb(var(--jc-slate-700) / 0.55); }
  .catalog-body { flex: 1; min-width: 0; }
  .catalog-title { display: flex; align-items: center; gap: 0.65rem; }
  .catalog-title h3 { margin: 0; color: rgb(var(--jc-slate-200)); font-size: 0.9rem; }
  .catalog-body > p { overflow: hidden; margin: 0.3rem 0 0.55rem; color: rgb(var(--jc-slate-400)); font-size: 0.76rem; text-overflow: ellipsis; white-space: nowrap; }
  .catalog-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 0.25rem 0.65rem; color: rgb(var(--jc-slate-500)); font-size: 0.72rem; }
  .catalog-meta span + span::before { content: '/'; margin-right: 0.65rem; color: rgb(var(--jc-slate-700)); }
  .catalog-actions { display: flex; flex-shrink: 0; flex-direction: column; align-items: center; gap: 0.15rem; }
  .enroll-button { min-width: 78px; padding: 0.5rem 0.75rem; border: 1px solid rgb(var(--jc-blue-400) / 0.42); border-radius: 8px; background: rgb(var(--jc-blue-600) / 0.1); color: rgb(var(--jc-blue-200)); font-size: 0.76rem; font-weight: 750; cursor: pointer; }
  .enroll-button:hover { background: rgb(var(--jc-blue-600)); color: white; }
  .catalog-empty { color: rgb(var(--jc-slate-500)); font-size: 0.85rem; }

  /* Hidden courses */
  .hidden-link { margin: 1.25rem 0 0; }
  .hidden-courses { margin-top: 1.25rem; padding-top: 1.1rem; border-top: 1px solid rgb(var(--jc-slate-700) / 0.48); }
  .hidden-heading { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; }
  .hidden-heading h2 { margin: 0; color: rgb(var(--jc-slate-300)); font-size: 0.9rem; font-weight: 650; }
  .hidden-courses ul { margin: 0.5rem 0 0; padding: 0; list-style: none; }
  .hidden-courses li { display: flex; align-items: center; justify-content: space-between; gap: 1rem; padding: 0.35rem 0; color: rgb(var(--jc-slate-400)); font-size: 0.82rem; }
  .hidden-courses li > span { min-width: 0; overflow-wrap: anywhere; }

  /* Fixed, so feedback never moves the list under the pointer. */
  .notice { position: fixed; z-index: 20; bottom: 1.25rem; left: 50%; max-width: calc(100vw - 2rem); padding: 0.55rem 0.9rem; border: 1px solid rgb(var(--jc-slate-700)); border-radius: 9px; background: rgb(var(--jc-panel)); color: rgb(var(--jc-slate-200)); font-size: 0.78rem; opacity: 0; pointer-events: none; transform: translateX(-50%); }
  .notice.visible { opacity: 1; }

  @media (max-width: 720px) {
    .tracks-main { padding: 2rem 1rem 4rem; }
    .library-header { align-items: flex-start; flex-direction: column; }
    .empty-state { align-items: flex-start; flex-wrap: wrap; }
    .empty-state .btn-primary { width: 100%; }
    .resume-card { align-items: stretch; flex-direction: column; gap: 1rem; }
    .resume-cover { width: 100%; height: 110px; }
    .resume-action { text-align: center; }
    .toolbar { align-items: stretch; flex-direction: column; }
    .course-row { grid-template-columns: minmax(0, 1fr) auto; gap: 0.75rem 1rem; }
    .row-side, .diff-dot { display: none; }
    .catalog-row { align-items: stretch; flex-direction: column; }
    .catalog-actions { flex-direction: row; gap: 0.75rem; }
    .catalog-actions form:first-child { flex: 1; }
    .enroll-button { width: 100%; }
    .quiet-button { padding: 0.5rem; }
    .catalog-copy { align-items: flex-start; }
    .catalog-title { flex-wrap: wrap; gap: 0.3rem 0.65rem; }
    .catalog-title h3 { min-width: 0; overflow-wrap: anywhere; }
    .catalog-body > p { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 3; line-clamp: 3; white-space: normal; }
  }
  @media (max-width: 480px) {
    /* Stack the actions under the course so titles get the full row width. */
    .course-row { grid-template-columns: minmax(0, 1fr); }
    .row-main { align-items: flex-start; gap: 0.8rem; }
    .row-cover, .catalog-cover { width: 60px; height: 44px; }
    .catalog-copy { gap: 0.8rem; }
    .row-title h2, .row-next { overflow: visible; overflow-wrap: anywhere; white-space: normal; }
    .row-actions { flex-direction: row; align-items: center; gap: 0.9rem; }
    .row-go { flex: 1; }
  }
</style>
