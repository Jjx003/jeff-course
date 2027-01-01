<script lang="ts">
  import Header from '$lib/components/Header.svelte';
  import ProgressRing from '$lib/components/ProgressRing.svelte';
  import CourseCover from '$lib/components/CourseCover.svelte';
  import type { PageData } from './$types';

  let { data }: { data: PageData } = $props();

  let track = $derived(data.track);
  let completions = $derived(data.completions);
  let enrolled = $derived(data.enrolled);

  // Build a quick lookup: problemId → completion record.
  let completionMap = $derived.by(() => {
    const m = new Map<string, (typeof completions)[number]>();
    for (const c of completions) m.set(c.problemId, c);
    return m;
  });

  // Optional modules (appendices, deep dives) sit outside the track's spine:
  // finishing the required run should read as 100%, not as 45 of 52.
  let coreProblems = $derived(track.problems.filter((problem) => !problem.optional));
  let completedCount = $derived(
    completions.filter(
      (c) => c.completed && coreProblems.some((p) => `${track.slug}/${p.slug}` === c.problemId)
    ).length
  );
  let totalCount = $derived(coreProblems.length);
  let progress = $derived(totalCount === 0 ? 0 : completedCount / totalCount);
  let nextProblem = $derived(
    coreProblems.find((problem) => !isCompleted(problem.slug)) ?? coreProblems[0] ?? null
  );
  let totalMinutes = $derived(coreProblems.reduce((sum, problem) => sum + problem.estimatedMinutes, 0));
  let moduleCounts = $derived.by(() => {
    const counts: Record<string, number> = { coding: 0, reading: 0, quiz: 0, test: 0, drill: 0 };
    for (const problem of coreProblems) counts[problem.type] = (counts[problem.type] ?? 0) + 1;
    return counts;
  });

  const DIFFICULTY_BADGE: Record<string, string> = {
    beginner:     'badge-green',
    intermediate: 'badge-yellow',
    advanced:     'badge-red'
  };

  function isCompleted(problemSlug: string): boolean {
    return completionMap.get(`${track.slug}/${problemSlug}`)?.completed ?? false;
  }

  function moduleKind(type: string): string {
    if (type === 'reading') return 'Read';
    if (type === 'quiz') return 'Quiz';
    if (type === 'test') return 'Test';
    if (type === 'drill') return 'Drill';
    if (type === 'flashcards') return 'Cards';
    if (type === 'game') return 'Table';
    if (type === 'construction') return 'Build';
    return 'Code';
  }

  function typeTone(type: string): string {
    if (type === 'reading') return 'type-reading';
    if (type === 'quiz') return 'type-quiz';
    if (type === 'test') return 'type-test';
    if (type === 'drill') return 'type-drill';
    if (type === 'flashcards') return 'type-cards';
    if (type === 'game') return 'type-game';
    if (type === 'construction') return 'type-build';
    return 'type-code';
  }
</script>

<Header
  crumbs={[
    { label: 'Tracks', href: '/tracks' },
    { label: track.title }
  ]}
/>

<main class="flex-1 overflow-y-auto px-4 sm:px-6 py-6 sm:py-10 max-w-5xl mx-auto w-full">
  <div class="track-cover-banner" aria-hidden="true">
    <CourseCover slug={track.slug} fit="contain" />
  </div>
  <section class="track-hero">
    <div class="track-header-meta">
      <div class="flex items-center gap-3 mb-2 flex-wrap">
        <h1 class="track-title text-slate-100">{track.title}</h1>
        <span class="badge {DIFFICULTY_BADGE[track.difficulty] ?? 'badge-blue'}">
          {track.difficulty}
        </span>
      </div>
      <p class="text-slate-400 text-sm leading-relaxed max-w-2xl">{track.description}</p>
      {#if track.tags.length > 0}
        <div class="flex gap-2 mt-3 flex-wrap">
          {#each track.tags as tag}
            <span class="badge badge-blue">{tag}</span>
          {/each}
        </div>
      {/if}
    </div>

    {#if totalCount > 0 && enrolled}
      <div class="track-hero-side">
        <ProgressRing
          value={progress}
          size={88}
          stroke={7}
          label="{Math.round(progress * 100)}%"
          sublabel="Progress"
        />
        {#if nextProblem}
          <a class="continue-link" href="/tracks/{track.slug}/problems/{nextProblem.slug}">
            {completedCount > 0 && completedCount < totalCount ? 'Continue' : completedCount === totalCount ? 'Review track' : 'Start track'}
          </a>
        {/if}
      </div>
    {:else if totalCount > 0}
      <div class="track-hero-side enroll-side">
        <span class="preview-label">Syllabus preview</span>
        <form method="POST" action="?/enroll">
          <button class="continue-link" type="submit">Enroll in course</button>
        </form>
        <span class="enroll-note">Add this course to My courses to begin.</span>
      </div>
    {/if}
  </section>

  {#if totalCount > 0 && enrolled}
    <section class="track-summary" aria-label="Track summary">
      <div>
        <span class="summary-value">{totalCount}</span>
        <span class="summary-label">Modules</span>
      </div>
      <div>
        <span class="summary-value">{Math.round(totalMinutes / 60 * 10) / 10}<span class="summary-unit">h</span></span>
        <span class="summary-label">Estimated time</span>
      </div>
      <div>
        <span class="summary-value">{moduleCounts.coding}</span>
        <span class="summary-label">Coding</span>
      </div>
      <div>
        <span class="summary-value">{moduleCounts.reading + moduleCounts.quiz + moduleCounts.test + moduleCounts.drill}</span>
        <span class="summary-label">Study and practice</span>
      </div>
    </section>
  {/if}

  <!-- Progress bar (linear) under the header for quick visual scan -->
  {#if totalCount > 0}
    <div class="progress-strip" aria-label="track completion">
      <div class="progress-strip-bar" style="width: {progress * 100}%"></div>
    </div>
    <div class="progress-strip-label">
      {completedCount}/{totalCount} completed
    </div>
  {/if}

  <!-- Problem list -->
  <div class="module-list mt-6">
    {#each track.problems as problem, idx}
      {@const done = isCompleted(problem.slug)}
      {#if problem.section && problem.section !== track.problems[idx - 1]?.section}
        <div class="section-divider">
          <span class="section-rule"></span>
          <span class="section-label">{problem.section}</span>
          <span class="section-rule"></span>
        </div>
      {/if}
      <svelte:element
        this={enrolled ? 'a' : 'div'}
        href={enrolled ? `/tracks/${track.slug}/problems/${problem.slug}` : undefined}
        class="module-row group"
        class:row-done={done}
        class:row-default={!done}
        class:row-locked={!enrolled}
      >
        <!-- Order number / check -->
        <span class="row-status">
          {#if done}
            <span class="check-mark" aria-label="completed">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
                <path d="M5 13l4 4L19 7" />
              </svg>
            </span>
          {:else}
            <span class="text-slate-600 text-sm font-mono">{String(idx + 1).padStart(2, '0')}</span>
          {/if}
        </span>

        <!-- Title + description -->
        <div class="module-copy">
          <div class="text-sm font-semibold truncate"
               class:text-slate-200={!done}
               class:text-slate-100={done}>
            {problem.title}
          </div>
          {#if problem.description}
            <div class="text-xs text-slate-500 mt-0.5 truncate">{problem.description}</div>
          {/if}
        </div>

        <!-- Metadata -->
        <div class="module-meta">
          {#if problem.optional}
            <span class="type-pill pill-optional">Optional</span>
          {/if}
          <span class="type-pill {typeTone(problem.type)}">{moduleKind(problem.type)}</span>
          <span class="badge {DIFFICULTY_BADGE[problem.difficulty] ?? 'badge-blue'}">
            {problem.difficulty}
          </span>
          <span class="text-xs text-slate-600">{problem.estimatedMinutes}m</span>
          {#if problem.type === 'coding'}
            {#each problem.languages as lang}
              <span class="text-xs text-slate-600 font-mono">{lang === 'cpp' ? 'C++' : 'Py'}</span>
            {/each}
          {/if}
        </div>

        <span class="text-slate-600 group-hover:text-slate-400 transition-colors">→</span>
      </svelte:element>
    {/each}
  </div>

  {#if track.problems.length === 0}
    <div class="rounded-xl border border-slate-700 bg-surface-900 p-8 text-center">
      <p class="text-slate-400">No problems in this track yet.</p>
      <p class="text-slate-500 text-sm mt-1">
        Add module directories with <code class="text-sky-400">module.yaml</code> inside
        <code class="text-sky-400">courses/{track.slug}/</code>.
      </p>
    </div>
  {/if}
</main>

<style>
  .track-cover-banner {
    position: relative;
    height: clamp(140px, 22vw, 210px);
    margin-bottom: 1.4rem;
    overflow: hidden;
    border: 1px solid rgb(var(--jc-slate-700) / 0.55);
    border-radius: 14px;
  }
  .track-cover-banner::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, transparent 40%, rgb(var(--jc-bg0) / 0.55));
    pointer-events: none;
  }
  .track-title {
    margin: 0;
    font-family: Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Times New Roman', serif;
    font-size: clamp(1.6rem, 3.4vw, 2.2rem);
    font-weight: 600;
    letter-spacing: -0.015em;
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .track-hero {
    display: flex;
    align-items: flex-start;
    gap: 1.5rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
  }
  .track-header-meta {
    flex: 1;
    min-width: 0;
  }
  .track-hero-side {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.75rem;
    flex-shrink: 0;
  }
  .enroll-side { align-items: stretch; width: 190px; }
  .enroll-side form, .enroll-side .continue-link { width: 100%; }
  .preview-label { color: rgb(var(--jc-blue-300)); font-size: 0.68rem; font-weight: 750; letter-spacing: 0.08em; text-align: center; text-transform: uppercase; }
  .enroll-note { color: rgb(var(--jc-slate-500)); font-size: 0.7rem; line-height: 1.45; text-align: center; }
  .continue-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 9rem;
    padding: 0.55rem 0.9rem;
    border: 1px solid rgb(var(--jc-blue-400) / 0.45);
    border-radius: 7px;
    background: rgb(var(--jc-blue-700));
    color: #fff;
    font-size: 0.84rem;
    font-weight: 700;
    text-decoration: none;
    transition: background 140ms ease, border-color 140ms ease;
  }
  .continue-link:hover {
    background: rgb(var(--jc-blue-600));
    border-color: rgb(var(--jc-blue-300));
  }
  .track-summary {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 1rem;
  }
  .track-summary > div {
    min-width: 0;
    padding: 0.85rem 1rem;
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 8px;
    background: rgb(var(--jc-bg4));
  }
  .summary-value {
    display: block;
    color: rgb(var(--jc-slate-50));
    font-size: 1.25rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }
  .summary-unit {
    margin-left: 0.1rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    font-weight: 700;
  }
  .summary-label {
    display: block;
    margin-top: 0.25rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }

  .progress-strip {
    height: 4px;
    background: rgb(var(--jc-bg6));
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 0.25rem;
  }
  .progress-strip-bar {
    height: 100%;
    background: linear-gradient(90deg, rgb(var(--jc-blue-600)), rgb(var(--jc-blue-400)));
    transition: width 600ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .progress-strip-label {
    font-size: 0.7rem;
    color: rgb(var(--jc-slate-500));
    font-variant-numeric: tabular-nums;
  }
  .module-list {
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }
  .module-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.15rem;
    border: 1px solid;
    border-radius: 8px;
    text-decoration: none;
    transition: border-color 150ms ease, background 150ms ease;
  }
  .row-locked { cursor: default; opacity: 0.72; }
  .row-locked:hover { border-color: rgb(var(--jc-slate-700)); background: rgb(var(--jc-bg3)); }
  .row-locked > span:last-child { display: none; }
  .row-locked::after { content: 'Enroll to unlock'; flex-shrink: 0; color: rgb(var(--jc-slate-500)); font-size: 0.68rem; font-weight: 650; }
  .module-copy {
    flex: 1;
    min-width: 0;
  }
  .module-meta {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-shrink: 0;
  }
  .type-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 3.4rem;
    padding: 0.22rem 0.5rem;
    border: 1px solid;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 750;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  /* Muted on purpose: an appendix row should read as available, not as work owed. */
  .pill-optional {
    border-color: rgb(var(--jc-slate-400) / 0.3);
    background: rgb(var(--jc-slate-400) / 0.07);
    color: rgb(var(--jc-slate-300));
  }
  .section-divider {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    margin: 1.6rem 0 0.4rem;
  }
  .section-rule {
    flex: 1;
    height: 1px;
    background: linear-gradient(to right, transparent, rgb(var(--jc-slate-400) / 0.28), transparent);
  }
  .section-label {
    font-size: 0.7rem;
    font-weight: 750;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: rgb(var(--jc-slate-400));
    white-space: nowrap;
  }
  .type-code {
    border-color: rgb(var(--jc-sky-400) / 0.3);
    background: rgb(var(--jc-sky-400) / 0.09);
    color: rgb(var(--jc-sky-300));
  }
  .type-reading {
    border-color: rgb(var(--jc-emerald-400) / 0.28);
    background: rgb(var(--jc-emerald-400) / 0.08);
    color: rgb(var(--jc-green-300));
  }
  .type-quiz {
    border-color: rgb(var(--jc-indigo-400) / 0.32);
    background: rgb(var(--jc-indigo-400) / 0.1);
    color: rgb(var(--jc-indigo-300));
  }
  .type-test {
    border-color: rgb(var(--jc-amber-400) / 0.3);
    background: rgb(var(--jc-amber-400) / 0.08);
    color: rgb(var(--jc-amber-200));
  }
  .type-drill {
    border-color: rgb(var(--jc-rose-400) / 0.32);
    background: rgb(var(--jc-rose-400) / 0.08);
    color: rgb(var(--jc-rose-300));
  }

  .type-cards {
    border-color: rgb(var(--jc-teal-400) / 0.32);
    background: rgb(var(--jc-teal-400) / 0.08);
    color: rgb(var(--jc-teal-300));
  }

  .type-game {
    border-color: rgb(var(--jc-green-400) / 0.32);
    background: rgb(var(--jc-green-400) / 0.08);
    color: rgb(var(--jc-green-300));
  }
  .type-build {
    border-color: rgb(var(--jc-sky-400) / 0.32);
    background: rgb(var(--jc-sky-400) / 0.08);
    color: rgb(var(--jc-sky-300));
  }

  /* Row variants */
  .row-default {
    border-color: rgb(var(--jc-slate-700));
    background: rgb(var(--jc-bg3));
  }
  .row-default:hover {
    border-color: rgb(var(--jc-blue-400));
    background: rgb(var(--jc-bg6));
  }
  .row-done {
    border-color: rgb(var(--jc-blue-400) / 0.25);
    background: linear-gradient(180deg, rgb(var(--jc-blue-400) / 0.05), rgb(var(--jc-bg3)));
  }
  .row-done:hover {
    border-color: rgb(var(--jc-blue-400) / 0.5);
  }

  .row-status {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 1.5rem;
    flex-shrink: 0;
  }
  .check-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 20px;
    height: 20px;
    border-radius: 999px;
    background: rgb(var(--jc-blue-400) / 0.18);
    color: rgb(var(--jc-blue-400));
  }

  @media (max-width: 760px) {
    .track-hero {
      flex-direction: column;
    }
    .track-hero-side {
      width: 100%;
      align-items: stretch;
      flex-direction: row;
      justify-content: space-between;
    }
    .enroll-side {
      flex-direction: column;
    }
    .track-summary {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .module-row {
      align-items: flex-start;
    }
    .module-meta {
      align-items: flex-end;
      flex-direction: column;
      gap: 0.35rem;
    }
  }

  @media (max-width: 560px) {
    .track-hero-side {
      align-items: center;
      flex-direction: column;
    }
    .track-summary {
      gap: 0.5rem;
    }
    .track-summary > div {
      padding: 0.7rem 0.8rem;
    }
    .section-label {
      min-width: 0;
      text-align: center;
      white-space: normal;
    }
    .section-rule {
      min-width: 1rem;
    }
    .module-row {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr);
      gap: 0.65rem 0.8rem;
    }
    /* The arrow and the locked hint would otherwise land in the number column. */
    .module-row > span:last-child {
      display: none;
    }
    .row-locked::after {
      grid-column: 2;
    }
    .module-copy > div {
      overflow-wrap: anywhere;
      white-space: normal;
    }
    .module-meta {
      grid-column: 2;
      align-items: flex-start;
      flex-direction: row;
      flex-wrap: wrap;
    }
  }
</style>
