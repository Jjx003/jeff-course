<script lang="ts">
  import Header from '$lib/components/Header.svelte';
  import InteractiveChallenge from '$lib/components/InteractiveChallenge.svelte';
  import CourseCover from '$lib/components/CourseCover.svelte';
  import { APP_TAGLINE } from '$lib/config/app.js';
  import type { PageData } from './$types';

  let { data }: { data: PageData } = $props();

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

  const TITLE = {
    active: 'Pick up where you left off',
    complete: 'Core modules complete',
    paused: 'Your courses are paused',
    new: 'First steps'
  };

  const moduleHref = (trackSlug: string, slug: string) =>
    `/tracks/${trackSlug}/problems/${slug}`;

  const resume = $derived(data.resume);
  const greeting = $derived(
    `${data.status === 'new' ? 'Welcome' : 'Welcome back'}${data.user ? `, ${data.user.name}` : ''}.`
  );
  const reviewTotal = $derived(data.review.due + data.review.fresh);
</script>

<Header />

<main class="home">
  <!-- Masthead -------------------------------------------------------------->
  <header class="masthead">
    <p class="dateline">
      <span class="dateline-mark" aria-hidden="true"></span>The Studio &middot; {APP_TAGLINE}
    </p>
    <h1>{greeting}</h1>
    <p class="lede">
      A single figure to train the eye, then the exact next step in your work.
      Everything below is drawn from your own progress — nothing staged.
    </p>
    <dl class="ledger" aria-label="Your progress at a glance">
      <div>
        <dt>Active courses</dt>
        <dd>{data.ledger.courses}</dd>
      </div>
      <div>
        <dt>Core modules done</dt>
        <dd>{data.ledger.modulesDone}</dd>
      </div>
    </dl>
  </header>

  <!-- Centerpiece: the playable challenge ----------------------------------->
  <section class="plate" aria-labelledby="plate-title">
    <div class="plate-head">
      <span class="plate-no">Figure I</span>
      <h2 id="plate-title">Today&rsquo;s exercise for the eye</h2>
    </div>
    <div class="plate-frame">
      <InteractiveChallenge />
    </div>
    <p class="plate-caption">
      A vanishing-point puzzle. Judge the construction by eye, then check it —
      the same discipline the drawing tracks ask for on paper.
    </p>
  </section>

  <!-- Shelf: continue + practice ------------------------------------------->
  <section class="shelf">
    <!-- Continue / first steps -->
    <article class="column column-continue" aria-labelledby="continue-title">
      <h2 id="continue-title" class="column-title">
        {TITLE[data.status]}
      </h2>

      {#if resume}
        <a class="resume-card" href={moduleHref(resume.slug, resume.next.slug)}>
          <span class="resume-cover" aria-hidden="true">
            <CourseCover slug={resume.slug} />
          </span>
          <span class="resume-body">
            <span class="resume-track">{resume.title}</span>
            <span class="resume-next">{resume.next.title}</span>
            <span class="resume-meta">
              <span class="tag">{TYPE_LABEL[resume.next.type] ?? resume.next.type}</span>
              <span>Module {resume.next.position} of {resume.total}</span>
              <span>&middot; ~{resume.next.estimatedMinutes} min</span>
            </span>
            <span class="resume-progress" aria-hidden="true">
              <span
                class="resume-bar"
                style={`width:${resume.total ? Math.round((resume.completed / resume.total) * 100) : 0}%`}
              ></span>
            </span>
          </span>
          <svg class="resume-go" aria-hidden="true" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 10h12M11 5l5 5-5 5" /></svg>
        </a>

        {#if data.continueMore.length}
          <ul class="mini-list">
            {#each data.continueMore as row (row.slug)}
              <li>
                <a href={moduleHref(row.slug, row.next.slug)}>
                  <span class="mini-track">{row.title}</span>
                  <span class="mini-next">{row.next.title}</span>
                </a>
              </li>
            {/each}
          </ul>
        {/if}
      {:else if data.firstSteps.length}
        <p class="column-lede">Enroll in a course to start tracking progress. A few to begin with:</p>
        <ul class="mini-list">
          {#each data.firstSteps as card (card.slug)}
            <li>
              <a href={`/tracks/${card.slug}`}>
                <span class="mini-track">{card.title}</span>
                <span class="mini-next">{card.description}</span>
              </a>
            </li>
          {/each}
        </ul>
      {:else if data.status === 'paused'}
        <p class="column-lede">Your progress is saved. Enroll again from My courses to carry on.</p>
      {:else if data.status === 'complete'}
        <p class="column-lede">Every core module in your active courses is done. Keep the habit with practice and review.</p>
      {:else}
        <p class="column-lede">No courses are installed yet.</p>
      {/if}
      <a class="column-link" href="/tracks">My courses &rarr;</a>
    </article>

    <!-- Practice & review -->
    <aside class="column column-practice" aria-labelledby="practice-title">
      <h2 id="practice-title" class="column-title">Practice &amp; review</h2>

      <a class="review-card" href="/review">
        <span class="review-count">{reviewTotal}</span>
        <span class="review-body">
          <span class="review-label">Cards for your next review</span>
          <span class="review-sub">
            {#if reviewTotal}
              {data.review.due} due &middot; {data.review.fresh} new &middot; {data.review.decks}
              {data.review.decks === 1 ? 'deck' : 'decks'}
            {:else if data.review.decks === 0}
              No flashcard decks in your active courses.
            {:else}
              You&rsquo;re all caught up.
            {/if}
          </span>
        </span>
      </a>

      {#if data.practice.length}
        <ul class="practice-list">
          {#each data.practice as item (item.trackSlug + item.slug)}
            <li>
              <a href={moduleHref(item.trackSlug, item.slug)}>
                <span class="tag">{TYPE_LABEL[item.type] ?? item.type}</span>
                <span class="practice-title">{item.title}</span>
                <span class="practice-track">{item.trackTitle}</span>
              </a>
            </li>
          {/each}
        </ul>
      {/if}

      <a class="column-link" href="/stats">See your full progress &rarr;</a>
    </aside>
  </section>
</main>

<style>
  .home {
    flex: 1;
    overflow-y: auto;
    width: min(1120px, calc(100% - 3rem));
    margin: 0 auto;
    padding: clamp(2.5rem, 5vw, 4.5rem) 0 6rem;
  }

  /* Shared serif display face for an editorial, textbook feel. */
  .masthead h1,
  .plate h2,
  .column-title {
    font-family: 'Iowan Old Style', 'Palatino Linotype', Palatino, Charter, Georgia, 'Times New Roman', serif;
    font-weight: 600;
    letter-spacing: -0.015em;
  }

  /* ── Masthead ─────────────────────────────────────────────────────────── */
  .masthead {
    max-width: 680px;
    padding-bottom: 2.5rem;
    border-bottom: 1px solid rgb(var(--jc-line2));
  }
  .dateline {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0 0 1.1rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }
  .dateline-mark {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: rgb(var(--jc-amber-400));
    box-shadow: 0 0 0 4px rgb(var(--jc-amber-400) / 0.12);
  }
  .masthead h1 {
    margin: 0;
    color: rgb(var(--jc-slate-50));
    font-size: clamp(2.1rem, 4.5vw, 3.35rem);
    line-height: 1.04;
  }
  .lede {
    max-width: 58ch;
    margin: 1rem 0 0;
    color: rgb(var(--jc-slate-400));
    font-size: clamp(1rem, 1.5vw, 1.1rem);
    line-height: 1.7;
  }
  .ledger {
    display: flex;
    flex-wrap: wrap;
    gap: 1.75rem 2.5rem;
    margin: 1.9rem 0 0;
  }
  .ledger div {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
  }
  .ledger dt {
    color: rgb(var(--jc-slate-500));
    font-size: 0.68rem;
    font-weight: 650;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }
  .ledger dd {
    margin: 0;
    color: rgb(var(--jc-slate-100));
    font-size: 1.6rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1;
  }
  /* ── Centerpiece plate ────────────────────────────────────────────────── */
  .plate {
    margin-top: clamp(2.5rem, 5vw, 3.75rem);
  }
  .plate-head {
    display: flex;
    align-items: baseline;
    gap: 1rem;
    margin-bottom: 1.1rem;
  }
  .plate-no {
    color: rgb(var(--jc-amber-400));
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }
  .plate h2 {
    margin: 0;
    color: rgb(var(--jc-slate-100));
    font-size: clamp(1.3rem, 2.6vw, 1.85rem);
  }
  .plate-frame {
    position: relative;
    overflow: hidden;
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 14px;
    background:
      radial-gradient(120% 120% at 50% 0%, rgb(var(--jc-bg4) / 0.6), rgb(var(--jc-bg2) / 0.85));
  }
  .plate-caption {
    max-width: 62ch;
    margin: 1rem 0 0;
    padding-left: 1rem;
    border-left: 2px solid rgb(var(--jc-amber-400) / 0.5);
    color: rgb(var(--jc-slate-400));
    font-size: 0.88rem;
    font-style: italic;
    line-height: 1.6;
  }

  /* ── Shelf ────────────────────────────────────────────────────────────── */
  .shelf {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: clamp(1.25rem, 3vw, 2.5rem);
    margin-top: clamp(3rem, 6vw, 4.5rem);
    padding-top: clamp(2rem, 4vw, 3rem);
    border-top: 1px solid rgb(var(--jc-line2));
  }
  .column-title {
    margin: 0 0 1.1rem;
    color: rgb(var(--jc-slate-100));
    font-size: 1.25rem;
  }
  .column-lede {
    margin: 0 0 1rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.9rem;
    line-height: 1.6;
  }
  .column-link {
    display: inline-block;
    margin-top: 1rem;
    color: rgb(var(--jc-blue-300));
    font-size: 0.82rem;
    font-weight: 600;
    text-decoration: none;
    transition: color 150ms ease;
  }
  .column-link:hover {
    color: rgb(var(--jc-blue-200));
  }

  /* Resume card */
  .resume-card {
    display: grid;
    grid-template-columns: auto 1fr auto;
    align-items: center;
    gap: 1rem;
    padding: 1.1rem;
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 12px;
    background: rgb(var(--jc-panel) / 0.8);
    text-decoration: none;
    transition: transform 150ms ease, border-color 150ms ease, background 150ms ease;
  }
  .resume-card:hover {
    transform: translateY(-2px);
    border-color: rgb(var(--jc-blue-400) / 0.5);
    background: rgb(var(--jc-bg6) / 0.9);
  }
  .resume-cover {
    display: block;
    width: 64px;
    height: 64px;
    flex-shrink: 0;
    overflow: hidden;
    border-radius: 9px;
    border: 1px solid rgb(var(--jc-line2));
  }
  .resume-body {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    min-width: 0;
  }
  .resume-track {
    color: rgb(var(--jc-slate-500));
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  .resume-next {
    color: rgb(var(--jc-slate-100));
    font-size: 1.02rem;
    font-weight: 600;
    line-height: 1.25;
  }
  .resume-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.15rem;
    color: rgb(var(--jc-slate-500));
    font-size: 0.74rem;
  }
  .resume-progress {
    display: block;
    height: 4px;
    margin-top: 0.55rem;
    border-radius: 999px;
    background: rgb(var(--jc-slate-700) / 0.6);
    overflow: hidden;
  }
  .resume-bar {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: rgb(var(--jc-blue-400));
  }
  .resume-go {
    color: rgb(var(--jc-slate-500));
    transition: transform 150ms ease, color 150ms ease;
  }
  .resume-card:hover .resume-go {
    transform: translateX(3px);
    color: rgb(var(--jc-blue-300));
  }

  .tag {
    padding: 0.08rem 0.45rem;
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 999px;
    color: rgb(var(--jc-slate-300));
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  /* Mini list (secondary continue / first steps) */
  .mini-list {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    margin: 0.85rem 0 0;
    padding: 0;
    list-style: none;
  }
  .mini-list a {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    padding: 0.7rem 0.85rem;
    border: 1px solid transparent;
    border-radius: 9px;
    text-decoration: none;
    transition: background 150ms ease, border-color 150ms ease;
  }
  .mini-list a:hover {
    border-color: rgb(var(--jc-line2));
    background: rgb(var(--jc-panel) / 0.6);
  }
  .mini-track {
    color: rgb(var(--jc-slate-500));
    font-size: 0.7rem;
    font-weight: 650;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .mini-next {
    color: rgb(var(--jc-slate-200));
    font-size: 0.88rem;
    line-height: 1.4;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 1;
    line-clamp: 1;
    -webkit-box-orient: vertical;
  }

  /* Practice & review */
  .review-card {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1.1rem;
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 12px;
    background: rgb(var(--jc-panel) / 0.8);
    text-decoration: none;
    transition: transform 150ms ease, border-color 150ms ease;
  }
  .review-card:hover {
    transform: translateY(-2px);
    border-color: rgb(var(--jc-emerald-400) / 0.5);
  }
  .review-count {
    min-width: 2.2ch;
    color: rgb(var(--jc-emerald-300));
    font-size: 2rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1;
    text-align: center;
  }
  .review-body {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }
  .review-label {
    color: rgb(var(--jc-slate-100));
    font-size: 0.95rem;
    font-weight: 600;
  }
  .review-sub {
    color: rgb(var(--jc-slate-500));
    font-size: 0.76rem;
  }
  .practice-list {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    margin: 0.85rem 0 0;
    padding: 0;
    list-style: none;
  }
  .practice-list a {
    display: grid;
    grid-template-columns: auto 1fr;
    align-items: center;
    gap: 0.6rem;
    padding: 0.65rem 0.85rem;
    border: 1px solid transparent;
    border-radius: 9px;
    text-decoration: none;
    transition: background 150ms ease, border-color 150ms ease;
  }
  .practice-list a:hover {
    border-color: rgb(var(--jc-line2));
    background: rgb(var(--jc-panel) / 0.6);
  }
  .practice-title {
    grid-column: 2;
    color: rgb(var(--jc-slate-200));
    font-size: 0.88rem;
    line-height: 1.3;
  }
  .practice-track {
    grid-column: 2;
    color: rgb(var(--jc-slate-500));
    font-size: 0.72rem;
  }

  @media (max-width: 820px) {
    .shelf {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 560px) {
    .home {
      width: min(100% - 2rem, 1120px);
    }
    .ledger {
      gap: 1.25rem 2rem;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .resume-card,
    .review-card,
    .resume-go,
    .mini-list a,
    .practice-list a,
    .column-link {
      transition: none;
    }
  }
</style>
