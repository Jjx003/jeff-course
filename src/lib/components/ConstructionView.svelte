<script lang="ts">
  /**
   * ConstructionView
   *
   * Page layout for a `construction` module: an intro board, then one
   * drafting-table task at a time, then a summary.
   *
   * Grading is a round trip on purpose. The browser owns the drawing; the
   * server owns the verdict, and replays the submitted graph on perturbed
   * givens before it answers. The learner can pre-test the same way with
   * Shake, which is the honest version of "check your work".
   */
  import { onMount } from 'svelte';
  import { browser } from '$app/environment';
  import Header from '$lib/components/Header.svelte';
  import CourseExplorer, { type ExplorerSection } from '$lib/components/CourseExplorer.svelte';
  import MarkdownRenderer from '$lib/components/MarkdownRenderer.svelte';
  import ProblemNav from '$lib/components/ProblemNav.svelte';
  import DraftingTable from '$lib/components/DraftingTable.svelte';
  import { buildQueue, formatDueIn } from '$lib/flashcards/scheduler.js';
  import { constructionService } from '$lib/services/index.js';
  import type { ConstructionVerdict } from '$lib/services/constructionService.js';
  import type { Step, Tool } from '$lib/geometry/kernel.ts';
  import type {
    ConstructionConfig,
    ConstructionTaskYaml,
    GameProgress,
    Problem,
    ProblemMeta,
    Track
  } from '$lib/types/course.js';

  interface Props {
    track: Track;
    problem: Problem;
    prevProblem: ProblemMeta | null;
    nextProblem: ProblemMeta | null;
    construction: ConstructionConfig;
    initiallyCompleted?: boolean;
    initialProgress?: GameProgress | null;
    onPassed?: (solved: number, total: number) => void;
  }

  let {
    track,
    problem,
    prevProblem,
    nextProblem,
    construction,
    initiallyCompleted = false,
    initialProgress = null,
    onPassed
  }: Props = $props();

  type Phase = 'intro' | 'working' | 'summary';

  let phase = $state<Phase>('intro');
  let progress = $state<GameProgress | null>(null);
  let isComplete = $state(false);
  let queue = $state<ConstructionTaskYaml[]>([]);
  let queueIndex = $state(0);
  let steps = $state<Step[]>([]);
  let marks = $state<string[]>([]);
  let hintsOpen = $state(0);
  let verdict = $state<ConstructionVerdict | null>(null);
  let checking = $state(false);
  let showProof = $state(false);
  let showSolution = $state(false);
  let solvedThisSession = $state(0);
  let lastSeenProblemId = $state('');
  let confirmingReset = $state(false);
  /**
   * Sticky for the current task: a learner who reveals the solution, clears
   * the board and rebuilds it from the overlay has still not solved it cold,
   * so the flag survives everything except moving on. `resetTask` clears it.
   */
  let assisted = $state(false);

  let problemId = $derived(`${track.slug}/${problem.slug}`);
  let tasks = $derived(construction.tasks ?? []);
  let current = $derived<ConstructionTaskYaml | null>(queue[queueIndex] ?? null);
  let stateMap = $derived(new Map((progress?.states ?? []).map((s) => [s.cardId, s])));
  let solvedCount = $derived(progress?.learned ?? 0);
  let pct = $derived(tasks.length === 0 ? 0 : Math.round((solvedCount / tasks.length) * 100));

  let currentTools = $derived<Tool[]>(
    (current?.tools as Tool[] | undefined) ?? ['line', 'circle', 'compass', 'intersect', 'point']
  );

  onMount(() => {
    if (!browser) return;
    progress = initialProgress;
    isComplete = initiallyCompleted;
    lastSeenProblemId = problemId;
    // Refresh from the server, as the practice tables do on mount: the page
    // payload can be stale if the same module was worked on elsewhere.
    void constructionService.getProgress(problemId).then((p) => {
      if (problemId === lastSeenProblemId) progress = p;
    });
  });

  // Navigating between two construction modules reuses this component.
  $effect(() => {
    if (!browser) return;
    if (problemId !== lastSeenProblemId) {
      lastSeenProblemId = problemId;
      phase = 'intro';
      queue = [];
      queueIndex = 0;
      solvedThisSession = 0;
      resetTask();
      progress = initialProgress;
      isComplete = initiallyCompleted;
    }
  });

  function resetTask() {
    steps = [];
    marks = [];
    hintsOpen = 0;
    verdict = null;
    showProof = false;
    showSolution = false;
    assisted = false;
  }

  function start(all = false) {
    // The scheduler is written against flashcards, but it only ever reads
    // `id`, so a task stands in for a card without any adapter.
    const asCards = tasks.map((t) => ({ id: t.id, front: t.title, back: '' }));
    const ordered = buildQueue(asCards, progress?.states ?? [], {
      newPerSession: construction.newPerSession ?? 4,
      maxPerSession: construction.maxPerSession ?? 12,
      includeAll: all
    });
    const byId = new Map(tasks.map((t) => [t.id, t]));
    queue = ordered
      .map((c) => byId.get(c.id))
      .filter((t): t is ConstructionTaskYaml => !!t);
    if (queue.length === 0) queue = tasks.slice();
    queueIndex = 0;
    solvedThisSession = 0;
    resetTask();
    phase = 'working';
  }

  async function check() {
    if (!current || checking) return;
    checking = true;
    verdict = null;
    try {
      const outcome = await constructionService.attempt(problemId, {
        taskId: current.id,
        steps,
        marks,
        assisted: assisted || hintsOpen > 0
      });
      if (!outcome) {
        verdict = {
          passed: false,
          message: 'Could not reach the grader. Your drawing is safe - try again.',
          steps: 0
        };
        return;
      }
      verdict = outcome.result;
      progress = outcome.progress;
      if (verdict.passed) {
        solvedThisSession += 1;
        showProof = true;
        if (!isComplete && outcome.progress?.hasPassed) {
          isComplete = true;
          onPassed?.(outcome.progress.learned, tasks.length);
        }
      }
    } finally {
      checking = false;
    }
  }

  function next() {
    if (queueIndex + 1 >= queue.length) {
      phase = 'summary';
      return;
    }
    queueIndex += 1;
    resetTask();
  }

  async function resetProgress() {
    confirmingReset = false;
    const fresh = await constructionService.reset(problemId);
    if (fresh) progress = fresh;
  }

  let explorerOpen = $state(true);
  let explorerSections = $derived.by<ExplorerSection[]>(() => [
    { id: 'problem', label: 'Briefing', content: problem.tabs.problem }
  ]);
</script>

<div class="cx-shell">
  <Header
    crumbs={[
      { label: 'Tracks', href: '/tracks' },
      { label: track.title, href: `/tracks/${track.slug}` },
      { label: problem.title }
    ]}
  />

  <main class="cx-main">
    <div class="cx-layout">
      <CourseExplorer
        {track}
        currentSlug={problem.slug}
        sections={explorerSections}
        activeSectionId="problem"
        bind:open={explorerOpen}
        onsection={() => (phase = 'intro')}
        onheading={() => (phase = 'intro')}
      />

      <article class="cx-article">
        <header class="cx-header">
          <div class="cx-eyebrow">
            Drafting table · {track.title} · Module {problem.order.toString().padStart(2, '0')}
          </div>
          <h1>{construction.title ?? problem.title}</h1>
          <div class="cx-meta">
            <span class="badge">{tasks.length} construction{tasks.length === 1 ? '' : 's'}</span>
            {#if (progress?.due ?? 0) > 0}
              <span class="badge due">{progress?.due} due for review</span>
            {/if}
            {#if isComplete}<span class="badge done">All solved</span>{/if}
          </div>
        </header>

        {#if phase === 'intro'}
          <section class="panel">
            <MarkdownRenderer content={problem.tabs.problem} variant="study" headingPrefix="problem" />
          </section>

          <section class="panel">
            <div class="progress-row">
              <div class="bar"><div class="fill" style="width:{pct}%"></div></div>
              <span class="pct">{solvedCount}/{tasks.length} solved</span>
            </div>
            <div class="actions">
              <button class="primary" onclick={() => start(false)}>
                {solvedCount === 0 ? 'Start' : (progress?.due ?? 0) > 0 ? 'Review what is due' : 'Practice'}
              </button>
              <button class="secondary" onclick={() => start(true)}>Work all {tasks.length}</button>
              {#if solvedCount > 0}
                {#if confirmingReset}
                  <button class="danger" onclick={resetProgress}>Confirm reset</button>
                  <button class="secondary" onclick={() => (confirmingReset = false)}>Cancel</button>
                {:else}
                  <button class="secondary" onclick={() => (confirmingReset = true)}>Reset schedule</button>
                {/if}
              {/if}
            </div>
            {#if construction.instructions}
              <p class="instructions">{construction.instructions}</p>
            {/if}
          </section>

          <section class="panel">
            <h2 class="panel-title">The constructions</h2>
            <ul class="task-list">
              {#each tasks as t (t.id)}
                {@const st = stateMap.get(t.id)}
                <li>
                  <span class="dot" class:solved={st?.learned}></span>
                  <span class="task-name">{t.title}</span>
                  {#if t.source}<span class="task-source">{t.source}</span>{/if}
                  {#if st?.learned}
                    <span class="task-due">{formatDueIn(st.dueAt)}</span>
                  {/if}
                </li>
              {/each}
            </ul>
          </section>
        {:else if phase === 'working' && current}
          <section class="panel task-panel">
            <div class="task-head">
              <div>
                <h2 class="task-title">{current.title}</h2>
                {#if current.source}<div class="task-source">{current.source}</div>{/if}
              </div>
              <div class="task-counter">{queueIndex + 1} / {queue.length}</div>
            </div>

            <div class="prompt">
              <MarkdownRenderer content={current.prompt} variant="compact" />
            </div>

            <!-- Keyed on the task: a fresh table per construction, so nudged
                 givens and a half-finished tool never leak across tasks. -->
            {#key current.id}
              <DraftingTable
                setup={current.setup as Step[]}
                bind:steps
                bind:marks
                tools={currentTools}
                markCount={current.goal?.count ?? 1}
                readonly={verdict?.passed ?? false}
                overlay={showSolution ? ((current.solution ?? []) as Step[]) : null}
              />
            {/key}

            <div class="task-actions">
              <button class="primary" onclick={check} disabled={checking || (verdict?.passed ?? false)}>
                {checking ? 'Replaying your construction…' : 'Check'}
              </button>
              {#if (current.hints?.length ?? 0) > hintsOpen && !verdict?.passed}
                <button class="secondary" onclick={() => (hintsOpen += 1)}>
                  Hint {hintsOpen + 1} of {current.hints?.length}
                </button>
              {/if}
              {#if verdict && !verdict.passed && current.solution}
                <button
                  class="secondary"
                  onclick={() => {
                    showSolution = !showSolution;
                    if (showSolution) assisted = true;
                  }}
                >
                  {showSolution ? 'Hide' : 'Show'} one solution
                </button>
              {/if}
              {#if verdict?.passed}
                <button class="primary" onclick={next}>
                  {queueIndex + 1 >= queue.length ? 'Finish' : 'Next construction'}
                </button>
              {/if}
            </div>

            {#if hintsOpen > 0}
              <ol class="hints">
                {#each (current.hints ?? []).slice(0, hintsOpen) as h, i (i)}
                  <li><MarkdownRenderer content={h} variant="compact" /></li>
                {/each}
              </ol>
            {/if}

            {#if verdict}
              <div class="verdict" class:good={verdict.passed} class:bad={!verdict.passed}>
                <MarkdownRenderer content={verdict.message} variant="compact" />
                {#if verdict.passed && current.par !== undefined}
                  <div class="par-line">
                    Steps: <strong>{verdict.steps}</strong> · Par: <strong>{current.par}</strong>
                    {#if verdict.steps > current.par}
                      <span class="par-note">There is a shorter way. Try again later from the review queue.</span>
                    {/if}
                  </div>
                {/if}
              </div>
            {/if}

            {#if showProof && current.proof}
              <div class="proof">
                <h3>Why it cannot fail</h3>
                <MarkdownRenderer content={current.proof} variant="compact" />
              </div>
            {/if}
          </section>
        {:else}
          <section class="panel">
            <h2 class="panel-title">Session done</h2>
            <p class="summary-line">
              You solved <strong>{solvedThisSession}</strong> of {queue.length} this sitting.
              {#if (progress?.learned ?? 0) < tasks.length}
                {tasks.length - (progress?.learned ?? 0)} construction{tasks.length - (progress?.learned ?? 0) === 1 ? '' : 's'} still to crack.
              {:else}
                Every construction in this module is solved. They will come back on the review queue.
              {/if}
            </p>
            <div class="actions">
              <button class="primary" onclick={() => (phase = 'intro')}>Back to the board</button>
              <button class="secondary" onclick={() => start(true)}>Work all again</button>
            </div>
          </section>
        {/if}

        {#if phase !== 'working' && problem.tabs.theory.trim()}
          <details class="theory-details">
            <summary>The reasoning behind these constructions</summary>
            <MarkdownRenderer content={problem.tabs.theory} variant="study" />
          </details>
        {/if}
        {#if phase !== 'working' && problem.tabs.tips.trim()}
          <details class="theory-details">
            <summary>Habits and hints</summary>
            <MarkdownRenderer content={problem.tabs.tips} variant="study" />
          </details>
        {/if}

        <ProblemNav {prevProblem} {nextProblem} trackSlug={track.slug} />
      </article>
    </div>
  </main>
</div>

<style>
  .cx-shell {
    display: flex;
    flex-direction: column;
    min-height: 0;
    height: 100%;
    overflow: hidden;
    overscroll-behavior: none;
    background: rgb(var(--jc-bg5));
    color: rgb(var(--jc-slate-200));
  }
  .cx-main {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
  }
  .cx-layout {
    display: flex;
    gap: 0;
    align-items: flex-start;
    min-height: 100%;
  }
  .cx-article {
    flex: 1;
    min-width: 0;
    max-width: 62rem;
    margin: 0 auto;
    padding: 1.6rem 1.8rem 4rem;
    display: flex;
    flex-direction: column;
    gap: 1.1rem;
  }
  .cx-header h1 {
    font-size: 1.7rem;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    margin: 0.2rem 0 0.5rem;
  }
  .cx-eyebrow {
    font-size: 0.75rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: rgb(var(--jc-slate-500));
  }
  .cx-meta {
    display: flex;
    gap: 0.4rem;
    flex-wrap: wrap;
  }
  .badge {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    background: rgb(var(--jc-bg3));
    color: rgb(var(--jc-slate-300));
    border: 1px solid rgb(var(--jc-line2));
  }
  .badge.due {
    background: rgb(var(--jc-amber-500) / 0.16);
    color: rgb(var(--jc-amber-200));
    border-color: rgb(var(--jc-amber-400) / 0.4);
  }
  .badge.done {
    background: rgb(var(--jc-emerald-500) / 0.16);
    color: rgb(var(--jc-emerald-200));
    border-color: rgb(var(--jc-emerald-400) / 0.4);
  }

  .panel {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 0.75rem;
    padding: 1.1rem 1.3rem;
  }
  .panel-title {
    font-size: 1rem;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    margin: 0 0 0.7rem;
  }

  .progress-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.9rem;
  }
  .bar {
    flex: 1;
    height: 8px;
    border-radius: 999px;
    background: rgb(var(--jc-bg4));
    overflow: hidden;
  }
  .fill {
    height: 100%;
    background: rgb(var(--jc-emerald-400));
  }
  .pct {
    font-size: 0.8rem;
    font-variant-numeric: tabular-nums;
    color: rgb(var(--jc-slate-400));
  }

  .actions {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .primary,
  .secondary,
  .danger {
    padding: 0.45rem 1rem;
    border-radius: 0.5rem;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
  }
  .primary {
    background: rgb(var(--jc-sky-500));
    color: rgb(var(--jc-slate-950));
  }
  .primary:disabled {
    opacity: 0.55;
    cursor: default;
  }
  .secondary {
    background: rgb(var(--jc-bg3));
    color: rgb(var(--jc-slate-300));
    border-color: rgb(var(--jc-line2));
  }
  .danger {
    background: rgb(var(--jc-rose-500) / 0.2);
    color: rgb(var(--jc-rose-200));
    border-color: rgb(var(--jc-rose-400) / 0.4);
  }
  .instructions {
    margin: 0.8rem 0 0;
    font-size: 0.86rem;
    color: rgb(var(--jc-slate-400));
  }

  .task-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }
  .task-list li {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 0.88rem;
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: rgb(var(--jc-bg4));
    border: 1px solid rgb(var(--jc-line2));
    flex: none;
  }
  .dot.solved {
    background: rgb(var(--jc-emerald-400));
    border-color: rgb(var(--jc-emerald-400));
  }
  .task-name {
    color: rgb(var(--jc-slate-200));
  }
  .task-source {
    font-size: 0.76rem;
    color: rgb(var(--jc-slate-500));
  }
  .task-due {
    margin-left: auto;
    font-size: 0.76rem;
    color: rgb(var(--jc-slate-500));
  }

  .task-panel {
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
  }
  .task-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
  }
  .task-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    margin: 0;
  }
  .task-counter {
    font-size: 0.8rem;
    color: rgb(var(--jc-slate-500));
    font-variant-numeric: tabular-nums;
  }
  .prompt {
    font-size: 0.95rem;
  }
  .task-actions {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .hints {
    margin: 0;
    padding-left: 1.2rem;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    font-size: 0.9rem;
    color: rgb(var(--jc-slate-300));
  }

  .verdict {
    border-radius: 0.55rem;
    padding: 0.75rem 0.95rem;
    font-size: 0.9rem;
    border: 1px solid transparent;
  }
  .verdict.good {
    background: rgb(var(--jc-emerald-500) / 0.14);
    border-color: rgb(var(--jc-emerald-400) / 0.35);
    color: rgb(var(--jc-emerald-100));
  }
  .verdict.bad {
    background: rgb(var(--jc-amber-500) / 0.12);
    border-color: rgb(var(--jc-amber-400) / 0.32);
    color: rgb(var(--jc-amber-100));
  }
  .par-line {
    margin-top: 0.4rem;
    font-size: 0.82rem;
    opacity: 0.9;
  }
  .par-note {
    display: block;
    color: rgb(var(--jc-slate-400));
  }

  .proof {
    border-left: 3px solid rgb(var(--jc-violet-400) / 0.6);
    padding: 0.2rem 0 0.2rem 0.9rem;
  }
  .proof h3 {
    font-size: 0.92rem;
    font-weight: 700;
    margin: 0 0 0.3rem;
    color: rgb(var(--jc-violet-200));
  }

  .summary-line {
    font-size: 0.95rem;
    color: rgb(var(--jc-slate-300));
    margin: 0 0 0.9rem;
  }

  .theory-details {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 0.75rem;
    padding: 0.7rem 1.1rem;
  }
  .theory-details summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.9rem;
    color: rgb(var(--jc-slate-300));
  }

  @media (max-width: 720px) {
    .cx-article {
      padding: 1.1rem 0.9rem 3rem;
    }
  }
</style>
