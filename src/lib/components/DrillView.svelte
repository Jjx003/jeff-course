<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { browser } from '$app/environment';
  import Header from '$lib/components/Header.svelte';
  import CourseExplorer, { type ExplorerSection } from '$lib/components/CourseExplorer.svelte';
  import MarkdownRenderer from '$lib/components/MarkdownRenderer.svelte';
  import ProblemNav from '$lib/components/ProblemNav.svelte';
  import type { DrillConfig, DrillItem, DrillProgress, Problem, ProblemMeta, Track } from '$lib/types/course.js';
  import { generateChessPrompt, type ChessDrillBoard } from '$lib/chess/drills.js';
  import { generateGeometryPrompt, type GeomFigure as GeomFigureSpec } from '$lib/geometry/drills.ts';
  import ChessBoard from '$lib/components/ChessBoard.svelte';
  import GeomFigure from '$lib/components/GeomFigure.svelte';

  interface Props {
    track: Track;
    problem: Problem;
    prevProblem: ProblemMeta | null;
    nextProblem: ProblemMeta | null;
    drill: DrillConfig;
    initiallyCompleted?: boolean;
    initialProgress?: DrillProgress | null;
    onPassed?: (correct: number, total: number) => void;
  }

  type Phase = 'intro' | 'running' | 'results';
  /**
   * One dealt prompt. Numeric items keep the historical shape; chess items
   * add a board plus one of three answer forms (choice buttons, tap-a-square,
   * or the same numeric input).
   */
  type GeneratedPrompt = {
    item: DrillItem;
    prompt: string;
    correct: number;
    explanation: string;
    suffix: string;
    answerKind: 'numeric' | 'choice' | 'square' | 'point';
    board?: ChessDrillBoard;
    choices?: string[];
    correctIndex?: number;
    correctSquare?: string;
    /** Geometry items: the figure, the answer point, and the truth overlay. */
    figure?: GeomFigureSpec;
    correctPoint?: { x: number; y: number };
    pointTolerance?: number;
    reveal?: string;
    /** Generator-supplied numeric slack, which wins over the item's own. */
    generatedTolerance?: number;
  };
  type ResponseRecord = {
    prompt: GeneratedPrompt;
    answer: string;
    correct: boolean;
    responseMs: number;
  };

  let {
    track,
    problem,
    prevProblem,
    nextProblem,
    drill,
    initiallyCompleted = false,
    initialProgress = null,
    onPassed
  }: Props = $props();

  const DEFAULT_SECONDS = 120;
  const DEFAULT_TARGET = 0.8;
  const DEFAULT_ITEMS = 20;

  let phase = $state<Phase>('intro');
  let progress = $state<DrillProgress | null>(null);
  let isComplete = $state(false);
  let prompts = $state<GeneratedPrompt[]>([]);
  let responses = $state<ResponseRecord[]>([]);
  let currentIndex = $state(0);
  let currentAnswer = $state('');
  let answeredCurrent = $state<ResponseRecord | null>(null);
  let itemStartedAt = $state(0);
  let roundStartedAt = $state(0);
  let remainingSeconds = $state(DEFAULT_SECONDS);
  let isRecording = $state(false);
  let lastSeenProblemId = $state('');

  let timer: ReturnType<typeof setInterval> | null = null;

  let problemId = $derived(`${track.slug}/${problem.slug}`);
  let targetAccuracy = $derived(drill.targetAccuracy ?? DEFAULT_TARGET);
  let targetPct = $derived(Math.round(targetAccuracy * 100));
  let roundSeconds = $derived(drill.roundSeconds ?? DEFAULT_SECONDS);
  let itemsPerRound = $derived(drill.itemsPerRound ?? DEFAULT_ITEMS);
  let currentPrompt = $derived(prompts[currentIndex] ?? null);
  let correctCount = $derived(responses.filter((r) => r.correct).length);
  let accuracy = $derived(responses.length === 0 ? 0 : correctCount / responses.length);
  let accuracyPct = $derived(Math.round(accuracy * 100));
  let avgMs = $derived.by(() => {
    if (responses.length === 0) return 0;
    return Math.round(responses.reduce((sum, r) => sum + r.responseMs, 0) / responses.length);
  });
  let bestStreak = $derived.by(() => {
    let best = 0;
    let current = 0;
    for (const r of responses) {
      current = r.correct ? current + 1 : 0;
      best = Math.max(best, current);
    }
    return best;
  });
  let didPass = $derived(responses.length > 0 && accuracy >= targetAccuracy);

  /** Until hydration the button is server-rendered HTML with no handler. */
  let hydrated = $state(false);

  onMount(() => {
    if (!browser) return;
    hydrated = true;
    progress = initialProgress;
    isComplete = initiallyCompleted;
    remainingSeconds = drill.roundSeconds ?? DEFAULT_SECONDS;
    lastSeenProblemId = problemId;
    void refreshProgress();
  });

  $effect(() => {
    const pid = problemId;
    if (!lastSeenProblemId || pid === lastSeenProblemId) return;
    stopTimer();
    lastSeenProblemId = pid;
    phase = 'intro';
    progress = initialProgress;
    isComplete = initiallyCompleted;
    prompts = [];
    responses = [];
    currentIndex = 0;
    currentAnswer = '';
    answeredCurrent = null;
    pickedPoint = null;
    remainingSeconds = drill.roundSeconds ?? DEFAULT_SECONDS;
    void refreshProgress();
  });

  onDestroy(() => {
    stopTimer();
  });

  async function refreshProgress() {
    try {
      const { drillService, readingProgressService } = await import('$lib/services/index.js');
      const [p, completed] = await Promise.all([
        drillService.getProgress(problemId, targetAccuracy),
        readingProgressService.isCompleted(problemId)
      ]);
      progress = p;
      isComplete = completed;
    } catch {
      // non-fatal
    }
  }

  function randomParam(def: { min: number; max: number; step: number }): number {
    const minSteps = Math.round(def.min / def.step);
    const maxSteps = Math.round(def.max / def.step);
    const n = Math.floor(Math.random() * (maxSteps - minSteps + 1)) + minSteps;
    return n * def.step;
  }

  function evalExpr(expr: string, names: string[], values: number[]): number {
    try {
      // eslint-disable-next-line @typescript-eslint/no-implied-eval
      return Number(new Function(...names, `return (${expr})`)(...values));
    } catch {
      return 0;
    }
  }

  function interpolate(template: string, names: string[], values: number[]): string {
    return template.replace(/\{\{([^}]+)\}\}/g, (_, inner: string) => {
      try {
        // eslint-disable-next-line @typescript-eslint/no-implied-eval
        const result = new Function(...names, `return (${inner.trim()})`)(...values);
        return String(result);
      } catch {
        return `{{${inner}}}`;
      }
    });
  }

  /**
   * Absolute slack and percentage slack are combined by taking whichever is
   * larger, so one item can span its whole parameter grid: the absolute value
   * keeps small answers gradeable, the percentage stops the top of the range
   * from demanding four-significant-figure mental arithmetic.
   */
  function effectiveTolerance(item: DrillItem, correct: number): number {
    const absolute = item.tolerance ?? 0;
    const pct = item.tolerancePercent ?? 0;
    if (pct <= 0) return absolute;
    return Math.max(absolute, (Math.abs(correct) * pct) / 100);
  }

  /** Weighted item pick (weight defaults to 1). */
  function pickItem(): DrillItem {
    const items = drill.items ?? [];
    const total = items.reduce((sum, item) => sum + Math.max(0, item.weight ?? 1), 0);
    let roll = Math.random() * (total || 1);
    for (const item of items) {
      roll -= Math.max(0, item.weight ?? 1);
      if (roll <= 0) return item;
    }
    return items[items.length - 1];
  }

  function generatePrompt(): GeneratedPrompt {
    const item = pickItem();

    if (item.kind === 'chess') {
      const chess = generateChessPrompt(item.generator ?? '', item.options ?? {});
      return {
        item,
        prompt: chess.prompt,
        correct: chess.correctNumber ?? 0,
        explanation: chess.explanation,
        suffix: chess.suffix ?? '',
        answerKind: chess.answerKind,
        ...(chess.board ? { board: chess.board } : {}),
        ...(chess.choices ? { choices: chess.choices } : {}),
        ...(chess.correctIndex !== undefined ? { correctIndex: chess.correctIndex } : {}),
        ...(chess.correctSquare !== undefined ? { correctSquare: chess.correctSquare } : {})
      };
    }

    if (item.kind === 'geometry') {
      const g = generateGeometryPrompt(item.generator ?? '', item.options ?? {});
      return {
        item,
        prompt: g.prompt,
        correct: g.correctNumber ?? 0,
        explanation: g.explanation,
        suffix: g.suffix ?? '',
        answerKind: g.answerKind,
        ...(g.figure ? { figure: g.figure } : {}),
        ...(g.choices ? { choices: g.choices } : {}),
        ...(g.correctIndex !== undefined ? { correctIndex: g.correctIndex } : {}),
        ...(g.correctPoint ? { correctPoint: g.correctPoint } : {}),
        ...(g.pointTolerance !== undefined ? { pointTolerance: g.pointTolerance } : {}),
        ...(g.tolerance !== undefined ? { generatedTolerance: g.tolerance } : {}),
        ...(g.reveal ? { reveal: g.reveal } : {})
      };
    }

    const names = Object.keys(item.params ?? {});
    const values = names.map((name) => randomParam((item.params ?? {})[name]));
    return {
      item,
      prompt: interpolate(item.prompt_template ?? '', names, values),
      correct: evalExpr(item.correct_formula ?? '0', names, values),
      explanation: interpolate(item.explanation_template ?? '', names, values),
      suffix: item.answer_suffix ?? '',
      answerKind: 'numeric'
    };
  }

  function buildRound(): GeneratedPrompt[] {
    return Array.from({ length: itemsPerRound }, () => generatePrompt());
  }

  function startRound() {
    if (!drill.items || drill.items.length === 0) return;
    stopTimer();
    prompts = buildRound();
    responses = [];
    currentIndex = 0;
    currentAnswer = '';
    answeredCurrent = null;
    pickedPoint = null;
    remainingSeconds = roundSeconds;
    itemStartedAt = Date.now();
    roundStartedAt = itemStartedAt;
    phase = 'running';
    timer = setInterval(() => {
      remainingSeconds = Math.max(0, remainingSeconds - 1);
      if (remainingSeconds === 0) {
        void finishRound();
      }
    }, 1000);
  }

  function stopTimer() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function recordResponse(answer: string, isCorrect: boolean) {
    if (!currentPrompt) return;
    const record: ResponseRecord = {
      prompt: currentPrompt,
      answer,
      correct: isCorrect,
      responseMs: Math.max(0, Date.now() - itemStartedAt)
    };
    answeredCurrent = record;
    responses = [...responses, record];
  }

  function submitAnswer() {
    if (phase !== 'running' || !currentPrompt || answeredCurrent) return;
    if (currentPrompt.answerKind !== 'numeric') return;
    const numeric = Number(currentAnswer.replace(/[,%\s]/g, ''));
    // A generated item computes its own slack from the geometry it drew; an
    // authored parametric item declares it in drill.yaml.
    const tolerance =
      currentPrompt.generatedTolerance ??
      effectiveTolerance(currentPrompt.item, currentPrompt.correct);
    const isCorrect = Number.isFinite(numeric) && Math.abs(numeric - currentPrompt.correct) <= tolerance;
    recordResponse(currentAnswer, isCorrect);
  }

  function answerChoice(index: number) {
    if (phase !== 'running' || !currentPrompt || answeredCurrent) return;
    if (currentPrompt.answerKind !== 'choice') return;
    recordResponse(currentPrompt.choices?.[index] ?? '', index === currentPrompt.correctIndex);
  }

  function answerSquare(square: string) {
    if (phase !== 'running' || !currentPrompt || answeredCurrent) return;
    if (currentPrompt.answerKind !== 'square') return;
    recordResponse(square, square === currentPrompt.correctSquare);
  }

  /** The learner's tap on a geometry figure, in figure space. */
  let pickedPoint = $state<{ x: number; y: number } | null>(null);

  function answerPoint(p: { x: number; y: number }) {
    if (phase !== 'running' || !currentPrompt || answeredCurrent) return;
    if (currentPrompt.answerKind !== 'point' || !currentPrompt.correctPoint) return;
    pickedPoint = p;
    const d = Math.hypot(p.x - currentPrompt.correctPoint.x, p.y - currentPrompt.correctPoint.y);
    recordResponse(
      `${Math.round(d)} off`,
      d <= (currentPrompt.pointTolerance ?? 10)
    );
  }

  /** Human-readable correct answer for feedback and the review list. */
  function correctLabel(p: GeneratedPrompt): string {
    if (p.answerKind === 'choice') return p.choices?.[p.correctIndex ?? 0] ?? '';
    if (p.answerKind === 'square') return p.correctSquare ?? '';
    if (p.answerKind === 'point') return 'the marked spot';
    return `${p.correct}${p.suffix}`;
  }

  async function nextPrompt() {
    if (!answeredCurrent) return;
    if (currentIndex >= prompts.length - 1) {
      await finishRound();
      return;
    }
    currentIndex += 1;
    currentAnswer = '';
    answeredCurrent = null;
    pickedPoint = null;
    itemStartedAt = Date.now();
  }

  async function finishRound() {
    if (phase !== 'running') return;
    stopTimer();
    phase = 'results';
    const durationMs = Math.max(0, Date.now() - roundStartedAt);
    if (!browser) return;
    isRecording = true;
    try {
      const { drillService } = await import('$lib/services/index.js');
      const outcome = await drillService.recordAttempt(problemId, {
        total: responses.length,
        correct: correctCount,
        avgMs,
        bestStreak,
        durationMs,
        targetAccuracy
      });
      if (outcome.wasNewCompletion) {
        isComplete = true;
        onPassed?.(correctCount, responses.length);
      }
      progress = await drillService.getProgress(problemId, targetAccuracy);
    } catch {
      // Results remain useful locally even if persistence fails.
    } finally {
      isRecording = false;
    }
  }

  function onKeydown(e: KeyboardEvent) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    if (phase === 'intro' && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      startRound();
    } else if (phase === 'running' && e.key === 'Enter') {
      e.preventDefault();
      if (answeredCurrent) void nextPrompt();
      else submitAnswer();
    } else if (
      phase === 'running' &&
      !answeredCurrent &&
      currentPrompt?.answerKind === 'choice' &&
      /^[1-9]$/.test(e.key)
    ) {
      const index = parseInt(e.key, 10) - 1;
      if (index < (currentPrompt.choices?.length ?? 0)) {
        e.preventDefault();
        answerChoice(index);
      }
    } else if (phase === 'results' && e.key.toLowerCase() === 'r') {
      e.preventDefault();
      startRound();
    }
  }

  function formatMs(ms: number | null | undefined): string {
    if (!ms) return '-';
    return `${(ms / 1000).toFixed(1)}s`;
  }

  // ── Course explorer (side nav) ───────────────────────────────────────
  let explorerOpen = $state(true);
  let explorerSections = $derived.by<ExplorerSection[]>(() => [
    { id: 'problem', label: 'Briefing', content: problem.tabs.problem }
  ]);
</script>

<svelte:window onkeydown={onKeydown} />

<div class="drill-shell">
  <Header
    crumbs={[
      { label: 'Tracks', href: '/tracks' },
      { label: track.title, href: `/tracks/${track.slug}` },
      { label: problem.title }
    ]}
  />

  <main class="drill-main">
    <div class="drill-layout">
    <CourseExplorer
      {track}
      currentSlug={problem.slug}
      sections={explorerSections}
      activeSectionId="problem"
      bind:open={explorerOpen}
      onsection={() => { phase = 'intro'; }}
      onheading={() => { phase = 'intro'; }}
    />
    <article class="drill-article">
      <header class="drill-header">
        <div class="drill-eyebrow">Drill · {track.title} · Module {problem.order.toString().padStart(2, '0')}</div>
        <h1>{drill.title ?? problem.title}</h1>
        <div class="drill-meta">
          <span class="badge badge-blue">{itemsPerRound} prompts</span>
          <span class="badge badge-blue">{roundSeconds}s round</span>
          <span class="badge badge-blue">Target {targetPct}%</span>
          {#if isComplete}<span class="badge badge-green">Completed</span>{/if}
        </div>
        {#if problem.description}
          <p>{problem.description}</p>
        {/if}
      </header>

      {#if phase === 'intro'}
        {#if problem.tabs.problem.trim()}
          <section class="drill-copy">
            <MarkdownRenderer content={problem.tabs.problem} variant="study" />
          </section>
        {/if}

        <section class="drill-card">
          <div class="stats-grid">
            <div>
              <span class="stat-value">{progress?.attempts ?? 0}</span>
              <span class="stat-label">Rounds</span>
            </div>
            <div>
              <span class="stat-value">{progress?.bestAccuracy === null || progress?.bestAccuracy === undefined ? '-' : `${Math.round(progress.bestAccuracy * 100)}%`}</span>
              <span class="stat-label">Best accuracy</span>
            </div>
            <div>
              <span class="stat-value">{formatMs(progress?.bestAvgMs)}</span>
              <span class="stat-label">Best avg time</span>
            </div>
            <div>
              <span class="stat-value">{progress?.bestStreak ?? '-'}</span>
              <span class="stat-label">Best streak</span>
            </div>
          </div>
          <button class="cta-primary" onclick={startRound} disabled={!hydrated}>Start drill</button>
          <span class="hint">Press <kbd>Enter</kbd> to start. Type numbers only; suffixes are optional.</span>
        </section>
      {:else if phase === 'running' && currentPrompt}
        <section class="play-card">
          <div class="play-topbar">
            <span>Prompt {currentIndex + 1} / {prompts.length}</span>
            <span>{remainingSeconds}s</span>
            <span>{correctCount} / {responses.length} correct</span>
          </div>
          <div class="prompt">
            <MarkdownRenderer content={currentPrompt.prompt} variant="compact" />
          </div>

          {#if currentPrompt.board}
            <div class="drill-board">
              <ChessBoard
                fen={currentPrompt.board.fen}
                orientation={currentPrompt.board.orientation ?? 'white'}
                coords={currentPrompt.board.coords ?? true}
                highlights={answeredCurrent && currentPrompt.answerKind === 'square' && currentPrompt.correctSquare
                  ? [...(currentPrompt.board.highlights ?? []), currentPrompt.correctSquare]
                  : currentPrompt.board.highlights ?? []}
                arrows={currentPrompt.board.arrows ?? []}
                interactive={currentPrompt.answerKind === 'square' && !answeredCurrent ? 'pick' : 'none'}
                size={420}
                onPick={answerSquare}
              />
            </div>
          {/if}

          {#if currentPrompt.figure}
            <div class="drill-board">
              <GeomFigure
                figure={currentPrompt.figure}
                reveal={answeredCurrent ? currentPrompt.reveal ?? '' : ''}
                interactive={currentPrompt.answerKind === 'point' && !answeredCurrent}
                picked={pickedPoint}
                target={answeredCurrent ? currentPrompt.correctPoint ?? null : null}
                tolerance={currentPrompt.pointTolerance ?? 0}
                onPick={answerPoint}
              />
            </div>
          {/if}

          {#if currentPrompt.answerKind === 'point'}
            <div class="answer-row">
              {#if !answeredCurrent}
                <span class="tap-hint">Tap the figure.</span>
              {:else}
                <button class="cta-primary" onclick={nextPrompt}>
                  {currentIndex >= prompts.length - 1 ? 'Finish' : 'Next'}
                </button>
              {/if}
            </div>
          {:else if currentPrompt.answerKind === 'choice'}
            <div class="choice-row">
              {#each currentPrompt.choices ?? [] as choice, i}
                <button
                  class="choice-btn"
                  class:choice-correct={answeredCurrent && i === currentPrompt.correctIndex}
                  class:choice-wrong={answeredCurrent && answeredCurrent.answer === choice && i !== currentPrompt.correctIndex}
                  disabled={answeredCurrent !== null}
                  onclick={() => answerChoice(i)}
                >
                  <span class="choice-key">{i + 1}</span>
                  {choice}
                </button>
              {/each}
              {#if answeredCurrent}
                <button class="cta-primary" onclick={nextPrompt}>
                  {currentIndex >= prompts.length - 1 ? 'Finish' : 'Next'}
                </button>
              {/if}
            </div>
          {:else if currentPrompt.answerKind === 'square'}
            <div class="answer-row">
              {#if !answeredCurrent}
                <span class="tap-hint">Tap the square on the board.</span>
              {:else}
                <button class="cta-primary" onclick={nextPrompt}>
                  {currentIndex >= prompts.length - 1 ? 'Finish' : 'Next'}
                </button>
              {/if}
            </div>
          {:else}
            <div class="answer-row">
              <input
                bind:value={currentAnswer}
                inputmode="decimal"
                autocomplete="off"
                disabled={answeredCurrent !== null}
                placeholder="Your answer"
              />
              <span class="suffix">{currentPrompt.suffix}</span>
              <button class="cta-primary" onclick={answeredCurrent ? nextPrompt : submitAnswer}>
                {answeredCurrent ? (currentIndex >= prompts.length - 1 ? 'Finish' : 'Next') : 'Check'}
              </button>
            </div>
          {/if}

          {#if answeredCurrent}
            <div class="feedback" class:feedback-ok={answeredCurrent.correct} class:feedback-bad={!answeredCurrent.correct}>
              <strong>{answeredCurrent.correct ? 'Correct' : `Answer: ${correctLabel(currentPrompt)}`}</strong>
              {#if currentPrompt.explanation}
                <MarkdownRenderer content={currentPrompt.explanation} variant="compact" />
              {/if}
            </div>
          {/if}
        </section>
      {:else if phase === 'results'}
        <section class="results-card" class:results-pass={didPass}>
          <div>
            <div class="result-kicker">{didPass ? 'Target met' : 'Keep building fluency'}</div>
            <h2>{correctCount} / {responses.length} · {accuracyPct}%</h2>
            <p>
              Average response {formatMs(avgMs)} · best streak {bestStreak}
              {#if isRecording} · saving...{/if}
            </p>
          </div>
          <button class="cta-primary" onclick={startRound}>Run it again <kbd>R</kbd></button>
        </section>

        <section class="review-list">
          {#each responses as r, i}
            <div class="review-row" class:review-ok={r.correct}>
              <span>{i + 1}</span>
              <div>
                <MarkdownRenderer content={r.prompt.prompt} variant="compact" />
                <small>Your answer: {r.answer || '-'} · Correct: {correctLabel(r.prompt)} · {formatMs(r.responseMs)}</small>
              </div>
            </div>
          {/each}
        </section>
      {/if}

      <ProblemNav {prevProblem} {nextProblem} trackSlug={track.slug} />
    </article>
    </div>
  </main>
</div>

<style>
  .drill-shell {
    display: flex;
    flex-direction: column;
    min-height: 0;
    height: 100%;
    overflow: hidden;
    overscroll-behavior: none;
    background: rgb(var(--jc-bg5));
    color: rgb(var(--jc-slate-200));
  }
  .drill-main {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
  }
  .drill-layout {
    min-height: 100%;
    display: flex;
    align-items: stretch;
  }
  .drill-layout :global(.course-explorer) {
    position: sticky;
    top: 0;
    align-self: flex-start;
    height: calc(100dvh - 56px);
    max-height: calc(100dvh - 56px);
  }
  .drill-article {
    width: min(100%, 860px);
    max-width: 860px;
    margin: 0 auto;
    padding: 1.5rem 1.5rem 3rem;
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .drill-header {
    border-bottom: 1px solid rgb(var(--jc-slate-800));
    padding-bottom: 1rem;
  }
  .drill-eyebrow {
    color: rgb(var(--jc-blue-400));
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  h1 {
    font-size: 2rem;
    margin: 0.35rem 0;
  }
  .drill-meta, .play-topbar, .answer-row {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
  }
  .drill-card, .play-card, .results-card {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 1.25rem;
  }
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
  }
  .stats-grid > div {
    background: rgb(var(--jc-bg5));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 8px;
    padding: 0.8rem;
  }
  .stat-value {
    display: block;
    font-size: 1.4rem;
    font-weight: 800;
    color: rgb(var(--jc-slate-50));
  }
  .stat-label, .hint {
    color: rgb(var(--jc-slate-400));
    font-size: 0.78rem;
  }
  .play-topbar {
    justify-content: space-between;
    color: rgb(var(--jc-slate-400));
    font-size: 0.82rem;
    margin-bottom: 1rem;
  }
  .prompt {
    font-size: 1.25rem;
    margin-bottom: 1rem;
  }
  input {
    min-width: 180px;
    background: rgb(var(--jc-bg5));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 8px;
    color: rgb(var(--jc-slate-50));
    padding: 0.7rem 0.85rem;
    font-size: 1rem;
  }
  input:focus {
    outline: none;
    border-color: rgb(var(--jc-blue-400));
  }
  .suffix {
    color: rgb(var(--jc-slate-400));
    min-width: 1.5rem;
  }
  .drill-board {
    margin: 0 auto 1rem;
    max-width: 440px;
  }
  .choice-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
  }
  .choice-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgb(var(--jc-bg5));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 10px;
    color: rgb(var(--jc-slate-200));
    font-size: 0.95rem;
    font-weight: 650;
    padding: 0.65rem 1rem;
    cursor: pointer;
    transition: border-color 120ms ease, transform 120ms ease;
  }
  .choice-btn:hover:not(:disabled) {
    border-color: rgb(var(--jc-blue-400));
    transform: translateY(-1px);
  }
  .choice-btn:disabled {
    cursor: default;
  }
  .choice-correct {
    border-color: rgb(var(--jc-green-500));
    background: rgb(var(--jc-green-500) / 0.12);
    color: rgb(var(--jc-green-200));
  }
  .choice-wrong {
    border-color: rgb(var(--jc-red-500));
    background: rgb(var(--jc-red-500) / 0.12);
    color: rgb(var(--jc-red-200));
  }
  .choice-key {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.3rem;
    height: 1.3rem;
    border-radius: 5px;
    background: rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-400));
    font-size: 0.7rem;
    font-weight: 700;
  }
  .tap-hint {
    color: rgb(var(--jc-slate-400));
    font-size: 0.85rem;
  }
  .cta-primary {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgb(var(--jc-blue-600));
    border: 1px solid rgb(var(--jc-blue-500));
    color: white;
    border-radius: 8px;
    padding: 0.65rem 1rem;
    font-weight: 700;
    cursor: pointer;
  }
  .cta-primary:hover {
    background: rgb(var(--jc-blue-700));
  }
  .feedback {
    margin-top: 1rem;
    border-left: 3px solid rgb(var(--jc-red-500));
    background: rgb(var(--jc-red-500) / 0.08);
    border-radius: 8px;
    padding: 0.85rem 1rem;
  }
  .feedback-ok {
    border-left-color: rgb(var(--jc-green-500));
    background: rgb(var(--jc-green-500) / 0.08);
  }
  .results-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
  }
  .results-pass {
    border-color: rgb(var(--jc-green-500) / 0.35);
  }
  .result-kicker {
    color: rgb(var(--jc-blue-400));
    font-size: 0.75rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .results-pass .result-kicker {
    color: rgb(var(--jc-green-400));
  }
  h2 {
    margin: 0.25rem 0;
    font-size: 2rem;
  }
  .review-list {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .review-row {
    display: grid;
    grid-template-columns: 2rem 1fr;
    gap: 0.75rem;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-left: 3px solid rgb(var(--jc-red-500));
    border-radius: 8px;
    padding: 0.75rem;
  }
  .review-ok {
    border-left-color: rgb(var(--jc-green-500));
  }
  small {
    color: rgb(var(--jc-slate-400));
  }
  kbd {
    background: rgb(var(--jc-slate-800));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 4px;
    padding: 0.05rem 0.3rem;
    font-size: 0.72rem;
  }
  @media (max-width: 680px) {
    .stats-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .results-card {
      align-items: flex-start;
      flex-direction: column;
    }
  }
</style>
