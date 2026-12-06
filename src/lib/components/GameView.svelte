<script lang="ts">
  /**
   * GameView — the practice-table module page.
   *
   * Four phases:
   *   home    → briefing, progress stats, pattern mastery, mode picker.
   *   session → one scenario at a time on the PokerTable, in one of three
   *             modes:
   *               learn    — guided walkthrough: coach steps with table
   *                          spotlights and optional numeric checks, then the
   *                          decision, then the authored ideal line.
   *               practice — cold decisions on a spaced-repetition queue
   *                          (due scenarios first, then new ones).
   *               coach    — the learner writes out their reasoning, picks an
   *                          action, and the AI tutor grades the written line
   *                          against the authored ideal.
   *   done    → session summary with per-pattern results.
   *
   * Completion semantics: every scenario answered with the best (or an
   * acceptable) line at least once → module complete, matching decks. The
   * schedule itself keeps running — scenarios come back due like cards.
   */
  import { onMount } from 'svelte';
  import { browser } from '$app/environment';
  import Header from '$lib/components/Header.svelte';
  import CourseExplorer, { type ExplorerSection } from '$lib/components/CourseExplorer.svelte';
  import MarkdownRenderer from '$lib/components/MarkdownRenderer.svelte';
  import InlineMarkdown from '$lib/components/InlineMarkdown.svelte';
  import ProblemNav from '$lib/components/ProblemNav.svelte';
  import PokerTable from '$lib/components/PokerTable.svelte';
  import FreePlayTable from '$lib/components/FreePlayTable.svelte';
  import ChessScenarioStage from '$lib/components/ChessScenarioStage.svelte';
  import GeometryScenarioStage from '$lib/components/GeometryScenarioStage.svelte';
  import ChessFreePlay from '$lib/components/ChessFreePlay.svelte';
  import type {
    ChessFreePlayConfig,
    ChessGameSetup,
    GeometryGameSetup,
    GameCoachFeedback,
    GameConfig,
    GameFreePlayConfig,
    GameProgress,
    GameScenario,
    GameSetup,
    Problem,
    ProblemMeta,
    Track
  } from '$lib/types/course.js';

  type Mode = 'learn' | 'practice' | 'coach';
  type Phase = 'home' | 'session' | 'done' | 'freeplay';

  interface Props {
    track: Track;
    problem: Problem;
    prevProblem: ProblemMeta | null;
    nextProblem: ProblemMeta | null;
    game: GameConfig;
    initiallyCompleted?: boolean;
    initialProgress?: GameProgress | null;
    onPassed?: (learned: number, total: number) => void;
  }

  let {
    track,
    problem,
    prevProblem,
    nextProblem,
    game,
    initiallyCompleted = false,
    initialProgress = null,
    onPassed
  }: Props = $props();

  const DIFFICULTY_BADGE: Record<string, string> = {
    beginner: 'badge-green',
    intermediate: 'badge-yellow',
    advanced: 'badge-red'
  };

  const DEFAULT_NEW_PER_SESSION = 4;
  const DEFAULT_MAX_PER_SESSION = 10;

  let problemId = $derived(`${track.slug}/${problem.slug}`);
  let scenarios = $derived(game.scenarios ?? []);
  let patternById = $derived(new Map((game.patterns ?? []).map((p) => [p.id, p])));
  let hasScenarios = $derived(scenarios.length > 0);
  let variant = $derived(game.variant ?? 'poker');
  /**
   * Free play exists for poker and chess. A `geometry` game.yaml declaring
   * `freePlay` would otherwise render a card that opened the poker felt, so
   * the variant is part of the test rather than only the render branch.
   */
  let hasFreePlay = $derived(!!game.freePlay && variant !== 'geometry');

  /** Domain-flavored copy so the same machinery reads right on felt and board. */
  let copy = $derived(
    variant === 'geometry'
      ? {
          eyebrowIcon: '△',
          eyebrowLabel: 'Critique table',
          unit: 'Drawing',
          unitPlural: 'drawings',
          attemptsLabel: 'Drawings diagnosed',
          learnDesc:
            'Guided walkthrough of every drawing. The coach points at the figure, shows you what to look for, and names the fault with you.',
          practiceIcon: '◺',
          practiceDesc:
            "Cold diagnoses, no hand-holding. Spaced repetition deals the faults you're weakest at, mixing them so you learn to recognize them on sight.",
          coachDesc:
            'Write out your diagnosis before you choose — what looks wrong, which rule it breaks, what would fix it. The coach grades your reasoning, not just the click.',
          coachPlaceholder:
            'e.g. The ellipse on the cup rim has its minor axis tilted away from the cup’s axis, so the opening reads as sliced rather than cut square. The fix is to square the major axis to the axis line…',
          nextLabel: 'Next drawing →',
          enterHint: 'for the next drawing',
          doneIcon: '△',
          doneIconAlt: '◿',
          masteredLine:
            'Every fault in this set diagnosed at least once. The drawings will keep coming back due as the schedule stretches out.'
        }
      : variant === 'chess'
      ? {
          eyebrowIcon: '♞',
          eyebrowLabel: 'Practice board',
          unit: 'Position',
          unitPlural: 'positions',
          attemptsLabel: 'Positions played',
          learnDesc:
            'Guided walkthrough of every position. The coach points at the board, shows you what to look for, and reasons through it with you.',
          practiceIcon: '♟',
          practiceDesc:
            "Cold decisions, no hand-holding. Spaced repetition deals the positions you're weakest at, mixing patterns so you learn to recognize them.",
          coachDesc:
            'Write out your thinking before you move — threats, targets, candidate moves. The coach grades your reasoning against the ideal line, not just the click.',
          coachPlaceholder:
            'e.g. His knight forks my queen and rook if it reaches d5… but my bishop covers d5, so the real threat is the pin on f6. Candidates: h3, Be2…',
          freePlayIcon: '♚',
          freePlayName: 'Play a game',
          freePlayDesc:
            'Full games against a bot — four difficulty tiers, from random mover to a real calculator. Endgame positions included when the module offers them.',
          freePlayCta: 'Sit down at the board →',
          nextLabel: 'Next position →',
          enterHint: 'for the next position',
          doneIcon: '♛',
          doneIconAlt: '♞',
          masteredLine:
            'Board mastered — every position answered well at least once. Positions will keep coming back due as the schedule stretches out.'
        }
      : {
          eyebrowIcon: '♠',
          eyebrowLabel: 'Practice table',
          unit: 'Hand',
          unitPlural: 'scenarios',
          attemptsLabel: 'Hands played',
          learnDesc:
            'Guided walkthrough of every scenario. The coach points at the table, shows you what to look for, and walks the numbers with you.',
          practiceIcon: '🃏',
          practiceDesc:
            "Cold decisions, no hand-holding. Spaced repetition deals the spots you're weakest at, mixing patterns so you learn to recognize them.",
          coachDesc:
            'Write out your read before you act — outs, price, plan. The coach grades your reasoning against the ideal line, not just the click.',
          coachPlaceholder:
            'e.g. I have 9 outs to the nut flush… rule of 4 says ~36%. The bet lays me 24% pot odds, so calling is clearly +EV. Raising also works as a semi-bluff because…',
          freePlayIcon: '🎰',
          freePlayName: 'Free play',
          freePlayDesc:
            "Full heads-up hands against a bot — pick your opponent's difficulty. Bots see only their own cards and how you've been playing, and you can review their reasoning after every hand.",
          freePlayCta: 'Take a seat →',
          nextLabel: 'Next hand →',
          enterHint: 'for the next hand',
          doneIcon: '♠',
          doneIconAlt: '♦',
          masteredLine:
            'Table mastered — every scenario answered well at least once. Spots will keep coming back due as the schedule stretches out.'
        }
  );

  // ── Progress + completion ─────────────────────────────────────────────
  let progress = $state<GameProgress | null>(null);
  let isComplete = $state(false);
  let tutorEnabled = $state(false);
  let lastSeenProblemId = $state<string | null>(null);

  onMount(() => {
    isComplete = initiallyCompleted;
    progress = initialProgress;
    lastSeenProblemId = problemId;
    void refreshProgress(problemId);
    void probeTutor();
  });

  $effect(() => {
    const pid = problemId;
    if (pid === lastSeenProblemId) return;
    lastSeenProblemId = pid;
    phase = 'home';
    isComplete = false;
    progress = null;
    sessionQueue = [];
    void refreshProgress(pid);
  });

  async function refreshProgress(pid: string) {
    if (!browser) return;
    try {
      const { gameService } = await import('$lib/services/index.js');
      progress = await gameService.getProgress(pid);
      isComplete = progress.hasPassed;
    } catch {
      // non-fatal
    }
  }

  async function probeTutor() {
    if (!browser) return;
    try {
      const res = await fetch('/api/tutor/config');
      if (!res.ok) return;
      const cfg = (await res.json()) as { enabled?: boolean };
      tutorEnabled = cfg.enabled === true;
    } catch {
      tutorEnabled = false;
    }
  }

  // ── Session state ─────────────────────────────────────────────────────
  let phase = $state<Phase>('home');
  let mode = $state<Mode>('learn');
  let sessionQueue = $state<string[]>([]);
  let sessionIndex = $state(0);
  let sessionResults = $state<Array<{ scenarioId: string; verdict: 'best' | 'ok' | 'bad' }>>([]);

  /** Re-rolled at each session start so option order differs between runs. */
  let shuffleSeed = $state(1);

  /**
   * Authors list the best line first, so the options are shuffled for display
   * (otherwise "always pick option 1" masters every table). The order is a
   * pure function of the seed, the scenario and its queue slot, so it stays
   * put across re-renders. Attempts are recorded by action text, not index.
   */
  function shuffledOptions<T>(options: T[], key: string): T[] {
    let h = shuffleSeed >>> 0;
    for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 2654435761) >>> 0;
    const out = [...options];
    for (let i = out.length - 1; i > 0; i--) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      h = (h ^ (h >>> 13)) >>> 0; // `^` yields a signed int; keep it unsigned
      const j = h % (i + 1);
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  let currentScenario = $derived.by<GameScenario | null>(() => {
    const id = sessionQueue[sessionIndex];
    const s = scenarios.find((sc) => sc.id === id);
    if (!s) return null;
    return {
      ...s,
      decision: { ...s.decision, options: shuffledOptions(s.decision.options, `${s.id}:${sessionIndex}`) }
    };
  });

  // ── Per-scenario state ────────────────────────────────────────────────
  /** Learn mode: how many coach steps are visible (last one is "active"). */
  let stepIndex = $state(0);
  /** Whether the decision block is visible (always true outside learn mode). */
  let decisionOpen = $state(false);
  let chosenIndex = $state<number | null>(null);
  /** Whether the ideal-line note is expanded. */
  let noteOpen = $state(false);
  /** Practice mode: pattern cue revealed as a hint. */
  let hintOpen = $state(false);

  // Numeric checks, keyed by step index.
  let checkInputs = $state<Record<number, string>>({});
  let checkStatus = $state<Record<number, 'idle' | 'wrong' | 'right' | 'revealed'>>({});

  // Coach mode.
  let coachNote = $state('');
  let coachBusy = $state(false);
  let coachFeedback = $state<GameCoachFeedback | null>(null);
  let coachError = $state<string | null>(null);

  let learnSteps = $derived(mode === 'learn' ? (currentScenario?.learn ?? []) : []);
  let activeStep = $derived(learnSteps[stepIndex] ?? null);
  let allStepsDone = $derived(stepIndex >= learnSteps.length);
  let highlight = $derived.by<'hero' | 'board' | 'pot' | 'villain' | 'none'>(() => {
    if (mode === 'learn' && !allStepsDone && activeStep?.look) return activeStep.look;
    return 'none';
  });
  /** Chess: the active learn step's board annotations (squares/arrows). */
  let stepShow = $derived.by<{ squares?: string[]; arrows?: string[] } | null>(() => {
    if (mode === 'learn' && !allStepsDone && activeStep?.show) return activeStep.show;
    return null;
  });

  /** Geometry: extra ```geom directives the active learn step wants drawn. */
  let stepGeom = $derived(
    mode === 'learn' && !allStepsDone ? (activeStep?.show?.geom ?? '') : ''
  );

  let chosenOption = $derived(
    chosenIndex !== null ? (currentScenario?.decision.options[chosenIndex] ?? null) : null
  );
  let isAnswered = $derived(chosenIndex !== null);
  let isLastScenario = $derived(sessionIndex >= sessionQueue.length - 1);

  function resetScenarioState() {
    stepIndex = 0;
    decisionOpen = mode !== 'learn' || (currentScenario?.learn ?? []).length === 0;
    chosenIndex = null;
    noteOpen = false;
    hintOpen = false;
    checkInputs = {};
    checkStatus = {};
    coachNote = '';
    coachBusy = false;
    coachFeedback = null;
    coachError = null;
  }

  // ── Queue building ────────────────────────────────────────────────────

  /**
   * Practice/Coach queue: due scenarios first (oldest due leading), then new
   * ones up to `newPerSession`, all capped at `maxPerSession`. When nothing is
   * due and nothing is new, fall back to the scenarios closest to falling due
   * so "one more session" always has something to deal.
   */
  function buildSpacedQueue(): string[] {
    const now = Date.now();
    const stateById = new Map((progress?.states ?? []).map((s) => [s.cardId, s]));
    const newCap = game.newPerSession ?? DEFAULT_NEW_PER_SESSION;
    const maxCap = game.maxPerSession ?? DEFAULT_MAX_PER_SESSION;

    const due: { id: string; dueAt: number }[] = [];
    const fresh: string[] = [];
    const later: { id: string; dueAt: number }[] = [];

    for (const s of scenarios) {
      const st = stateById.get(s.id);
      if (!st || st.lastReviewedAt === null) fresh.push(s.id);
      else if (st.dueAt <= now) due.push({ id: s.id, dueAt: st.dueAt });
      else later.push({ id: s.id, dueAt: st.dueAt });
    }

    due.sort((a, b) => a.dueAt - b.dueAt);
    later.sort((a, b) => a.dueAt - b.dueAt);

    let queue = [...due.map((d) => d.id), ...fresh.slice(0, newCap)];
    if (queue.length === 0) queue = later.slice(0, maxCap).map((d) => d.id);
    queue = queue.slice(0, maxCap);
    return interleaveByPattern(queue);
  }

  /** Round-robin scenarios across patterns so one pattern never runs back-to-back
   *  when others are waiting — variety is half the training value. */
  function interleaveByPattern(ids: string[]): string[] {
    const buckets = new Map<string, string[]>();
    for (const id of ids) {
      const pattern = scenarios.find((s) => s.id === id)?.pattern ?? '';
      const bucket = buckets.get(pattern) ?? [];
      bucket.push(id);
      buckets.set(pattern, bucket);
    }
    if (buckets.size <= 1) return ids;
    const out: string[] = [];
    const lists = [...buckets.values()];
    let remaining = ids.length;
    while (remaining > 0) {
      for (const list of lists) {
        const next = list.shift();
        if (next !== undefined) {
          out.push(next);
          remaining -= 1;
        }
      }
    }
    return out;
  }

  function startSession(newMode: Mode) {
    if (scenarios.length === 0) return;
    mode = newMode;
    shuffleSeed = (Math.random() * 2 ** 32) >>> 0;
    sessionQueue = newMode === 'learn' ? scenarios.map((s) => s.id) : buildSpacedQueue();
    if (sessionQueue.length === 0) sessionQueue = scenarios.map((s) => s.id);
    sessionIndex = 0;
    sessionResults = [];
    phase = 'session';
    resetScenarioState();
  }

  function exitSession() {
    phase = sessionResults.length > 0 ? 'done' : 'home';
  }

  function nextScenario() {
    if (isLastScenario) {
      phase = 'done';
      return;
    }
    sessionIndex += 1;
    resetScenarioState();
  }

  // ── Learn steps ───────────────────────────────────────────────────────
  function stepHasOpenCheck(i: number): boolean {
    const step = learnSteps[i];
    if (!step?.check) return false;
    const status = checkStatus[i] ?? 'idle';
    return status !== 'right' && status !== 'revealed';
  }

  function advanceStep() {
    if (stepHasOpenCheck(stepIndex)) return;
    if (stepIndex < learnSteps.length) stepIndex += 1;
    if (stepIndex >= learnSteps.length) decisionOpen = true;
  }

  function submitCheck(i: number) {
    const step = learnSteps[i];
    if (!step?.check) return;
    // String answers (chess squares/moves) compare case-insensitively.
    if (typeof step.check.answer === 'string') {
      const given = (checkInputs[i] ?? '').trim().toLowerCase();
      if (!given) return;
      checkStatus[i] = given === step.check.answer.trim().toLowerCase() ? 'right' : 'wrong';
      return;
    }
    const raw = (checkInputs[i] ?? '').trim().replace(/[%$,]/g, '');
    if (raw === '') return;
    const value = Number(raw);
    if (!Number.isFinite(value)) return;
    const tolerance = step.check.tolerance ?? 0;
    checkStatus[i] = Math.abs(value - step.check.answer) <= tolerance ? 'right' : 'wrong';
  }

  function revealCheck(i: number) {
    checkStatus[i] = 'revealed';
  }

  // ── Decision ──────────────────────────────────────────────────────────
  async function chooseOption(i: number) {
    if (isAnswered || !currentScenario) return;
    const option = currentScenario.decision.options[i];
    if (!option) return;
    chosenIndex = i;
    sessionResults = [...sessionResults, { scenarioId: currentScenario.id, verdict: option.verdict }];

    // Coach mode records after the feedback round-trip so the note and the
    // model's verdict land in the same attempt row.
    if (mode === 'coach') {
      await runCoach(option.action);
      return;
    }
    await recordAttempt(option.action);
  }

  async function recordAttempt(action: string, note?: string, feedback?: string) {
    if (!browser || !currentScenario) return;
    try {
      const { gameService } = await import('$lib/services/index.js');
      const outcome = await gameService.attempt(problemId, {
        scenarioId: currentScenario.id,
        mode,
        action,
        ...(note ? { note } : {}),
        ...(feedback ? { feedback } : {})
      });
      if (outcome) {
        progress = outcome.progress;
        if (outcome.wasNewCompletion) {
          isComplete = true;
          onPassed?.(outcome.progress.learned, outcome.progress.totalScenarios);
        }
      }
    } catch {
      // non-fatal — the session keeps going.
    }
  }

  async function runCoach(action: string) {
    if (!browser || !currentScenario) return;
    coachBusy = true;
    coachError = null;
    let feedbackJson: string | undefined;
    try {
      const { gameService } = await import('$lib/services/index.js');
      const result = await gameService.coach(problemId, {
        scenarioId: currentScenario.id,
        action,
        note: coachNote
      });
      if (result && 'error' in result) {
        coachError = result.error;
      } else if (result) {
        coachFeedback = result;
        feedbackJson = JSON.stringify(result);
      } else {
        coachError = 'The coach did not respond. Your attempt still counts.';
      }
    } finally {
      coachBusy = false;
    }
    await recordAttempt(action, coachNote, feedbackJson);
  }

  // ── Keyboard shortcuts ────────────────────────────────────────────────
  function onKeyDown(e: KeyboardEvent) {
    if (e.defaultPrevented || e.altKey || e.metaKey || e.ctrlKey) return;
    const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase() ?? '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (phase !== 'session' || !currentScenario) return;

    if (!isAnswered && decisionOpen && mode !== 'coach' && /^[1-9]$/.test(e.key)) {
      const i = parseInt(e.key, 10) - 1;
      if (i < currentScenario.decision.options.length) {
        e.preventDefault();
        void chooseOption(i);
      }
      return;
    }
    if (e.key === 'Enter') {
      if (isAnswered && !coachBusy) {
        e.preventDefault();
        nextScenario();
      } else if (mode === 'learn' && !allStepsDone && !stepHasOpenCheck(stepIndex)) {
        e.preventDefault();
        advanceStep();
      }
    }
  }

  // ── Display helpers ───────────────────────────────────────────────────
  /**
   * Verdict wording per variant. Poker talks in money, chess in lines; the
   * critique table is diagnosing a drawing, where "well played" and "costs
   * money" make no sense.
   */
  let verdictCopy = $derived(
    variant === 'geometry'
      ? {
          label: { best: 'Right diagnosis', ok: 'Partly right', bad: 'Misdiagnosis' } as Record<string, string>,
          best: 'Right diagnosis.',
          ok: 'Partly right, but there was a sharper diagnosis.',
          bad: 'That is not the fault in this drawing.',
          bestPrefix: 'The fault',
          tallyOk: 'partly right',
          tallyBad: 'missed',
          comeBack: 'Missed faults come back sooner'
        }
      : variant === 'chess'
        ? {
            label: { best: 'Best move', ok: 'Playable', bad: 'Mistake' } as Record<string, string>,
            best: 'Well played.',
            ok: 'Playable, but there was a better move.',
            bad: 'That move gives something away.',
            bestPrefix: 'Best move',
            tallyOk: 'playable',
            tallyBad: 'mistakes',
            comeBack: 'Mistakes come back sooner'
          }
        : {
            label: { best: 'Best line', ok: 'Playable', bad: 'Costly' } as Record<string, string>,
            best: 'Well played.',
            ok: 'Playable, but there was a better line.',
            bad: 'That line costs money.',
            bestPrefix: 'Best line',
            tallyOk: 'playable',
            tallyBad: 'costly',
            comeBack: 'Costly lines come back sooner'
          }
  );

  function patternName(id: string): string {
    return patternById.get(id)?.name ?? id;
  }

  function patternCue(id: string): string {
    return patternById.get(id)?.cue ?? '';
  }

  let sessionTally = $derived.by(() => {
    const tally = { best: 0, ok: 0, bad: 0 };
    for (const r of sessionResults) tally[r.verdict] += 1;
    return tally;
  });

  let patternRows = $derived.by(() => {
    const rows = new Map<string, { learned: number; total: number }>();
    const stateById = new Map((progress?.states ?? []).map((s) => [s.cardId, s]));
    for (const s of scenarios) {
      const row = rows.get(s.pattern) ?? { learned: 0, total: 0 };
      row.total += 1;
      if (stateById.get(s.id)?.learned) row.learned += 1;
      rows.set(s.pattern, row);
    }
    return [...rows.entries()].map(([id, row]) => ({ id, name: patternName(id), ...row }));
  });

  let dueLabel = $derived.by(() => {
    if (!progress) return null;
    if (progress.due > 0) return `${progress.due} due now`;
    if (progress.nextDueAt) {
      const hours = Math.max(1, Math.round((progress.nextDueAt - Date.now()) / 3_600_000));
      return hours >= 48 ? `next due in ${Math.round(hours / 24)}d` : `next due in ${hours}h`;
    }
    return null;
  });

  async function resetSchedule() {
    if (!browser) return;
    if (!confirm('Start the practice schedule over? Your attempt history and completion stay.')) return;
    const { gameService } = await import('$lib/services/index.js');
    const fresh = await gameService.reset(problemId);
    if (fresh) progress = fresh;
  }

  // ── Explorer ──────────────────────────────────────────────────────────
  let explorerOpen = $state(true);
  let explorerSections = $derived.by<ExplorerSection[]>(() => [
    { id: 'problem', label: 'Briefing', content: problem.tabs.problem }
  ]);
</script>

<svelte:window onkeydown={onKeyDown} />

<div class="game-shell">
  <Header
    crumbs={[
      { label: 'Tracks', href: '/tracks' },
      { label: track.title, href: `/tracks/${track.slug}` },
      { label: problem.title }
    ]}
  />

  <main class="game-main">
    <div class="game-layout">
      <CourseExplorer
        {track}
        currentSlug={problem.slug}
        sections={explorerSections}
        activeSectionId="problem"
        bind:open={explorerOpen}
        onsection={() => { phase = 'home'; }}
        onheading={() => { phase = 'home'; }}
      />

      <article class="game-article">
        <!-- ── Meta header ── -->
        <header class="game-header">
          <div class="game-eyebrow">
            <span class="game-eyebrow-icon" aria-hidden="true">{copy.eyebrowIcon}</span>
            <span>{copy.eyebrowLabel} · {track.title} · Module {problem.order.toString().padStart(2, '0')}</span>
          </div>
          <h1 class="game-title">{game.title ?? problem.title}</h1>
          <div class="game-meta">
            <span class="badge {DIFFICULTY_BADGE[problem.difficulty] ?? 'badge-blue'}">{problem.difficulty}</span>
            <span class="text-xs text-slate-500">{problem.estimatedMinutes} min</span>
            {#if hasScenarios}
              <span class="badge badge-blue">{scenarios.length} {copy.unitPlural}</span>
            {/if}
            {#if hasFreePlay}
              <span class="badge badge-blue">free play</span>
            {/if}
            {#if isComplete}
              <span class="badge badge-green">✓ Completed</span>
            {/if}
            {#each problem.tags as tag}
              <span class="badge badge-blue">{tag}</span>
            {/each}
          </div>
        </header>

        {#if scenarios.length === 0 && !hasFreePlay}
          <div class="game-empty">
            <p>No scenarios found for this practice table. Check that <code>game.yaml</code> exists and is valid.</p>
          </div>

        <!-- ══ Phase: free play ══ -->
        {:else if phase === 'freeplay' && game.freePlay}
          {#if variant === 'chess'}
            <ChessFreePlay config={game.freePlay as ChessFreePlayConfig} onExit={() => (phase = 'home')} />
          {:else}
            <FreePlayTable config={game.freePlay as GameFreePlayConfig} onExit={() => (phase = 'home')} />
          {/if}

        <!-- ══ Phase: home ══ -->
        {:else if phase === 'home'}
          {#if problem.tabs.problem.trim()}
            <section class="game-briefing">
              <MarkdownRenderer content={problem.tabs.problem} variant="study" headingPrefix="problem" />
            </section>
          {/if}

          <!-- Stats -->
          {#if hasScenarios}
          <section class="stat-grid">
            <div class="stat-card">
              <div class="stat-value">{progress?.learned ?? 0}<span class="stat-unit">/{scenarios.length}</span></div>
              <div class="stat-label">
              {variant === 'chess'
                ? 'Positions mastered'
                : variant === 'geometry'
                  ? 'Drawings mastered'
                  : 'Scenarios mastered'}
            </div>
            </div>
            <div class="stat-card" class:stat-card-due={(progress?.due ?? 0) > 0}>
              <div class="stat-value">{progress?.due ?? 0}</div>
              <div class="stat-label">{dueLabel ?? 'Due for review'}</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{progress?.fresh ?? scenarios.length}</div>
              <div class="stat-label">Never played</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{progress?.attempts ?? 0}</div>
              <div class="stat-label">{copy.attemptsLabel}</div>
            </div>
          </section>
          {/if}

          <!-- Mode cards -->
          <section class="mode-grid" class:mode-grid-single={!hasScenarios}>
            {#if hasScenarios}
            <button class="mode-card" onclick={() => startSession('learn')}>
              <span class="mode-icon mode-icon-learn" aria-hidden="true">🎓</span>
              <span class="mode-name">Learn the spots</span>
              <span class="mode-desc">{copy.learnDesc}</span>
              <span class="mode-cta">Start guided session →</span>
            </button>
            <button class="mode-card" onclick={() => startSession('practice')}>
              <span class="mode-icon mode-icon-practice" aria-hidden="true">{copy.practiceIcon}</span>
              <span class="mode-name">Practice</span>
              <span class="mode-desc">{copy.practiceDesc}</span>
              <span class="mode-cta">
                Deal me in{#if (progress?.due ?? 0) > 0}&nbsp;· {progress?.due} due{/if} →
              </span>
            </button>
            <button
              class="mode-card"
              class:mode-card-disabled={!tutorEnabled}
              disabled={!tutorEnabled}
              onclick={() => startSession('coach')}
              title={tutorEnabled ? '' : 'Set OPENROUTER_API_KEY to enable the AI coach.'}
            >
              <span class="mode-icon mode-icon-coach" aria-hidden="true">🤖</span>
              <span class="mode-name">AI coach</span>
              <span class="mode-desc">{copy.coachDesc}</span>
              <span class="mode-cta">
                {tutorEnabled ? 'Open the notebook →' : 'Needs the AI tutor configured'}
              </span>
            </button>
            {/if}
            {#if hasFreePlay}
              <button class="mode-card" onclick={() => (phase = 'freeplay')}>
                <span class="mode-icon" aria-hidden="true">{copy.freePlayIcon}</span>
                <span class="mode-name">{copy.freePlayName}</span>
                <span class="mode-desc">{copy.freePlayDesc}</span>
                <span class="mode-cta">{copy.freePlayCta}</span>
              </button>
            {/if}
          </section>

          <!-- Pattern mastery -->
          {#if patternRows.length > 0}
            <section class="pattern-section">
              <h2 class="section-title">Patterns on this table</h2>
              <div class="pattern-list">
                {#each patternRows as row}
                  <div class="pattern-row">
                    <span class="pattern-name">{row.name}</span>
                    {#if patternCue(row.id)}
                      <span class="pattern-cue">{patternCue(row.id)}</span>
                    {/if}
                    <span class="pattern-count" class:pattern-count-done={row.learned >= row.total}>
                      {row.learned}/{row.total}
                    </span>
                  </div>
                {/each}
              </div>
            </section>
          {/if}

          {#if (progress?.seen ?? 0) > 0}
            <button class="reset-link" onclick={resetSchedule}>Reset practice schedule</button>
          {/if}

        <!-- ══ Phase: session ══ -->
        {:else if phase === 'session' && currentScenario}
          <div class="session-topbar">
            <div class="session-progress-row">
              <span class="session-progress-label">
                {copy.unit} {sessionIndex + 1} of {sessionQueue.length}
              </span>
              <div class="session-bar-track" aria-hidden="true">
                <div
                  class="session-bar-fill"
                  style="width: {((sessionIndex + (isAnswered ? 1 : 0)) / sessionQueue.length) * 100}%"
                ></div>
              </div>
            </div>
            <span class="mode-chip mode-chip-{mode}">
              {mode === 'learn' ? 'Guided' : mode === 'practice' ? 'Practice' : 'AI coach'}
            </span>
            <button class="exit-link" onclick={exitSession}>← Exit</button>
          </div>

          {#if currentScenario.title}
            <div class="scenario-title-row">
              <h2 class="scenario-title">{currentScenario.title}</h2>
              <span class="scenario-pattern">{patternName(currentScenario.pattern)}</span>
            </div>
          {/if}

          {#if variant === 'geometry'}
            <GeometryScenarioStage
              setup={currentScenario.setup as GeometryGameSetup}
              highlight={stepGeom}
            />
          {:else if variant === 'chess'}
            <ChessScenarioStage
              setup={currentScenario.setup as ChessGameSetup}
              {stepShow}
              dealKey={currentScenario.id}
            />
          {:else}
            <PokerTable setup={currentScenario.setup as GameSetup} {highlight} dealKey={currentScenario.id} />
          {/if}

          {#if currentScenario.setup.history?.length}
            <div class="history-log">
              {#each currentScenario.setup.history as line}
                <div class="history-line">{line}</div>
              {/each}
            </div>
          {/if}

          <!-- ── Learn-mode coach steps ── -->
          {#if mode === 'learn' && learnSteps.length > 0}
            <div class="coach-steps">
              {#each learnSteps.slice(0, Math.min(stepIndex + 1, learnSteps.length)) as step, i}
                <div class="coach-bubble" class:coach-bubble-active={i === stepIndex && !allStepsDone}>
                  <span class="coach-avatar" aria-hidden="true">{variant === 'geometry' ? '△' : variant === 'chess' ? '♞' : '♣'}</span>
                  <div class="coach-copy">
                    <MarkdownRenderer content={step.say} variant="compact" />
                    {#if step.check}
                      {@const status = checkStatus[i] ?? 'idle'}
                      <div class="check-block">
                        <label class="check-prompt">
                          <InlineMarkdown content={step.check.prompt} />
                        </label>
                        <div class="check-row">
                          <input
                            class="check-input"
                            type="text"
                            inputmode={typeof step.check.answer === 'string' ? 'text' : 'decimal'}
                            placeholder="?"
                            aria-label="Your answer"
                            bind:value={checkInputs[i]}
                            disabled={status === 'right' || status === 'revealed'}
                            onkeydown={(e) => { if (e.key === 'Enter') { e.preventDefault(); submitCheck(i); } }}
                          />
                          {#if step.check.suffix}<span class="check-suffix">{step.check.suffix}</span>{/if}
                          {#if status !== 'right' && status !== 'revealed'}
                            <button class="btn-check" onclick={() => submitCheck(i)}>Check</button>
                            {#if status === 'wrong'}
                              <button class="btn-reveal" onclick={() => revealCheck(i)}>Show me</button>
                            {/if}
                          {/if}
                        </div>
                        {#if status === 'right'}
                          <div class="check-feedback check-feedback-ok">
                            ✓ Exactly — {step.check.answer}{step.check.suffix ?? ''}.
                          </div>
                        {:else if status === 'revealed'}
                          <div class="check-feedback check-feedback-reveal">
                            It's {step.check.answer}{step.check.suffix ?? ''}.
                            {#if step.check.hint}<InlineMarkdown content={step.check.hint} />{/if}
                          </div>
                        {:else if status === 'wrong'}
                          <div class="check-feedback check-feedback-bad">
                            Not quite{#if step.check.hint}&nbsp;— <InlineMarkdown content={step.check.hint} />{/if}. Try again.
                          </div>
                        {/if}
                      </div>
                    {/if}
                  </div>
                </div>
              {/each}

              {#if !allStepsDone}
                <div class="coach-continue">
                  <button
                    class="cta-primary"
                    onclick={advanceStep}
                    disabled={stepHasOpenCheck(stepIndex)}
                    title={stepHasOpenCheck(stepIndex) ? 'Answer the check first (or reveal it)' : ''}
                  >
                    Continue
                  </button>
                  <span class="kbd-hint"><kbd>Enter</kbd></span>
                </div>
              {/if}
            </div>
          {/if}

          <!-- ── Practice-mode hint ── -->
          {#if mode === 'practice' && !isAnswered && patternCue(currentScenario.pattern)}
            <div class="hint-row">
              {#if hintOpen}
                <div class="hint-box">
                  <span class="hint-label">What to look for</span>
                  {patternCue(currentScenario.pattern)}
                </div>
              {:else}
                <button class="hint-toggle" onclick={() => (hintOpen = true)}>Need a nudge?</button>
              {/if}
            </div>
          {/if}

          <!-- ── Coach-mode notebook ── -->
          {#if mode === 'coach' && !isAnswered}
            <div class="notebook">
              <label class="notebook-label" for="coach-note">
                Your read, in writing — pattern, numbers if relevant, and the plan:
              </label>
              <textarea
                id="coach-note"
                class="notebook-input"
                rows="5"
                placeholder={copy.coachPlaceholder}
                bind:value={coachNote}
              ></textarea>
              <p class="notebook-sub">
                Write it like you'd explain it to a study partner, then pick your action below.
                The coach grades the reasoning, not just the click.
              </p>
            </div>
          {/if}

          <!-- ── Decision ── -->
          {#if decisionOpen || mode !== 'learn'}
            <div class="decision-card">
              <div class="decision-prompt">
                <InlineMarkdown content={currentScenario.decision.prompt} />
              </div>
              <div class="decision-options">
                {#each currentScenario.decision.options as option, i (option.action)}
                  {@const chosen = chosenIndex === i}
                  {@const revealed = isAnswered}
                  <button
                    class="option-btn"
                    class:option-best={revealed && option.verdict === 'best'}
                    class:option-ok={revealed && chosen && option.verdict === 'ok'}
                    class:option-bad={revealed && chosen && option.verdict === 'bad'}
                    class:option-faded={revealed && !chosen && option.verdict !== 'best'}
                    disabled={isAnswered || (mode === 'coach' && coachNote.trim().length < 10)}
                    title={mode === 'coach' && coachNote.trim().length < 10 && !isAnswered
                      ? 'Write your reasoning first — that\'s the exercise.'
                      : ''}
                    onclick={() => void chooseOption(i)}
                  >
                    {#if mode !== 'coach'}<span class="option-key">{i + 1}</span>{/if}
                    <span class="option-action">{option.action}</span>
                    {#if revealed && (chosen || option.verdict === 'best')}
                      <span class="option-verdict option-verdict-{option.verdict}">
                        {verdictCopy.label[option.verdict]}
                      </span>
                    {/if}
                  </button>
                {/each}
              </div>

              {#if isAnswered && chosenOption}
                <div
                  class="why-box"
                  class:why-best={chosenOption.verdict === 'best'}
                  class:why-ok={chosenOption.verdict === 'ok'}
                  class:why-bad={chosenOption.verdict === 'bad'}
                >
                  <div class="why-label">
                    {chosenOption.verdict === 'best'
                      ? verdictCopy.best
                      : chosenOption.verdict === 'ok'
                        ? verdictCopy.ok
                        : verdictCopy.bad}
                  </div>
                  <MarkdownRenderer content={chosenOption.why} variant="compact" />
                  {#if chosenOption.verdict !== 'best'}
                    {@const best = currentScenario.decision.options.find((o) => o.verdict === 'best')}
                    {#if best}
                      <div class="why-best-line">
                        <span class="why-best-label">{verdictCopy.bestPrefix}: {best.action}</span>
                        <MarkdownRenderer content={best.why} variant="compact" />
                      </div>
                    {/if}
                  {/if}
                </div>
              {/if}
            </div>
          {/if}

          <!-- ── AI coach feedback ── -->
          {#if mode === 'coach' && isAnswered}
            {#if coachBusy}
              <div class="coach-wait">
                <span class="coach-spinner" aria-hidden="true"></span>
                The coach is reading your note…
              </div>
            {:else if coachError}
              <div class="coach-error">{coachError}</div>
            {:else if coachFeedback}
              <div class="feedback-card">
                {#if coachFeedback.raw}
                  <MarkdownRenderer content={coachFeedback.raw} variant="compact" />
                {:else}
                  <div class="feedback-header">
                    <div class="align-meter" role="img" aria-label="Alignment {coachFeedback.alignment} out of 100">
                      <div class="align-track">
                        <div
                          class="align-fill"
                          class:align-high={coachFeedback.alignment >= 75}
                          class:align-mid={coachFeedback.alignment >= 45 && coachFeedback.alignment < 75}
                          style="width: {coachFeedback.alignment}%"
                        ></div>
                      </div>
                      <span class="align-num">{coachFeedback.alignment}</span>
                    </div>
                    <p class="feedback-verdict">{coachFeedback.verdict}</p>
                  </div>
                  {#if coachFeedback.strengths.length}
                    <div class="feedback-group feedback-strengths">
                      <div class="feedback-group-label">What you nailed</div>
                      <ul>{#each coachFeedback.strengths as s}<li>{s}</li>{/each}</ul>
                    </div>
                  {/if}
                  {#if coachFeedback.gaps.length}
                    <div class="feedback-group feedback-gaps">
                      <div class="feedback-group-label">What you missed</div>
                      <ul>{#each coachFeedback.gaps as g}<li>{g}</li>{/each}</ul>
                    </div>
                  {/if}
                  {#if coachFeedback.corrections.length}
                    <div class="feedback-group feedback-corrections">
                      <div class="feedback-group-label">Corrections</div>
                      <ul>{#each coachFeedback.corrections as c}<li>{c}</li>{/each}</ul>
                    </div>
                  {/if}
                {/if}
              </div>
            {/if}
          {/if}

          <!-- ── Ideal line + next ── -->
          {#if isAnswered && !coachBusy}
            {#if currentScenario.note && mode !== 'coach'}
              <div class="note-card">
                <button class="note-toggle" onclick={() => (noteOpen = !noteOpen)} aria-expanded={noteOpen}>
                  <span>How a pro would think it through</span>
                  <span aria-hidden="true">{noteOpen ? '▴' : '▾'}</span>
                </button>
                {#if noteOpen}
                  <div class="note-body">
                    <MarkdownRenderer content={currentScenario.note} variant="compact" />
                  </div>
                {/if}
              </div>
            {/if}

            <div class="next-row">
              <span class="kbd-hint kbd-hint-inline"><kbd>Enter</kbd> {isLastScenario ? 'to finish' : copy.enterHint}</span>
              <button class="cta-primary" onclick={nextScenario}>
                {isLastScenario ? 'Finish session' : copy.nextLabel}
              </button>
            </div>
          {/if}

        <!-- ══ Phase: done ══ -->
        {:else if phase === 'done'}
          <section class="done-hero" class:done-hero-strong={sessionTally.bad === 0 && sessionResults.length > 0}>
            <div class="done-icon" aria-hidden="true">
              {sessionTally.bad === 0 && sessionResults.length > 0 ? copy.doneIcon : copy.doneIconAlt}
            </div>
            <div class="done-copy">
              <div class="done-eyebrow">Session complete</div>
              <div class="done-score">
                <span class="done-tally done-tally-best">{sessionTally.best} best</span>
                <span class="done-tally done-tally-ok">{sessionTally.ok} {verdictCopy.tallyOk}</span>
                <span class="done-tally done-tally-bad">{sessionTally.bad} {verdictCopy.tallyBad}</span>
              </div>
              <p class="done-sub">
                {#if isComplete}
                  {copy.masteredLine}
                {:else if mode === 'learn'}
                  Guided sessions teach, but they don't count as mastered — Practice
                  mode is where {copy.unitPlural} get checked off, cold.
                {:else if progress}
                  {progress.learned}/{progress.totalScenarios} {copy.unitPlural} mastered so far.
                  {verdictCopy.comeBack} — that's the schedule working.
                {/if}
              </p>
            </div>
          </section>

          <section class="done-actions">
            <button class="cta-primary" onclick={() => startSession(mode)}>↻ Another session</button>
            <button class="cta-secondary" onclick={() => (phase = 'home')}>Back to the lobby</button>
            {#if isComplete && nextProblem}
              <a class="cta-secondary" href="/tracks/{track.slug}/problems/{nextProblem.slug}">Next module →</a>
            {/if}
          </section>
        {/if}

        <footer class="game-footer">
          <ProblemNav trackSlug={track.slug} {prevProblem} {nextProblem} />
        </footer>
      </article>
    </div>
  </main>
</div>

<style>
  .game-shell {
    display: flex;
    flex-direction: column;
    min-height: 0;
    height: 100%;
    overflow: hidden;
    overscroll-behavior: none;
    background: rgb(var(--jc-bg5));
  }

  .game-main {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
  }

  .game-layout {
    min-height: 100%;
    display: flex;
    align-items: stretch;
  }

  .game-layout :global(.course-explorer) {
    position: sticky;
    top: 0;
    align-self: flex-start;
    height: calc(100dvh - 56px);
    max-height: calc(100dvh - 56px);
  }

  .game-article {
    width: min(100%, 860px);
    max-width: 860px;
    margin: 0 auto;
    padding: 2rem 1.5rem 4rem;
  }

  /* ── Header ── */
  .game-header {
    padding-bottom: 1.25rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
  }

  .game-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-size: 0.7rem;
    font-weight: 600;
    color: rgb(var(--jc-green-400));
    margin-bottom: 0.75rem;
    padding: 0.2rem 0.55rem 0.2rem 0.45rem;
    background: rgb(var(--jc-green-400) / 0.08);
    border: 1px solid rgb(var(--jc-green-400) / 0.25);
    border-radius: 999px;
  }
  .game-eyebrow-icon { font-size: 0.85rem; }

  .game-title {
    font-size: 2rem;
    line-height: 1.15;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    margin: 0 0 1rem;
    letter-spacing: -0.01em;
  }

  .game-meta {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
  }

  .game-empty {
    padding: 2rem;
    color: rgb(var(--jc-slate-500));
    font-size: 0.9rem;
    text-align: center;
    background: rgb(var(--jc-panel));
    border: 1px dashed rgb(var(--jc-slate-800));
    border-radius: 10px;
  }

  .game-briefing { margin-bottom: 1.5rem; }

  /* ── Stats ── */
  .stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.25rem;
  }
  @media (max-width: 560px) {
    .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }

  .stat-card {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 0.85rem;
    text-align: center;
  }
  .stat-card-due {
    border-color: rgb(var(--jc-amber-400) / 0.4);
    background: rgb(var(--jc-amber-400) / 0.06);
  }
  .stat-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
  }
  .stat-unit {
    font-size: 0.85rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
  }
  .stat-label {
    font-size: 0.68rem;
    color: rgb(var(--jc-slate-400));
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.25rem;
  }

  /* ── Mode cards ── */
  .mode-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.75rem;
  }
  .mode-grid-single { grid-template-columns: minmax(0, 1fr); max-width: 440px; }
  @media (max-width: 720px) {
    .mode-grid { grid-template-columns: 1fr; }
  }

  .mode-card {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.45rem;
    text-align: left;
    background: linear-gradient(180deg, rgb(var(--jc-emerald-700) / 0.12), rgb(var(--jc-panel)) 70%);
    border: 1px solid rgb(var(--jc-emerald-700) / 0.45);
    border-radius: 14px;
    padding: 1.1rem 1.1rem 1rem;
    cursor: pointer;
    transition: transform 120ms ease, border-color 120ms ease, box-shadow 120ms ease;
  }
  .mode-card:hover:not(:disabled) {
    transform: translateY(-2px);
    border-color: rgb(var(--jc-emerald-600));
    box-shadow: 0 10px 24px rgb(var(--jc-bg0) / 0.35);
  }
  .mode-card-disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }

  .mode-icon { font-size: 1.5rem; line-height: 1; }
  .mode-name {
    color: rgb(var(--jc-slate-100));
    font-size: 1rem;
    font-weight: 700;
  }
  .mode-desc {
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    line-height: 1.55;
    flex: 1;
  }
  .mode-cta {
    color: rgb(var(--jc-green-400));
    font-size: 0.8rem;
    font-weight: 700;
  }

  /* ── Patterns ── */
  .section-title {
    font-size: 1rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-200));
    margin: 0 0 0.75rem;
  }

  .pattern-section { margin-bottom: 1.5rem; }

  .pattern-list {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }

  .pattern-row {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 8px;
    padding: 0.55rem 0.85rem;
  }
  .pattern-name {
    color: rgb(var(--jc-slate-200));
    font-size: 0.85rem;
    font-weight: 650;
    white-space: nowrap;
  }
  .pattern-cue {
    color: rgb(var(--jc-slate-500));
    font-size: 0.75rem;
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .pattern-count {
    margin-left: auto;
    color: rgb(var(--jc-slate-400));
    font-size: 0.75rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
  }
  .pattern-count-done { color: rgb(var(--jc-green-400)); }

  .reset-link {
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-500));
    font-size: 0.75rem;
    cursor: pointer;
    padding: 0.2rem 0;
    text-decoration: underline dotted;
  }
  .reset-link:hover { color: rgb(var(--jc-slate-300)); }

  /* ── Session topbar ── */
  .session-topbar {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 1rem;
  }
  .session-progress-row {
    flex: 1;
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }
  .session-progress-label {
    font-size: 0.75rem;
    color: rgb(var(--jc-slate-400));
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .session-bar-track {
    flex: 1;
    height: 5px;
    background: rgb(var(--jc-slate-800));
    border-radius: 999px;
    overflow: hidden;
  }
  .session-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, rgb(var(--jc-green-500)), rgb(var(--jc-green-400)));
    border-radius: 999px;
    transition: width 280ms cubic-bezier(0.22, 1, 0.36, 1);
  }

  .mode-chip {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-radius: 999px;
    padding: 0.2rem 0.6rem;
  }
  .mode-chip-learn { color: rgb(var(--jc-blue-300)); background: rgb(var(--jc-blue-400) / 0.12); border: 1px solid rgb(var(--jc-blue-400) / 0.3); }
  .mode-chip-practice { color: rgb(var(--jc-green-300)); background: rgb(var(--jc-green-500) / 0.12); border: 1px solid rgb(var(--jc-green-500) / 0.3); }
  .mode-chip-coach { color: rgb(var(--jc-violet-300)); background: rgb(var(--jc-violet-500) / 0.12); border: 1px solid rgb(var(--jc-violet-500) / 0.3); }

  .exit-link {
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-500));
    font-size: 0.78rem;
    cursor: pointer;
    padding: 0.2rem 0.4rem;
    border-radius: 4px;
  }
  .exit-link:hover { color: rgb(var(--jc-slate-300)); background: rgb(var(--jc-slate-800)); }

  .scenario-title-row {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
  }
  .scenario-title {
    font-size: 1.05rem;
    font-weight: 650;
    color: rgb(var(--jc-slate-200));
    margin: 0;
  }
  .scenario-pattern {
    color: rgb(var(--jc-slate-500));
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
  }

  .history-log {
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 0.65rem 0.95rem;
    margin: 0.25rem 0 1rem;
  }
  .history-line {
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    line-height: 1.6;
  }
  .history-line + .history-line {
    border-top: 1px dashed rgb(var(--jc-line2));
    margin-top: 0.3rem;
    padding-top: 0.3rem;
  }

  /* ── Coach steps ── */
  .coach-steps {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    margin-bottom: 1rem;
  }

  .coach-bubble {
    display: flex;
    gap: 0.65rem;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
    animation: bubble-in 300ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .coach-bubble-active {
    border-color: rgb(var(--jc-blue-400) / 0.45);
    box-shadow: 0 0 0 1px rgb(var(--jc-blue-400) / 0.15);
  }
  @keyframes bubble-in {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .coach-avatar {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: linear-gradient(160deg, rgb(var(--jc-emerald-700)), rgb(var(--jc-emerald-900)));
    color: rgb(var(--jc-emerald-200));
    font-size: 0.9rem;
    flex-shrink: 0;
  }

  .coach-copy {
    flex: 1;
    min-width: 0;
    color: rgb(var(--jc-slate-300));
    font-size: 0.9rem;
    line-height: 1.6;
  }
  .coach-copy :global(.prose) { padding: 0; }

  .coach-continue {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding-left: 2.6rem;
  }

  /* ── Checks ── */
  .check-block {
    margin-top: 0.6rem;
    background: rgb(var(--jc-bg5) / 0.7);
    border: 1px solid rgb(var(--jc-slate-700) / 0.6);
    border-radius: 8px;
    padding: 0.6rem 0.75rem;
  }
  .check-prompt {
    display: block;
    color: rgb(var(--jc-slate-200));
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.45rem;
  }
  .check-row {
    display: flex;
    align-items: center;
    gap: 0.45rem;
  }
  .check-input {
    width: 90px;
    background: rgb(var(--jc-bg1));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 6px;
    color: rgb(var(--jc-slate-100));
    padding: 0.35rem 0.55rem;
    font-size: 0.9rem;
    font-variant-numeric: tabular-nums;
  }
  .check-input:focus { outline: none; border-color: rgb(var(--jc-blue-400)); }
  .check-suffix { color: rgb(var(--jc-slate-400)); font-size: 0.85rem; }
  .btn-check {
    background: rgb(var(--jc-slate-800));
    border: 1px solid rgb(var(--jc-slate-700));
    color: rgb(var(--jc-slate-200));
    border-radius: 6px;
    padding: 0.32rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 650;
    cursor: pointer;
  }
  .btn-check:hover { border-color: rgb(var(--jc-blue-400)); }
  .btn-reveal {
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-500));
    font-size: 0.75rem;
    cursor: pointer;
    text-decoration: underline dotted;
  }
  .btn-reveal:hover { color: rgb(var(--jc-slate-300)); }
  .check-feedback {
    margin-top: 0.45rem;
    font-size: 0.8rem;
    line-height: 1.5;
  }
  .check-feedback-ok { color: rgb(var(--jc-green-400)); }
  .check-feedback-bad { color: rgb(var(--jc-amber-400)); }
  .check-feedback-reveal { color: rgb(var(--jc-slate-400)); }

  /* ── Hint ── */
  .hint-row { margin-bottom: 1rem; }
  .hint-toggle {
    background: transparent;
    border: 1px dashed rgb(var(--jc-slate-700));
    color: rgb(var(--jc-slate-400));
    border-radius: 999px;
    padding: 0.3rem 0.8rem;
    font-size: 0.78rem;
    cursor: pointer;
  }
  .hint-toggle:hover { color: rgb(var(--jc-slate-200)); border-color: rgb(var(--jc-blue-400)); }
  .hint-box {
    background: rgb(var(--jc-blue-400) / 0.06);
    border: 1px solid rgb(var(--jc-blue-400) / 0.25);
    border-radius: 10px;
    padding: 0.6rem 0.85rem;
    color: rgb(var(--jc-slate-300));
    font-size: 0.85rem;
    line-height: 1.55;
  }
  .hint-label {
    display: block;
    color: rgb(var(--jc-blue-300));
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.2rem;
  }

  /* ── Notebook (coach mode) ── */
  .notebook { margin-bottom: 1rem; }
  .notebook-label {
    display: block;
    color: rgb(var(--jc-slate-200));
    font-size: 0.88rem;
    font-weight: 650;
    margin-bottom: 0.45rem;
  }
  .notebook-input {
    width: 100%;
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-slate-700) / 0.75);
    border-radius: 10px;
    color: rgb(var(--jc-slate-100));
    padding: 0.7rem 0.85rem;
    font-size: 0.9rem;
    line-height: 1.6;
    resize: vertical;
  }
  .notebook-input:focus { outline: none; border-color: rgb(var(--jc-violet-500)); }
  .notebook-sub {
    margin: 0.4rem 0 0;
    color: rgb(var(--jc-slate-500));
    font-size: 0.75rem;
  }

  /* ── Decision ── */
  .decision-card {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 1rem;
  }
  .decision-prompt {
    color: rgb(var(--jc-slate-100));
    font-size: 1rem;
    font-weight: 650;
    margin-bottom: 0.85rem;
    line-height: 1.5;
  }
  .decision-options {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
  }

  .option-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 10px;
    background: rgb(var(--jc-bg5));
    color: rgb(var(--jc-slate-200));
    font-size: 0.92rem;
    font-weight: 650;
    padding: 0.65rem 1rem;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease, transform 120ms ease, opacity 120ms ease;
  }
  .option-btn:hover:not(:disabled) {
    border-color: rgb(var(--jc-green-400));
    background: rgb(var(--jc-green-400) / 0.06);
    transform: translateY(-1px);
  }
  .option-btn:disabled { cursor: default; }
  .option-best {
    border-color: rgb(var(--jc-green-500));
    background: rgb(var(--jc-green-500) / 0.1);
    color: rgb(var(--jc-green-200));
  }
  .option-ok {
    border-color: rgb(var(--jc-yellow-500));
    background: rgb(var(--jc-yellow-500) / 0.1);
    color: rgb(var(--jc-amber-200));
  }
  .option-bad {
    border-color: rgb(var(--jc-red-500));
    background: rgb(var(--jc-red-500) / 0.1);
    color: rgb(var(--jc-red-200));
  }
  .option-faded { opacity: 0.5; }

  .option-key {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.35rem;
    height: 1.35rem;
    border-radius: 5px;
    background: rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-400));
    font-size: 0.7rem;
    font-weight: 700;
  }

  .option-verdict {
    font-size: 0.65rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-radius: 999px;
    padding: 0.12rem 0.45rem;
  }
  .option-verdict-best { background: rgb(var(--jc-green-500) / 0.2); color: rgb(var(--jc-green-300)); }
  .option-verdict-ok { background: rgb(var(--jc-yellow-500) / 0.2); color: rgb(var(--jc-yellow-300)); }
  .option-verdict-bad { background: rgb(var(--jc-red-500) / 0.2); color: rgb(var(--jc-red-300)); }

  .why-box {
    margin-top: 1rem;
    border-left: 3px solid rgb(var(--jc-slate-700));
    border-radius: 10px;
    background: rgb(var(--jc-bg5) / 0.7);
    padding: 0.85rem 1rem;
    font-size: 0.88rem;
    color: rgb(var(--jc-slate-300));
    line-height: 1.6;
  }
  .why-box :global(.prose) { padding: 0; }
  .why-best { border-left-color: rgb(var(--jc-green-500)); background: rgb(var(--jc-green-500) / 0.05); }
  .why-ok { border-left-color: rgb(var(--jc-yellow-500)); background: rgb(var(--jc-yellow-500) / 0.05); }
  .why-bad { border-left-color: rgb(var(--jc-red-500)); background: rgb(var(--jc-red-500) / 0.05); }
  .why-label {
    font-size: 0.78rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.4rem;
  }
  .why-best .why-label { color: rgb(var(--jc-green-400)); }
  .why-ok .why-label { color: rgb(var(--jc-yellow-400)); }
  .why-bad .why-label { color: rgb(var(--jc-red-400)); }

  .why-best-line {
    margin-top: 0.7rem;
    padding-top: 0.7rem;
    border-top: 1px dashed rgb(var(--jc-slate-700) / 0.6);
  }
  .why-best-label {
    display: block;
    color: rgb(var(--jc-green-400));
    font-size: 0.75rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
  }

  /* ── Coach feedback ── */
  .coach-wait {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.85rem;
    padding: 0.85rem 1rem;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    margin-bottom: 1rem;
  }
  .coach-spinner {
    width: 14px;
    height: 14px;
    border-radius: 999px;
    border: 2px solid rgb(var(--jc-slate-700));
    border-top-color: rgb(var(--jc-violet-300));
    animation: spin 700ms linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .coach-error {
    color: rgb(var(--jc-red-300));
    font-size: 0.85rem;
    padding: 0.85rem 1rem;
    background: rgb(var(--jc-red-500) / 0.06);
    border: 1px solid rgb(var(--jc-red-500) / 0.3);
    border-radius: 10px;
    margin-bottom: 1rem;
  }

  .feedback-card {
    background: linear-gradient(180deg, rgb(var(--jc-violet-500) / 0.07), rgb(var(--jc-panel)) 60%);
    border: 1px solid rgb(var(--jc-violet-500) / 0.3);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 1rem;
  }
  .feedback-header { margin-bottom: 0.85rem; }
  .align-meter {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.5rem;
  }
  .align-track {
    flex: 1;
    height: 10px;
    background: rgb(var(--jc-slate-800));
    border-radius: 999px;
    overflow: hidden;
  }
  .align-fill {
    height: 100%;
    background: linear-gradient(90deg, rgb(var(--jc-red-500)), rgb(var(--jc-red-400)));
    border-radius: 999px;
    transition: width 700ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .align-fill.align-mid { background: linear-gradient(90deg, rgb(var(--jc-yellow-600)), rgb(var(--jc-yellow-400))); }
  .align-fill.align-high { background: linear-gradient(90deg, rgb(var(--jc-green-500)), rgb(var(--jc-green-400))); }
  .align-num {
    color: rgb(var(--jc-slate-100));
    font-size: 1.1rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    min-width: 2.2rem;
    text-align: right;
  }
  .feedback-verdict {
    margin: 0;
    color: rgb(var(--jc-slate-200));
    font-size: 0.92rem;
    line-height: 1.55;
  }
  .feedback-card :global(.prose) { padding: 0; }

  .feedback-group { margin-top: 0.75rem; }
  .feedback-group-label {
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.3rem;
  }
  .feedback-strengths .feedback-group-label { color: rgb(var(--jc-green-400)); }
  .feedback-gaps .feedback-group-label { color: rgb(var(--jc-yellow-400)); }
  .feedback-corrections .feedback-group-label { color: rgb(var(--jc-red-400)); }
  .feedback-group ul {
    margin: 0;
    padding-left: 1.1rem;
    color: rgb(var(--jc-slate-300));
    font-size: 0.85rem;
    line-height: 1.6;
  }

  /* ── Ideal-line note ── */
  .note-card {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    margin-bottom: 1rem;
    overflow: hidden;
  }
  .note-toggle {
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    background: transparent;
    border: none;
    color: rgb(var(--jc-blue-300));
    font-size: 0.85rem;
    font-weight: 650;
    padding: 0.7rem 1rem;
    cursor: pointer;
  }
  .note-toggle:hover { background: rgb(var(--jc-slate-400) / 0.05); }
  .note-body {
    padding: 0.25rem 1rem 0.95rem;
    color: rgb(var(--jc-slate-300));
    font-size: 0.88rem;
    line-height: 1.65;
    border-top: 1px solid rgb(var(--jc-slate-800));
  }
  .note-body :global(.prose) { padding: 0; }

  .next-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    justify-content: flex-end;
    margin-bottom: 1rem;
  }

  /* ── Done ── */
  .done-hero {
    display: flex;
    align-items: center;
    gap: 1.1rem;
    background: linear-gradient(180deg, rgb(var(--jc-blue-400) / 0.06), rgb(var(--jc-panel)) 70%);
    border: 1px solid rgb(var(--jc-blue-400) / 0.2);
    border-radius: 14px;
    padding: 1.4rem;
    margin-bottom: 1.25rem;
  }
  .done-hero-strong {
    background: linear-gradient(180deg, rgb(var(--jc-green-500) / 0.08), rgb(var(--jc-panel)) 70%);
    border-color: rgb(var(--jc-green-500) / 0.3);
  }
  .done-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 54px;
    height: 54px;
    border-radius: 999px;
    background: rgb(var(--jc-slate-400) / 0.1);
    color: rgb(var(--jc-slate-200));
    font-size: 1.5rem;
    flex-shrink: 0;
  }
  .done-eyebrow {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgb(var(--jc-slate-400));
    margin-bottom: 0.35rem;
  }
  .done-score {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .done-tally {
    font-size: 0.8rem;
    font-weight: 700;
    border-radius: 999px;
    padding: 0.22rem 0.65rem;
    font-variant-numeric: tabular-nums;
  }
  .done-tally-best { background: rgb(var(--jc-green-500) / 0.15); color: rgb(var(--jc-green-300)); }
  .done-tally-ok { background: rgb(var(--jc-yellow-500) / 0.15); color: rgb(var(--jc-yellow-300)); }
  .done-tally-bad { background: rgb(var(--jc-red-500) / 0.15); color: rgb(var(--jc-red-300)); }
  .done-sub {
    margin: 0.5rem 0 0;
    color: rgb(var(--jc-slate-400));
    font-size: 0.85rem;
    line-height: 1.55;
  }

  .done-actions {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
  }

  /* ── Shared CTAs / hints ── */
  .cta-primary {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: linear-gradient(180deg, rgb(var(--jc-green-600)), rgb(var(--jc-green-700)));
    color: #fff;
    border: 1px solid rgb(var(--jc-green-500) / 0.4);
    box-shadow: 0 1px 0 rgba(255, 255, 255, 0.08) inset, 0 6px 16px rgb(var(--jc-green-700) / 0.28);
    padding: 0.6rem 1.1rem;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
    transition: transform 80ms ease, box-shadow 120ms ease;
  }
  .cta-primary:hover:not(:disabled) {
    box-shadow: 0 1px 0 rgba(255, 255, 255, 0.1) inset, 0 8px 20px rgb(var(--jc-green-700) / 0.36);
  }
  .cta-primary:active { transform: translateY(1px); }
  /* Paper inverts the shade ramp; keep white text on a dark fill there. */
  :global([data-theme='paper']) .cta-primary {
    background: linear-gradient(180deg, rgb(var(--jc-green-300)), rgb(var(--jc-green-200)));
  }
  .cta-primary:disabled { opacity: 0.55; cursor: not-allowed; }

  .cta-secondary {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgb(var(--jc-panel));
    color: rgb(var(--jc-slate-200));
    border: 1px solid rgb(var(--jc-slate-700));
    padding: 0.55rem 0.95rem;
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.88rem;
    text-decoration: none;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease;
  }
  .cta-secondary:hover { border-color: rgb(var(--jc-green-400)); background: rgb(var(--jc-green-500) / 0.08); }

  .kbd-hint {
    font-size: 0.72rem;
    color: rgb(var(--jc-slate-500));
  }
  .kbd-hint-inline { margin-right: auto; }
  kbd {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.1rem;
    padding: 0.05rem 0.35rem;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    color: rgb(var(--jc-slate-300));
    background: rgb(var(--jc-slate-800));
    border: 1px solid rgb(var(--jc-slate-700));
    border-bottom-width: 2px;
    border-radius: 4px;
    line-height: 1;
  }

  .game-footer {
    margin-top: 2rem;
    padding-top: 2rem;
    border-top: 1px solid rgb(var(--jc-slate-800));
  }
</style>
