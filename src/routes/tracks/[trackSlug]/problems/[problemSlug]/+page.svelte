<script lang="ts">
  /**
   * Problem page — the main exercise view.
   *
   * Layout:
   *   Header
   *   SplitPane
   *     left:  TabGroup (Problem / Theory / Tips) + ProblemNav
   *     right: LanguageSwitcher + CodeEditor + action bar + OutputPanel
   *
   * All persistence (drafts, run history, submissions) is handled client-side
   * via the service layer. The server only supplies static course content.
   */
  import { onDestroy, onMount, tick, untrack } from 'svelte';
  import { browser } from '$app/environment';
  import { beforeNavigate } from '$app/navigation';

  import Header from '$lib/components/Header.svelte';
  import CourseExplorer, { type ExplorerSection } from '$lib/components/CourseExplorer.svelte';
  import SplitPane from '$lib/components/SplitPane.svelte';
  import TabGroup from '$lib/components/TabGroup.svelte';
  import MarkdownRenderer from '$lib/components/MarkdownRenderer.svelte';
  import { highlightCode } from '$lib/markdown/highlightCode.js';
  import CodeEditor from '$lib/components/CodeEditor.svelte';
  import LanguageSwitcher from '$lib/components/LanguageSwitcher.svelte';
  import OutputPanel from '$lib/components/OutputPanel.svelte';
  import ProblemNav from '$lib/components/ProblemNav.svelte';
  import ReadingView from '$lib/components/ReadingView.svelte';
  import QuizView from '$lib/components/QuizView.svelte';
  import DrillView from '$lib/components/DrillView.svelte';
  import FlashcardsView from '$lib/components/FlashcardsView.svelte';
  import GameView from '$lib/components/GameView.svelte';
  import ConstructionView from '$lib/components/ConstructionView.svelte';
  import RewardToast from '$lib/components/RewardToast.svelte';
  import StudyTimeTracker from '$lib/components/StudyTimeTracker.svelte';
  import ConfirmDialog from '$lib/components/ConfirmDialog.svelte';
  import TutorPanel from '$lib/components/TutorPanel.svelte';
  import RlVizPanel from '$lib/components/rl/RlVizPanel.svelte';

  import { parseGraderMessage } from '$lib/execution/graderDiff.js';

  import type { Language } from '$lib/types/course.js';
  import type { RunSnapshot, SubmitSnapshot, RunResult, SubmitResult } from '$lib/types/execution.js';
  import type { Achievement } from '$lib/types/gamification.js';
  import type {
    LogChunk,
    ResourceLimits,
    SandboxCapabilities,
    SandboxMode,
    SessionRecord,
    SessionStatus
  } from '$lib/types/sandbox.js';
  import type { PageData } from './$types';

  const POINTS_BY_DIFFICULTY: Record<string, number> = {
    beginner: 10,
    intermediate: 20,
    advanced: 35
  };

  let { data }: { data: PageData } = $props();

  let track        = $derived(data.track);
  let problem      = $derived(data.problem);
  let prevProblem  = $derived(data.prevProblem);
  let nextProblem  = $derived(data.nextProblem);
  let isReading    = $derived(problem.type === 'reading');
  let isAssessment = $derived(problem.type === 'quiz' || problem.type === 'test');
  let isDrill      = $derived(problem.type === 'drill');
  let isDeck       = $derived(problem.type === 'flashcards');
  let isGame       = $derived(problem.type === 'game');
  let isConstruct  = $derived(problem.type === 'construction');

  /**
   * Every module type that has no editor, runner, drafts or run history.
   * Written once: this test appeared in four places, and when `construction`
   * was added it reached only one of them - so drafting-table pages were
   * loading Monaco state, hitting IndexedDB for submissions, and swallowing
   * Ctrl+S for a code runner that was not on the page.
   */
  let isNonCoding = $derived(isReading || isAssessment || isDrill || isDeck || isGame || isConstruct);

  // ── Problem ID ────────────────────────────────────────────────────────
  let problemId = $derived(`${track.slug}/${problem.slug}`);

  // ── Language state ────────────────────────────────────────────────────
  let currentLanguage = $state<Language>('python');
  // Set proper default once problem is available (skipped for reading/assessment modules,
  // which have no editor and may carry placeholder language values).
  $effect.pre(() => {
    if (!isNonCoding) currentLanguage = problem.defaultLanguage;
  });

  // ── Editor ref ────────────────────────────────────────────────────────
  let editorRef = $state<CodeEditor | undefined>(undefined);
  /** Coding pages highlight untagged fences and code-shaped inline code in the module's language. */
  let proseCodeLanguage = $derived(isNonCoding ? undefined : problem.defaultLanguage);
  let editorInitialValue = $derived(problem.starterCode[problem.defaultLanguage] ?? '');

  // ── Output state ─────────────────────────────────────────────────────
  let latestRun = $state<RunSnapshot | null>(null);
  let latestSubmit = $state<SubmitSnapshot | null>(null);
  let submissions = $state<SubmitSnapshot[]>([]); // accepted only, for the dropdown

  // ── Submissions dropdown ──────────────────────────────────────────────
  let showSubmissions = $state(false);

  // ── Reset starter-code confirmation ───────────────────────────────────
  let showResetConfirm = $state(false);

  function openResetConfirm() {
    showResetConfirm = true;
  }

  async function performReset() {
    if (!editorRef) return;
    const starter = problem.starterCode[currentLanguage] ?? '';
    // keepUndo: Ctrl+Z brings the user's work back if they hit Reset by mistake.
    editorRef.setValue(starter, { keepUndo: true });
    markDirty(starter);
    await flushDraft();
  }

  // ── Running / submitting state ────────────────────────────────────────
  let isRunning = $state(false);
  let isSubmitting = $state(false);

  /**
   * The id of the currently in-flight sandbox session, or null if nothing
   * is running. We track this so the navigation/unmount handlers can
   * dispatch a cancel to the server (which tree-kills the child process
   * even when the SSE connection is already torn down).
   */
  let activeSessionId = $state<string | null>(null);
  /** Unsubscribe callback for the active SSE log stream. */
  let unsubscribeStream: (() => void) | null = null;
  /** Stable status string from the most recent SSE `status` event. */
  let liveStatus = $state<SessionStatus | null>(null);

  function isExecutionLive(): boolean {
    return activeSessionId !== null;
  }

  // ── Run mode + resource picker ────────────────────────────────────────
  //
  // Per-track preference: stored on the server in `sandbox_preferences`,
  // seeded on mount via GET /api/sandbox/preferences/[trackSlug] and pushed
  // back via PUT whenever the user changes anything. The defaults come from
  // `defaultResourcesFor(mode)` on the server side; we mirror the same
  // numbers here so the UI never has to wait for a fetch before being
  // usable.

  const DEFAULT_RESOURCES: Record<SandboxMode, ResourceLimits> = {
    baremetal:    { memoryMb: 0,      cpus: 0, gpu: 'none', timeoutMs: 60_000   },
    docker:       { memoryMb: 4096,   cpus: 2, gpu: 'none', timeoutMs: 600_000  },
    'docker-gpu': { memoryMb: 16_384, cpus: 4, gpu: 'all',  timeoutMs: 1_200_000 }
  };

  let runMode = $state<SandboxMode>('baremetal');
  let memoryMb = $state<number>(DEFAULT_RESOURCES.baremetal.memoryMb);
  let cpus = $state<number>(DEFAULT_RESOURCES.baremetal.cpus);
  let timeoutMs = $state<number>(DEFAULT_RESOURCES.baremetal.timeoutMs);
  let gpuDevice = $state<'all' | number>('all');
  let showAdvanced = $state(false);

  let capabilities = $state<SandboxCapabilities | null>(null);
  /** Per-session-only dismissal of the "Docker not detected" banner. */
  let dockerBannerDismissed = $state(false);
  /** Suppresses the PUT during the initial preference seed. */
  let preferenceLoaded = $state(false);

  function modeLabel(mode: SandboxMode): string {
    if (mode === 'baremetal') return 'baremetal';
    if (mode === 'docker') return 'container';
    if (mode === 'docker-gpu') return 'container + GPU';
    return mode;
  }

  function isModeAvailable(mode: SandboxMode): boolean {
    if (mode === 'baremetal') return true;
    if (!capabilities) return true; // optimistic until probed
    if (mode === 'docker') return capabilities.docker.available;
    if (mode === 'docker-gpu') return capabilities.docker.available && capabilities.gpu.available;
    return false;
  }

  function modeUnavailableReason(mode: SandboxMode): string {
    if (!capabilities) return '';
    if (mode === 'docker' && !capabilities.docker.available) {
      return capabilities.docker.reason ?? 'Docker not available';
    }
    if (mode === 'docker-gpu') {
      if (!capabilities.docker.available) return capabilities.docker.reason ?? 'Docker not available';
      if (!capabilities.gpu.available) return capabilities.gpu.reason ?? 'GPU passthrough not available';
    }
    return '';
  }

  /**
   * Apply the per-mode defaults to the local sliders. Used both on the
   * initial preference fetch and whenever the user picks a different
   * mode from the segmented control.
   */
  function applyModeDefaults(mode: SandboxMode) {
    const d = DEFAULT_RESOURCES[mode];
    memoryMb = d.memoryMb;
    cpus = d.cpus;
    timeoutMs = d.timeoutMs;
    if (mode === 'docker-gpu') {
      gpuDevice = 'all';
    }
  }

  function selectRunMode(mode: SandboxMode) {
    if (!isModeAvailable(mode)) return;
    if (mode === runMode) return;
    runMode = mode;
    applyModeDefaults(mode);
  }

  async function savePreference() {
    if (!services || !preferenceLoaded) return;
    const gpu: ResourceLimits['gpu'] = runMode === 'docker-gpu'
      ? (gpuDevice === 'all' ? 'all' : { device: gpuDevice })
      : 'none';
    try {
      await services.sessionsService.setPreference({
        trackSlug: track.slug,
        preferredMode: runMode,
        resources: { memoryMb, cpus, gpu, timeoutMs }
      });
    } catch {
      // non-fatal — picker stays usable even if the PUT fails.
    }
  }

  /**
   * Push the preference whenever any of the relevant fields changes. We
   * gate on `preferenceLoaded` so the initial seed doesn't immediately
   * overwrite the server state with our local defaults.
   */
  $effect(() => {
    if (!browser || !preferenceLoaded) return;
    // Read every dependency so $effect re-runs on any change.
    runMode; memoryMb; cpus; timeoutMs; gpuDevice;
    void savePreference();
  });

  function resourcesForStart(): ResourceLimits {
    const gpu: ResourceLimits['gpu'] = runMode === 'docker-gpu'
      ? (gpuDevice === 'all' ? 'all' : { device: gpuDevice })
      : 'none';
    return { memoryMb, cpus, gpu, timeoutMs };
  }

  /**
   * The preferences endpoint returns a "default" baremetal preference when
   * no row exists for this track. We use this helper to detect that case
   * so we can fall back to the module's `runtime.recommendedMode` hint.
   */
  function isDefaultPreference(pref: import('$lib/types/sandbox.js').TrackPreference): boolean {
    const d = DEFAULT_RESOURCES.baremetal;
    return pref.preferredMode === 'baremetal'
      && pref.resources.memoryMb === d.memoryMb
      && pref.resources.cpus === d.cpus
      && pref.resources.timeoutMs === d.timeoutMs
      && pref.resources.gpu === d.gpu;
  }

  // ── Reward toast ──────────────────────────────────────────────────────
  let toastRef = $state<RewardToast | undefined>(undefined);
  /** Whether this problem was already solved when the page loaded. Seeded
   *  from SSR so re-submits never trigger the first-solve toast. */
  let wasAlreadySolved = $state(false);
  /** Snapshot of unlocked achievement IDs taken on mount; used to detect new unlocks. */
  let knownAchievementIds = $state<Set<string>>(new Set());

  // ── Editor font size ──────────────────────────────────────────────────
  const FONT_SIZE_MIN = 10;
  const FONT_SIZE_MAX = 24;
  let editorFontSize = $state(14);
  function zoomIn()  { editorFontSize = Math.min(FONT_SIZE_MAX, editorFontSize + 1); }
  function zoomOut() { editorFontSize = Math.max(FONT_SIZE_MIN, editorFontSize - 1); }

  // ── Vim keybindings ───────────────────────────────────────────────────
  const VIM_KEY = 'editor-vim-mode';
  let vimEnabled = $state(false);
  function toggleVim() {
    vimEnabled = !vimEnabled;
    if (browser) localStorage.setItem(VIM_KEY, String(vimEnabled));
  }

  // ── Output panel resize ───────────────────────────────────────────────
  const OUTPUT_MIN = 60;
  const OUTPUT_MAX = 700;
  let outputHeight = $state(220);
  let outputCollapsed = $state(false);
  /** Which OutputPanel view is showing. Run and Submit each bring their own forward. */
  let outputTab = $state<'output' | 'result'>('output');
  let outputResizing = $state(false);
  let editorPane = $state<HTMLDivElement | undefined>(undefined);

  function onOutputResizerDown(e: MouseEvent) {
    e.preventDefault();
    outputResizing = true;
  }
  function onOutputResizerMove(e: MouseEvent) {
    if (!outputResizing || !editorPane) return;
    const rect = editorPane.getBoundingClientRect();
    const h = Math.max(OUTPUT_MIN, Math.min(OUTPUT_MAX, rect.bottom - e.clientY));
    outputHeight = h;
    if (outputCollapsed && h > OUTPUT_MIN + 10) outputCollapsed = false;
  }
  function onOutputResizerUp() {
    if (!outputResizing) return;
    outputResizing = false;
    if (browser) {
      localStorage.setItem('output-panel-height', String(outputHeight));
      localStorage.setItem('output-panel-collapsed', String(outputCollapsed));
    }
  }
  function toggleOutput() {
    outputCollapsed = !outputCollapsed;
    if (browser) localStorage.setItem('output-panel-collapsed', String(outputCollapsed));
  }

  // ── Tab state ─────────────────────────────────────────────────────────
  // Coding modules with a `viz:` block get a Lab tab that renders training
  // telemetry (`@viz` stdout lines) live while the code runs.
  let hasLab = $derived(problem.type === 'coding' && !!problem.viz);
  let TABS = $derived([
    { id: 'problem',  label: 'Problem'  },
    ...(hasLab ? [{ id: 'lab', label: 'Lab' }] : []),
    { id: 'theory',   label: 'Theory'   },
    { id: 'tips',     label: 'Tips'     },
    ...(problem.tabs.solution ? [{ id: 'solution', label: 'Solution' }] : [])
  ]);
  let activeTabId = $state('problem');
  let activeExplorerHeadingId = $state('');
  let tabScroll = $state<HTMLElement | undefined>(undefined);
  let explorerOpen = $state(true);
  let explorerSections = $derived.by<ExplorerSection[]>(() => [
    { id: 'problem', label: 'Problem', content: problem.tabs.problem },
    { id: 'theory', label: 'Theory', content: problem.tabs.theory },
    { id: 'tips', label: 'Tips', content: problem.tabs.tips },
    ...(problem.tabs.solution ? [{ id: 'solution', label: 'Solution', content: problem.tabs.solution }] : [])
  ]);

  async function selectExplorerSection(sectionId: string) {
    activeTabId = sectionId;
    activeExplorerHeadingId = '';
    await tick();
    tabScroll?.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function selectExplorerHeading(sectionId: string, headingId: string) {
    activeTabId = sectionId;
    activeExplorerHeadingId = headingId;
    await tick();
    scrollWithin(tabScroll, tabScroll?.querySelector<HTMLElement>(`[data-markdown-heading-id="${headingId}"]`));
  }

  function updateExplorerHeadingFromScroll() {
    if (!tabScroll) return;
    const headings = Array.from(
      tabScroll.querySelectorAll<HTMLElement>('[data-markdown-heading-id]')
    );
    const containerTop = tabScroll.getBoundingClientRect().top;
    const threshold = containerTop + 56;
    let activeHeading = '';

    for (const heading of headings) {
      if (heading.getBoundingClientRect().top <= threshold) {
        activeHeading = heading.dataset.markdownHeadingId ?? '';
      } else {
        break;
      }
    }

    activeExplorerHeadingId = activeHeading;
  }

  $effect(() => {
    const _ = activeTabId;
    activeExplorerHeadingId = '';
    tick().then(updateExplorerHeadingFromScroll);
  });

  function scrollWithin(container: HTMLElement | undefined, target: HTMLElement | null | undefined) {
    if (!container || !target) return;
    const containerRect = container.getBoundingClientRect();
    const targetRect = target.getBoundingClientRect();
    const rawTop = targetRect.top - containerRect.top + container.scrollTop - 12;
    const maxTop = Math.max(0, container.scrollHeight - container.clientHeight);
    container.scrollTo({
      top: Math.min(Math.max(0, rawTop), maxTop),
      behavior: 'smooth',
    });
  }

  // Solution gate
  let solutionRevealed = $state(false);

  // ── Services (client-side only) ───────────────────────────────────────
  // Imported lazily to avoid SSR issues
  let services: typeof import('$lib/services/index.js') | null = null;

  onMount(async () => {
    // Seed first-solve guard from SSR before any user interaction.
    wasAlreadySolved = data.initiallyCompleted ?? false;

    services = await import('$lib/services/index.js');

    // Snapshot current achievements (used by both reading & coding views).
    try {
      const summary = await services.statsService.getSummary();
      knownAchievementIds = new Set(
        summary.achievements.filter((a) => a.unlockedAt !== null).map((a) => a.id)
      );
    } catch {
      // non-fatal — toasts just won't show
    }

    // Modules with no editor, runner, or drafts — stop here.
    if (isNonCoding) return;

    // Restore editor keybinding mode
    vimEnabled = localStorage.getItem(VIM_KEY) === 'true';

    // Restore output panel size/state
    const savedH = localStorage.getItem('output-panel-height');
    if (savedH) outputHeight = Math.max(OUTPUT_MIN, Math.min(OUTPUT_MAX, parseInt(savedH)));
    const savedC = localStorage.getItem('output-panel-collapsed');
    if (savedC) outputCollapsed = savedC === 'true';

    // Restore latest run and accepted submissions on page load
    const [savedRuns, savedSubmissions] = await Promise.all([
      services.runHistoryStorage.getRuns(problemId),
      services.submissionStorage.getSubmissions(problemId)
    ]);
    latestRun = savedRuns[0] ?? null;
    submissions = savedSubmissions;
    latestSubmit = savedSubmissions[0] ?? null;
    wasAlreadySolved = savedSubmissions.length > 0;

    // Sandbox capabilities + per-track preference. Both are best-effort —
    // if either fetch fails we silently fall back to baremetal defaults.
    void services.sessionsService.capabilities()
      .then((caps) => { capabilities = caps; })
      .catch(() => { capabilities = null; });

    try {
      const pref = await services.sessionsService.getPreference(track.slug);
      // The API returns a "default" preference (baremetal) for first-visit
      // tracks. We treat it as "no real preference" only when it matches
      // the baked-in defaults exactly. Otherwise the user has explicitly
      // saved something and we honor it as-is.
      const hasRealPreference = pref && !isDefaultPreference(pref);
      if (hasRealPreference && pref) {
        // Apply mode first, then layer the persisted resources on top of
        // the per-mode defaults so any field the user never touched stays
        // sensible.
        runMode = pref.preferredMode;
        applyModeDefaults(pref.preferredMode);
        memoryMb = pref.resources.memoryMb ?? memoryMb;
        cpus = pref.resources.cpus ?? cpus;
        timeoutMs = pref.resources.timeoutMs ?? timeoutMs;
        if (pref.preferredMode === 'docker-gpu') {
          const g = pref.resources.gpu;
          if (g === 'all') gpuDevice = 'all';
          else if (typeof g === 'object' && g.device !== undefined) gpuDevice = g.device;
        }
      } else if (problem.runtime?.recommendedMode && isModeAvailable(problem.runtime.recommendedMode)) {
        // No saved per-track preference yet — fall back to the module
        // author's recommendation if it's actually usable on this host.
        const hint = problem.runtime;
        const hintMode = hint.recommendedMode!;
        runMode = hintMode;
        applyModeDefaults(hintMode);
        const r = hint.resources;
        if (r) {
          if (typeof r.memoryMb === 'number') memoryMb = r.memoryMb;
          if (typeof r.cpus === 'number') cpus = r.cpus;
          if (typeof r.timeoutMs === 'number') timeoutMs = r.timeoutMs;
          if (hintMode === 'docker-gpu' && r.gpu) {
            if (r.gpu === 'all') gpuDevice = 'all';
            else if (typeof r.gpu === 'object' && r.gpu.device !== undefined) gpuDevice = r.gpu.device;
          }
        }
      } else {
        applyModeDefaults('baremetal');
      }
    } catch {
      applyModeDefaults('baremetal');
    } finally {
      preferenceLoaded = true;
    }

    // Load saved draft for the default language
    await loadDraftIntoEditor(problem.defaultLanguage);
  });

  // ── Reset state when navigating between problems ──────────────────────
  // SvelteKit reuses this +page.svelte component across [problemSlug]
  // changes, so onMount only runs once. Without this effect, the Monaco
  // editor keeps the previous problem's starter code, and the run/submit
  // panels show stale results when the user clicks Prev/Next.
  let lastSeenProblemId = $state(untrack(() => problemId));
  $effect(() => {
    if (problemId === lastSeenProblemId) return;
    lastSeenProblemId = problemId;

    // The pending edit still carries the problem it was typed under, so
    // flushing here writes it to the module the learner just left.
    void flushDraft();

    latestRun = null;
    latestSubmit = null;
    submissions = [];
    solutionRevealed = false;
    activeTabId = 'problem';
    activeExplorerHeadingId = '';
    showSubmissions = false;
    outputTab = 'output';

    // The tab body scrolls in a nested element rather than the window, so
    // SvelteKit's own scroll reset never reaches it. Without this, clicking
    // Next opens the following problem already scrolled to wherever the
    // previous one was left — which is the bottom, since that is where the
    // Next link lives.
    tabScroll?.scrollTo({ top: 0, behavior: 'auto' });

    if (isNonCoding || !services) return;

    const svc = services;
    const pid = problemId;
    void (async () => {
      const [savedRuns, savedSubmissions] = await Promise.all([
        svc.runHistoryStorage.getRuns(pid),
        svc.submissionStorage.getSubmissions(pid)
      ]);
      latestRun = savedRuns[0] ?? null;
      submissions = savedSubmissions;
      latestSubmit = savedSubmissions[0] ?? null;
      wasAlreadySolved = savedSubmissions.length > 0;
      await loadDraftIntoEditor(problem.defaultLanguage);
    })();
  });

  // ── Draft loading ─────────────────────────────────────────────────────

  async function loadDraftIntoEditor(lang: Language) {
    if (!services || !browser) return;
    const draft = await services.draftStorage.getDraft(problemId, lang);
    const code = draft?.code ?? problem.starterCode[lang] ?? '';
    editorInitialValue = code;
    // If editor is already mounted, push the new value directly. This is a
    // programmatic write, so it must not leave the buffer looking dirty.
    editorRef?.setValue(code);
    pendingSave = null;
    if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
    saveState = 'clean';
    saveError = null;
    lastSavedAt = draft?.lastSavedAt ?? null;
  }

  // ── Language switching ────────────────────────────────────────────────

  async function handleLanguageChange(lang: Language) {
    if (lang === currentLanguage) return;

    // Write out whatever is pending first. `pendingSave` carries the
    // language it was typed under, so this lands in the right row even
    // though we are about to switch.
    await flushDraft();

    currentLanguage = lang;
    await loadDraftIntoEditor(lang);
  }

  // ── Draft autosave ────────────────────────────────────────────────────
  //
  // The editor reports every keystroke; the debounce lives here because
  // this is the only layer that knows which (problem, language) pair an
  // edit belongs to. A timer that fires after the learner has navigated to
  // the next module must still write to the buffer it was typed in — the
  // previous design let a late timer save module A's code onto module B.
  //
  // Every exit from the page (navigation, tab close, language switch, Run,
  // Submit, asking the tutor) flushes first, so "in progress" code is never
  // stranded in a timer that never got to fire.

  const AUTOSAVE_DEBOUNCE_MS = 600;
  const SAVE_RETRY_MS = 4000;

  type SaveState = 'clean' | 'dirty' | 'saving' | 'saved' | 'error';

  let saveState = $state<SaveState>('clean');
  let lastSavedAt = $state<number | null>(null);
  let saveError = $state<string | null>(null);

  /** Newest edit not yet written, tagged with the buffer it came from. */
  let pendingSave: { problemId: string; language: Language; code: string } | null = null;
  let saveTimer: ReturnType<typeof setTimeout> | null = null;
  /** Serializes writes so a slow request can't land on top of a newer one. */
  let saveChain: Promise<void> = Promise.resolve();

  let hasUnsavedWork = $derived(saveState === 'dirty' || saveState === 'saving' || saveState === 'error');

  function markDirty(code: string) {
    pendingSave = { problemId, language: currentLanguage, code };
    saveState = 'dirty';
    saveError = null;
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => { void flushDraft(); }, AUTOSAVE_DEBOUNCE_MS);
  }

  /** Write the pending edit now. Resolves once it has actually landed. */
  function flushDraft(): Promise<void> {
    if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
    const job = pendingSave;
    if (!job || !services) return saveChain;

    const svc = services;
    pendingSave = null;
    saveState = 'saving';

    saveChain = saveChain.then(async () => {
      try {
        await svc.draftStorage.saveDraft(job.problemId, job.language, job.code);
        lastSavedAt = Date.now();
        saveError = null;
        // A keystroke may have landed while the request was in flight;
        // don't claim "saved" over the top of it.
        if (!pendingSave) saveState = 'saved';
      } catch (err) {
        // Put the work back so the retry (and any later flush) still has it.
        if (!pendingSave) pendingSave = job;
        saveError = err instanceof Error ? err.message : String(err);
        saveState = 'error';
        if (saveTimer) clearTimeout(saveTimer);
        saveTimer = setTimeout(() => { void flushDraft(); }, SAVE_RETRY_MS);
      }
    });
    return saveChain;
  }

  /** Ctrl/Cmd+S, the save chip, and `:w` all land here. */
  async function saveNow() {
    if (!editorRef) return;
    // Always write, even when nothing is pending: an explicit save that
    // silently does nothing reads as a broken save.
    markDirty(editorRef.getValue());
    await flushDraft();
  }

  function handleEditorChange(code: string) {
    markDirty(code);
  }

  /**
   * Persist the editor buffer right now, bypassing the autosave debounce.
   *
   * The tutor reads the learner's code from the `drafts` table rather than
   * receiving it in the request, so a question asked mid-keystroke would
   * otherwise be answered against code that is up to a debounce interval old.
   */
  async function flushDraftForTutor() {
    await flushDraft();
  }

  // ── Save-status chip ──────────────────────────────────────────────────
  // Ticks so "saved 2 min ago" doesn't go stale while the learner reads.
  let saveClock = $state(Date.now());
  $effect(() => {
    if (!browser) return;
    const t = setInterval(() => { saveClock = Date.now(); }, 20_000);
    return () => clearInterval(t);
  });

  function agoLabel(ts: number, now: number): string {
    const secs = Math.max(0, Math.round((now - ts) / 1000));
    if (secs < 45) return 'just now';
    const mins = Math.round(secs / 60);
    if (mins < 60) return `${mins}m ago`;
    return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  let saveLabel = $derived.by(() => {
    switch (saveState) {
      case 'dirty':  return 'Unsaved changes';
      case 'saving': return 'Saving…';
      case 'error':  return 'Save failed — retry';
      case 'saved':  return lastSavedAt ? `Saved ${agoLabel(lastSavedAt, saveClock)}` : 'Saved';
      default:       return lastSavedAt ? `Saved ${agoLabel(lastSavedAt, saveClock)}` : 'Draft saved automatically';
    }
  });

  // ── Run ───────────────────────────────────────────────────────────────
  //
  // Switched from the legacy single-shot /api/execute call to the new
  // sandbox session pipeline. The flow is:
  //   1. sessionsService.start(...) — POST /api/sessions, get an id back
  //   2. subscribe via SSE — chunks fan in for live tail
  //   3. on the `exit` event — fetch the final SessionRecord for verdict
  //
  // While the session is running we mutate `latestRun.result.stdout/stderr`
  // in place; Svelte 5's $state proxy re-renders OutputPanel on each chunk.

  function statusToRunStatus(status: SessionStatus, exitCode: number | null): RunResult['status'] {
    if (status === 'completed' && exitCode === 0) return 'ok';
    if (status === 'killed') return 'timeout';
    // Stopping your own run on purpose is not a failure, and labelling it
    // as one sends people hunting for a bug that isn't there.
    if (status === 'cancelled') return 'cancelled';
    return 'error';
  }

  /**
   * Append a chunk to the chronological log, merging into the previous
   * entry when it came from the same stream. Keeps the array short while
   * preserving the interleaving that makes output readable — an error
   * printed halfway through a run belongs halfway through the transcript,
   * not in a separate block underneath everything else.
   */
  function appendLog(result: RunResult, stream: 'stdout' | 'stderr', data: string) {
    const log = result.log ?? (result.log = []);
    const last = log[log.length - 1];
    if (last && last.stream === stream) last.text += data;
    else log.push({ stream, text: data });
  }

  function freshRunResult(): RunResult {
    return { stdout: '', stderr: '', log: [], durationMs: null, success: false, status: 'ok', exitCode: null };
  }

  /** Write the run that just finished to history, with its actual output. */
  async function persistRun() {
    if (!services || !latestRun) return;
    const snap = $state.snapshot(latestRun) as RunSnapshot;
    await services.runHistoryStorage.addRun(snap).catch(() => {});
  }

  /**
   * Resolver for the in-flight stream promise, so Stop can settle the UI
   * even if the exit event never arrives.
   */
  let settleActiveStream: (() => void) | null = null;

  async function handleRun() {
    if (!services || !editorRef || isRunning || isSubmitting || activeSessionId) return;
    // Whatever is about to run is worth keeping — write it before we spend
    // a minute in a container.
    await flushDraft();
    isRunning = true;
    liveStatus = null;
    outputTab = 'output';
    if (outputCollapsed) toggleOutput();
    // Lab modules: bring the visualization forward so the learner watches
    // training rather than raw telemetry lines scrolling by.
    if (hasLab) activeTabId = 'lab';

    const code = editorRef.getValue();
    const startedAt = Date.now();

    // Seed an empty snapshot so the Output panel renders the live tail
    // as chunks arrive. We mutate result.stdout/result.stderr in place.
    const snapshot: RunSnapshot = {
      id: services.generateId(),
      problemId,
      language: currentLanguage,
      code,
      result: freshRunResult(),
      timestamp: startedAt
    };
    latestRun = snapshot;

    let sessionId: string;
    try {
      const started = await services.sessionsService.start({
        problemId,
        language: currentLanguage,
        code,
        action: 'run',
        mode: runMode,
        resources: resourcesForStart()
      });
      sessionId = started.id;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      snapshot.result.stderr = msg;
      appendLog(snapshot.result, 'stderr', msg);
      snapshot.result.status = 'error';
      // Reassign rather than mutate: `snapshot` is the raw object, and
      // Svelte only tracks writes that go through the $state reference.
      latestRun = { ...snapshot };
      isRunning = false;
      return;
    }
    activeSessionId = sessionId;

    await new Promise<void>((resolve) => {
      settleActiveStream = resolve;
      const unsub = services!.sessionsService.subscribe(sessionId, async (chunk: LogChunk) => {
        if (chunk.kind === 'stdout') {
          latestRun!.result.stdout += chunk.data;
          appendLog(latestRun!.result, 'stdout', chunk.data);
        } else if (chunk.kind === 'stderr') {
          latestRun!.result.stderr += chunk.data;
          appendLog(latestRun!.result, 'stderr', chunk.data);
        } else if (chunk.kind === 'status') {
          liveStatus = chunk.status;
        } else if (chunk.kind === 'exit') {
          const rec = await services!.sessionsService.get(sessionId).catch(() => null);
          const finalStatus = rec?.status ?? 'completed';
          latestRun!.result.durationMs = chunk.durationMs;
          latestRun!.result.exitCode = chunk.exitCode;
          latestRun!.result.status = statusToRunStatus(finalStatus, chunk.exitCode);
          latestRun!.result.success = finalStatus === 'completed' && chunk.exitCode === 0;
          resolve();
        }
      });
      unsubscribeStream = unsub;
    });

    settleActiveStream = null;
    if (unsubscribeStream) {
      unsubscribeStream();
      unsubscribeStream = null;
    }
    activeSessionId = null;
    isRunning = false;
    liveStatus = null;

    // Persist the run snapshot so it shows up after a page refresh.
    // Snapshot the *state* rather than the local object: the streamed
    // output was written through the $state proxy, so the plain `snapshot`
    // we created up top is still empty.
    await persistRun();
  }

  // ── Load submission into editor ───────────────────────────────────────

  async function handleLoadSubmission(code: string, language: Language) {
    if (language !== currentLanguage) {
      await handleLanguageChange(language);
    }
    // keepUndo so Ctrl+Z walks back to whatever was in the buffer before.
    editorRef?.setValue(code, { keepUndo: true });
    // setValue is programmatic and so doesn't report a change — record it
    // ourselves, otherwise a reload would resurrect the pre-load draft.
    markDirty(code);
    void flushDraft();
    showSubmissions = false;
  }

  // ── Submit ────────────────────────────────────────────────────────────

  async function handleSubmit() {
    if (!services || !editorRef || isRunning || isSubmitting || activeSessionId) return;
    await flushDraft();
    isSubmitting = true;
    liveStatus = null;
    outputTab = 'result';
    if (outputCollapsed) toggleOutput();

    const code = editorRef.getValue();
    const startedAt = Date.now();

    // Live snapshot: result mutates as chunks arrive. We pre-populate
    // verdict='pending' / message='Running…' so the UI shows progress
    // immediately. The final verdict comes from the SessionRecord on exit.
    const submitSnapshot: SubmitSnapshot = {
      id: services.generateId(),
      problemId,
      language: currentLanguage,
      code,
      result: {
        verdict: 'pending',
        message: 'Running…',
        summary: 'Running…',
        score: null
      },
      timestamp: startedAt
    };
    latestSubmit = submitSnapshot;

    // Output tab mirrors stdout/stderr live so the user can watch progress.
    const runSnapshot: RunSnapshot = {
      id: services.generateId(),
      problemId,
      language: currentLanguage,
      code,
      result: freshRunResult(),
      timestamp: startedAt
    };
    latestRun = runSnapshot;

    let sessionId: string;
    try {
      const started = await services.sessionsService.start({
        problemId,
        language: currentLanguage,
        code,
        action: 'submit',
        mode: runMode,
        resources: resourcesForStart()
      });
      sessionId = started.id;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      submitSnapshot.result = {
        verdict: 'error',
        message: msg,
        summary: 'The run could not be started.',
        stderr: msg,
        score: null
      };
      latestSubmit = { ...submitSnapshot };
      isSubmitting = false;
      return;
    }
    activeSessionId = sessionId;

    // Captured in the closure below and read after the promise settles.
    const finalRecordRef: { value: SessionRecord | null } = { value: null };
    await new Promise<void>((resolve) => {
      settleActiveStream = resolve;
      const unsub = services!.sessionsService.subscribe(sessionId, async (chunk: LogChunk) => {
        if (chunk.kind === 'stdout') {
          latestRun!.result.stdout += chunk.data;
          appendLog(latestRun!.result, 'stdout', chunk.data);
        } else if (chunk.kind === 'stderr') {
          latestRun!.result.stderr += chunk.data;
          appendLog(latestRun!.result, 'stderr', chunk.data);
        } else if (chunk.kind === 'status') {
          liveStatus = chunk.status;
        } else if (chunk.kind === 'exit') {
          finalRecordRef.value = await services!.sessionsService.get(sessionId).catch(() => null);
          latestRun!.result.durationMs = chunk.durationMs;
          latestRun!.result.exitCode = chunk.exitCode;
          const fStatus = finalRecordRef.value?.status ?? 'completed';
          latestRun!.result.status = statusToRunStatus(fStatus, chunk.exitCode);
          latestRun!.result.success = fStatus === 'completed' && chunk.exitCode === 0;
          resolve();
        }
      });
      unsubscribeStream = unsub;
    });
    const finalRecord = finalRecordRef.value;

    settleActiveStream = null;
    if (unsubscribeStream) {
      unsubscribeStream();
      unsubscribeStream = null;
    }
    activeSessionId = null;
    isSubmitting = false;
    liveStatus = null;

    // Build the final SubmitResult from the record's verdict fields.
    //
    // The grader hands back one string with the unified diff appended to a
    // headline. We split it here so the panel can render an actual
    // comparison, and so the structured form is what gets persisted — the
    // tutor and the history dropdown then read the same shape.
    const verdict = finalRecord?.submitVerdict ?? 'error';
    const message = finalRecord?.submitMessage ?? 'Submission completed.';
    const score = finalRecord?.submitScore ?? null;
    const parsedMessage = parseGraderMessage(message);

    const submitResult: SubmitResult = {
      verdict,
      message,
      score: verdict === 'pending' ? null : score,
      summary: parsedMessage.summary,
      ...(parsedMessage.diff
        ? {
            diff: parsedMessage.diff,
            expectedText: parsedMessage.expectedText,
            actualText: parsedMessage.actualText
          }
        : {}),
      ...(verdict === 'error'
        // Read through the state reference — the streamed stderr landed
        // on the proxy, not on the `runSnapshot` object we built earlier.
        ? { stderr: (latestRun?.result.stderr ?? '').trim() || parsedMessage.summary }
        : {})
    };
    submitSnapshot.result = submitResult;
    // `submitSnapshot` is the raw object behind the $state proxy — writing
    // to it directly is invisible to Svelte, which is why the verdict used
    // to sit on "Running…" forever. Reassign so the panel actually updates.
    latestSubmit = { ...submitSnapshot, result: submitResult };

    // A submit is also a run — record it so a page refresh (and the
    // tutor's "what did my last run print?") sees the real output.
    await persistRun();
    await services.submissionStorage.addSubmission($state.snapshot(latestSubmit) as SubmitSnapshot).catch(() => {});
    if (submitResult.verdict === 'accepted') {
      const isFirstSolve = !wasAlreadySolved;
      submissions = await services.submissionStorage.getSubmissions(problemId).catch(() => submissions);
      wasAlreadySolved = true;

      if (isFirstSolve) {
        const pts = POINTS_BY_DIFFICULTY[problem.difficulty] ?? 10;
        toastRef?.show({
          kind: 'points',
          title: `+${pts} pts`,
          subtitle: 'First solve'
        });
        void checkForNewAchievements(1400);
      }
    }
  }

  // ── In-flight execution lifecycle ─────────────────────────────────────
  //
  // With the sessions pipeline the SSE connection is decoupled from the
  // running child process: closing the stream doesn't stop the sandbox
  // session by itself. We must explicitly POST /api/sessions/[id]/cancel
  // to tear down the underlying spawn / container.
  //
  // Three scenarios where we need to cancel:
  //   1. Client-side navigation: beforeNavigate → confirm → cancel.
  //   2. Tab close / reload: beforeunload prompt + best-effort cancel via
  //      sendBeacon-equivalent fetch (browsers may interrupt, but the
  //      server-side AbortSignal on the SSE will also fire on disconnect).
  //   3. Component teardown for other reasons (HMR, etc): silent cancel.

  function cancelActiveSession() {
    if (!activeSessionId || !services) return;
    void services.sessionsService.cancel(activeSessionId);
    if (unsubscribeStream) {
      unsubscribeStream();
      unsubscribeStream = null;
    }
  }

  /**
   * User-facing Stop. Unlike `cancelActiveSession` this leaves the stream
   * open so the `exit` event still arrives and the panel settles into a
   * real final state. The watchdog covers the case where it never does.
   */
  function stopActiveSession() {
    if (!activeSessionId || !services) return;
    void services.sessionsService.cancel(activeSessionId);
    const settle = settleActiveStream;
    setTimeout(() => {
      if (settle && settle === settleActiveStream) settle();
    }, 5000);
  }

  beforeNavigate(({ cancel }) => {
    // Drafts first: the pending edit is tagged with the buffer it came
    // from, so this write is correct even mid-navigation.
    void flushDraft();

    if (!isExecutionLive()) return;
    const ok = browser
      ? confirm(`A ${modeLabel(runMode)} run is still in progress. Cancel it and leave the page?`)
      : true;
    if (!ok) {
      cancel();
      return;
    }
    cancelActiveSession();
  });

  onDestroy(() => {
    void flushDraft();
    cancelActiveSession();
  });

  $effect(() => {
    if (!browser) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      // Last chance to get the buffer out. Fire-and-forget: the browser may
      // cut it short, but the debounce is short enough that there is
      // usually nothing left to write by this point.
      void flushDraft();
      if (!isExecutionLive() && !hasUnsavedWork) return;
      // Browsers ignore custom strings since 2017 and just show a generic
      // "Leave site?" prompt, but the preventDefault + returnValue dance
      // is still what triggers it.
      e.preventDefault();
      e.returnValue = '';
    };
    // Backgrounding a tab is the moment a phone or laptop may freeze it, so
    // treat it as a save point too.
    const onHide = () => { void flushDraft(); };
    const onVisibility = () => { if (document.visibilityState === 'hidden') void flushDraft(); };

    window.addEventListener('beforeunload', onBeforeUnload);
    window.addEventListener('pagehide', onHide);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.removeEventListener('beforeunload', onBeforeUnload);
      window.removeEventListener('pagehide', onHide);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  });

  // ── Keyboard shortcuts ────────────────────────────────────────────────
  //
  // Monaco registers the same chords internally (see CodeEditor) so they
  // work with the cursor in the buffer. These cover the rest of the page —
  // notably Ctrl+S, which would otherwise hand the browser's "Save page
  // as…" dialog to someone who just wanted to keep their work.

  function onWindowKeydown(e: KeyboardEvent) {
    if (isNonCoding) return;
    if (!(e.ctrlKey || e.metaKey)) return;

    const key = e.key.toLowerCase();
    if (key === 's') {
      e.preventDefault();
      void saveNow();
      return;
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      if (e.shiftKey) void handleSubmit();
      else void handleRun();
    }
  }

  /**
   * Fetch latest stats and surface any achievements unlocked since mount.
   * The server persists the unlock on first GET, so the second time we
   * fetch this same achievement set won't trigger again.
   */
  async function checkForNewAchievements(delayMs: number) {
    if (!services) return;
    await new Promise((r) => setTimeout(r, delayMs));
    try {
      const summary = await services.statsService.getSummary();
      const newOnes: Achievement[] = summary.achievements.filter(
        (a) => a.unlockedAt !== null && !knownAchievementIds.has(a.id)
      );
      // Stagger toasts so each one has a moment in the spotlight.
      for (let i = 0; i < newOnes.length; i++) {
        const a = newOnes[i];
        knownAchievementIds.add(a.id);
        await new Promise((r) => setTimeout(r, i === 0 ? 0 : 3500));
        toastRef?.show({
          kind: 'achievement',
          title: a.title,
          subtitle: a.description
        });
      }
    } catch {
      // non-fatal
    }
  }

  // ── Difficulty badge ──────────────────────────────────────────────────
  const DIFFICULTY_BADGE: Record<string, string> = {
    beginner:     'badge-green',
    intermediate: 'badge-yellow',
    advanced:     'badge-red'
  };
</script>

<!-- Page-level shortcuts. Monaco owns these chords while the cursor is in
     the buffer; this covers everywhere else. The handler no-ops on
     reading / quiz / drill modules, which have no editor. -->
<svelte:window onkeydown={onWindowKeydown} />

<RewardToast bind:this={toastRef} />

<!-- Study-time tracker. Keyed on problemId so navigating between problems
     ends the current session and starts a fresh one. Works for both
     coding and reading paths since the component renders nothing on
     screen (other than the idle-prompt modal). -->
{#key problemId}
  <StudyTimeTracker {problemId} />
{/key}

<!-- AI tutor drawer. Rendered outside the module-type branch so reading,
     quiz, test, drill, and coding pages all get it. The tutor reads the
     editor buffer server-side from the drafts table, so the page only has
     to flush the pending autosave before a question is asked. -->
<TutorPanel
  trackSlug={track.slug}
  problemSlug={problem.slug}
  problemTitle={problem.title}
  isCoding={!isNonCoding}
  flushDraft={flushDraftForTutor}
  language={currentLanguage}
  activeTab={activeTabId}
/>

{#if isReading}
  <ReadingView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    initiallyCompleted={data.initiallyCompleted}
    onMarkedComplete={() => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: 'Reading complete'
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else if isAssessment}
  <QuizView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    quizQuestions={problem.quizQuestions ?? []}
    initiallyCompleted={data.initiallyCompleted}
    initialProgress={data.initialQuizProgress}
    onPassed={(score, total) => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: `Quiz passed · ${score}/${total}`
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else if isDrill}
  <DrillView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    drill={problem.drill ?? { items: [] }}
    initiallyCompleted={data.initiallyCompleted}
    initialProgress={data.initialDrillProgress}
    onPassed={(score, total) => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: `Drill target met · ${score}/${total}`
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else if isGame}
  <GameView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    game={problem.game ?? { scenarios: [] }}
    initiallyCompleted={data.initiallyCompleted}
    initialProgress={data.initialGameProgress}
    onPassed={(learned, total) => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: `Table mastered · ${learned}/${total} scenarios`
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else if isConstruct}
  <ConstructionView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    construction={problem.construction ?? { tasks: [] }}
    initiallyCompleted={data.initiallyCompleted}
    initialProgress={data.initialConstructionProgress}
    onPassed={(solved, total) => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: `Constructions solved · ${solved}/${total}`
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else if isDeck}
  <FlashcardsView
    {track}
    {problem}
    {prevProblem}
    {nextProblem}
    deck={problem.deck ?? { cards: [] }}
    initiallyCompleted={data.initiallyCompleted}
    initialProgress={data.initialFlashcardProgress}
    onDeckLearned={(total) => {
      toastRef?.show({
        kind: 'points',
        title: '+5 pts',
        subtitle: `Deck learned · ${total} cards`
      });
      void checkForNewAchievements(1400);
    }}
  />
{:else}
<!-- Full-height shell: header + split pane -->
<div class="page-shell">
  <Header
    crumbs={[
      { label: 'Tracks', href: '/tracks' },
      { label: track.title, href: `/tracks/${track.slug}` },
      { label: problem.title }
    ]}
  />

  <div class="content-area">
    <SplitPane>
      <!-- ── LEFT: Instructions pane ───────────────────────────────── -->
      {#snippet left()}
        <div class="instructions-pane">
          <!-- Problem meta header -->
          <div class="problem-header">
            <h1 class="text-base font-bold text-slate-100 leading-snug">{problem.title}</h1>
            <div class="flex items-center gap-2 mt-1.5 flex-wrap">
              <span class="badge {DIFFICULTY_BADGE[problem.difficulty] ?? 'badge-blue'}">
                {problem.difficulty}
              </span>
              <span class="text-xs text-slate-500">{problem.estimatedMinutes} min</span>
              {#each problem.tags as tag}
                <span class="badge badge-blue">{tag}</span>
              {/each}
            </div>
          </div>

          <div class="instructions-body">
            <CourseExplorer
              {track}
              currentSlug={problem.slug}
              sections={explorerSections}
              activeSectionId={activeTabId}
              activeHeadingId={activeExplorerHeadingId}
              bind:open={explorerOpen}
              onsection={(sectionId) => void selectExplorerSection(sectionId)}
              onheading={(sectionId, headingId) => void selectExplorerHeading(sectionId, headingId)}
            />

            <div class="instructions-content">
              <!-- Tabs -->
              <div class="tab-area">
                <TabGroup tabs={TABS} bind:activeId={activeTabId} children={tabContent} />
                {#snippet tabContent({ activeId }: { activeId: string })}
                  <div class="tab-scroll" bind:this={tabScroll} onscroll={updateExplorerHeadingFromScroll}>
                {#if activeId === 'problem'}
                  <MarkdownRenderer content={problem.tabs.problem} variant="study" headingPrefix="problem" codeLanguage={proseCodeLanguage} />
                {:else if activeId === 'lab' && hasLab && problem.viz}
                  <RlVizPanel
                    renderer={problem.viz.renderer}
                    stdout={latestRun?.result.stdout ?? ''}
                    running={isRunning || isSubmitting}
                    runKey={latestRun?.timestamp ?? 0}
                  />
                {:else if activeId === 'theory'}
                  <MarkdownRenderer content={problem.tabs.theory} variant="study" headingPrefix="theory" codeLanguage={proseCodeLanguage} />
                {:else if activeId === 'tips'}
                  <MarkdownRenderer content={problem.tabs.tips} variant="study" headingPrefix="tips" codeLanguage={proseCodeLanguage} />
                {:else if activeId === 'solution'}
                  {#if !solutionRevealed}
                    <!-- Confirm gate -->
                    <div class="solution-gate">
                      <div class="solution-gate-box">
                        <div class="solution-gate-icon">&#128274;</div>
                        <h3 class="solution-gate-title">View Solution?</h3>
                        <p class="solution-gate-body">
                          Revealing the solution before solving the problem yourself will reduce your learning.
                          Only proceed if you are truly stuck or have already solved it.
                        </p>
                        <div class="solution-gate-actions">
                          <button
                            class="btn-ghost"
                            onclick={() => { activeTabId = 'problem'; }}
                          >
                            Go Back
                          </button>
                          <button
                            class="btn-danger"
                            onclick={() => { solutionRevealed = true; }}
                          >
                            Reveal Solution
                          </button>
                        </div>
                      </div>
                    </div>
                  {:else}
                    <!-- Solution content -->
                    <MarkdownRenderer content={problem.tabs.solution ?? ''} variant="study" headingPrefix="solution" codeLanguage={proseCodeLanguage} />
                    {#if problem.solutionCode}
                      <div class="solution-code-section">
                        <h3 class="solution-code-title">Solution Code</h3>
                        {#each problem.languages as lang}
                          {#if problem.solutionCode[lang]}
                            <div class="solution-code-block">
                              <div class="solution-code-lang-label">{lang === 'python' ? 'Python' : 'C++'}</div>
                              <pre class="solution-code-pre"><code
                                  class="language-{lang}"
                                  use:highlightCode={{ code: problem.solutionCode[lang] ?? '', language: lang }}
                                ></code></pre>
                            </div>
                          {/if}
                        {/each}
                      </div>
                    {/if}
                  {/if}
                {/if}
                  </div>
                {/snippet}
              </div>

              <!-- Prev / Next navigation -->
              <ProblemNav
                trackSlug={track.slug}
                {prevProblem}
                {nextProblem}
              />
            </div>
          </div>
        </div>
      {/snippet}

      <!-- ── RIGHT: Editor pane ────────────────────────────────────── -->
      {#snippet right()}
        <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
        <div
          class="editor-pane"
          class:cursor-row-resize={outputResizing}
          bind:this={editorPane}
          onmousemove={onOutputResizerMove}
          onmouseup={onOutputResizerUp}
          onmouseleave={onOutputResizerUp}
          role="presentation"
        >
          <!-- Docker-missing banner: only when capabilities are loaded and
               docker is unavailable, and the user hasn't dismissed it. -->
          {#if capabilities && !capabilities.docker.available && !dockerBannerDismissed}
            <div class="docker-banner">
              <span>
                Container runtime not detected. Install
                <a href="https://www.docker.com/products/docker-desktop/" target="_blank" rel="noopener noreferrer">Docker Desktop</a>
                to enable sandboxed execution.
                {#if capabilities.docker.reason}<span class="docker-banner-reason"> ({capabilities.docker.reason})</span>{/if}
              </span>
              <button
                class="docker-banner-dismiss"
                aria-label="Dismiss banner"
                onclick={() => { dockerBannerDismissed = true; }}
              >×</button>
            </div>
          {/if}

          <!-- Editor toolbar -->
          <div class="editor-toolbar">
            <LanguageSwitcher
              languages={problem.languages}
              current={currentLanguage}
              onchange={handleLanguageChange}
            />
            <!-- Run-mode segmented control + advanced panel -->
            <div class="run-mode-wrap">
              <div class="segmented" role="group" aria-label="Run mode">
                {#each ['baremetal', 'docker', 'docker-gpu'] as const as m}
                  {@const available = isModeAvailable(m)}
                  {@const reason = modeUnavailableReason(m)}
                  <button
                    type="button"
                    class="segment"
                    class:segment-active={runMode === m}
                    class:segment-disabled={!available}
                    disabled={!available}
                    onclick={() => selectRunMode(m)}
                    title={available
                      ? `Use ${modeLabel(m)} for Run / Submit`
                      : `${modeLabel(m)} unavailable: ${reason}`}
                  >
                    {m === 'baremetal' ? 'Baremetal' : m === 'docker' ? 'Container' : 'Container + GPU'}
                  </button>
                {/each}
              </div>
              <button
                type="button"
                class="advanced-toggle"
                onclick={() => { showAdvanced = !showAdvanced; }}
                title="Show resource limits"
              >
                Advanced {showAdvanced ? '▴' : '▾'}
              </button>
            </div>
            <!-- Font size controls -->
            <div class="flex items-center gap-0.5 ml-2">
              <button
                class="zoom-btn"
                onclick={zoomOut}
                disabled={editorFontSize <= FONT_SIZE_MIN}
                title="Decrease font size"
              >−</button>
              <span class="zoom-label">{editorFontSize}</span>
              <button
                class="zoom-btn"
                onclick={zoomIn}
                disabled={editorFontSize >= FONT_SIZE_MAX}
                title="Increase font size"
              >+</button>
            </div>
            <div class="flex items-center gap-2 ml-auto">
              <!-- Save status. Click to force a save; doubles as the "your
                   work is safe" reassurance that was missing entirely. -->
              <button
                class="save-chip save-{saveState}"
                onclick={() => void saveNow()}
                title={saveError
                  ? `Could not save your draft: ${saveError}. Click to try again.`
                  : 'Your code saves automatically. Click (or press Ctrl+S) to save right now.'}
              >
                <span class="save-dot"></span>
                {saveLabel}
              </button>

              <!-- Reset to starter code -->
              <button
                class="btn-ghost text-xs"
                onclick={openResetConfirm}
                title="Reset editor to the starter code for this problem"
              >
                Reset
              </button>

              <!-- Submissions dropdown -->
              <div class="relative">
                <button
                  class="btn-ghost text-xs"
                  onclick={() => showSubmissions = !showSubmissions}
                  title="View accepted submissions"
                >
                  Submissions
                  {#if submissions.length > 0}
                    <span class="ml-1 badge badge-green">{submissions.length}</span>
                  {/if}
                  <span class="ml-1 text-slate-500">{showSubmissions ? '▲' : '▼'}</span>
                </button>

                {#if showSubmissions}
                  <!-- Backdrop to close on outside click -->
                  <div
                    class="fixed inset-0 z-10"
                    role="presentation"
                    onclick={() => showSubmissions = false}
                  ></div>
                  <!-- Dropdown panel -->
                  <div class="submissions-dropdown z-20">
                    {#if submissions.length === 0}
                      <p class="text-slate-500 italic text-xs px-3 py-2">No accepted submissions yet.</p>
                    {:else}
                      {#each submissions as s}
                        <div class="submission-row">
                          <span class="text-slate-400 text-xs">{new Date(s.timestamp).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</span>
                          <span class="badge badge-blue text-xs">{s.language}</span>
                          {#if s.result.score !== null}
                            <span class="text-green-400 text-xs">{s.result.score}/100</span>
                          {/if}
                          <button
                            class="ml-auto text-xs text-accent-400 hover:text-accent-300 border border-accent-600 hover:border-accent-400 rounded px-2 py-0.5 transition-colors"
                            onclick={() => handleLoadSubmission(s.code, s.language)}
                          >
                            Load
                          </button>
                        </div>
                      {/each}
                    {/if}
                  </div>
                {/if}
              </div>

              {#if isRunning || isSubmitting}
                <!-- One clearly-labelled way out of a run that is taking too
                     long, instead of navigating away and hoping. -->
                <button
                  class="btn-ghost text-xs"
                  onclick={stopActiveSession}
                  title="Stop the running program"
                >
                  ■ Stop
                </button>
              {/if}
              <button
                class="btn-ghost"
                onclick={handleRun}
                disabled={isRunning || isSubmitting}
                title="Run your code and watch its output — Ctrl+Enter"
              >
                {#if isRunning}
                  <span class="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-600 border-t-slate-200"></span>
                {:else}
                  <span>▶</span>
                {/if}
                Run
              </button>
              <button
                class="btn-success"
                onclick={handleSubmit}
                disabled={isRunning || isSubmitting}
                title="Check your output against what this module expects — Ctrl+Shift+Enter"
              >
                {#if isSubmitting}
                  <span class="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-green-800 border-t-white"></span>
                {:else}
                  <span>↑</span>
                {/if}
                Submit
              </button>
            </div>
          </div>

          {#if showAdvanced}
            <div class="advanced-panel">
              <label class="advanced-field advanced-field-check">
                <span>Vim keybindings</span>
                <input
                  type="checkbox"
                  checked={vimEnabled}
                  onchange={toggleVim}
                  title="Use vim keybindings in the editor"
                />
              </label>
              <label class="advanced-field">
                <span>Memory (MB)</span>
                <input
                  type="number"
                  min="0"
                  step="256"
                  bind:value={memoryMb}
                  disabled={runMode === 'baremetal'}
                  title={runMode === 'baremetal' ? 'Memory limits only apply to container modes.' : ''}
                />
              </label>
              <label class="advanced-field">
                <span>CPUs</span>
                <input
                  type="number"
                  min="0"
                  step="0.5"
                  bind:value={cpus}
                  disabled={runMode === 'baremetal'}
                  title={runMode === 'baremetal' ? 'CPU limits only apply to container modes.' : ''}
                />
              </label>
              <label class="advanced-field">
                <span>Timeout (s)</span>
                <input
                  type="number"
                  min="1"
                  step="1"
                  value={Math.round(timeoutMs / 1000)}
                  oninput={(e) => {
                    const v = parseInt((e.currentTarget as HTMLInputElement).value, 10);
                    if (!isNaN(v) && v > 0) timeoutMs = v * 1000;
                  }}
                />
              </label>
              {#if runMode === 'docker-gpu'}
                <label class="advanced-field">
                  <span>GPU device</span>
                  <select
                    bind:value={gpuDevice}
                  >
                    <option value="all">all</option>
                    {#if capabilities?.gpu.deviceCount}
                      {#each Array(capabilities.gpu.deviceCount) as _, idx}
                        <option value={idx}>device {idx}</option>
                      {/each}
                    {/if}
                  </select>
                </label>
              {/if}
            </div>
          {/if}

          <!-- Monaco editor — grows to fill space -->
          <div class="editor-area">
            <CodeEditor
              bind:this={editorRef}
              language={currentLanguage}
              initialValue={editorInitialValue}
              fontSize={editorFontSize}
              vim={vimEnabled}
              onchange={handleEditorChange}
              onsave={() => void saveNow()}
              onrun={() => void handleRun()}
              onsubmit={() => void handleSubmit()}
            />
          </div>

          <!-- Output resize handle -->
          <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
          <div
            class="output-resizer"
            role="separator"
            aria-label="Resize output panel"
            onmousedown={onOutputResizerDown}
          >
            <button
              class="output-toggle"
              onclick={toggleOutput}
              onmousedown={(e) => e.stopPropagation()}
              title={outputCollapsed ? 'Expand output' : 'Collapse output'}
            >{outputCollapsed ? '▲ Output' : '▼'}</button>
          </div>

          <!-- Output panel — resizable -->
          {#if !outputCollapsed}
            <div class="output-area" style="height: {outputHeight}px">
              <OutputPanel
                {latestRun}
                {latestSubmit}
                {liveStatus}
                {isRunning}
                {isSubmitting}
                bind:activeTab={outputTab}
                oncancel={stopActiveSession}
              />
            </div>
          {/if}
        </div>
      {/snippet}
    </SplitPane>
  </div>

  <ConfirmDialog
    bind:open={showResetConfirm}
    title="Reset to starter code?"
    body="Your current code will be replaced with the original starter for this problem. This cannot be undone."
    confirmLabel="Reset"
    cancelLabel="Cancel"
    tone="danger"
    onConfirm={performReset}
  />
</div>
{/if}

<style>
  .page-shell {
    display: flex;
    flex-direction: column;
    min-height: 0;
    height: 100%;
    overflow: hidden;
    overscroll-behavior: none;
  }

  .content-area {
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }

  /* ── Left pane ── */
  .instructions-pane {
    display: flex;
    flex-direction: column;
    height: 100%;
    background: rgb(var(--jc-panel));
    border-right: 1px solid rgb(var(--jc-slate-800));
    overflow: hidden;
  }

  .problem-header {
    padding: 1rem 1.25rem 0.75rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
    flex-shrink: 0;
  }

  .instructions-body {
    flex: 1;
    min-height: 0;
    display: flex;
  }

  .instructions-body :global(.course-explorer:not(.collapsed)) {
    width: 205px;
    flex-basis: 205px;
  }

  .instructions-content {
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }

  .tab-area {
    flex: 1;
    min-height: 0;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }

  .tab-scroll {
    overflow-y: auto;
    overscroll-behavior: contain;
    height: 100%;
  }

  /* ── Right pane ── */
  .editor-pane {
    display: flex;
    flex-direction: column;
    height: 100%;
    background: rgb(var(--jc-bg5));
    overflow: hidden;
  }

  .editor-toolbar {
    display: flex;
    align-items: center;
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
    flex-shrink: 0;
    gap: 0.5rem;
    background: rgb(var(--jc-panel));
    flex-wrap: wrap;
  }

  /* ── Run-mode picker ── */
  .run-mode-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
  }
  .segmented {
    display: inline-flex;
    align-items: stretch;
    background: rgb(var(--jc-bg5));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 6px;
    overflow: hidden;
  }
  .segment {
    padding: 0.3rem 0.65rem;
    font-size: 0.72rem;
    font-weight: 500;
    color: rgb(var(--jc-slate-400));
    background: transparent;
    border: none;
    border-right: 1px solid rgb(var(--jc-slate-800));
    cursor: pointer;
    transition: color 0.1s, background 0.1s;
    white-space: nowrap;
  }
  .segment:last-child { border-right: none; }
  .segment:hover:not(:disabled) {
    background: rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-200));
  }
  .segment-active {
    background: rgb(var(--jc-blue-900) / 0.8) !important;
    color: rgb(var(--jc-blue-300)) !important;
  }
  .segment-disabled {
    color: rgb(var(--jc-slate-600)) !important;
    cursor: not-allowed;
  }
  .advanced-toggle {
    font-size: 0.7rem;
    color: rgb(var(--jc-slate-400));
    background: transparent;
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 4px;
    padding: 0.25rem 0.55rem;
    cursor: pointer;
    transition: color 0.1s, background 0.1s, border-color 0.1s;
  }
  .advanced-toggle:hover {
    color: rgb(var(--jc-slate-200));
    background: rgb(var(--jc-slate-800));
    border-color: rgb(var(--jc-slate-600));
  }

  /* ── Advanced panel ── */
  .advanced-panel {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
    background: rgb(var(--jc-bg2));
  }
  .advanced-field {
    display: inline-flex;
    flex-direction: column;
    gap: 0.2rem;
    font-size: 0.65rem;
    color: rgb(var(--jc-slate-400));
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .advanced-field input,
  .advanced-field select {
    background: rgb(var(--jc-bg1));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 4px;
    color: rgb(var(--jc-slate-200));
    padding: 0.25rem 0.5rem;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
    text-transform: none;
    letter-spacing: 0;
    min-width: 90px;
  }
  .advanced-field input:focus,
  .advanced-field select:focus {
    outline: none;
    border-color: rgb(var(--jc-blue-400));
  }
  .advanced-field input:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  /* Checkbox fields read as a labelled switch, not a boxed text input. */
  .advanced-field-check {
    flex-direction: row-reverse;
    align-items: center;
    justify-content: flex-start;
    gap: 0.4rem;
    cursor: pointer;
  }
  .advanced-field-check input[type='checkbox'] {
    min-width: 0;
    width: 0.9rem;
    height: 0.9rem;
    padding: 0;
    accent-color: rgb(var(--jc-green-500));
    cursor: pointer;
  }

  /* ── Docker banner ── */
  .docker-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.45rem 0.8rem;
    background: rgb(var(--jc-yellow-950));
    color: rgb(var(--jc-amber-200));
    border-bottom: 1px solid rgb(var(--jc-amber-700));
    font-size: 0.75rem;
  }
  .docker-banner a {
    color: rgb(var(--jc-amber-300));
    text-decoration: underline;
  }
  .docker-banner a:hover {
    color: rgb(var(--jc-amber-200));
  }
  .docker-banner-reason {
    color: rgb(var(--jc-amber-300));
    opacity: 0.85;
  }
  .docker-banner-dismiss {
    background: transparent;
    border: none;
    color: rgb(var(--jc-amber-300));
    font-size: 1.1rem;
    line-height: 1;
    cursor: pointer;
    padding: 0 0.35rem;
  }
  .docker-banner-dismiss:hover {
    color: rgb(var(--jc-amber-200));
  }

  .editor-area {
    flex: 1;
    overflow: hidden;
    min-height: 0;
  }

  .output-resizer {
    flex-shrink: 0;
    height: 6px;
    background: rgb(var(--jc-slate-800));
    cursor: row-resize;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: background 0.15s;
  }
  .output-resizer:hover {
    background: rgb(var(--jc-slate-700) / 0.8);
  }

  .output-toggle {
    position: absolute;
    right: 0.5rem;
    top: 50%;
    transform: translateY(-50%);
    padding: 0 0.4rem;
    height: 18px;
    font-size: 0.65rem;
    color: rgb(var(--jc-slate-500));
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-700) / 0.85);
    border-radius: 3px;
    cursor: pointer;
    white-space: nowrap;
    line-height: 1;
    display: flex;
    align-items: center;
  }
  .output-toggle:hover {
    color: rgb(var(--jc-slate-400));
    border-color: rgb(var(--jc-slate-600));
  }

  .output-area {
    flex-shrink: 0;
    overflow: hidden;
  }

  /* ── Zoom controls ── */
  :global(.zoom-btn) {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.5rem;
    height: 1.5rem;
    border-radius: 4px;
    font-size: 1rem;
    line-height: 1;
    color: rgb(var(--jc-slate-400));
    background: transparent;
    border: 1px solid rgb(var(--jc-slate-700));
    cursor: pointer;
    transition: background 0.1s, color 0.1s;
  }
  :global(.zoom-btn:hover:not(:disabled)) {
    background: rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-200));
  }
  :global(.zoom-btn:disabled) {
    opacity: 0.3;
    cursor: not-allowed;
  }
  .zoom-label {
    min-width: 2rem;
    text-align: center;
    font-size: 0.7rem;
    color: rgb(var(--jc-slate-500));
    font-variant-numeric: tabular-nums;
  }

  /* ── Save status chip ── */
  .save-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.15rem 0.5rem;
    border-radius: 9999px;
    border: 1px solid rgb(var(--jc-slate-800));
    background: rgb(var(--jc-bg5));
    font-size: 0.68rem;
    color: rgb(var(--jc-slate-500));
    white-space: nowrap;
    transition: color 0.15s, border-color 0.15s;
  }
  .save-chip:hover { color: rgb(var(--jc-slate-300)); border-color: rgb(var(--jc-slate-700)); }

  .save-dot {
    width: 0.375rem;
    height: 0.375rem;
    border-radius: 9999px;
    background: rgb(var(--jc-slate-600));
    flex-shrink: 0;
  }

  .save-clean .save-dot,
  .save-saved .save-dot  { background: rgb(var(--jc-green-400)); }
  .save-dirty            { color: rgb(var(--jc-amber-400)); border-color: rgb(var(--jc-yellow-900)); }
  .save-dirty .save-dot  { background: rgb(var(--jc-amber-400)); }
  .save-saving .save-dot { background: rgb(var(--jc-blue-400)); animation: save-pulse 1s ease-in-out infinite; }
  .save-error            { color: rgb(var(--jc-red-300)); border-color: rgb(var(--jc-red-900)); }
  .save-error .save-dot  { background: rgb(var(--jc-red-400)); }

  @keyframes save-pulse { 50% { opacity: 0.3; } }


  /* ── Submissions dropdown ── */
  .submissions-dropdown {
    position: absolute;
    top: calc(100% + 4px);
    right: 0;
    min-width: 320px;
    max-height: 280px;
    background: rgb(var(--jc-bg6));
    border: 1px solid rgb(var(--jc-slate-700) / 0.85);
    border-radius: 6px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
    overflow-y: auto;
  }

  .submission-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800));
  }

  .submission-row:last-child {
    border-bottom: none;
  }

  .submission-row:hover {
    background: rgb(var(--jc-bg6));
  }

  /* ── Solution gate ── */
  .solution-gate {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    padding: 2rem 1.5rem;
  }

  .solution-gate-box {
    text-align: center;
    max-width: 340px;
  }

  .solution-gate-icon {
    font-size: 2.5rem;
    margin-bottom: 1rem;
    filter: grayscale(0.3);
  }

  .solution-gate-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-200));
    margin-bottom: 0.75rem;
  }

  .solution-gate-body {
    font-size: 0.85rem;
    color: rgb(var(--jc-slate-400));
    line-height: 1.6;
    margin-bottom: 1.5rem;
  }

  .solution-gate-actions {
    display: flex;
    gap: 0.75rem;
    justify-content: center;
  }

  /* ── Solution code section ── */
  .solution-code-section {
    padding: 0 1.25rem 1.5rem;
    border-top: 1px solid rgb(var(--jc-slate-800));
    margin-top: 0.5rem;
  }

  .solution-code-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-200));
    padding: 1rem 0 0.75rem;
  }

  .solution-code-block {
    margin-bottom: 1rem;
  }

  .solution-code-lang-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgb(var(--jc-slate-500));
    margin-bottom: 0.35rem;
  }

  .solution-code-pre {
    background: rgb(var(--jc-bg1));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 6px;
    padding: 0.85rem 1rem;
    overflow-x: auto;
    font-size: 0.8rem;
    line-height: 1.6;
    color: rgb(var(--jc-slate-300));
    white-space: pre;
  }
</style>
