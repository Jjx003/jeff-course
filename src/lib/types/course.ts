/**
 * Core domain types for the course content model.
 *
 * These types are the normalized representation produced by the course parser
 * and consumed by UI components. They are intentionally decoupled from the
 * raw filesystem format (YAML + Markdown) so the parser can evolve
 * independently of the UI.
 *
 * Future: a remote CMS/API implementation would produce the same types.
 */

/** Supported editor languages. Extend here to add more. */
export type Language = 'python' | 'cpp';

import type { SandboxMode, ResourceLimits } from './sandbox.js';

/**
 * Optional per-module hint for the sandbox runtime. When present, the
 * problem page uses these as fallback defaults for new visitors who don't
 * have a per-track preference saved yet. Course authors can use this to
 * nudge users toward, say, "Container + GPU" for a training exercise.
 */
export interface RuntimeHint {
  recommendedMode?: SandboxMode;
  resources?: Partial<ResourceLimits>;
}

/** The canonical tab IDs shown in the left instruction pane. */
export type TabId = 'problem' | 'lab' | 'theory' | 'tips' | 'solution';

/**
 * Built-in visualization renderers for coding modules that stream training
 * telemetry (`@viz {...}` lines on stdout). Keep in sync with the renderer
 * dispatch in `RlVizPanel.svelte` and the validator in
 * `tools/course-packs/manager.mjs`.
 *
 *   - `curves`     : generic live learning-curve charts only.
 *   - `bandit`     : multi-armed bandit arm estimates + curves.
 *   - `gridworld`  : value heatmap, policy arrows, rollout replay, playground.
 *   - `cartpole`   : cart-pole animation, rollout replay, playground.
 *   - `lm-samples` : language-model sample feed + reward curves.
 */
export type VizRenderer = 'curves' | 'bandit' | 'gridworld' | 'cartpole' | 'lm-samples';

/**
 * Optional `viz:` block in a coding module.yaml. When present, the problem
 * page adds a "Lab" tab that renders the named visualization live from the
 * run's stdout telemetry.
 */
export interface VizConfig {
  renderer: VizRenderer;
}

/** Difficulty classification for a problem. */
export type Difficulty = 'beginner' | 'intermediate' | 'advanced';

/**
 * The kind of module:
 *   - `coding`  : standard split-pane exercise with a code editor (default).
 *   - `reading` : full-width textbook-style page (no editor, no runner). Use
 *                 for theory, background concepts, or pure-reading lessons.
 *   - `quiz`    : interactive self-assessment with multiple-choice / true-false
 *                 questions loaded from `quiz.yaml`. No editor, no runner.
 *   - `test`    : exam-style assessment using `quiz.yaml`; correctness and
 *                 explanations are withheld until the results screen.
 *   - `drill`   : replayable timed practice using `drill.yaml`, optimized for
 *                 speed, fluency, and visible improvement over time.
 *   - `flashcards` : spaced-repetition deck loaded from `cards.yaml`. Cards are
 *                 scheduled per learner with an SM-2-style algorithm, so unlike
 *                 a quiz the deck is never "done" — learned cards keep coming
 *                 back on the global /review page when they fall due.
 *   - `construction` : straightedge-and-compass tasks loaded from
 *                 `construction.yaml`, worked on the drafting table. The
 *                 learner builds a construction *graph* rather than a
 *                 picture, and the grader replays it on perturbed givens, so
 *                 a construction that merely looks right is rejected. Tasks
 *                 are scheduled for review like flashcards.
 *   - `game`    : interactive practice-table scenarios loaded from `game.yaml`.
 *                 Each scenario renders on a visual game table with a guided
 *                 Learn mode, a spaced-repetition Practice mode (scenarios are
 *                 scheduled like flashcards), and an optional AI Coach mode
 *                 where the learner writes out their reasoning and the tutor
 *                 model compares it against the authored ideal line.
 */
export type ModuleType =
  | 'coding'
  | 'reading'
  | 'quiz'
  | 'test'
  | 'drill'
  | 'flashcards'
  | 'game'
  | 'construction';

// ── Quiz types ───────────────────────────────────────────────────────────

/** A single question in a quiz module as stored in quiz.yaml on disk. */
export interface QuizQuestion {
  id: string;
  type: 'multiple_choice' | 'true_false' | 'parametric';

  // ── Static fields (multiple_choice / true_false) ──────────────────────
  /** Question text. May contain inline LaTeX ($...$). */
  stem?: string;
  /** Options array — required for multiple_choice, omit for true_false. */
  options?: string[];
  /** For multiple_choice: 0-indexed integer. For true_false: boolean. */
  correct?: number | boolean;
  /** Explanation shown after the user answers. May contain LaTeX. */
  explanation?: string;

  // ── Parametric fields ─────────────────────────────────────────────────
  /**
   * Question stem with `{{expr}}` interpolation slots.
   * Plain variable: `{{pot}}` → param value.
   * JS expression: `{{pot + 2 * bet}}` → evaluated result.
   */
  stem_template?: string;
  /** Numeric parameter ranges. Each entry: `{ min, max, step }`. */
  params?: Record<string, { min: number; max: number; step: number }>;
  /** JS expression (param names in scope) that yields the correct numeric answer. */
  correct_formula?: string;
  /** JS expressions yielding distractor (wrong-answer) values. */
  distractor_formulas?: string[];
  /** Suffix appended to every answer option label (e.g. `"%"`). */
  answer_suffix?: string;
  /**
   * Explanation with `{{expr}}` interpolation (same rules as stem_template).
   * Rendered after the user answers.
   */
  explanation_template?: string;
}

/**
 * Normalized, render-ready question produced by resolving static or
 * parametric raw questions. All question types collapse into this uniform
 * shape so the quiz renderer only needs to handle one type of data.
 */
export interface ResolvedQuestion {
  id: string;
  type: 'multiple_choice' | 'true_false';
  /** Final rendered stem (all interpolation already applied). */
  stem: string;
  /**
   * For multiple_choice: 4 option strings (already shuffled).
   * For true_false: ['True', 'False'].
   */
  options: string[];
  /** Index into options[] that is the correct answer. */
  correctIndex: number;
  /** Final rendered explanation (all interpolation already applied). */
  explanation: string;
}

/** Raw shape of quiz.yaml on disk. */
export interface RawQuizYaml {
  questions: QuizQuestion[];
}

// ── Quiz progress / attempts (persisted) ────────────────────────────────

/**
 * Aggregate per-quiz progress used by the intro and results screens. Backed
 * by the `quiz_attempts` table on the server.
 */
export interface QuizProgress {
  problemId: string;
  /** Total recorded attempts (any score). */
  attempts: number;
  /** Highest `correct` ever recorded for this problem, or null if no attempts. */
  bestScore: number | null;
  /** Question count of the best-scoring attempt. */
  bestTotal: number | null;
  /** Whether the user has ever cleared the pass threshold. */
  hasPassed: boolean;
  /** Timestamp of the first passing attempt, or null. */
  passedAt: number | null;
  /** Pass threshold as a fraction (e.g. 0.7 for 70%). */
  passThreshold: number;
}

/** A single recorded quiz attempt. */
export interface QuizAttempt {
  problemId: string;
  total: number;
  correct: number;
  /** Score as a fraction (0..1). */
  score: number;
  /** Whether this attempt cleared the pass threshold. */
  passed: boolean;
  /** Milliseconds spent in the quiz phase (start → results). */
  durationMs: number;
  completedAt: number;
}

export interface DrillItem {
  id: string;
  /**
   * `numeric` (default): parametric mental-math item — prompt_template,
   * params, and correct_formula are required.
   * `chess`: board-vision item generated by a named generator in
   * `$lib/chess/drills.ts`; the generator produces the prompt, the board to
   * show, the answer form (choice buttons / square tap / number), and the
   * verified answer. Only `generator` is required.
   * `geometry`: eye-calibration item generated by a named generator in
   * `$lib/geometry/drills.ts`; produces an SVG figure plus a choice,
   * numeric, or tap-a-point answer computed from the same geometry that
   * drew the figure, so the key can never drift from the picture.
   */
  kind?: 'numeric' | 'chess' | 'geometry';
  /** Generator id (kind: chess / geometry only), e.g. "ellipse_degree". */
  generator?: string;
  /** Free-form options passed to the generator. */
  options?: Record<string, unknown>;
  /** Relative frequency when a round mixes items. Defaults to 1. */
  weight?: number;
  prompt_template?: string;
  params?: Record<string, { min: number; max: number; step: number }>;
  correct_formula?: string;
  answer_suffix?: string;
  /** Absolute slack, in answer units. Acts as a floor so small answers stay gradeable. */
  tolerance?: number;
  /**
   * Slack as a percentage of the correct answer, applied alongside `tolerance`
   * (the larger of the two wins). Multiplicative items span 30-100x across
   * their parameter grid, so a single absolute tolerance either punishes sound
   * approximation at the top of the range or accepts garbage at the bottom.
   */
  tolerancePercent?: number;
  explanation_template?: string;
}

export interface DrillConfig {
  title?: string;
  instructions?: string;
  roundSeconds?: number;
  targetAccuracy?: number;
  itemsPerRound?: number;
  items: DrillItem[];
}

// ── Flashcard types ─────────────────────────────────────

/** One card as authored in `cards.yaml`. Front/back support Markdown + LaTeX. */
export interface Flashcard {
  id: string;
  front: string;
  back: string;
  /** Optional nudge the learner can reveal before the answer. */
  hint?: string;
  /** Free-form labels, shown on the card and usable for filtering. */
  tags?: string[];
  /** Where the fact came from (paper, blog, lecture). Rendered under the back. */
  source?: string;
}

/** Raw shape of `cards.yaml` on disk. */
export interface FlashcardDeck {
  title?: string;
  instructions?: string;
  /** Cap on previously unseen cards introduced in one sitting. */
  newPerSession?: number;
  /** Hard cap on total cards in one sitting (new + due reviews). */
  maxPerSession?: number;
  cards: Flashcard[];
}

/** The four self-grades, ordered from worst to best recall. */
export type FlashcardGrade = 'again' | 'hard' | 'good' | 'easy';

/** Per-learner scheduling state for a single card. */
export interface FlashcardCardState {
  cardId: string;
  /** Successful reviews in the current streak (reset to 0 by `again`). */
  reps: number;
  /** How many times this card was forgotten after having been learned. */
  lapses: number;
  /** SM-2 ease factor, clamped to [1.3, 2.8]. */
  ease: number;
  /** Current scheduling interval in days (0 while still in learning). */
  intervalDays: number;
  /** Epoch ms when this card next becomes due. */
  dueAt: number;
  lastGrade: FlashcardGrade | null;
  lastReviewedAt: number | null;
  /** True once the card has been graded `good` or `easy` at least once. */
  learned: boolean;
}

/** Aggregate deck progress used by the intro screen and the review page. */
export interface FlashcardProgress {
  problemId: string;
  totalCards: number;
  /** Cards with any recorded review. */
  seen: number;
  /** Cards ever graded `good` or `easy`. */
  learned: number;
  /** Cards that are scheduled and due right now. */
  due: number;
  /** Cards never reviewed. */
  fresh: number;
  /** Total reviews recorded across all cards in this deck. */
  reviews: number;
  /** Soonest future due timestamp among scheduled cards, or null. */
  nextDueAt: number | null;
  /** True once every card in the deck has been learned at least once. */
  hasPassed: boolean;
  passedAt: number | null;
  states: FlashcardCardState[];
}

/** One deck's due counts, used by the cross-course /review page. */
export interface FlashcardDueDeck {
  trackSlug: string;
  trackTitle: string;
  problemSlug: string;
  problemTitle: string;
  deckTitle: string;
  totalCards: number;
  due: number;
  fresh: number;
  learned: number;
}

// ── Practice-game types ─────────────────────────────────────────────────

/**
 * A recurring, nameable decision pattern (e.g. "flush draw facing a bet").
 * Scenarios reference a pattern by id; the practice queue interleaves
 * patterns and the results screen groups performance by them.
 */
export interface GamePattern {
  id: string;
  name: string;
  /** One-breath recognition cue: what to look for at the table. */
  cue?: string;
}

/** A playing card in compact notation, e.g. "Ah", "Td", "9s". */
export type CardCode = string;

/** The table state a scenario opens on. */
export interface GameSetup {
  street: 'preflop' | 'flop' | 'turn' | 'river';
  /** Hero's position label, e.g. "BTN", "BB", "CO". */
  heroPosition?: string;
  /** Blind sizes as a display string, e.g. "$1/$2". */
  blinds?: string;
  /** Villain's display name. Defaults to "Villain". */
  villainName?: string;
  /** Villain's position label. */
  villainPosition?: string;
  heroStack?: number;
  villainStack?: number;
  heroCards: CardCode[];
  board?: CardCode[];
  /** Pot size before the pending action. */
  pot: number;
  /** Amount hero must call, if facing a bet. */
  toCall?: number;
  /** Villain's outstanding bet shown on the felt. */
  villainBet?: number;
  /** Narrated action so far, one line per street/action. */
  history?: string[];
}

/**
 * An optional mini-question inside a learn step. Numeric answers get
 * tolerance grading; string answers (chess squares/moves like "e5" or
 * "Nf3") are compared case-insensitively after trimming.
 */
export interface GameCheck {
  prompt: string;
  answer: number | string;
  /** Absolute slack; defaults to 0. Numeric answers only. */
  tolerance?: number;
  /** Unit suffix on the input, e.g. "%". */
  suffix?: string;
  hint?: string;
}

/** One step of the guided (Learn-mode) walkthrough. */
export interface GameLearnStep {
  /** What the poker table should spotlight while this step is shown. */
  look?: 'hero' | 'board' | 'pot' | 'villain' | 'none';
  /** Chess spotlight: squares to outline / arrows to draw for this step.
   *  Geometry spotlight: `geom` holds extra fence directives appended to the
   *  scenario's figure while this step is on screen, so the coach can light
   *  up exactly the edge being discussed. */
  show?: { squares?: string[]; arrows?: string[]; geom?: string };
  /** Coach narration. Markdown + LaTeX. */
  say: string;
  /** Optional numeric check the learner answers before moving on. */
  check?: GameCheck;
}

export type GameVerdict = 'best' | 'ok' | 'bad';

/** One selectable action at the decision point. */
export interface GameOption {
  /** Button label, e.g. "Call", "Raise to $28". */
  action: string;
  verdict: GameVerdict;
  /** Feedback shown after choosing this option. Markdown + LaTeX. */
  why: string;
}

/**
 * The chess position a scenario opens on (variant: chess). Mirrors
 * `GameSetup`'s role for the poker felt.
 */
export interface ChessGameSetup {
  /** Position as FEN; side to move comes from the FEN. */
  fen: string;
  /** Board orientation. Defaults to the side to move. */
  orientation?: 'white' | 'black';
  /** Squares outlined when the position appears. */
  squares?: string[];
  /** Arrows "from-to" drawn when the position appears. */
  arrows?: string[];
  /** The move that just happened, as "e2-e4" (tints both squares). */
  lastMove?: string;
  /** Narrated context so far, one line per entry. */
  history?: string[];
}

/**
 * The drawing a geometry critique scenario opens on (variant: geometry).
 * The figure is authored in the same ```geom fence language the course text
 * uses, so a diagram can be lifted straight out of a reading and turned into
 * a scenario.
 */
export interface GeometryGameSetup {
  /** Fence source for the figure. */
  geom: string;
  /** Narrated context so far, one line per entry. */
  history?: string[];
}

/** A single hand scenario on the practice table. */
export interface GameScenario {
  id: string;
  pattern: string;
  title?: string;
  setup: GameSetup | ChessGameSetup | GeometryGameSetup;
  /** Guided walkthrough. Empty/absent scenarios are practice-only. */
  learn?: GameLearnStep[];
  decision: {
    prompt: string;
    options: GameOption[];
  };
  /**
   * The authored ideal reasoning: shown after the decision in Learn mode and
   * used as the reference line by the AI coach. Markdown + LaTeX.
   */
  note?: string;
}

/** Free-play (continuous heads-up hands vs a bot) configuration. */
export interface GameFreePlayConfig {
  /** [small blind, big blind]. Defaults to [1, 2]. */
  blinds?: [number, number];
  /** Starting (and top-up) stack for both seats. Defaults to 200. */
  startingStack?: number;
}

/** A named starting position offered in chess free play. */
export interface ChessFreePlayPosition {
  name: string;
  /** Starting FEN; omit for the normal initial position. */
  fen?: string;
  /** Force the learner's side for this position. */
  side?: 'white' | 'black';
  description?: string;
}

/** Chess free-play (full games vs a bot) configuration (variant: chess). */
export interface ChessFreePlayConfig {
  /** Named starting positions (endgame practice etc.). "Standard game" is always offered. */
  positions?: ChessFreePlayPosition[];
}

/** Raw shape of `game.yaml` on disk. */
export interface GameConfig {
  title?: string;
  instructions?: string;
  /**
   * Which game system renders the scenarios: the poker felt (default), the
   * chess board, or the geometry critique stage (a drawing carrying one
   * geometric error to diagnose). The variant also selects the free-play
   * implementation and the AI coach's domain framing.
   */
  variant?: 'poker' | 'chess' | 'geometry';
  /** Cap on previously unseen scenarios introduced per practice session. */
  newPerSession?: number;
  /** Hard cap on scenarios per practice session (new + due). */
  maxPerSession?: number;
  patterns?: GamePattern[];
  scenarios: GameScenario[];
  /** When present, the module offers a free-play table against bots. */
  freePlay?: GameFreePlayConfig | ChessFreePlayConfig;
}

// ── Construction (drafting table) types ─────────────────────────────────

/**
 * Raw shape of `construction.yaml`. The task bodies are validated and
 * graded by `$lib/geometry/grader.ts`; this interface deliberately keeps
 * them as loose records at the type boundary, because the geometry module
 * owns their schema and the course parser should not duplicate it.
 */
export interface ConstructionConfig {
  title?: string;
  instructions?: string;
  /** Cap on previously unseen tasks introduced per practice session. */
  newPerSession?: number;
  /** Hard cap on tasks per session (new + due). */
  maxPerSession?: number;
  /** One entry per drafting-table task. See `ConstructionTask` in geometry. */
  tasks: ConstructionTaskYaml[];
}

/**
 * A task as authored on disk. Mirrors `ConstructionTask` in
 * `$lib/geometry/grader.ts`; kept structurally identical so the parser can
 * hand it straight through.
 */
export interface ConstructionTaskYaml {
  id: string;
  title: string;
  prompt: string;
  setup: unknown[];
  tools?: string[];
  par?: number;
  goal: {
    find: 'point' | 'line' | 'circle' | 'none';
    count?: number;
    where: unknown[];
    requires?: unknown[];
  };
  hints?: string[];
  proof?: string;
  solution?: unknown[];
  solutionMarks?: string[];
  jitter?: number;
  samples?: number;
  /** Where this task comes from, e.g. "Elements I.10". Shown as a footnote. */
  source?: string;
}

/** Aggregate per-game progress; scenario states reuse the flashcard shape. */
export interface GameProgress {
  problemId: string;
  totalScenarios: number;
  seen: number;
  learned: number;
  due: number;
  fresh: number;
  attempts: number;
  nextDueAt: number | null;
  hasPassed: boolean;
  passedAt: number | null;
  states: FlashcardCardState[];
}

/** Outcome of recording one scenario attempt. */
export interface GameAttemptOutcome {
  state: FlashcardCardState;
  progress: GameProgress;
  wasNewCompletion: boolean;
}

/** Structured feedback returned by the AI coach for one written decision note. */
export interface GameCoachFeedback {
  /** 0–100 alignment with the ideal line. */
  alignment: number;
  /** One-line overall verdict. */
  verdict: string;
  strengths: string[];
  gaps: string[];
  /** Misused or missing terminology / calculation corrections. */
  corrections: string[];
  /** Raw model text fallback when structured parsing failed. */
  raw?: string;
}

export interface DrillProgress {
  problemId: string;
  attempts: number;
  bestCorrect: number | null;
  bestTotal: number | null;
  bestAccuracy: number | null;
  bestAvgMs: number | null;
  bestStreak: number | null;
  hasPassed: boolean;
  passedAt: number | null;
  targetAccuracy: number;
}

// ── Raw filesystem metadata shapes (used by the parser) ─────────────────

/**
 * Shape of `course.yaml` on disk.
 * The parser reads this and converts it to `Track`.
 */
export interface RawCourseYaml {
  title: string;
  slug: string;
  description: string;
  tags?: string[];
  difficulty?: Difficulty;
  order?: number;
}

/**
 * Shape of `module.yaml` on disk.
 * The parser reads this and converts it to `Problem`.
 */
export interface RawModuleYaml {
  title: string;
  slug: string;
  description?: string;
  order?: number;
  difficulty?: Difficulty;
  estimatedMinutes?: number;
  tags?: string[];
  /** Defaults to `coding` when omitted. */
  type?: ModuleType;
  languages?: Language[];
  defaultLanguage?: Language;
  /** Optional sandbox runtime hint (recommended mode + default resources). */
  runtime?: RuntimeHint;
  /** Optional live-training visualization for coding modules. */
  viz?: VizConfig;
  /**
   * Heading this module sits under in the track list. Modules sharing a
   * section render beneath one divider; omitting it keeps the flat list.
   */
  section?: string;
  /** Excluded from track progress, module counts, and "continue where you left off". */
  optional?: boolean;
}

// ── Normalized app models ────────────────────────────────────────────────

/**
 * A "track" is the top-level grouping (e.g. "Tensors", "Matrix Multiplication").
 * Each track contains an ordered list of problems.
 */
export interface Track {
  slug: string;
  title: string;
  description: string;
  tags: string[];
  difficulty: Difficulty;
  order: number;
  /** Ordered list of problem slugs belonging to this track. */
  problems: ProblemMeta[];
}

/**
 * Lightweight metadata for a problem used in lists and navigation.
 * Does not include the heavy markdown content.
 */
export interface ProblemMeta {
  slug: string;
  trackSlug: string;
  title: string;
  description: string;
  order: number;
  difficulty: Difficulty;
  estimatedMinutes: number;
  tags: string[];
  /** `coding` (split pane + editor), `reading` (textbook layout), `quiz`, or `test`. */
  type: ModuleType;
  languages: Language[];
  defaultLanguage: Language;
  /** Optional sandbox runtime hint authored in module.yaml. */
  runtime?: RuntimeHint;
  /** Live-training visualization ("Lab" tab) for coding modules, if any. */
  viz?: VizConfig;
  /** Heading this module sits under in the track list, if any. */
  section?: string;
  /** Excluded from track progress, module counts, and "continue where you left off". */
  optional?: boolean;
}

/**
 * Full problem data including rendered tab content and starter code.
 * Loaded on demand when the user navigates to a specific problem.
 */
export interface Problem extends ProblemMeta {
  /** Raw markdown source for each tab. Rendering happens client-side. */
  tabs: {
    problem: string;
    theory: string;
    tips: string;
    /** Solution walkthrough markdown. Absent if no solution.md exists. */
    solution?: string;
  };
  /** Starter code source per language. Empty string if not provided. */
  starterCode: Record<Language, string>;
  /** Full solution code per language. Absent if no solution/ dir exists. */
  solutionCode?: Partial<Record<Language, string>>;
  /** Previous problem slug in this track, or null if first. */
  prevSlug: string | null;
  /** Next problem slug in this track, or null if last. */
  nextSlug: string | null;
  /** Absolute path to requirements.txt if present (used by executor). */
  requirementsPath?: string;
  /** Pre-computed expected stdout per language (from expected_output/<lang>.txt). */
  expectedOutput?: Record<Language, string>;
  /** Present only for type: quiz/test modules. Loaded from quiz.yaml. */
  quizQuestions?: QuizQuestion[];
  /** Present only for type: drill modules. Loaded from drill.yaml. */
  drill?: DrillConfig;
  /** Present only for type: flashcards modules. Loaded from cards.yaml. */
  deck?: FlashcardDeck;
  /** Present only for type: game modules. Loaded from game.yaml. */
  game?: GameConfig;
  /** Present only for type: construction modules. From construction.yaml. */
  construction?: ConstructionConfig;
}
