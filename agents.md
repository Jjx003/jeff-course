# agents.md - Agent Onboarding Guide

> Keep this file current. If you change routes, services, persistence, course
> formats, execution, setup requirements, deployment assumptions, or major docs,
> update this guide before finishing.

## Project Purpose

`jeff-course` is a local-first course platform where courses are portable file
folders. It turns YAML, Markdown, starter code, quizzes, tests, and drills into
a browser-based learning app with progress tracking.

The philosophy matters:

- People should be able to learn any subject that an agent can generate course
  content for.
- Generated courses should be easy for humans to review, edit, copy, and share.
- The app should work for many device types: powerful workstations, ordinary
  laptops, low-power machines, and browser-only clients such as tablets.
- Progress and rewards should feel calm: useful streaks, achievements, and
  practice history, without feeds, accounts, leaderboards, or noisy incentives.

Course content lives in `courses/`. User progress and app state live in DuckDB
at `data/jeff-course.duckdb` by default.

In both dev and production, `courseLoader.ts` shares one read-only metadata
catalog (tracks, module metadata, module paths) across requests; there is no
uncached full-scan fallback. A browser hard reload (Ctrl+Shift+R, handled in
`hooks.server.ts`) or a change in resolved course roots (`COURSES_DIR`, enabled
packs) rebuilds it. In dev, Vite watcher events on course/module YAML or
directory changes also invalidate it, and a 60-second TTL covers missed events
(notably WSL or ignored `data/` packs). Production has no TTL: the catalog
lasts until restart, hard reload, or a roots change, so requests never pay for
periodic rescans. Lesson bodies are parsed fresh on every module load, and
learner progress is never cached here.

Course content can also come from git-backed course packs. Enabled packs are
listed in `data/course-packs.yaml` and checked out under
`data/course-packs/repos/` by default. The app loads built-in courses first,
then enabled pack roots.

## User-Facing Docs

Keep these aligned with this file:

- `README.md` - front door: purpose, quick start, features, sharing model.
- `docs/setup.md` - platform/device setup, optional execution tools, Docker.
- `docs/course-authoring.md` - course file format and sharing workflow.
- `docs/experience-plan.md` - product philosophy, experience priorities,
  quality gates, roadmap, ownership, and success measures.
- `docs/geometry-for-artists.md` - drawing-course spine, historical provenance,
  core/extension routes, paper-practice rubric, and revision review status.

Use `docs/experience-plan.md` for durable product decisions. New learner or
creator experiences should name the principle, priority, acceptance criterion,
and workstream they advance. Do not treat activity, time-on-site, points, or
content volume as success without outcome evidence.

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | SvelteKit 2 + Svelte 5 runes |
| Language | TypeScript strict mode |
| Styling | Tailwind CSS v3 + `@tailwindcss/typography` |
| Editor | Monaco Editor, loaded client-side in `onMount` |
| Markdown | unified, remark, rehype, KaTeX, Mermaid, highlight.js core (lazy, client-side) |
| Course parsing | `js-yaml` + Node `fs`, server-side only |
| Persistence | DuckDB native addon, server-side singleton |
| AI tutor | OpenRouter chat completions over `fetch`, with a hand-rolled tool-calling loop, streamed to the client as SSE |
| Execution | Session-based sandbox pipeline using `uv`, `g++`, and optional Docker |
| Deployment | `@sveltejs/adapter-node` |
| Build tool | Vite 6 |

Important: `@sveltejs/vite-plugin-svelte` must stay on v5 or newer for Vite 6.

## Cross-Platform Principles

Design changes and docs should assume different users have different devices.

- A normal desktop or laptop can run the Node server and use the app locally.
- Phones and tablets should be treated as browser clients. They can open a
  server running on another machine via `npm run dev -- --host 0.0.0.0`.
- Chromebooks and low-power devices may work through Linux development mode, but
  they are often better as browser clients.
- Reading, quiz, test, and drill modules should work without Python, C++, Docker,
  CUDA, or heavy local dependencies.
- Coding modules should degrade gracefully when optional tools are missing.
- Do not make Docker, CUDA, or a high-end GPU mandatory for general use.
- The app has passwordless local profiles for trusted LAN sharing. Do not expose
  shared or remote instances publicly without a stronger external access-control
  layer.

Optional execution tools:

| Tool | Needed for |
|---|---|
| `uv` | Python coding modules |
| `g++` | C++ coding modules |
| Docker | Containerized sandbox mode |
| NVIDIA driver + Docker GPU support | `docker-gpu` mode and heavy CUDA work |

Windows notes:

- PowerShell may block `npm.ps1`; use `npm.cmd run <script>` when needed.
- Use PowerShell syntax for env vars: `$env:COURSES_DIR = "C:\path\to\courses"`.
- Docker image build scripts require Git Bash or WSL when invoking `.sh` files.
- Baremetal cancellation uses `taskkill /F /T` for process trees.

POSIX notes:

- Bash-style env vars work: `COURSES_DIR=/path/to/courses npm run dev`.
- Baremetal cancellation uses process-group kill.

## Running And Verification

```bash
npm install
npm run dev
npm run build
npm run preview
npm run check
npm run course:add -- <git-url-or-local-path>
npm run course:update
npm run course:list
npm run course:validate
```

On Windows PowerShell, prefer this when script execution policy blocks npm:

```powershell
npm.cmd run check
```

If you only change Markdown docs, `npm.cmd run check` / `npm run check` is still
a useful sanity check, but note any pre-existing warnings separately.

Environment variables:

| Variable | Purpose |
|---|---|
| `COURSES_DIR` | Override course content root. Defaults to `<repo>/courses`. Multiple roots can be separated with the platform path delimiter. |
| `COURSE_PACKS_MANIFEST` | Override course-pack manifest path. Defaults to `<repo>/data/course-packs.yaml`. |
| `COURSE_PACKS_DIR` | Override course-pack checkout directory. Defaults to `<repo>/data/course-packs/repos`. |
| `DB_PATH` | Override DuckDB file path. Defaults to `<repo>/data/jeff-course.duckdb`. |
| `TORCH_INDEX_URL` | Override PyTorch wheel index for Python modules using `torch`. |
| `SANDBOX_SKIP_GPU_PROBE=1` | Skip Docker GPU probing at startup. |
| `OPENROUTER_API_KEY` | Enables the AI tutor. Absent means the tutor is disabled. |
| `OPENROUTER_MODEL` | Tutor model slug. Defaults to `openai/gpt-4o-mini`. |
| `OPENROUTER_BASE_URL` | OpenAI-compatible endpoint for the tutor. Defaults to `https://openrouter.ai/api/v1`. |
| `TUTOR_ALLOW_SOLUTIONS=1` | Allow the tutor to read solutions and quiz answer keys. Off by default. |

Tutor variables are read through `$env/dynamic/private`, not `process.env`,
because that is the only way a repo-root `.env` file reaches server code in this
setup. Everything else in the table is read from `process.env` directly. See
`.env.example`.

## Directory Layout

```text
jeff-course/
  agents.md
  README.md
  docs/
    setup.md
    course-authoring.md
    experience-plan.md
  courses/
    <track-slug>/
      course.yaml
      <NN>-<module-slug>/
        module.yaml
        problem.md
        theory.md
        tips.md
        solution.md          optional
        starter/             coding only
        solution/            optional coding reference code
        quiz.yaml            quiz/test only
        drill.yaml           drill only
        cards.yaml           flashcards only
        game.yaml            game (practice-table) only
        construction.yaml    construction (drafting-table) only
        requirements.txt     optional coding deps
        expected_output/     optional deterministic grading refs
  static/
    courses/<track-slug>/    bundled course images
  data/
    jeff-course.duckdb       local progress DB
    cache/                   sandbox/Hugging Face caches
    course-packs.yaml        optional local course-pack manifest
    course-packs/repos/      default git checkout location for packs
  infra/docker/              local sandbox Dockerfiles
  tools/course-packs/        git-backed course pack manager CLI
  src/
    lib/content/             server-only course parser/loader
    lib/markdown/            Markdown, math, proof callout rendering
    lib/reading/             gradual reading splitting
    lib/rl/                  client-safe RL lab telemetry protocol + env dynamics
    lib/server/              DuckDB, stats, grading, sandbox
    lib/server/tutor/        OpenRouter client, agent loop, tools, context, conversations
    lib/services/            service interfaces and client implementations
    lib/components/          Svelte UI components
    lib/components/rl/       Lab-tab visualization renderers for RL coding labs
    routes/                  pages and API routes
```

## Course Content Format

Track metadata: `courses/<track-slug>/course.yaml`

```yaml
title: "Introduction to Tensors"
slug: "tensors"
description: "Build tensor primitives from scratch."
tags: [machine-learning, linear-algebra]
difficulty: intermediate
order: 1
```

Module metadata: `courses/<track-slug>/<NN>-<module-slug>/module.yaml`

```yaml
title: "Tensor Basics: Shape and Strides"
slug: "intro-to-tensors"
description: "Create a minimal Tensor class."
order: 1
difficulty: beginner
estimatedMinutes: 25
tags: [tensors, numpy]
type: coding
languages: [python, cpp]
defaultLanguage: python
```

Supported `type` values:

| Type | Required files | Notes |
|---|---|---|
| `reading` | `problem.md`, `theory.md`, `tips.md` | Full article plus focus mode. No editor. |
| `coding` | Markdown files plus `starter/` | Optional `solution/`, `solution.md`, `requirements.txt`, `expected_output/`. |
| `quiz` | `problem.md`, `quiz.yaml` | Immediate feedback. Passing attempt marks complete. |
| `test` | `problem.md`, `quiz.yaml` | Same schema as quiz, but answers/explanations wait until results. |
| `drill` | `problem.md`, `drill.yaml` | Timed generated practice. Items default to numeric-parametric; `kind: chess` items delegate to named generators in `src/lib/chess/drills.ts` that produce board-vision prompts (choice / tap-a-square / numeric answers) with engine-verified answers; `kind: geometry` items delegate to `src/lib/geometry/drills.ts` for eye-calibration prompts (angle, ratio, ellipse degree, vanishing point) answered by choice, number, or a tap on the figure. |
| `flashcards` | `problem.md`, `cards.yaml` | SM-2 spaced-repetition deck; feeds the cross-course /review page. |
| `game` | `problem.md`, `game.yaml` | Practice-table scenarios with guided Learn mode, spaced-repetition Practice mode (reuses the flashcard scheduler), and an AI-coach mode that grades written reasoning via the tutor model. `variant` selects the game system: `poker` (default) renders on the felt (`PokerTable.svelte`, `src/lib/poker/`); `chess` renders on an interactive board (`ChessScenarioStage.svelte`, `src/lib/chess/`) with FEN setups, square/arrow annotations per learn step, and SAN decision options; `geometry` renders a ```geom figure (`GeometryScenarioStage.svelte`) as a critique table, where each scenario is a drawing with one geometric fault to diagnose and a learn step may append fence lines to light up the offending object. A `freePlay` config additionally offers session-local games against client-side bots — poker: heads-up NLHE (`src/lib/poker/bots.ts`, bots see only a `BotView`); chess: full games vs four difficulty tiers (`src/lib/chess/bots.ts`), optionally seeded from named FEN positions. Free play writes nothing to the DB. |
| `construction` | `problem.md`, `construction.yaml` | Straightedge-and-compass tasks drawn on `DraftingTable.svelte`. The learner builds a dependency graph of steps, not pixels; the server replays that graph on jittered givens and checks geometric predicates on every sample, so a point placed by eye fails however right it looks. See "Geometry" below. |

Only coding modules should include `languages`, `defaultLanguage`, `starter/`,
`requirements.txt`, or `expected_output/`.

The numeric prefix in the directory name controls sorting. The URL uses the
`slug` field in `module.yaml`.

Markdown supports GitHub-flavored Markdown, inline/block LaTeX, Mermaid,
textbook-style callouts (`**Definition:**` / `**Theorem:**` / `**Key idea:**` /
`**Pitfall:**` / `**Derivation:**` paragraphs, or blockquotes led by such a
label for multi-paragraph boxes — vocabulary in
`src/lib/markdown/proofBlocks.ts`, styles in `src/app.css`, docs in
`docs/course-authoring.md`, mirroring the `/textbook` skill's LaTeX
environments), and ```chess fences (FEN plus optional
squares/arrows/orientation/caption/size lines) that render as static SVG
board diagrams via `src/lib/chess/diagram.ts`, and ```geom fences (a
line-oriented construction script: `point` / `line` / `seg` / `circle` /
`meet` plus role and decoration directives, including an `ellipse`
decoration for foreshortened circles, which the two tools cannot construct) that render as static SVG figures
via `src/lib/geometry/diagram.ts` — both available in readings, quiz
stems/explanations, flashcards, drill explanations, and game.yaml text
fields. Fenced code tagged `python`, `cpp`, `cuda` (C++ grammar), `sql` or
`bash` (plus short aliases) is syntax-highlighted client-side by
`src/lib/markdown/highlightCode.ts`, called from `MarkdownRenderer.svelte`'s
post-render pass: highlight.js core and those grammars load lazily, with no
auto-detection, escaped output, and a stale-render check; other fences stay
plain. The Python grammar is wrapped with extra modes (calls, constructors,
assignment targets, receivers) colored by `--jc-hl-variable` /
`--jc-hl-property`. Coding problem pages pass `codeLanguage` (the module's
`defaultLanguage`) to `MarkdownRenderer`, which then also highlights untagged
code-like fences and code-shaped inline spans; elsewhere inline code stays
plain. The Solution Code panel uses the `highlightCode` action from the same
module. Token colors are `.hljs-*` rules in `src/app.css`
built from theme tokens. Keep that grammar list small. Use `static/courses/<track-slug>/` for bundled images and reference
them as `/courses/<track-slug>/<image>.png`.

The chess system lives in `src/lib/chess/`: `engine.ts` (0x88 board, FEN,
full legal move generation, SAN, game status — dependency-free and runnable
under plain Node for tooling), `pieces.ts` + `diagram.ts` (SVG rendering),
`drills.ts` (drill generators), `bots.ts` (free-play opponents). Components:
`ChessBoard.svelte` (interactive tap-to-move board), `ChessScenarioStage.svelte`,
`ChessFreePlay.svelte`. Engine self-checks: `node tools/chess-selfcheck.ts`
(perft, SAN round-trips). Chess content checks:
`node tools/chess-course-check.ts` engine-verifies every FEN, SAN option
(legality + canonical +/# suffixes), and chess fence in the `courses/chess-*`
tracks — run it whenever chess content changes.

The geometry system lives in `src/lib/geometry/`: `kernel.ts` (points, lines,
circles, the `Step` union, and `evaluate()`, which replays a construction graph
and never throws), `predicates.ts` (the goal language — `midpoint`,
`perpendicular`, `tangent`, `crossRatio`, `equalRatio` and eighteen others;
`holds()` returns `null` for a sample it cannot judge, and a predicate with too
few arguments is refused rather than thrown), `grader.ts` (perturbation grading: replay
the learner's graph on ~24 jittered copies of the givens and require the goal
predicate on all of them), `diagram.ts` (the ```geom fence), `drills.ts`
(eye-calibration generators). Components:
`DraftingTable.svelte` (the canvas and its tools), `ConstructionView.svelte`,
`GeomFigure.svelte`, `GeometryScenarioStage.svelte`. Grading is server-side
(`src/lib/server/constructions.ts`, `src/routes/api/construction/`) — the client
submits the graph and never a verdict.

Two things are load-bearing and easy to break. Intersections are ordered by a
*continuous* rule (line x circle by parameter along p -> q, circle x circle by
side of the centre line) so that `branch: 0` keeps meaning the same point as the
givens move; without that, jitter would swap branches and every task would fail.
And intersections are free in `stepCost()` while lines, circles and chosen
points are not, so `par` counts drawing actions rather than bookkeeping.

Geometry self-checks: `node tools/geometry-selfcheck.ts` (kernel sanity, branch
stability under random jitter, classical constructions, and cheat cases that
must be rejected). Geometry content checks: `node tools/geometry-course-check.ts`
parses and renders every ```geom fence, runs every construction's reference
solution through the real grader, checks `par` against the solution's actual
cost, checks that every solution point and labelled given lands inside the
drafting canvas (120 × 88.9 world units minus a margin; there is no pan or
zoom), checks bundled Markdown image paths, and samples every drill generator — run it whenever geometry content
changes.

The geometry tracks teach drawing through worked examples followed by paper
transfer exercises. Their studio rubric and historical scope live in
`docs/geometry-for-artists.md`. Keep exact Euclidean constructions, perspective
projection and observational approximations distinct. In particular,
`ellipse_degree` and `cylinder_axis` drills use an orthographic model; their
minor-axis/sine relationships are not universal perspective rules. App scores
do not assess the learner's paper portfolio or establish drawing mastery.
Geometry III modules 13–21 as displayed (folders 13–20, including 14.5)
extend the core route from turned/joined solids to heads, facial features,
hands and figure mannequins, followed by a studio capstone (displayed 20) and
a reasoning quiz (displayed 21). Module 12 remains a foundation checkpoint with
its original slug. Original orthographic scaffold figures are generated by
`tools/generate-constructed-drawing-figures.py`; SVG and PNG use shared
coordinates, with optional Pillow only for authoring. Transparent models
retain internal guides and are not anatomical replicas or final contours.

Intra-`src/lib/geometry/` imports use explicit `.ts` specifiers so the tooling
runs under plain `node` type-stripping; `tsconfig.json` sets
`allowImportingTsExtensions`, which is legal here because the config is
`noEmit`.

### Live-lab visualization (`viz`)

A coding module may declare a visualization renderer in module.yaml:

```yaml
viz:
  renderer: gridworld   # curves | bandit | gridworld | cartpole | lm-samples
```

This adds a "Lab" tab to the problem page (`RlVizPanel.svelte`), which the
page auto-switches to on Run. The running program streams telemetry by
printing `@viz {json}` lines on stdout (flushed); the page already tails
stdout live over SSE, so the panel parses those lines incrementally
(`src/lib/rl/protocol.ts`) and renders learning curves, value/policy
heatmaps, episode replays, LM sample feeds, and — after a `policy` event —
interactive in-browser playback of the trained policy. The TypeScript env
dynamics in `src/lib/rl/gridworld.ts`, `cartpole.ts`, and `charlm.ts` must
stay behaviourally identical to the Python environments embedded in the
course starters (`courses/reinforcement-learning/`).

The `curves` renderer is generic (one line chart per series) and is also
used by measurement labs that are not RL, such as the GPU course's
bandwidth-vs-stride and GFLOP/s charts; with `curves` the Lab tab's wording
talks about measurements rather than training.

Conventions for lab authors: telemetry and graded output go to stdout,
per-step progress chatter goes to stderr, and every printed string should be
ASCII (Windows pipes use cp1252). The grader strips `@viz ` lines from both
sides before comparing (`stripVizLines` in `src/lib/server/grading.ts`), and
the Output console hides them at display time, so telemetry never affects
grading or readability. Keep the renderer whitelist in sync across
`src/lib/types/course.ts`, `RlVizPanel.svelte`, and the validator in
`tools/course-packs/manager.mjs`.

### GPU labs (CuPy + NVRTC)

The `gpu-cuda-fundamentals` track's coding modules are real CUDA C++ kernels
held in a Python string and compiled at runtime by NVRTC through CuPy, so
they need an NVIDIA GPU and driver but no CUDA toolkit. Their
`requirements.txt` is `numpy`, `cupy-cuda12x>=13`,
`nvidia-cuda-runtime-cu12==12.*` and `nvidia-cuda-nvrtc-cu12==12.*` (about
150 MB; do not add cuBLAS/cuRAND wheels, which are over 500 MB). Each lab
starts with a short "environment plumbing" block that extends
`site.getsitepackages()` with the `site-packages` entries on `sys.path`:
`uv run --with-requirements` installs into a layered environment that
`site.getsitepackages()` does not report, and CuPy's `cuda.pathfinder` looks
there for the pip-installed CUDA headers and NVRTC. Keep that block when
adding labs. Graded stdout holds only hardware-independent lines (booleans,
exact integers); timings go to stderr. Measured figures read JSON written by
`tools/course-figures/gpu_data/measure_<NN>.py`, and the artwork comes from
`tools/course-figures/gpu_fundamentals_figures.py` plus per-module
`gpu_figures_<NN>.py` files.

For more examples, see `docs/course-authoring.md`.

## Course Packs

A course pack is a git repo that contains either:

```text
courses/<track-slug>/course.yaml
```

or a single track at the repo root:

```text
course.yaml
01-module/module.yaml
```

Users and agents install packs with:

```bash
npm run course:add -- https://github.com/org/course-pack.git
```

This writes `data/course-packs.yaml` and clones the repo under
`data/course-packs/repos/<safe-pack-id>/`. `npm run course:update` fetches and
fast-forwards enabled git packs. `npm run course:validate` checks built-in
courses plus enabled packs for required files, unsupported module types,
duplicate slugs, missing starter files, and dependency-bearing coding modules.

Course-pack manifest shape:

```yaml
packs:
  - id: org/course-pack
    repo: https://github.com/org/course-pack.git
    ref: main
    enabled: true
    # Optional; defaults to courses/ when it exists, otherwise repo root.
    # coursesDir: courses
```

Bundled courses win track-slug collisions. Treat every course pack as trusted
authored behavior, not only packs with coding modules. Markdown may render raw
HTML and external resources; parametric quiz and drill formulas are evaluated
as JavaScript expressions in the browser; coding modules and dependencies may
execute on the host or in containers. Structural validation does not establish
security, factual accuracy, or assessment validity. Review pack updates before
enabling them, especially when following a moving git ref.

## Services And Boundaries

Server-only modules:

- `src/lib/content/courseParser.ts`
- `src/lib/content/courseLoader.ts`
- `src/lib/server/**`

Never import server-only modules into Svelte components or client-side service
files. Components should use data from load functions and services from
`src/lib/services/index.ts`.

Current services:

| Service | Implementation |
|---|---|
| Course repository | Server load functions use filesystem-backed local repository |
| Draft storage | API service backed by DuckDB |
| Run history | API service backed by DuckDB |
| Submission storage | API service backed by DuckDB |
| Reading progress | API service backed by DuckDB |
| Quiz progress | API service backed by DuckDB |
| Drill progress | API service backed by DuckDB |
| Game (practice-table) progress | API service backed by DuckDB; AI-coach evaluation via the tutor's OpenRouter client |
| Study time | API service backed by DuckDB heartbeats |
| Stats | API service backed by server aggregate helpers |
| Sessions | API service with SSE output and DuckDB session records |
| Execution | Local client service that calls the session/execute APIs |
| AI tutor | API service streaming reply text and tool activity over SSE, with DuckDB conversation records |

## Persistence

DuckDB is the single local source of truth. The default path is
`data/jeff-course.duckdb`; override with `DB_PATH`.

Main tables:

- `users`
- `auth_sessions`
- `course_enrollments`
- `drafts`
- `runs`
- `submissions`
- `reading_completions`
- `achievements`
- `study_sessions`
- `quiz_attempts`
- `drill_attempts`
- `flashcard_states`
- `flashcard_reviews`
- `game_states`
- `game_attempts`
- `sandbox_sessions`
- `sandbox_preferences`
- `tutor_messages`

Learner-owned tables include `user_id` so profiles have separate progress,
drafts, attempts, achievements, study time, sandbox sessions, and sandbox
preferences. Enrollment is also profile-scoped: `/tracks` shows enrolled courses
as the learner's active list and keeps other courses in a compact discovery
catalog. Course detail pages are syllabus previews, while module pages require
enrollment. Pausing a course keeps its `course_enrollments` row with
`enrolled_at = 0`, which preserves learner work and prevents startup progress
backfill from re-enrolling it; enrolling again replaces that marker with the
current timestamp. Hiding sets `enrolled_at = -1` and keeps learner work but
excludes the course from home, the library, Discover, review, course previews
and completed session listings. Live jobs stay cancellable and aggregate stats
retain past activity. Only `/tracks?hidden=1` lists hidden titles. Restore moves
a hidden course to Discover (`0`), not active enrollment. Course files and
enabled course packs remain shared by the server.

There is no migration framework. For breaking local schema changes during
development, stop the server and remove the DB file.

## Code Execution And Sandbox

Active execution flows through `src/lib/server/sandbox/`.

```text
Problem page
  -> sessions service
  -> POST /api/sessions
  -> GET /api/sessions/[id]/stream
  -> sandbox orchestrator
  -> baremetal or Docker runtime
```

Session modes:

| Mode | Behavior |
|---|---|
| `baremetal` | Spawns `uv` or `g++` directly on the host. Default. |
| `docker` | Runs in a short-lived local container with resource settings. |
| `docker-gpu` | Docker mode with NVIDIA GPU passthrough. |

`POST /api/execute` still exists as a legacy compatibility shim. New code should
prefer the session service.

Coding module grading:

- If `expected_output/<language>.txt` exists, submit compares stdout against it.
- `@viz {json}` telemetry lines are stripped from both sides before comparison,
  so live-lab modules grade on their deterministic check lines only.
- If expected output is missing, submit returns a `pending` verdict.
- Omit expected output for nondeterministic, GPU-heavy, model-loading, or
  network-dependent exercises.

Optional module runtime hint:

```yaml
runtime:
  recommendedMode: docker-gpu
  resources:
    memoryMb: 8192
    cpus: 4
    timeoutMs: 600000
    gpu: all
```

The UI respects saved per-track preferences first. A module hint is only a
fallback when available on the host.

## AI Tutor

`TutorPanel.svelte` is a collapsed drawer rendered once per module page,
outside the module-type branch, so reading, coding, quiz, test, and drill pages
all get it.

The tutor is agentic: instead of stuffing the module material and the editor
buffer into every request, the system prompt is small and the model pulls what
it needs through tools. There is no LLM SDK. OpenRouter is OpenAI-compatible,
so tool calling is a `tools` array in the request plus `tool_calls` deltas in
the stream, and the loop is a plain `for` loop in `agent.ts`.

```text
TutorPanel
  -> tutorService
    -> POST /api/tutor/[trackSlug]/[problemSlug]/message
      -> buildTutorContext()   metadata + task statement only
      -> runAgent()            loop, max 4 steps
           -> streamChatCompletion()  one step; text or tool calls
           -> tools.ts                executes calls against disk + DuckDB
      -> tutor_messages        learner turn + reply + tool steps
```

Tools (`src/lib/server/tutor/tools.ts`):

| Tool | Reads |
|---|---|
| `read_learner_code` | the `drafts` row for this learner/module/language, line-numbered |
| `read_module_section` | `problem` / `theory` / `tips` markdown |
| `read_last_run` | latest `runs` row: stdout, stderr, status |
| `read_submission_result` | latest `submissions` row: verdict, score, failing diffs |

The last three are withheld on non-coding modules. The final loop step is sent
without tools, which forces a prose answer instead of an endless tool chain.

Rules to preserve:

- The API key stays server-side. `/api/tutor/config` exposes only `enabled` and
  the model slug.
- Tools resolve the learner and module from the session and the route, never
  from the request body. The client sends only the message, the open language,
  and the active tab. It cannot point the tutor at another learner's work.
- The editor buffer is read from the `drafts` table, not uploaded per message.
  The page passes a `flushDraft` callback so the pending autosave debounce is
  committed before a question is answered; without it the tutor reads code up
  to one debounce interval stale.
- `solution.md`, `solution/` code, and quiz answer keys are excluded unless
  `TUTOR_ALLOW_SOLUTIONS=1`, and no tool exposes them. The system prompt tells
  the model to hint first and escalate only when the learner stays stuck.
- Threads are scoped to `(user_id, problem_id)` and persist across reloads.
  Aborted replies are saved with whatever text and tool steps arrived.
- Tool activity streams to the client as `tool-start` / `tool-end` SSE events
  and is persisted in `tutor_messages.steps` as JSON, so reopening a thread
  still shows what the tutor looked at.
- A tool that throws must not kill the reply; the failure is passed back to the
  model as text and shown in the UI as a failed step.
- The tutor is optional. With no key configured, the drawer explains the setup
  and every other feature is unaffected. Do not make it a hard dependency.
- `tools/tutor-mock-openrouter.mjs` is a local stand-in endpoint for testing
  the pipeline without a key. It emits streamed tool calls on the first step of
  a turn and prose on the next, so it exercises the agent loop; pass
  `--no-tools` for prose only.

## Routes

Pages:

- `/` - learner studio: a session-only perspective puzzle, course discovery or resume, enrolled practice links, and a review queue preview. Keep review limits aligned with `/review`.
- `/auth/setup` - first local learner profile setup
- `/auth/sign-in` - trusted-user profile picker and switching
- `/auth/users` - profile list and learner creation
- `/tracks` - enrolled courses plus the discovery catalog
- `/tracks/[trackSlug]` - course detail and enrollment preview
- `/tracks/[trackSlug]/problems/[problemSlug]` - reading/coding/quiz/test/drill page
- `/stats` - progress and gamification dashboard
- `/sessions` - sandbox session history and live logs

API routes include:

- `/auth/sign-out`
- `/api/sessions` and `/api/sessions/[id]/*`
- `/api/tutor/config`
- `/api/tutor/[trackSlug]/[problemSlug]` (GET thread, DELETE thread)
- `/api/tutor/[trackSlug]/[problemSlug]/message` (POST, SSE reply stream)
- `/api/sandbox/capabilities`
- `/api/sandbox/preferences/[trackSlug]`
- `/api/execute`
- `/api/drafts/...`
- `/api/runs/...`
- `/api/submissions/...`
- `/api/stats`
- `/api/reading/...`
- `/api/quiz/...`
- `/api/drill/...`
- `/api/flashcards/...`
- `/api/game/[trackSlug]/[problemSlug]` (GET progress; `attempt`, `coach`, `reset` POST)
- `/api/construction/[trackSlug]/[problemSlug]` (GET progress; `attempt`, `reset` POST — `attempt` grades a submitted step graph server-side)
- `/api/study-time/heartbeat`

## Svelte 5 Conventions

Use runes syntax:

```svelte
let { foo, bar = 'default' } = $props();
let count = $state(0);
let doubled = $derived(count * 2);

$effect(() => {
  // side effect
});
```

Do not use Svelte 4 `export let`, `$:`, or `on:` patterns in new code.

Monaco must stay dynamically imported inside `onMount`.

## CSS Rules

- In `src/app.css`, KaTeX `@import` must come before any `@tailwind` directive.
- `postcss.config.cjs` intentionally uses CommonJS despite `"type": "module"`.
- Shared component utilities live in `@layer components`.

### Themes and appearance

- Every color resolves through `--jc-<hue>-<shade>` CSS variables (space-separated RGB triples) defined in the `/* == jc-theme-tokens == */` block at the bottom of `src/app.css`. Custom surfaces have their own tokens (`--jc-bg0..bg6`, `--jc-panel`, `--jc-line2`).
- Write colors as `rgb(var(--jc-slate-400))` or `rgb(var(--jc-blue-500) / 0.4)` — never raw hex or `rgba(r,g,b,a)` literals in component styles. Tailwind palette classes already map onto the same variables via `tailwind.config.js`.
- Themes are `[data-theme="paper" | "ember" | "forest"]` override blocks in that same token section (no attribute = midnight, the default dark). Paper is the light theme: each hue's shade ramp is inverted, and `color-scheme` flips.
- User appearance settings (theme, font scale, figure scale, reading width) live in `src/lib/appearance.ts`, persist to localStorage `jc-appearance`, are applied pre-paint by an inline script in `src/app.html`, and broadcast live via a `jc-appearance` window event (Monaco listens to swap `course-dark`/`course-light`). The UI is `AppearanceMenu.svelte` ("Aa" in the header).
- Content sizing consumers: `.markdown-reading`/`.markdown-study` font-size uses `--jc-font-scale`, markdown `img` limits use `--jc-figure-scale`, and reading columns use `--jc-reading-width`.

## Gamification

The gamification layer is intentionally quiet and local.

- First accepted coding submission grants points based on difficulty.
- First reading completion grants 5 points.
- First passing quiz/test grants 5 points.
- First drill target clear marks the drill complete.
- Study time unlocks time achievements but does not grant points.
- Repeating solved modules does not farm points.

Core logic lives in `src/lib/server/stats.ts`. UI surfaces include `/stats`,
header streak/session pills, track progress, completion checkmarks, and toasts.

## Authoring New Courses

When asked to create a course:

1. Define the course spine first: audience, goals, prerequisites, module list,
   module types, shared vocabulary, figure needs, coding contracts, assessments.
2. Create `courses/<track-slug>/course.yaml`.
3. Create one folder per module with the correct files for its type.
4. Keep reading/quiz/drill modules usable on devices without local execution
   tools.
5. Add deterministic `expected_output/` only when grading is stable.
6. Put bundled figures under `static/courses/<track-slug>/`.
7. Run parser-facing checks and `npm run check` / `npm.cmd run check` when
   content or app code changes.
8. Follow the publication checklist and course-quality rubric in
   `docs/course-authoring.md` and `docs/experience-plan.md` for substantial or
   shared courses.
9. Update `README.md`, `docs/course-authoring.md`,
   `docs/experience-plan.md`, or this file if the course format, workflow, trust
   model, or major product assumptions change.

For large courses, use multi-agent authoring:

- Main agent owns the spine, `course.yaml`, shared terminology, and final pass.
- Writer agents get disjoint module ranges and must not edit outside them.
- Reviewer/integrator checks narrative flow, repeated definitions, broken paths,
  YAML shape, quiz validity, grading, and difficulty ramp.

## Update This File When

- A route is added, removed, or repurposed.
- A service interface or implementation changes.
- The course schema or Markdown conventions change.
- A DuckDB table, column, or index changes.
- Execution, sandboxing, Docker, GPU, or setup assumptions change.
- A new dependency or deployment target is introduced.
- The cross-platform user story changes.
- A major doc page is added or reorganized.
- Product principles, experience priorities, quality gates, ownership, or
  success measures change.
