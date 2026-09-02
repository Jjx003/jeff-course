# Course Authoring

Courses are plain folders. That is the main contract.

An agent can generate a course, a person can review it, and anyone can copy the
folder into their own `courses/` directory. No app code is needed for ordinary
course creation.

## Track Structure

```text
courses/
  my-track/
    course.yaml
    01-first-module/
      module.yaml
      problem.md
      theory.md
      tips.md
    02-coding-exercise/
      module.yaml
      problem.md
      theory.md
      tips.md
      starter/
        python.py
      solution/
        python.py
      solution.md
```

The numeric prefix controls ordering. The URL uses the `slug` inside
`module.yaml`.

## Track Metadata

`courses/<track-slug>/course.yaml`

```yaml
title: "Introduction to Tensors"
slug: "tensors"
description: "Build tensor primitives from scratch."
tags: [machine-learning, linear-algebra]
difficulty: intermediate
order: 1
```

## Module Metadata

`courses/<track-slug>/<NN>-<module-slug>/module.yaml`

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

Two optional keys control how a module appears in the track list:

| Key | Effect |
|---|---|
| `section: "Appendix — Optional Deep Dives"` | Renders a labelled divider above this module. Consecutive modules sharing a value sit under one divider. Omit for a flat list. |
| `optional: true` | Keeps the module out of track progress, module counts, and "continue where you left off". It still earns points and study time. Use for appendices and deep dives that are not prerequisites for anything. |

The two are independent, but an appendix normally wants both.

Supported `type` values:

| Type | Files |
|---|---|
| `reading` | `problem.md`, `theory.md`, `tips.md` |
| `coding` | Markdown files plus `starter/`; optional `solution/`, `solution.md`, `requirements.txt`, `expected_output/` |
| `quiz` | `problem.md` plus `quiz.yaml` |
| `test` | `problem.md` plus `quiz.yaml`; feedback is delayed until results |
| `drill` | `problem.md` plus `drill.yaml` |
| `flashcards` | `problem.md` plus `cards.yaml`; optional `theory.md`, `tips.md` |
| `game` | `problem.md` plus `game.yaml` — practice-table scenarios with guided, spaced-repetition, and AI-coach modes |

Only coding modules should include `languages`, `defaultLanguage`, starter code,
or expected output.

## Markdown

`problem.md`, `theory.md`, and `tips.md` support Markdown, GitHub-flavored
tables, LaTeX, and Mermaid diagrams.

````markdown
Inline math: $C_{ij} = \sum_k A_{ik} B_{kj}$

Block math:
$$
\text{stride}_i = \prod_{j=i+1}^{k-1} d_j
$$

```mermaid
flowchart TD
  A["Raw idea"] --> B["Agent draft"]
  B --> C["Human review"]
  C --> D["Shared course folder"]
```
````

### Textbook-style callouts

Course Markdown supports emphasis boxes in the style of the LaTeX textbooks
(`/textbook` skill) — same vocabulary, so course emphasis maps one-to-one onto
a textbook build. Two shapes, both plain Markdown that degrades gracefully in
any other renderer:

```markdown
**Definition (Markov property):** one-paragraph form — a paragraph opening
with a recognized bold label becomes a styled box.

> **Derivation (the policy gradient):** blockquote form — a blockquote whose
> first paragraph opens with a label becomes a multi-paragraph box.
>
> $$ ...display math, more paragraphs... $$
>
> ...all inside one callout.
```

Recognized labels (case-insensitive; an optional parenthetical title is shown
but ignored for matching):

| Labels | Box | Color |
|---|---|---|
| `Theorem`, `Lemma`, `Corollary`, `Proposition`, `Claim` | formal statement | sky |
| `Definition`, `Notation` | definition | emerald |
| `Example`, `Worked example` | worked example | amber |
| `Key idea` | the one thing to retain | violet |
| `Intuition` | why it's true | teal |
| `Pitfall`, `Warning`, `Gotcha` | mistakes worth naming | rose |
| `Proof`, `Proof sketch`, `Derivation` | proof-style, side-barred — **collapsed** | slate |
| `Answer`, `Solution`, `Try it`, `Check yourself` | hidden until revealed | emerald |
| `History`, `Aside` | muted aside | slate |

Budget like a textbook: prose carries the module, boxes punctuate it — at most
one `Key idea` per section, and if a screen shows more than two boxes, move
something into prose. The label vocabulary lives in
`src/lib/markdown/proofBlocks.ts` and the styles in `src/app.css`; keep the
three in sync.

#### Collapsed boxes: make the reader try first

The last two rows above render as a native `<details>`, closed by default: the
label becomes the summary line and the body stays hidden behind a **show**
control. Use them wherever the reader would learn more by attempting the thing
than by reading it — a derivation they could reconstruct, a derivative they
should be able to produce cold, an exercise answer.

```markdown
Differentiate $\sigma(x)$:

> **Answer (sigmoid):** $\sigma'(x) = \sigma(x)(1-\sigma(x))$
>
> Differentiating $(1+e^{-x})^{-1}$ by the chain rule gives
> $e^{-x}/(1+e^{-x})^2$, and $e^{-x}/(1+e^{-x})$ is exactly $1-\sigma(x)$.
```

Two authoring notes. Put the **prompt outside** the box — the reader needs to
know what to attempt before deciding to open it, so a bare answer with nothing
above it is a box with no question. And write the body so it *teaches* rather
than just answering; a reveal that restates the formula is worth less than one
that shows the two lines getting there.

`<details>` is deliberate over a scripted toggle: it works with JavaScript off,
it is keyboard operable, screen readers announce the open/closed state, and
browser in-page search still finds the hidden text.

Chess-position diagrams render from ```chess fences anywhere Markdown renders
(readings, quiz stems and explanations, flashcards, drill explanations,
game.yaml learn/why/note fields). The body is a FEN plus optional options:

````markdown
```chess
fen: r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4
squares: f7
arrows: f3-g5, c4-f7
orientation: white
coords: true
size: medium        # small | medium | large
caption: The f7 weak point
```
````

A bare FEN line (no `fen:` key) also works. Diagram FENs are display-lenient
(kings optional, for single-piece teaching boards); scenario FENs in chess
game.yaml files are validated strictly.

Course images should live in `static/courses/<track-slug>/` and be referenced as:

```markdown
![Alt text](/courses/<track-slug>/figure.png)
```

## Coding Modules

Starter files:

```text
starter/
  python.py
  cpp.cpp
```

Optional reference files:

```text
solution/
  python.py
  cpp.cpp
solution.md
```

Optional grading files:

```text
expected_output/
  python.txt
  cpp.txt
```

If expected output is missing, submissions return a pending verdict instead of a
pass/fail grade. That is useful for non-deterministic, GPU-heavy, or exploratory
exercises.

Use `requirements.txt` for Python dependencies. The runner uses `uv`; if the
requirements include `torch`, the app chooses a CPU or CUDA PyTorch index based
on the machine unless `TORCH_INDEX_URL` is set.

### Live-lab visualization (`viz`)

A coding module can stream training telemetry into a visual **Lab tab** that
renders live while the learner's code runs. Declare a renderer in module.yaml:

```yaml
viz:
  renderer: gridworld   # curves | bandit | gridworld | cartpole | lm-samples
```

The program emits telemetry by printing `@viz {json}` lines on stdout, one
event per line, flushed. The canonical Python helper (embed it in the starter):

```python
import json
def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)
```

Event vocabulary (the `t` field):

| Event | Purpose | Key fields |
|---|---|---|
| `run` | declares the environment; resets the panel | `env`, plus renderer-specific layout/physics |
| `metric` | one learning-curve point | `s` (series name), `x`, `y` |
| `grid` | value/policy snapshot (gridworld) | `label`, `v` and/or `q`, optional `pi` |
| `rollout` | one recorded episode for replay | `label`, `frames`, optional `ret` |
| `policy` | trained artifact for in-browser playback | `kind`: `qtable`, `linear-softmax`, or `bigram` |
| `sample` | one text generation (lm-samples) | `step`, `text`, `reward` |
| `bandit` | arm-estimate snapshot | `pulls`, `est`, optional `step` |
| `note` | freeform status shown in the Lab header | `text` |

Emitting a `policy` event unlocks the Lab tab's playground: the browser runs
the trained policy on TypeScript mirrors of the course environments
(`src/lib/rl/`), so the learner can drop the gridworld agent on any square,
nudge the cart-pole, or sample from the trained bigram model. If you author a
new environment, its Python dynamics and the TS mirror must match exactly.

Conventions that keep labs gradeable and readable:

- Telemetry and deterministic check lines go to **stdout**; noisy per-step
  progress goes to **stderr**. Keep printed strings ASCII on both streams.
- The grader strips `@viz ` lines before comparing against `expected_output/`,
  and the Output console hides them, so telemetry volume is free — within
  reason (the capture cap is 1 MB; round floats, snapshot every N episodes).
- Fix every seed. Prefer threshold checks with wide margins ("reward above
  0.45: True") over exact floats, so any correct implementation passes even
  if it perturbs the rng stream.

The `courses/reinforcement-learning/` track is the reference implementation
for all five renderers.

## Quiz And Test Modules

`quiz.yaml`

```yaml
questions:
  - id: q1
    type: multiple_choice
    stem: "What does a tensor stride describe?"
    options:
      - "The number of bytes in the file"
      - "The jump in memory needed to move along an axis"
      - "The number of model layers"
      - "The learning rate"
    correct: 1
    explanation: "A stride tells you how far to move in storage when an index changes."

  - id: q2
    type: true_false
    stem: "Broadcasting can reuse values without physically copying them."
    correct: true
    explanation: "A broadcasted dimension can be represented with a stride of zero."
```

Quizzes show correctness during the attempt. Tests wait until the final review.
Passing a quiz or test marks the module complete.

## Drill Modules

`drill.yaml`

```yaml
title: "Shape Arithmetic Drill"
instructions: "Answer with the resulting dimension size."
roundSeconds: 120
targetAccuracy: 0.85
itemsPerRound: 20
items:
  - id: broadcast_dim
    prompt_template: "Broadcast dimensions {{a}} and {{b}}. What is the result?"
    params:
      a: { min: 1, max: 8, step: 1 }
      b: { min: 1, max: 8, step: 1 }
    correct_formula: "a === 1 ? b : (b === 1 || a === b ? a : -1)"
    answer_suffix: ""
    tolerance: 0
    explanation_template: "Equal dimensions match; dimension 1 expands; otherwise it is incompatible."
```

Drills use generated numeric prompts and record accuracy, speed, best streak,
and personal bests.

### Chess drill items

A drill item with `kind: chess` delegates prompt generation to a named
generator in `src/lib/chess/drills.ts`. The generator produces the prompt, an
optional board, the answer form (choice buttons, tap-a-square, or numeric),
and an engine-verified answer — so chess drill content can never drift from
the truth of the position. Numeric and chess items can be mixed in one drill;
`weight` controls the mix.

```yaml
items:
  - id: colors
    kind: chess
    generator: square_color
    weight: 2
  - id: find
    kind: chess
    generator: find_square
    options: { orientation: black }   # generator-specific, optional
```

Available generators: `square_color`, `find_square`, `name_square`,
`line_vision` (option `blockers: true`), `knight_reach`, `knight_path`,
`notation_pick`, `blindfold_square`, `count_attackers`, `is_defended`,
`material_count`, `square_of_pawn`. Keep this list in sync with
`CHESS_DRILL_GENERATORS` in `src/lib/chess/drills.ts` and the validator in
`tools/course-packs/manager.mjs`.

### Tolerances

An answer counts as correct within `tolerance` (absolute, in answer units) or
`tolerancePercent` (a percentage of the correct answer), whichever is larger.

Use both on any item whose answer spans a wide range. A multiplicative item can
easily run 30–100× across its parameter grid, and a single absolute tolerance
then either demands four-significant-figure mental arithmetic at the top of the
range or accepts nearly anything at the bottom. The absolute value keeps small
answers gradeable; the percentage carries the large ones.

```yaml
    tolerance: 5          # floor, so an answer of 66 is not graded to 1%
    tolerancePercent: 1   # carries the top of the range, where answers reach 4196
```

Leave `tolerancePercent` off for exact arithmetic — `p * 2` bytes, `1/p`, a head
count — where any slack would accept a wrong method.

When adding or editing an item, sweep its full parameter grid before committing:
check that no combination yields a correct answer of 0 or a non-integer, and that
the tolerance is neither larger than the smallest answer nor an implausibly tight
fraction of the largest.

## Flashcard Modules

`cards.yaml`

```yaml
title: "Transformer Internals"
instructions: >
  Say each answer out loud before flipping.
newPerSession: 12
maxPerSession: 40
cards:
  - id: sqrt-dk
    front: "Why divide attention logits by $\sqrt{d_k}$?"
    back: |
      The dot product of two unit-variance vectors of length $d_k$ has
      standard deviation $\sqrt{d_k}$, so unscaled logits saturate softmax
      as head dimension grows.
    hint: "Think about the variance of a sum of $d_k$ products."
    tags: [attention]
    source: "Attention Is All You Need, section 3.2.1"
```

`front`, `back`, and `hint` support Markdown, LaTeX, and code blocks. `id` must
be unique within the deck and stable across edits — it is the key scheduling
state is stored under, so renaming an id resets that card's history for every
learner.

Cards are scheduled per learner with an SM-2-style algorithm implemented in
`src/lib/flashcards/scheduler.ts`. A review applies one of four grades:

| Grade | Effect |
|---|---|
| Again | back into learning, due in ~10 minutes, ease drops, lapse counted |
| Hard | short interval, ease drops slightly |
| Good | 1 day on the first pass, then `interval * ease` each time |
| Easy | the Good interval stretched by a bonus, ease rises |

`newPerSession` caps how many previously unseen cards are introduced in one
sitting (default 15); `maxPerSession` caps the total queue (default 60). A deck
also offers a "cram all" mode that ignores both.

The module completes once every card has been graded Good or Easy at least
once. Completion is deliberately a "you have been through the deck" bar rather
than a mastery bar — mastery is what the recurring queue is for, and gating
module completion behind a never-ending review schedule would make a track
impossible to finish.

Every flashcards module in every enrolled track also feeds the cross-course
`/review` page, which is where learners are expected to do their daily
repetition rather than revisiting individual deck pages.

## Practice-Game Modules

`game.yaml` drives a `type: game` module: a set of frozen decision points
("scenarios") rendered on a visual game table. Each scenario carries a table
setup, an optional guided walkthrough, a decision with authored verdicts, and
an optional ideal-reasoning note.

```yaml
title: "The Felt: Draws & Prices"
instructions: "Count what you can make, price the call, compare, commit."
newPerSession: 4
maxPerSession: 8
patterns:
  - id: price-a-call
    name: "Price a call"
    cue: "Needed equity = call ÷ (pot after your call)."
scenarios:
  - id: fd-price
    pattern: price-a-call
    title: "Nine hearts, one price"
    setup:
      street: flop            # preflop | flop | turn | river
      heroPosition: BTN
      villainPosition: BB
      blinds: "$1/$2"         # write without "$" for tournament chips
      villainName: "Vera"
      heroStack: 194
      villainStack: 174
      heroCards: [Ah, Jh]     # rank (2-9, T, J, Q, K, A) + suit (h, d, c, s)
      board: [Kh, 7h, 2s]     # 0-5 cards
      pot: 13
      toCall: 8               # optional; shown in the pot pill
      villainBet: 8           # optional; renders chips on the felt
      history:
        - "Pre-flop: you raise to $6 on the button. Vera calls."
    learn:                    # optional guided steps (Learn mode)
      - look: hero            # hero | board | pot | villain | none — table spotlight
        say: "Count your outs first…"     # Markdown + LaTeX
        check:                # optional numeric mini-question
          prompt: "How many outs?"
          answer: 9
          tolerance: 0        # optional slack
          suffix: "%"         # optional unit
          hint: "13 hearts minus the 4 you can see."
    decision:
      prompt: "Vera bets $8 into $13. Your move?"
      options:                # 2+ options, exactly one verdict: best
        - { action: "Fold", verdict: bad,  why: "…" }
        - { action: "Call", verdict: best, why: "…" }
        - { action: "Raise to $28", verdict: ok, why: "…" }
    note: |                   # optional ideal line; also the AI coach's reference
      Nine outs, Rule of 4 → ~36%…
```

Verdicts: `best` (the line to learn), `ok` (defensible), `bad` (costly).
Scenario `id`s must be unique and stable — they key per-learner scheduling
state, exactly like flashcard ids.

The three modes share the same scenarios:

- **Learn** plays the `learn` steps in order with table spotlights and
  optional numeric checks, then the decision, then the note. A best-line
  decision in Learn schedules like a `hard` flashcard grade — guided success
  is not mastery.
- **Practice** deals a spaced-repetition queue (due scenarios first, then up
  to `newPerSession` new ones, capped at `maxPerSession`, interleaved across
  patterns) with no hand-holding. Verdicts map to grades: `best` → good,
  `ok` → hard, `bad` → again, driving the same SM-2 scheduler as flashcards.
- **AI coach** asks the learner to write their reasoning before acting, then
  grades the written line against `note` and the option verdicts using the
  tutor's OpenRouter model. The mode is hidden when the tutor is not
  configured; everything else works without it.

The module completes once every scenario has been answered with the best
line in a cold mode (Practice or AI coach) at least once — only `good`-or-
better grades mark a scenario `learned`, matching the flashcards completion
philosophy.

A game module may also (or instead) offer **free play** — continuous
heads-up no-limit hands against built-in bots:

```yaml
scenarios: []          # allowed when freePlay is present
freePlay:
  blinds: [1, 2]       # [small blind, big blind]; default [1, 2]
  startingStack: 200   # both seats, auto top-up; default 200
```

Free play runs entirely client-side (`src/lib/poker/`) and records nothing
to the database, so a free-play-only module should set `optional: true` —
it has no completion condition. Three bot difficulties are built in
(loose-passive station, by-the-book TAG, adaptive range-modeling shark);
bots decide from a `BotView` that contains only the information a human in
that seat would have, and their per-decision reasoning is reviewable after
each hand.

The rendered-math audit in `npm run course:validate` covers game.yaml
fields: escape literal currency dollars as `\$` (block scalars) or `\\$`
(double-quoted strings) so amounts don't parse as `$...$` math.

### Chess game modules (`variant: chess`)

Setting `variant: chess` at the top of `game.yaml` renders scenarios on an
interactive chess board instead of the poker felt. The Learn/Practice/AI-coach
machinery, spaced-repetition scheduling, and completion semantics are
identical; only the setup shape, per-step board annotations, and free play
change:

```yaml
title: "The Fork Lab"
variant: chess
patterns:
  - id: knight-fork
    name: "Knight forks"
    cue: "Two big pieces on one knight-ring."
scenarios:
  - id: family-fork
    pattern: knight-fork
    title: "The c7 special"
    setup:
      fen: "r3kb2/pp1p1ppp/8/1N6/8/8/P4PPP/3R2K1 w - - 0 12"
      orientation: white       # optional; defaults to the side to move
      squares: [c7]            # optional pre-highlighted squares
      arrows: [b5-c7]          # optional arrows "from-to"
      lastMove: e7-e5          # optional just-played tint
      history:                 # optional narrated context lines
        - "Your knight has reached b5."
    learn:
      - show:                  # chess spotlight (replaces poker's `look`)
          squares: [e8, a8]
          arrows: [b5-c7]
        say: "From c7 the ring covers e8 and a8 at once…"
        check:
          prompt: "How many black pieces defend c7?"
          answer: 0            # numbers OR strings ("c1", "Nf3") are graded
    decision:
      prompt: "Your move."
      options:                 # SAN actions are validated as legal moves with
        - { action: "Nc7+", verdict: best, why: "…" }   # canonical +/# suffixes
        - { action: "Nd6+", verdict: bad,  why: "…" }
freePlay:                      # chess free play: full games vs the bots
  positions:                   # optional seeded starts ("Standard game" is
    - name: "Queen mate practice"        #  always offered)
      fen: "4k3/8/8/8/8/8/8/3Q2K1 w - - 0 1"
      side: white              # optional forced side
      description: "Shadow, freeze, mate."
```

Chess free play (`src/lib/chess/`) offers four bot tiers (random mover,
one-ply greedy, 2-ply and 3-ply alpha-beta searchers) and enforces all draw
rules; like poker free play it is session-local and records nothing.

`npm run course:validate` checks chess game.yaml structurally (FEN shape,
square/arrow syntax, verdicts). `node tools/chess-course-check.ts` goes
further and should be run whenever chess content changes: it engine-verifies
every FEN, confirms every SAN decision option is a legal move written in
canonical notation (including `+`/`#` suffixes), and validates every
```chess fence in the chess tracks' Markdown and YAML.

## Generate, Review, Validate, Preview, Share

Treat generation as the first draft, not the publication decision.

1. **Generate:** define the spine first: audience, outcomes, prerequisites,
   scope limits, module sequence and types, shared vocabulary, figures, coding
   contracts, assessments, device/runtime needs, and known high-risk claims.
   Then create the folders. For multi-agent work, give writers disjoint module
   ranges and keep one lead responsible for cross-course coherence.
2. **Review:** perform separate passes for factual accuracy and freshness,
   pedagogy and progression, assessment keys/formulas and answer leakage,
   accessibility, local assets/links, and the trust surfaces described below.
   Agent output must receive human review; an agent must not approve its own
   draft as publication-ready.
3. **Validate:** run `npm run course:validate` (or `npm.cmd run
   course:validate` on Windows when needed), then the relevant project checks.
   Fix every error and either fix or explicitly adjudicate each warning.
   Validation checks structure; it does not prove accuracy, safety, or quality.
4. **Preview:** use the course in the app as a learner. Check the course preview,
   every module type used, next/previous navigation, completion behavior,
   formulas and randomized edge cases, links and images, narrow layouts, and
   missing-runtime fallbacks. Run coding starter and solution paths in every
   declared language when deterministic execution is claimed.
5. **Share:** publish the complete track folder and matching static assets, or a
   pinned git-backed course pack. Include audience/scope, prerequisites, review
   date, generated-content involvement, known limitations, runtime needs, and
   the trust disclosure. Preserve stable track and module slugs across updates
   because changing them can disconnect existing progress.

Use the rubric and release criteria in
[Philosophy and Experience Plan](experience-plan.md) for substantial or shared
courses.

### Publication Checklist

- [ ] Audience, outcomes, prerequisites, scope, difficulty, and expected effort
  are explicit and mutually consistent.
- [ ] Every outcome maps to instruction plus observable practice or assessment;
  every scored item maps back to an outcome.
- [ ] Terminology, notation, examples, and difficulty progress coherently across
  module boundaries.
- [ ] Consequential facts, citations, assessment keys, parametric formulas,
  generated ranges, tolerances, and explanations were independently checked.
- [ ] Tests do not leak answers before results; hints and solutions preserve the
  intended amount of learner effort.
- [ ] Coding starters and reference solutions run in every declared language;
  deterministic expected outputs are stable, otherwise grading is intentionally
  left pending.
- [ ] Images are included, paths resolve from a clean checkout, alt text is
  meaningful, headings are structured, and content works with keyboard input
  and at a narrow browser width.
- [ ] External links/resources, raw or rendered Markdown behavior, Mermaid,
  quiz/drill expressions, dependencies, and executable code were reviewed.
- [ ] `npm run course:validate` passes and all warnings are resolved or recorded.
- [ ] Course preview, enrollment/start, all used module types, navigation,
  completion states, and missing-tool behavior were exercised in the app.
- [ ] Pack/folder includes provenance, review date, generated-content disclosure,
  runtime requirements, known limitations, and a maintainer or issue path.
- [ ] Stable slugs are preserved, and the shared artifact contains no learner
  progress, drafts, secrets, caches, or personal data.

## Sharing A Course

To share a course, share the whole `courses/<track-slug>/` folder. Include any
figures under `static/courses/<track-slug>/` if the course references local
images.

To install a shared course:

1. Copy the track folder into `courses/`.
2. Copy any matching static assets into `static/courses/`.
3. Restart the dev server or refresh the page.

For a separate course library, point the app at another directory:

```bash
COURSES_DIR=/path/to/course-library npm run dev
```

## Course Packs

For repeatable installs, publish the course as a git-backed course pack. A pack
repo can use either shape:

```text
my-course-pack/
  courses/
    my-track/
      course.yaml
      01-first-module/
        module.yaml
        problem.md
```

or, for a single-track pack:

```text
my-course-pack/
  course.yaml
  01-first-module/
    module.yaml
    problem.md
```

Install and update packs with:

```bash
npm run course:add -- https://github.com/someone/my-course-pack.git
npm run course:update
npm run course:validate
```

The default manifest is `data/course-packs.yaml`; cloned repos live under
`data/course-packs/repos/`. Both are local state and are ignored by git. Use
`course-packs.example.yaml` as a starting point when you want to curate a set of
packs by hand.

Validation checks track/module metadata, required files, duplicate slugs, and
some coding/dependency conditions. It is a structural check, not a security or
factual review.

### Trust Warning

Install and enable only course packs you trust after reviewing the full pack,
not just its coding folders. Authored content has several behavior surfaces:

- Markdown is rendered into the course page and may include raw HTML, links,
  images or other externally loaded resources, and Mermaid diagrams.
- Parametric questions in `quiz.yaml` and prompt/formula fields in `drill.yaml`
  are evaluated as JavaScript expressions in the learner's browser.
- Starter code, reference code, and learner-edited code can execute through the
  configured baremetal or Docker runtime. `requirements.txt` can cause third-
  party packages and their installation code to run.
- Expected outputs, answer keys, thresholds, explanations, and runtime hints can
  change grading, completion, resource use, and what the learner is told.

Review changes again before `npm run course:update`, especially when following a
moving branch. Docker can reduce host exposure but is not a guarantee that
untrusted content is safe. Structural validation does not sandbox Markdown or
browser expressions and does not establish that answers or explanations are
correct.

### Course Pack Metadata

Course packs do not need metadata beyond normal course files, but adding a small
README helps agents and people understand the intent. If you want a machine-
readable note, use `course-pack.yaml` at the repo root:

```yaml
id: someone/my-course-pack
title: "My Course Pack"
description: "A short description of the audience and scope."
version: 0.1.0
```

The current app does not require `course-pack.yaml`; the install manifest is the
source of truth for repo URL, enabled state, and pinned ref.
