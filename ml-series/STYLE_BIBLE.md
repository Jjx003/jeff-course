# Learning Machines — Style Bible

Every author and editor of every chapter reads this whole file first. It is the
contract that makes 94 chapters written by many hands read like one book.

## 1. Who we are writing for

One curious, capable adult studying alone: no instructor, no TA, nobody to ask
"wait, why?". They will read slowly, maybe on a tablet, maybe years from now
with no internet. They have read the earlier volumes. They are not in a hurry
and they are not stupid, but they *are* easily lost when a step is skipped.

The standard is Christopher Bishop's books (*Pattern Recognition and Machine
Learning*, *Deep Learning: Foundations and Concepts*): clean figures and
intuition that builds. We aim to go **past** that standard in one specific way:
**Bishop sometimes skips steps that send the reader off to ask an LLM. We never do.**
The tone is closer to a really good technical blog post (think 3Blue1Brown,
Distill.pub, Welch Labs, Chris Olah's blog, Jay Alammar's illustrated
Transformer): warm, visual, a little playful, and always precise.

## 2. Voice

- **Conversational, not chatty.** "We" for working through things together,
  "you" for the reader. Contractions are fine. Short paragraphs (2–5
  sentences). Vary sentence length.
- **Light humour, earned.** One wry aside per few pages is great; jokes that
  make the reader wait are not. Never mock the reader or other researchers.
- **Concrete before abstract.** Every new idea arrives as a picture, a small
  numerical example or a story *before* its general definition.
- **Honest about difficulty.** "This next step is the one everybody finds
  slippery, so let's go slowly" beats pretending it's obvious.
- **Banned phrases** (they're where gaps hide): "it is easy to see", "clearly",
  "obviously", "trivially", "it can be shown that" (unless followed by the
  showing or an exact pointer), "left as an exercise" for anything the main
  text depends on, "In this chapter we will…" boilerplate.
- **Relevance.** Tie ideas to things the reader has heard of: ChatGPT, image
  generators, AlphaGo, recommendation engines, spam filters, self-driving cars.
  A sentence of "here is where this shows up in the systems you use" per section.

## 3. The intuition ladder (how each concept is introduced)

For each substantial concept, climb these rungs in order (skip none silently):

1. **Why care** — the problem it solves, in one or two sentences.
2. **Picture** — a figure or mental image (`intuition` box or a figure).
3. **Words** — the idea in plain language.
4. **Symbols** — the formal statement (`definition`/`theorem`), with every
   symbol defined right there, its shape/type stated (e.g. $\mat{W} \in \R^{m\times n}$).
5. **Derivation** — every algebraic step. If a step uses a fact, name it
   ("by linearity of expectation", "using $\log ab = \log a + \log b$"). If a
   step is long, keep it but explain its *strategy* first ("we'll complete the
   square, then read off the mean").
6. **Worked example** — real numbers, finished to a stated answer.
7. **Code or practice** — when it helps: ≤25 lines of NumPy/PyTorch, runnable,
   or an `inpractice` box on how this appears in real systems.
8. **Sanity check** — a limiting case, a units/shape check, or "what if
   $\lambda \to 0$?"

## 4. Chapter anatomy (fixed order)

```latex
\epigraph{A real, accurately attributed quote.}{Person, \emph{Source}, year}   % optional, see §8
\chapter{Title}\label{ch:NN}     % NN = two-digit chapter number, e.g. ch:03
\begin{bridge} 2–4 sentences: what the reader has, what this chapter adds. \end{bridge}
<Opening hook: a story, puzzle, or surprising fact — half a page, no heading.>
\section{...}  ... 4–7 sections, each climbing the intuition ladder ...
\section{Summary}  % optional prose wrap-up of the arc (short)
\begin{recap} 5–9 bullets, each a capability: "You can derive…", "You can explain why…" \end{recap}
<One hand-off paragraph to the next chapter (or next volume).>
\exercisesection
\begin{exlist} 6–10 exercises, mixed: \easy / \medium / \hard. Include at least one
  "explain in words", one computation, one derivation, and (where natural) one
  short coding task. \end{exlist}
```

Solutions go in a **separate file** `chapters/chNN-solutions.tex`, starting with
`\section*{Chapter N: Title}` and then `\solution{N.1} ...` for every exercise,
fully worked (not just answers).

Length: **6,000–8,500 words of prose** in the chapter (roughly 20–30 typeset
pages including figures). Readers must not feel overwhelmed: a chapter is a
sitting or two, not a week. Depth over breadth: if the plan lists more than fits, go deep on the
core and give lighter topics a paragraph + forward pointer.

## 5. The boxes (and their budget)

All defined in `shared/preamble.tex`. Never invent new environments or use
ad-hoc colours, `\vspace`, or font switches.

| Environment | Use for | Budget |
|---|---|---|
| `definition{Title}{label}` / `theorem` / `lemma` | Formal statements. Follow theorems with `proof` or a pointer. | as needed |
| `example{Title}{label}` | Worked examples with numbers. | ≥1 per major concept |
| `keyidea` | The one sentence to remember from a section. | ≤1 per section |
| `whybox{The question?}` | **Signature box.** The question a reader would otherwise ask an LLM: "Why square the error and not take absolute value?", "Why does the gradient point uphill?", "Where did the 1/2 go?" Answer it fully. | 2–5 per chapter |
| `intuition` | A picture-first explanation. | 1–3 per chapter |
| `pitfall` | A concrete mistake, why it's tempting, the fix. | as earned |
| `history{Person/event (year)}` | People & ideas: who, when, the human story, why it mattered. | 1–3 per chapter |
| `inpractice` | How it shows up in real systems/code; practical rules of thumb. | 1–3 per chapter |
| `recap` | End-of-chapter checklist. | exactly 1 |
| `\sidenote{}` / `\gotchanote{}` | Margin asides (<40 words) / one-line warnings at the exact spot. | freely, never two on one line |

No page should be a wall of boxes: **prose carries the book; boxes punctuate it.**
Never put two boxes back to back without prose between them.

## 6. Figures — the heart of the series

Target **8–14 figures per chapter**. Figures are not decoration: each one
should make an idea click that prose alone would not. Draw what an excellent
teacher would draw on a whiteboard, then make it beautiful.

- **Kinds:** (a) conceptual diagrams in TikZ (architectures, flows, geometry),
  (b) data/mathematical plots in matplotlib using `shared/lmstyle.py`,
  (c) pgfplots for small inline plots. Prefer matplotlib for anything
  computed (surfaces, fields, distributions, training curves, heatmaps,
  small-multiples "strips" showing a process step by step).
- **Synthetic data is disclosed:** if a plot uses synthetic stand-ins for a
  real dataset (no internet: e.g. font-rendered digits instead of MNIST), the
  caption says so and the prose doesn't claim real-dataset numbers from it.
- **Must be truthful:** every plotted curve is computed from the actual math
  or a real simulation in the script (seeded RNG), never hand-drawn
  approximations of what a result "looks like". If you show a training curve,
  generate it by actually training a small model in NumPy in the script
  (keep runtime < ~60 s per script).
- **Style:** light backgrounds, the volume accent + series palette
  (`lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD, lm.GRAY`), direct labels
  on curves instead of legends where possible, annotations with arrows
  (`lm.annotate`), no chart junk. No figure-level titles (the caption is the
  title); short panel labels like "(a) one-hot" above subplots are fine. Text in figures ≥ 7pt at final size.
- **Small multiples** are wonderful for processes (gradient descent steps,
  diffusion noising, attention over time, k-means iterations).
- **Sizes:** `\includegraphics[width=\linewidth]` in a `figure`; use
  `widefigure` (spills into the margin) for big panoramas; `\marginfig` for
  tiny supporting visuals. Generate matplotlib figures at the matching width
  (`lm.figure("text")`, `"wide"`, `"margin"`).
- **Captions teach:** first a bold-free short title sentence, then what to
  *notice* ("Notice how the steps zig-zag across the narrow valley…").
- **Naming:** scripts `figures/src/chNN_topic.py` → `figures/chNN_topic.pdf`.
  One script may produce several figures. TikZ goes inline in the chapter.
- Every figure is referenced in prose (`Figure~\ref{fig:chNN-topic}`) *before*
  or right where it appears.

## 7. Notation (series-wide)

- Scalars italic $x$; vectors bold lowercase `\vect{x}` (column vectors);
  matrices bold uppercase `\mat{W}`; transpose `\mat{A}\T`; sets calligraphic
  $\mathcal{D}$; reals `\R`; expectation `\E`, `\Var`, `\Cov`, `\KL`.
- Data: $N$ examples, $D$ input dimensions, dataset
  $\mathcal{D}=\{(\vect{x}_n, y_n)\}_{n=1}^N$, design matrix $\mat{X}\in\R^{N\times D}$
  (rows are examples). Parameters $\bm{\theta}$ (generic) or $\vect{w}, b$.
  Loss $\mathcal{L}$; learning rate $\eta$; model output $\hat{y}$.
- Probability: $p(\vect{x})$, $p(y \given \vect{x})$ (use `\given`), Gaussian
  $\mathcal{N}(\vect{x} \given \bm{\mu}, \mat{\Sigma})$.
- Neural nets: layer $\ell$, activations $\vect{h}^{(\ell)}$, pre-activations
  $\vect{a}^{(\ell)}$, nonlinearity $\sigma(\cdot)$ or named (ReLU).
- Use `\argmin`, `\argmax`, `\softmax`, `\tr`, `\diag`, `\rank`, `\norm{}`,
  `\abs{}` from the preamble. Display math with `equation`/`align`, never `$$`.
- If a chapter must deviate, it says so in a sidenote.

## 8. Accuracy policy (non-negotiable)

This library is meant to outlive easy access to the internet. Errors are
worse than omissions.

- **Math:** every equation must be correct; check derivations line by line;
  check dimensions; check worked examples numerically (use Python while
  writing).
- **History:** dates, names, and attributions only when you're confident.
  Prefer well-documented facts (paper titles and years). If a detail is
  uncertain, leave it out or soften it ("around 1960"). Mention contested
  priority honestly (e.g. backprop's multiple inventors: Linnainmaa 1970,
  Werbos 1974, Rumelhart–Hinton–Williams 1986).
- **Quotes / epigraphs:** only quotes you are *certain* are real and correctly
  attributed (e.g. Box's "All models are wrong, but some are useful"; Firth's
  "You shall know a word by the company it keeps"). No paraphrases presented as
  quotes. If unsure, omit the epigraph — it's optional.
- **Recent developments:** describe them as of the author's knowledge, without
  inventing specifics (no made-up benchmark numbers or parameter counts).
  Where numbers are cited, they should be well-known published figures.
- **Code:** listings must run as written (test them).

## 9. LaTeX mechanics

- Chapter file: `chapters/chNN.tex` — begins with optional `\epigraph`,
  then `\chapter`. No preamble, no `\begin{document}`.
- Labels are chapter-prefixed to avoid collisions: `fig:ch03-gridwarp`,
  `eq:ch03-composition`, `sec:ch03-rotations`, `def:ch03-linear-map`, etc.
  (theorem-box labels get the env prefix automatically: label `ch03-linear-map`
  → reference `def:ch03-linear-map`).
- Cross-chapter references in the same volume: `Chapter~\ref{ch:05}` — every
  chapter is labelled `ch:NN`, so you can reference neighbours that are being
  written in parallel.
  Other volumes: `\seevol{3}{Chapter 4}` (plain text, no \ref).
- Don't use packages beyond the preamble. TikZ libraries available: arrows.meta,
  positioning, calc, shapes.geometric, decorations.pathreplacing, fit,
  backgrounds, matrix, patterns, 3d. TikZ styles: `lmnode`, `lmarrow`, `lmfaint`.
- Build a chapter preview from the volume dir: `bash ../shared/build.sh ch03`
  → `preview/ch03.pdf`. Render pages: `bash ../shared/render.sh preview/ch03.pdf`
  → `qc/ch03-*.png`, then **look at the pages** with the Read tool. Fix
  overfull boxes > 10pt, figures too large/small, ugly breaks, unreadable text.
- `preview/` and `qc/` are scratch (git-ignored).

## 10. Editor's rubric (used by review agents)

An editor scores each dimension 1–5 and fixes everything below 5 that can be
fixed by editing:

1. **Correctness** — math, code, facts, dates, quotes. (Any error = fix.)
2. **No gaps** — every step shown; every term defined before use or
   explicitly back-referenced; nothing assumed beyond prerequisite volumes.
   Read as the target reader: where would you get stuck? Add a `whybox` or
   the missing step there.
3. **Intuition** — does each major concept climb the ladder (§3)?
4. **Visuals** — 8+ meaningful, truthful, well-styled figures; captions teach;
   rendered pages look good.
5. **Readability** — voice (§2), paragraph length, flow, transitions, a bit of
   delight.
6. **Conformance** — anatomy (§4), boxes and budget (§5), notation (§7),
   LaTeX mechanics (§9), exercises + full solutions.

## 11. Working alongside other agents

Many chapters are written at the same time in this one container. Keep
scratch files (verification scripts, test builds) in a private directory such
as `/tmp/claude-0/s/548860356467/scratchpad/v<vol>c<ch>/`, never at the top
of a shared scratch folder, and never edit another chapter's files.
Margin notes (`\sidenote`, `\gotchanote`) are safe inside boxes; they fall
back to non-stacking notes there, so keep them short.

## 12. Volume 13 (The Dark Arts) — extra rules

Vol 13 follows everything above, plus:

- **Openings:** no `bridge` box. Start straight on the hook. Never announce what
  the chapter will do ("In this chapter we'll…", "Along the way…"). If a
  prerequisite matters, say it in one margin note.
- **Predict, then reveal.** Each chapter has 5–8 `\begin{predict}{Title} …
  \end{predict}` boxes, written like a quiz question: the exact experiment
  (config change or a short code diff against `lab/organism.py`), what is
  measured, and 2–5 options or a numeric guess. The answer comes later (at least
  a paragraph later, ideally after the reader has been given the tools to
  reason it out) in a `\begin{reveal} … \end{reveal}` box with the real plot and
  the explanation. Answers must come from experiments you actually ran. Mix
  easy, medium and hard; at least two should surprise most readers. These count
  separately from the box budget in §5, but keep other boxes lighter (≤6).
- **The model organism.** Use `lab/organism.py` (read its docstring and code; it
  is ~350 lines). It trains a ~100k-parameter char-level GPT on the series' own
  text in ~20 s on CPU. You may add options to it, but only additively (never
  change a default or remove anything: other chapters depend on it), and say so
  in your report. For phenomena it can't show (least squares, bandits, toy
  landscapes, recall tasks), write small standalone JAX or NumPy experiments.
- **Compute budget.** CPU only (4 cores shared with one other author). Keep each
  chapter's total experiment time under about 30 minutes. Prefer many small runs
  to a few big ones. Use 3+ seeds wherever you claim a difference, and show the
  spread.
- **Caching.** Wrap every experiment in `org.cached("chNN_name", fn)` (or write
  JSON to `figures/data/chNN_*.json` yourself) so figure scripts re-plot without
  retraining. Commit-sized JSON only (< 2 MB each); never save model weights.
- **JAX:** if `import jax` fails (fresh container), run `pip install jax optax`.
- **Honesty.** This volume is about phenomena researchers still argue over.
  Separate what you measured, what the literature reports, and folk wisdom, and
  say which is which. If your small-scale result disagrees with a published
  large-scale one, show it and discuss why, rather than hiding it.
- **Inspiration source.** `vol13-dark-arts/reference/*.txt` holds text extracted
  from the CS 312 Deep Learning Alchemy lectures, assignments and quizzes
  (Stanford, 2025–26). Read the ones relevant to your chapter for topics,
  phenomena and quiz style. Create your own experiments, questions and prose;
  don't copy theirs. Credit the course in a margin note or history box where an
  idea comes from it.
- **Exercises:** include at least two "design a prediction question" exercises
  (the reader writes the experiment, predicts, runs it with the organism).
