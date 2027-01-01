# Plan — *The Frontier Interview*

Textbook companion to the **Getting Hired at an AI Lab** course
(`courses/ai-lab-interviews/`, originally 45 core modules + a 4-module optional appendix).
The chapter map below uses that original numbering. The live course now has 22
core and 30 optional modules; match older entries by topic rather than number.

## Reader

Someone with a masters-level ML background preparing for Research Scientist,
Research Engineer, or MTS loops at a frontier lab. They chose the book over the
course because they want depth and offline focus. They will do the coding in
the course; here they want the derivations, the context, and the failure modes.

## Narrative arc

Each line is what the chapter answers and how it hands off.

**Part I — Groundwork**

1. **What the Loop Tests** — What are these six interviews actually scoring, and
   why does a strong CV fail them? Establishes that the rest of the book is
   organized around evidence you produce live. Hands off to the first thing
   they will be asked to produce: a gradient.
2. **Gradients from First Principles** — Two rules (gradients match their
   tensor; shared tensors sum, unshared stack) plus the chain rule generate
   every backward pass. Ends with the softmax/cross-entropy result, which is
   the loss of every model in the rest of the book.

**Part II — The Transformer**

3. **Anatomy of a Modern Transformer** — Every 2017 component has been
   replaced; this is what replaced it and why. Ends with the parameter count,
   which is the bridge into implementing it.
4. **Attention, Implemented** — The four tensor operations that trip people up,
   plus RoPE, RMSNorm, SwiGLU. Ends with the block complete.
5. **Assembling and Debugging a Language Model** — Blocks into an LM, then the
   six bug classes an interviewer will seed. Ends by noting every bug was found
   by an arithmetic check, motivating the next chapter.
6. **Model Accounting** — $12Ld^2$, $6ND$, 16 bytes per parameter, arithmetic
   intensity. The chapter that makes every later claim checkable.

**Part III — Training at Scale**

7. **Optimizers and Training Dynamics** — AdamW, bias correction, schedules,
   loss spikes. Ends on the fact that everything here assumed exact arithmetic.
8. **Precision and Numerical Stability** — Why bf16 beat fp16, what stays in
   fp32, online softmax. Ends with one GPU exhausted, motivating scale.
9. **Scaling Laws** — Kaplan, Chinchilla, why deployed models ignore both.
   Ends with the run that doesn't fit on one device.
10. **Parallelism** — Collectives, ZeRO, TP/PP/CP/EP, and the ordering to
    reach for them in. Ends with the trained model, which now must be served.

**Part IV — Inference**

11. **The Economics of Inference** — Arithmetic intensity explains the KV
    cache, batching, and paging all at once. Ends at the token-by-token loop.
12. **Decoding** — Cached generation, sampling, speculative decoding. Ends with
    a model that is fluent and not yet useful.

**Part V — After Pretraining**

13. **Preference Optimization and RL** — SFT → reward models → PPO → DPO →
    GRPO, each removing a component. Ends on reward hacking, which is an
    evaluation problem.
14. **Tokenization, Data, and Evaluation** — BPE and its pathologies, the data
    pipeline, contamination. Ends the technical arc.

**Part VI — The Other Interviews**

15. **Mathematics Under Pressure** — Probability, linear algebra, calculus, as
    techniques rather than facts.
16. **Coding with an ML Accent** — Six patterns and the interview choreography.
17. **The Human Interviews** — Research discussion, behavioral, the offer.
    Ends the main matter.

**Part VII — Deep Dives** (optional; matches the course appendix)

18. **Mixture-of-Experts** — 19. **Reasoning and Test-Time Compute** —
20. **Long Context and Efficient Attention** — 21. **Agents and Long-Horizon
    Work**

Back matter: solutions to all exercises.

## Module → chapter map

| Ch | Modules | Notes |
|---|---|---|
| 1 | 01 | |
| 2 | 02, 03 | 03 becomes the gradient-checking section |
| 3 | 06 | |
| 4 | 07, 08 | coding modules → prose + short listings |
| 5 | 09, 10 | the six bug classes become the spine |
| 6 | 13, 14 | 14 becomes the practice-pattern block |
| 7 | 15, 16 | |
| 8 | 17, 18 | online softmax derived properly |
| 9 | 21 | |
| 10 | 22 | |
| 11 | 25 | cache + batching + paging half |
| 12 | 26 | sampling + speculation half |
| 13 | 29, 30 | DPO derivation in full |
| 14 | 32, 33 | |
| 15 | 35, 36, 38 | 36 becomes the practice-pattern block |
| 16 | 39, 40 | |
| 17 | 41, 42, 44 | three short modules, one chapter |
| 18–21 | 46–49 | the appendix, one chapter each |

Quiz/test modules (12, 20, 24, 38, 45) are dissolved into end-of-chapter
exercises. Flashcard decks (04, 11, 19, 23, 28, 31, 34, 37, 43) become "Terms
to know" lists with a pointer to the course's review queue. Drills (05, 14, 27,
36) become worked practice patterns.

## Where the book goes beyond the course

- **Full derivations** the course states as results: the softmax Jacobian
  composed with cross-entropy, the $\sqrt{d_k}$ variance argument, DPO's
  partition-function cancellation, the online-softmax rescaling recurrence, the
  $K=\sqrt{N}$ checkpointing optimum, ring all-reduce's $2N(P-1)/P$.
- **Second examples** where the course gives one — a contrasting regime or a
  non-example that violates an assumption.
- **History and motivation**: what broke that forced each component's
  invention. The course states the current default; the book says what it
  replaced and why the replacement stuck.
- **Pitfall boxes** harvested from the quiz `explanation` fields, which are a
  catalogue of real misconceptions, placed at the point of danger.
- **Cross-chapter exercises** that combine ideas from several chapters — the
  ones that justify a book over a set of modules.

## Figures

24 course SVGs regenerated at book proportions by
`tools/course-figures/ai_lab_textbook_figures.py`. The course renders panels
side by side at 11.8 inches with the caption drawn into the image; that is
illegible in a 4.9-inch column, so the script transposes each row of panels
into a column, enlarges the type, and drops the baked caption in favour of a
LaTeX `\caption`. Mermaid diagrams in the course do not carry over and are
redrawn in TikZ.

## Deliberately out of scope

CUDA kernel authoring, production training operations, and any single lab's
internal stack — matching the course's own stated scope. The course's coding
modules are referenced, not reproduced: the book develops the algorithm and
points at the module for the executable version.

## Built

`main.pdf` — 234 pages, 21 chapters in 7 parts plus a solutions back matter
covering all 158 exercises. Build with `./build.ps1` from this directory (Docker
image `jeff-textbook-tex`, derived from `texlive/texlive:latest` with
`librsvg2-bin` for SVG conversion).

Figures: 23 regenerated course figures plus three drawn in TikZ for the book —
the loop diagram (ch. 1), the pipeline schedule showing the bubble (ch. 10), and
the MoE routing diagram (ch. 18, redrawn from the course's Mermaid).

Deliberately not included: the course's executable code. The book develops each
algorithm and points at the module for the version you run.
