# Volume 13 — The Dark Arts: Deep Learning by Experiment

*Strange phenomena, folk wisdom, and how to predict what training will do.*
Prerequisites: Vols 2, 5, 7, 8 (Vol 9 for Ch 8; Vol 4 Ch 3 for Ch 7). Accent `9A6B12`.
Inspired by Stanford CS 312 "Deep Learning Alchemy" (Hashimoto & Kotha); extracted
course text is in `reference/`. Experiments, questions and prose are our own.

**Status:** COMPLETE. All eight chapters and their solutions are written,
chapter-edited and volume-edited. Not committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references. 7 overfull boxes, the largest
4.4pt; none above 10pt.

**Size:** 323 PDF pages: 11 front matter (title, preface i–iv, contents v–vii,
How to Read viii–x), 269 main text (pp. 1–269), 43 solutions (pp. 270–312).
**100 figures**: 99 numbered figures in the chapters
(11 / 14 / 13 / 14 / 12 / 11 / 12 / 12) plus the preface roadmap. 68 Python
scripts in `figures/src/` (figure scripts plus experiment libraries) produce
85 figure PDFs; the rest are inline TikZ. 100 cached result files in
`figures/data/`. **57 PREDICT FIRST boxes** (7 / 7 / 7 / 8 / 8 / 7 / 6 / 7)
with 55 reveal boxes (two reveals answer two predictions each).
79 exercises, all with fully worked solutions (one solutions section per
chapter, each in the TOC with a "Solutions: Chapter N" running head).

The model organism is `lab/organism.py`: a 2-block, 109,312-parameter
character-level GPT (vocabulary 49, context 64) trained on the series' own
text; default run 600 steps × 32 sequences, AdamW, peak LR 3e-3, 2% warmup,
cosine; about 30 s on a laptop CPU.

## Front matter

- **Preface** (`chapters/00-preface.tex`, 4 pp.): opens on a width/learning-rate
  surprise from Ch 3; the predict-then-reveal method and its CS 312 origin; the
  organism; why the dark arts matter for frontier training; what you need;
  guided tour with a TikZ roadmap (Ch 1 highlighted as the method; threads:
  cooldown plunge 2→4, Adam's β2/ε 3→5, seed spread 1→8); what comes next
  (last volume; the habit outlasts the book). Hands off to Ch 1's one-ulp bet.
- Shared *How to Read This Book* (`../shared/howto.tex`). TOC depth 1.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Prediction Is Understanding | 1–33 | The one-ulp bet; meet the organism (2.4 nats/char, counting-model ladder, samples); seed noise (init vs data order); the butterfly test; log-grid sweeps and edge optima; is A better than B (power, confounds, compute matching); a debugging ritual; reading loss curves; writing your own prediction question. |
| 2 | The Learning Rate Is (Almost) Everything | 34–68 | The lopsided U and the coin-toss cliff; the noisy quadratic model (noise floor, stability edge); hyperparameter sensitivity; batch size, noise scale and the critical batch; warmup; schedules, WSD and the cooldown plunge; scaling laws fitted on the organism and how the best LR/batch move. |
| 3 | Inside the Optimizer | 69–103 | Gradient norm jitters but the step doesn't; Adam's β1, β2, ε; sign descent with a dimmer; weight decay as a norm thermostat (equilibrium norm, rotation rate, AdamW vs L2); width and the drifting LR; µP transfer; the right norm for a matrix, Muon. |
| 4 | Strange Landscapes | 104–138 | Monotonic linear interpolation; forks, permutation symmetry and mode connectivity; the river valley and weight averaging vs cooldown; saddles, not lakes; sharpness, 2/η and the edge of stability; self-stabilisation; catapults; flat vs sharp minima, SAM and the contested flatness story. |
| 5 | Keeping the Signal Alive | 139–171 | ResNet's paradox; order, chaos and the edge of chaos at init; the residual road and its growing norm; pre- vs post-norm after training; what blows up (logit growth, entropy collapse, output drift, β2/ε) and the fixes (QK-norm, z-loss, clipping); sinks and massive activations; hyper-connections. |
| 6 | What Architectures Can Really Do | 172–202 | The fragile sawtooth; realised vs possible linear regions; four ways to remember (RNN, outer product/linear attention, delta rule, softmax) and MQAR recall under training; depth vs width; the softmax bottleneck; parity and shortcuts instead of algorithms. |
| 7 | Generalisation Gets Weird | 203–236 | More data, worse model (sample-wise double descent); blame the weakest direction; ridge and the negative optimal ridge; grokking (Fourier features, weight decay); when data runs out (repetition, ensembles, distillation, transfer); memorisation. |
| 8 | The Dark Arts of Reinforcement Learning | 237–269 | Forty seeds in Apple-and-Treasure; data that talks back; high-variance gradients and baselines; seeds and runs that never take off; entropy as the exploration budget; sampler/learner mismatch and importance ratios; proxy rewards and hacking on the organism. |
| — | Solutions to the Exercises | 270–312 | One section per chapter. |

## Hand-offs (end of chapter → next opening)

Vol 13 chapters have no bridge box (Style Bible §12); each opens on a hook with a
prerequisites margin note. Hand-offs were checked against the next chapter's
actual content.

- **Preface → 1:** "We start with a bet about a single weight and the smallest change a computer can make to it." Ch 1 opens with the one-ulp bet.
- **1 → 2:** "Chapter 2 puts the learning rate under the microscope: why the sweep is a lopsided bowl with a cliff on one side, … warmup, … the end of a schedule, … how the best value moves as models grow." Ch 2 opens with the genie/one-hyperparameter hook and the lopsided sweep.
- **2 → 3:** "Chapter 3 opens the box: what Adam's β1, β2 and ε each do, why weight decay acts as a thermostat, why the best learning rate drifts when a model gets wider, … µP … Muon." Matches Ch 3's sections in order.
- **3 → 4:** "Chapter 4 turns to the landscape itself: why the loss drops abruptly when the learning rate decays, what the edge of stability is, and whether flatness tells you anything." Ch 4 covers river valley, EoS and flat minima.
- **4 → 5:** "… activations neither exploded nor vanished, attention didn't collapse onto one token, the residual stream kept a sensible size … Chapter 5 is about keeping the signal alive." Ch 5 opens on ResNet's deeper-is-worse paradox.
- **5 → 6:** "Chapter 6 asks what [a network] can do once it [trains]: recurrent networks, attention and state-space models … depth vs width … a shortcut instead." Ch 6 opens on expressivity on paper vs in training.
- **6 → 7:** "Chapter 7 turns to the deeper mystery of generalisation: … adding data can make a model worse … memorise and then, long after, suddenly understand." Ch 7 opens with more-data-worse.
- **7 → 8:** "Chapter 8 removes even that: in reinforcement learning the model collects its own data …" Ch 8 opens with forty RL seeds vs imitation.
- **8 → end of series:** closing paragraph (Volume 1 started with vectors; keep running small experiments).

## Volume-editor consistency fixes

- Solutions: added TOC entries and "Solutions: Chapter N" running heads to Chs 1–6 and 8 (only Ch 7 had them).
- Ch 4 river valley: now builds on Ch 2's noisy-quadratic explanation of the cooldown plunge instead of re-introducing it; the noise-floor example cites eq:ch02-minf/eq:ch02-floor. Ch 2 forward-points to the river valley.
- Ch 5 warmup: back-references Ch 2's warmup section for Adam's first steps rather than restating it.
- Ch 3 sign-descent: links the dimmer to the full-size first step of Ch 2's warmup whybox.
- Ch 4 sidenote: λ is a Hessian eigenvalue in Ch 4 (Ch 2's h_i), not Ch 3's weight decay.
- Ch 5 → 6 hand-off now uses \ref{ch:06}.
- Ch 2: a reasoning paragraph added between the first predict box and its reveal (they were nearly adjacent).

## Known limitations

- Several organism comparisons rest on one or two seeds (Ch 2 batch steps-to-target, some Ch 5 cells, Ch 3 µP sweep); captions say so.
- Ch 5 leaves Adam β2 and ε untested on the organism; Ch 3's earlier run logs total ~5.5 h of CPU (cached, so rebuilds are fast) — over the 30-minute per-chapter budget.
- Citations and recent-model details (Gu 2025, mHC, gpt-oss sinks, Qwen3-Next/Jamba, Kaplan shape details) were checked from memory without internet access and are hedged in the text.
- Ch 1 pp. 10–12 are box-heavy; Ch 6's memory and sawtrain figures each sit on a float page; Ch 2's "schedules" predict box breaks across a page.
- `../shared/howto.tex` still calls the series a "twelve-volume library" and does not describe the PREDICT FIRST / WHAT ACTUALLY HAPPENED boxes (the preface explains them). Shared file, not edited here.
- Vol 12's preface still says it is "the last volume of the series".
