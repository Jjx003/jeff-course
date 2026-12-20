# Volume 11: From Predictor to Assistant: Post-Training and Alignment

*How a raw language model becomes a helpful, honest, reasoning assistant.*
Prerequisites: Vols 8, 9 (Ch 6). Accent `2E86C1`.

**Status:** all eight chapters and their solutions are written,
chapter-edited and volume-edited. Nothing is committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references, no duplicate PDF destinations.
The largest overfull box is 7.4pt; none is above 10pt.

**Size:** 343 PDF pages: 11 front-matter pages (title, preface i–iv,
contents, How to Read), 282 pages of main text (pp. 1–282) and 50 pages of
solutions (pp. 283–332).
**94 figures:** 93 in the chapters (11 / 12 / 10 / 11 / 11 / 12 / 12 / 12,
counting margin figures) plus the preface roadmap. 57 figure scripts are in
`figures/src/`; the rest are inline TikZ. 76 exercises, each with a fully
worked solution. The solutions have one section per chapter, each listed in
the TOC with a running head "Solutions: Chapter N".

## Front matter

- **Preface** (`chapters/00-preface.tex`, about 3.5 pages with its figure):
  from mimic to assistant; the short history (Christiano 2017 → InstructGPT
  → ChatGPT → DPO, constitutions, reasoning models); why post-training
  matters; what the reader needs (Vol 8 base model, Vol 9 Ch 6 PPO, Vol 3
  KL); a guided tour; a TikZ chapter-dependency figure
  (`fig:preface-roadmap`); what comes next (Vol 12).
- Shared *How to Read This Book*. TOC shows chapters and sections only.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | The Base Model Problem | 1–33 | A thank-you note answered with a worksheet; a base model as a mixture of "authors"; three ways a perfect predictor disappoints (doesn't help, says false things, says harmful things); InstructGPT and the road to ChatGPT; the three-stage recipe on a toy; helpful, honest, harmless, calibration and refusal trade-offs. |
| 2 | Supervised Fine-Tuning | 34–71 | Alpaca for $600; SFT as the same loss on different data; where demonstrations come from; chat templates, special tokens and loss masking; what SFT teaches and why quality beats quantity (LIMA); LoRA derived from low-rank approximation; QLoRA and NF4. |
| 3 | Learning from Preferences: Reward Models | 72–106 | The backflipping Hopper; why compare rather than score; Bradley–Terry derived (and the Gumbel connection); fitting strengths by gradient ascent; a reward model built from a language model; Goodhart's law, best-of-n overoptimisation and reward hacking. |
| 4 | RLHF with PPO | 107–141 | The sign-flip bug; why maximising a judge needs a KL leash; the KL-regularised objective; from responses to tokens (token-level MDP, per-token KL); value head and GAE; the full PPO loop; a complete toy run; why RLHF with PPO is hard in practice. |
| 5 | Direct Preference Optimisation and Friends | 142–176 | Four networks in memory; the closed-form optimum of the KL objective; the policy as an implicit reward model; the DPO loss and its gradient; what DPO does to probabilities (both go down, coverage); IPO and KTO (prospect theory); online versus offline data. |
| 6 | AI Feedback and Constitutions | 177–211 | Constitutional AI's claim; why a model can judge (checking is easier than doing); RLAIF with soft labels and position bias; Constitutional AI's two phases; when self-critique helps; scalable oversight: debate as binary search, weak-to-strong generalisation. |
| 7 | Reasoning Models | 212–245 | R1-Zero's "aha moment"; chain of thought as a latent variable; verifiable rewards and what the optimum can and can't create; GRPO and its biases (Dr. GRPO, DAPO); a toy policy learning to think longer; outcome vs process reward models; test-time compute scaling. |
| 8 | Measuring and Securing Behaviour | 246–282 | Clever Hans; a score is an estimate (error bars, clustering); contamination and detection; LLM judges and arenas; red-teaming, jailbreaks (GCG), refusals; dangerous-capability evaluations; interpretability for safety and open problems. |
| — | Solutions to the Exercises | 283–332 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

Each hand-off was checked against the next chapter's bridge and opening.

- **1 → 2:** "The first stage of the recipe is the simplest and, in many ways, the most powerful: show the model what a good response looks like and let it imitate."
- **2 → 3:** "SFT gives us a model that responds in the right format and voice, but it can never be better than its demonstrations, and it has never been told that anything it does is bad."
- **3 → 4:** "The next step is to use the judge to improve the policy itself … Chapter 4 derives why the RL objective carries a KL penalty, shows numerically what its best policy looks like, and adapts PPO … Chapter 5 will then write that best policy down exactly." (Volume edit: previously claimed Ch 4 *finds* the optimal policy, which it only does numerically.)
- **4 → 5:** "Every piece of this chapter's machinery serves one objective, and we only ever found that objective's best policy numerically. Chapter 5 finds it exactly."
- **5 → 6:** "Every method in this chapter, and in the two before it, runs on human judgements … Chapter 6 asks what happens when we hand the judging to a model."
- **6 → 7:** "For some tasks there is a far more trustworthy judge: a program that checks the answer." (Volume edit: Ch 7 §7.5 now explicitly connects process reward models to Ch 6's debate, as the hand-off promises.)
- **7 → 8:** "Reasoning models are better at mathematics and code, and better at checking their own work, but are they better?"
- **8 → Vol 12:** "Everything in it … rests on an assumption we have barely examined: that we can afford to run these models at all."

## Notation (consistent across chapters)

x prompt, y response; π_θ policy; π_base, π_SFT (Chs 1–3), π_ref (Chs 4–7,
introduced as the frozen SFT model); r_φ learnt reward model; r_θ implicit
DPO reward (Ch 5); β KL coefficient; y_w / y_l winner/loser; σ the sigmoid
(Ch 3 renamed noise s.d. to τ to avoid a clash); V_ψ value head; Â advantage.

## Volume-edit changes

- Wrote the preface with roadmap figure.
- `main.tex`: unique hyperref anchors for chapter-numbered boxes (removed
  ~100 duplicate-destination warnings), `\pagenumbering{Alph}` for the
  title page, TOC depth 1.
- Solutions: each chapter section now added to the TOC with a
  "Solutions: Chapter N" running head.
- Ch 3 hand-off corrected (see above); Ch 7 back-reference to debate added.
- Ch 8 Fig 8.1: removed hyphenation in the table-like TikZ columns.
- Checked for duplication: the Christiano 2017 story appears in Ch 1
  (history box, pointing to Ch 3) and Ch 3 (full treatment); Ziegler 2019
  in Ch 1 (briefly) and Ch 4 (hook); position bias in Ch 6 with a
  back-reference from Ch 8; best-of-n introduced in Ch 1 and back-referenced
  in Chs 3, 6, 7; the closed-form optimum previewed in Chs 1 and 4 with
  pointers to Ch 5. Each is a deliberate short reminder, not a re-derivation.

## Known limitations

- Every chapter is 33–38 pages, above the bible's 20–30 page target
  (prose is within or slightly over the 6,000–8,500 word range; Ch 8 is
  about 8,900 words). The excess is mostly figures, boxes and worked
  examples.
- Ch 3: about a quarter page of white space before §3.4; an in-practice box
  breaks across a page after its first sentence.
- Ch 8: two pages end with about a quarter page blank before a heading.
- Recent-developments material (o1/R1, Claude's constitution, Dr. GRPO,
  DAPO) reflects the authors' knowledge and is worded cautiously.
- Ch 3 and Ch 5 chapter editors reported that another process committed
  some of their edits mid-run (commit f81553f); the working tree is the
  authoritative state.
