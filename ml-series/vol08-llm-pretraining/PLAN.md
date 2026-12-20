# Volume 8 — Large Language Models: Pretraining at Scale

*What happens when you train a Transformer on the internet — and how it works inside.*
Prerequisites: Vols 3, 5, 7 (and Vols 1–2). Accent `4A235A`.

**Status:** COMPLETE. All eight chapters and their solutions are written,
chapter-edited and volume-edited. Not committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references. Largest overfull box 8.4pt; none
above 10pt (9 overfull boxes in all, all under 9pt).

**Size:** 349 PDF pages: 10 front matter (title, preface i–iii, contents
iv–vi, How to Read vii–ix), 288 main text (pp. 1–288), 51 solutions
(pp. 289–339).
**106 figures**: 99 numbered figures in the chapters
(12 / 11 / 11 / 13 / 13 / 13 / 12 / 14), 6 margin figures, and the preface
roadmap. 58 figure scripts in `figures/src/` produce 73 PDFs; the rest are
inline TikZ. 9 code listings. 79 exercises, all with fully worked solutions
(one solutions section per chapter, each listed in the TOC).

## Front matter

- **Preface** (`chapters/00-preface.tex`, 3 pp. with the figure): why
  pretraining matters, what the reader needs, a guided tour in three parts
  (making the model 1–4, using it 5–6, improving and understanding it 7–8)
  with a TikZ roadmap showing two cross-chapter threads (KV cache 6→7,
  induction heads 5→8), and what comes next (Vols 9 and 11).
- Shared *How to Read This Book* (`../shared/howto.tex`). TOC depth 1.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Tokens: How Text Becomes Numbers | 1–33 | The strawberry puzzle; Unicode and UTF-8; characters vs words vs subwords; BPE by hand and on real text (byte-level, pre-splitting, vocabulary size); WordPiece and Unigram (Viterbi, EM); tokenizer quirks (spelling, numbers, multilingual cost, glitch tokens) and bits per byte. |
| 2 | The Pretraining Recipe | 34–71 | Next-token loss from the chain rule; prediction is compression (prequential coding); Common Crawl, language ID, heuristic and classifier filters (C4 rules), MinHash dedup, mixtures, repetition and contamination; GPT-1→4 and the open models. |
| 3 | Scaling Laws | 72–106 | Power laws; C ≈ 6ND derived (and what it leaves out); Kaplan's laws; Chinchilla's three approaches and the 20-tokens-per-parameter rule; over-training for inference; data limits, repetition, and what the laws don't say. |
| 4 | Training a Giant Without It Falling Over | 107–142 | Floating-point formats and mixed precision with loss scaling; warmup, cosine and WSD schedules; noise scale and critical batch size; loss spikes and their fixes; μP and hyperparameter transfer; failures, checkpoints and the life of a run. |
| 5 | In-Context Learning and Emergence | 143–178 | Few-shot prompting (GPT-3); ICL as implicit Bayesian inference; a linear-attention layer that performs a gradient step, and training that finds it; chain of thought and self-consistency; the emergence debate and the mirage argument. |
| 6 | Generating Text: Decoding and Inference | 179–214 | Logits to tokens on a Newton toy model; greedy and beam search and degeneration; temperature, top-k, nucleus, typical sampling and penalties; the KV cache derived and costed; roofline, prefill vs decode, batching; speculative decoding with its exactness theorem. |
| 7 | Architecture Upgrades of the Modern Era | 215–249 | GPT-2 vs LLaMA block; RMSNorm; RoPE wavelengths and context extension (PI, NTK, YaRN); MQA/GQA; SwiGLU; mixture of experts (routing, load balancing, Mixtral); state-space models and Mamba, hybrids. |
| 8 | Looking Inside: Mechanistic Interpretability | 250–288 | The residual stream as a channel; QK/OV circuits; induction heads on a toy model, including the phase change; superposition (toy models); sparse autoencoders; probes, ablation, activation patching (new patching figure and exercise). |
| — | Solutions to the Exercises | 289–339 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

All checked against the neighbouring bridge and the chapter's actual content.

- **Preface → 1:** "Let's count the r's in 'strawberry'." Ch 1 opens with the strawberry story.
- **1 → 2:** "We now know what a token is. The next question is what to feed the model, and how much." Ch 2 bridge: "Chapter 1 turned text into tokens … This chapter puts the two together."
- **2 → 3:** "We now have the whole recipe, but none of the quantities: how big should the model be, how many tokens should it see …" Ch 3 bridge: "What we do not yet have is a plan: how big should the model be …"
- **3 → 4:** "Scaling laws tell us what a run *should* achieve if nothing goes wrong … the craft of keeping a giant training run on its predicted curve." Ch 4 bridge: "That promise has fine print: it holds only if the run is executed well."
- **4 → 5:** "We now have a trained base model … What can it actually *do*? … in-context learning." Ch 5 bridge: "what comes out the other end that nobody explicitly put in."
- **5 → 6:** "We have never said how [the model writes] … That is the subject of Chapter 6." Ch 6 bridge: "a probability distribution is not a sentence."
- **6 → 7:** "Two of this chapter's villains, the KV cache … and the cost of attending over ever-longer contexts, are properties of the architecture itself." Ch 7 bridge: "Chapter 6 showed what it costs to run …"
- **7 → 8:** "What we have not done is ask what these parts actually *do* once trained." Ch 8 bridge: "We do not yet know what the trained network is *computing*."
- **8 → Vols 9, 11:** "What we have built is a *base model* … Volume 9 supplies … reinforcement learning. Volume 11 combines it with everything in this volume."

## Notation decisions (volume-wide)

- Vocabulary: set 𝒱, size **V** = |𝒱| (stated in a sidenote at Def. 1.1;
  Ch 8 changed from |𝒱| to V). Embedding **E** ∈ ℝ^{V×d}, unembedding
  **W**_U ∈ ℝ^{d×V} (Ch 8).
- Model width **d** throughout (Ch 3 and Ch 6 changed from d_model; the
  Ch 3 FLOP-share figure axis relabelled). Ch 3 keeps Kaplan's n_ctx for
  context length. Layers L, heads H (Ch 7 sidenote: Vol 7's h became H
  because h indexes heads), key width d_k, GQA groups G, FFN width d_ff.
- Scaling laws: N parameters, D training tokens, C compute (Ch 3 notes the
  clash with the series' N examples / D input dimensions). Forward pass ≈ 2N
  FLOPs per token, training ≈ 6N (Ch 3, reused in Ch 6 and Ch 7).
- Learning rate η (Ch 4's noise-scale section switched from ε; Adam's ε is
  separate). Ch 4 notes that S has two meanings.
- Ch 5: k demonstrations, m answer length (L is layers).
- Key equations: bits per byte `eq:ch01-bpb` (now referenced from Ch 2);
  KV-cache example `ex:ch06-kvbytes` (now referenced from Ch 7).
- Exercise labels use the `ex:` prefix, the same as the automatic prefix for
  Example boxes. No collisions today, but new labels must stay distinct.

## Volume-editor changes (this pass)

- **main.tex:** unique hyperlink anchors for chapter-numbered boxes,
  `\pagenumbering{Alph}` for the title page, TOC depth 1, and
  `\chapterinput` (as in Vol 7) so chapter labels survive a missing file.
- **Preface** written, with a roadmap figure.
- **Solutions:** each chapter's section now has a TOC entry and a
  "Solutions: Chapter N" running head.
- **Notation:** d_model → d (Ch 3, Ch 6 and their solutions; Ch 3 figure);
  |𝒱| → V (Ch 8) with a sidenote in Ch 1; head-count sidenote in Ch 7.
- **References and duplication:** Ch 7 bridge now names Chapter 6 by `\ref`;
  Ch 7's GQA opening points at Ch 6's KV-cache example instead of restating
  it; Ch 6's KV-cache section acknowledges Vol 7 Ch 8's outline of caching;
  Ch 2's two bits-per-byte uses point to Ch 1's definition.
- **Style:** `\textsc{Volume~N}` normalised to plain "Volume~N" (Ch 1, 3, 4,
  5); "obvious choices" in Ch 6's bridge reworded.
- Checked: every bridge against the previous hand-off; every in-volume
  `\ref{ch:..}` claim spot-checked (e.g. Ch 3's emergence preview, Ch 5's
  promise that Ch 8 returns to the induction-head phase change); exercise
  and solution counts match in every chapter; no banned phrases.

## Known limitations

- **Length:** every chapter runs 33–39 pages, above the 20–30 guideline.
  Chapter editors report prose at about 8,200 (Ch 1), 8,500–9,000 (Ch 6) and
  about 9,500 (Ch 8) words; Ch 8 is over the 8,500 cap. Cutting needs author
  decisions on content.
- `figures/src/ch04_mup.py` takes about 100 s, over the 60 s guideline.
- Ch 4 has only one exercise marked hard and no Summary section (optional).
- Ch 2: Figure 2.1 floats a page ahead of its first mention; the last
  exercise page holds only 4 lines.
- Ch 1 and Ch 2 have no epigraph (optional); the others do.
- A few boxes break across pages (e.g. a definition ending at the top of
  p. 230).
- Vol 5 / Vol 11 / Vol 12 chapter pointers follow SERIES_PLAN; those volumes
  are not finalised.
