# Volume 7 — Sequences and Attention: From Word Vectors to the Transformer

*How machines learned to read, culminating in the architecture behind modern AI.*
Prerequisites: Vol 5 (and Vols 1–4; Vol 6 optional). Accent `7B241C`.

**Status:** COMPLETE. All eight chapters and their solutions are written,
chapter-edited and volume-edited. Not committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references, no "Token not allowed" warnings.
Largest overfull box 5.7pt; none above 10pt.

**Size:** 327 PDF pages: 11 front matter (title, preface i–iv, contents v–vii,
How to Read viii–x), 269 main text (pp. 1–269), 47 solutions (pp. 270–316).
**99 figures**: 98 in the chapters (13 / 14 / 13 / 11 / 11 / 11 / 13 / 12)
plus the preface roadmap. 59 are matplotlib PDFs generated from
`figures/src/`; the rest are inline TikZ. 77 exercises, all with fully worked
solutions (one solutions section per chapter, each listed in the TOC).

## Front matter

- **Preface** (`chapters/00-preface.tex`, about 3.5 pp. with the figure): why
  the Transformer matters, what the reader needs, a guided tour in four pairs
  (words, memory, attention, the Transformer) with a TikZ roadmap, and what
  comes next (Vol 8).
- Shared *How to Read This Book* (`../shared/howto.tex`). TOC depth 1.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Words as Vectors | 1–35 | One-hot symbols have no geometry; Firth's distributional hypothesis gives co-occurrence counts, PPMI and the SVD; skip-gram and negative sampling are derived step by step; SGNS is shown to factorise shifted PMI, and GloVe does so on purpose; analogies, polysemy and bias. |
| 2 | Language Modelling Before Deep Learning | 36–72 | Shannon's guessing game; the chain rule and the Markov assumption; n-grams by counting; perplexity as an effective die size; zeros and Zipf; add-k, interpolation, Good–Turing, Kneser–Ney; Bengio's 2003 neural LM, where learned embeddings appear as a by-product. All on Newton's *Opticks*. |
| 3 | Recurrent Neural Networks | 73–107 | State as memory; the Elman cell; unrolling; BPTT derived and checked numerically; vanishing and exploding gradients (Hochreiter 1991), clipping and the cliff; teacher forcing; a character RNN on *Opticks*, trained, sampled and inspected. |
| 4 | Gated Memory: LSTMs and GRUs | 108–139 | Adding instead of rewriting; gates as soft valves; the LSTM gate by gate; why the cell-state gradient survives (the forget-gate lane), with the delayed-recall experiment rerun; the GRU; stacked and bidirectional RNNs, ELMo. |
| 5 | Sequence to Sequence and the Birth of Attention | 140–171 | Conditional language models; the encoder–decoder (Sutskever 2014); the bottleneck measured on a toy translator; Bahdanau attention as soft alignment, its geometry and gradients, alignment heatmaps; beam search and length normalisation. |
| 6 | Attention Is All You Need | 172–202 | Self-attention as soft lookup; queries, keys and values; why divide by √d_k; multi-head attention and a small experiment; the encoder layer (with a runnable NumPy listing) and the full encoder–decoder; why attention won. |
| 7 | Inside the Transformer | 203–236 | Order-blindness extended to the whole stack; learned, sinusoidal and rotary positions; the causal mask and why it makes training parallel; the residual stream; pre- vs post-LN; the FFN as key–value memory; parameter and FLOP counts, the O(n²) term. |
| 8 | Three Families: Encoders, Decoders, and Both | 237–269 | Pretrain-then-fine-tune; BERT and masked LM (80/10/10, [CLS], fine-tuning heads); GPT and GPT-2; T5 and span corruption; one block, three masks; why the decoder won (lessons per token, KV cache, simplicity). |
| — | Solutions to the Exercises | 270–316 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

All checked against the neighbouring bridge and the chapter's actual content.

- **Preface → 1:** "Let's start with a single word." Ch 1 opens with the *florp* story.
- **1 → 2:** "Word vectors tell us what each word is like, but language … comes in order … Chapter 2 goes back to Claude Shannon's guessing game …" Ch 2 bridge: "Chapter 1 turned words into vectors … This chapter puts words back in order."
- **2 → 3:** "Both the n-gram model and Bengio's network look at the past through a window of fixed width … Chapter 3 removes the window." Ch 3 bridge repeats the fixed-window limitation.
- **3 → 4:** "The vanilla RNN's problem is not that it can't hold a memory, but that gradients can't teach it to." Ch 4 bridge: "The vanilla RNN can *hold* a memory; gradients just can't teach it to."
- **4 → 5:** "Gated recurrent networks … still have to squeeze everything they have read into one fixed-size state vector … Chapter 5 builds the encoder–decoder networks …" Ch 5 bridge: joins two RNNs, finds the one-vector bottleneck, repairs it with attention.
- **5 → 6:** "What if every word in a sentence attended to every other word in the *same* sentence? … do we need the recurrence at all?" Ch 6 bridge: "This chapter turns attention inward …"
- **6 → 7:** "We've built the Transformer, but we've left some boxes closed … Chapter 7 opens the boxes one by one." Ch 7 bridge: "This chapter takes the block apart …"
- **7 → 8:** "The same parts, assembled with small differences, produced three great families of models …" Ch 8 bridge: encoders, decoders, encoder–decoders.
- **8 → Vol 8:** "Volume 8 takes the winning design, the decoder, and asks what happens when it is trained on a large part of the internet."

## Notation decisions (volume-wide)

- Vocabulary 𝒱, size |𝒱|; embedding table **E** ∈ ℝ^{|𝒱|×d}, rows are words
  (Ch 1, 2, 7, 8). Ch 3 stores input embeddings as columns of **W**_xh and says why.
- Words w_t in Ch 2; tokens x_t from Ch 3 on. Time / position in the subscript,
  superscript (ℓ) for layer or block (Ch 3 reserves it, Ch 4 and Ch 7 use it).
- Hidden size H in Ch 3–5; model width d, key width d_k, heads h, FFN width
  d_ff, blocks L, sequence length n in Ch 6–8. Ch 5 uses S, T for source and
  target lengths. Ch 4 uses L for the delay and, in its stacking subsection, for
  the number of layers (noted there).
- Ch 6 writes Attention(Q,K,V), MultiHead, LayerNorm, FFN and indexes positions
  by i, j. Ch 7 abbreviates Attention(XW^Q, XW^K, XW^V) as Attn(X) and LayerNorm
  as LN, and indexes positions by t, s; both changes are now stated where Ch 7
  sets up its notation. Ch 7 now uses MultiHead (was MHA).
- Unembedding **W**_U ∈ ℝ^{d×|𝒱|} (Ch 7, Ch 8).
- Key equations: chain rule eq. (2.1) `eq:ch02-chain`; perplexity
  `eq:ch02-ppl`; causal mask `eq:ch07-mask`; FLOPs `eq:ch07-flops`.
- Exercise labels use the `exr:` prefix (`ex:` is the automatic prefix for
  Example boxes).

## Volume-editor changes (this pass)

- Built the full book; it was already free of errors and undefined references.
- **Duplication:** Ch 7 re-derived the permutation-equivariance proof that
  Ch 6 proves in a whybox. Ch 7 now recalls the result in one equation, with a
  back-reference, and keeps only its own extension (multi-head, whole stack),
  noting that Ch 6's listing already checked two layers numerically.
- **Notation:** Ch 7's Attn/LN/position indices tied explicitly to Ch 6's;
  MHA → MultiHead.
- **References:** hard-coded "Exercise 5.8" (Ch 5) and "Exercise 5.4" (Ch 6)
  replaced with labels; Ch 4's exercise label renamed to `exr:`; preface figure
  caption now uses `\ref{ch:..}`.
- **Pointers:** Ch 7's KV-cache note pointed only to Vol 8, though Ch 8
  counts what the cache saves; it now points to Ch 8 first. Ch 6's
  masking tip now points to Ch 7's whybox on the same question.
- **Preface:** tour updated to mention Ch 4's stacked/bidirectional RNNs and
  Ch 5's beam search; removed "obvious".
- **Banned phrases:** three "obvious" in Ch 2 replaced.
- **TOC:** the Ch 5 solutions entry ran into its page number; it now breaks
  onto two lines (`\texorpdfstring` keeps the PDF bookmark clean).

## Known limitations

- **Length:** every chapter runs 31–37 pages, above the 20–30 guideline
  (chapter editors report about 8,200 words of prose in Ch 1 and about
  10,000 in Ch 3, over the 8,500 target).
  Cutting needs author decisions on content.
- The preface is about 3.5 pages including its figure, longer than the
  1–2-page target.
- A few boxes in Ch 8 (Example 8.2, two whyboxes, one in-practice box) break
  across a page at a paragraph boundary.
- Unverified history details flagged by chapter editors: Whisper decoding with
  a small beam, and Bahdanau as a "young researcher visiting" Bengio's lab (Ch 5).
- Ch 4's PyTorch listing could not be run (no torch in the container); the
  other listings run.
- Vol 5 pointers (Adam "Ch 6", normalisation and dropout "Ch 7",
  cross-entropy) follow SERIES_PLAN; Vol 5's chapters are not finalised.
- `figures/src/ch03_charrnn.py` reads `ch02_opticks.txt.gz` directly; renaming
  that file breaks Ch 3's figures. Ch 4's delay and forget-bias scripts redraw
  from cached `.npz` results (`--rerun` retrains, which takes minutes).
