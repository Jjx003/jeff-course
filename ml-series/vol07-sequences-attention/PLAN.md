# Volume 7 — Sequences and Attention: From Word Vectors to the Transformer

*How machines learned to read, culminating in the architecture behind modern AI.*
Prerequisites: Vol 5 (and Vols 1–4). Accent `7B241C`.

**Status:** PARTIAL. Chapters 1–3 are written, chapter-edited and volume-edited.
**Chapters 4–8 do not exist yet** (no `chapters/ch04.tex` … `ch08.tex`, no
solutions). `main.tex` uses `\chapterinput`, which inputs a chapter if its file
exists and otherwise just reserves its number and `ch:NN` label. So forward
references (`Chapter~\ref{ch:04}` and so on) resolve to the planned numbers and
the build stays clean. When a missing chapter file is added it is picked up
automatically.

The build (`bash ../shared/build.sh`) is clean: no errors, no undefined or
duplicate references, no duplicate PDF anchors, and no overfull box above
10pt (the largest is 1.6pt).

**Size:** 132 PDF pages: 10 front matter, 105 main text (pp. 1–105), and
17 solutions (pp. 106–122). 40 figures: 13 per chapter plus the roadmap in the
preface. 29 are matplotlib PDFs generated from `figures/src/`; the rest are
inline TikZ. 29 exercises (10 + 10 + 9), all with fully worked solutions.

## Front matter

- **Preface** (`chapters/00-preface.tex`, 3 pp.): why the Transformer matters,
  what the reader needs (Vols 1–5; Vol 6 optional), a guided tour in four pairs
  (words, memory, attention, the Transformer) with a TikZ roadmap, and what
  comes next (Vol 8). The tour describes all eight planned chapters.
- Shared *How to Read This Book* (`../shared/howto.tex`).
- TOC depth 1 (chapters and sections), as in Vol 1.

## Chapters

| # | Title | Pages | Status | Arc (one line) |
|---|-------|-------|--------|----------------|
| 1 | Words as Vectors | 1–34 | done | One-hot symbols have no geometry. Firth's distributional hypothesis leads to co-occurrence counts, PPMI and SVD; then skip-gram and negative sampling derived step by step; SGNS ≈ shifted-PMI factorisation, and GloVe; analogies, polysemy and bias. |
| 2 | Language Modelling Before Deep Learning | 35–70 | done | Shannon's guessing game; the chain rule and the Markov assumption; n-grams by counting (MLE); perplexity as an effective die size; zeros and Zipf; add-k, interpolation, Good–Turing, Kneser–Ney; Bengio's 2003 neural LM, with embeddings learned as a by-product. All on Newton's *Opticks*. |
| 3 | Recurrent Neural Networks | 71–105 | done | State as memory; the Elman cell; unrolling; BPTT derived and checked numerically; vanishing and exploding gradients (eigenvalues, Hochreiter 1991, Bengio et al. 1994), clipping and the cliff; teacher forcing; a character RNN on *Opticks* that is trained, sampled and inspected. |
| 4 | Gated Memory: LSTMs and GRUs | — | **missing** | (planned) LSTM gate by gate; why the additive cell state helps gradients; GRU; bidirectional and stacked RNNs. |
| 5 | Sequence to Sequence and the Birth of Attention | — | **missing** | (planned) encoder–decoder; the bottleneck; Bahdanau attention as soft alignment; beam search. |
| 6 | Attention Is All You Need | — | **missing** | (planned) self-attention as soft lookup; Q/K/V; why √d; multi-head; the Transformer block. |
| 7 | Inside the Transformer | — | **missing** | (planned) positional encodings (sinusoidal, learned, RoPE); causal masks; residual stream; pre/post-LN; FFN as memory; parameter and FLOP counts; O(n²). |
| 8 | Three Families: Encoders, Decoders, and Both | — | **missing** | (planned) BERT, GPT, T5; pretrain then fine-tune; why decoder-only won. |
| — | Solutions to the Exercises | 106–122 | 1–3 done | One section per chapter, each listed in the TOC. |

## Hand-offs (end of chapter → next bridge)

1 → 2: "Word vectors tell us what each word is like, but language … comes in
order … Chapter 2 goes back to Claude Shannon's guessing game and the n-gram
models … and ends with the 2003 neural language model in which learned word
vectors first appeared." Ch 2's bridge opens with "Chapter 1 turned words into
vectors". ✔

2 → 3: "Both the n-gram model and Bengio's network look at the past through a
window of fixed width … Chapter 3 removes the window … and, in Chapter 4, the
gated memories that tamed them." Ch 3's bridge opens with the same fixed-window
limitation. ✔

3 → 4: "The vanilla RNN's problem is not that it can't hold a memory, but that
gradients can't teach it to. Chapter 4 changes the cell itself …" The Ch 4
bridge must pick this up: additive cell state, gates, GRU,
bidirectional/stacked layers.

Forward promises that Chapters 4–8 must keep:
- Ch 3 promises that Ch 4 covers stacking recurrent layers (it reserves the
  superscript h^(ℓ) for layer index), explains gates' (0,1) range, and builds
  the LSTM's additive cell state.
- Ch 3 says Ch 6 shows how the Transformer won, and that Ch 7 explains what
  teacher forcing contributes to its training speed.
- Ch 1 says Ch 6's attention computes contextual word vectors and that BERT is
  in Ch 8.

## Notation decisions (volume-wide)

- Vocabulary 𝒱, size |𝒱|. Ch 3 abbreviates V = |𝒱| for alphabets.
- Embedding table **E** ∈ ℝ^{|𝒱|×d} (rows are words) in Ch 1 and Ch 2. Ch 2
  renamed Bengio's C to E and says so in a sidenote.
- Ch 2 writes words as w_t. Ch 3 writes tokens as x_t, with vectors **x**_t
  (sidenote at the start of Sec 3.1). Time goes in the subscript; the
  superscript (ℓ) means layer.
- The chain rule of probability is eq. (2.1) (`eq:ch02-chain`). Perplexity is
  eq. (2.4) (`eq:ch02-ppl`), with PPL = 2^{H_bits} = e^{H_nats}.

## Volume-editor changes (this pass)

- Wrote the preface, with a roadmap figure.
- Wrote `ch02-solutions.tex` (it was missing); all numbers checked in Python
  and the 2.10 listing run.
- Ch 2 had no chapter editor. I fixed 7 overfull boxes (up to 115pt) by
  splitting display equations, and split the KN definition into eqs (2.10)
  and (2.11). I reflowed the bigram listing so it no longer wraps, and changed
  its sampler to use one RNG so the three samples differ.
- Added `\addcontentsline` and `\markright` to every solutions section.
- Ported Vol 1's unique-anchor fix and `\pagenumbering{Alph}`, which removed 14
  duplicate PDF destinations.
- Made notation consistent: **C**→**E** in Ch 2; Mikolov's name spelled the
  same way everywhere; Ch 3 refers back to eq. (2.1) and Sec 2.6 instead of
  silently restating them.

## Known limitations

- **Chapters 4–8 and their solutions are missing.** The preface and forward
  references describe them as planned.
- Ch 2 was never independently chapter-edited. I checked layout, its listing
  and the cross-references, but did not re-run its figure scripts against the
  numbers in the prose.
- `figures/src/ch03_charrnn.py` reads `ch02_opticks.txt.gz` directly, so
  renaming that file breaks Ch 3's figures.
- Volume-5 chapter pointers in Ch 2 (Adam in "Vol 5 Ch 6", dropout in "Ch 7",
  cross-entropy in "Ch 3") were not checked against Vol 5's final layout.
