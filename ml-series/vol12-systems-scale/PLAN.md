# Volume 12 — Machines That Learn at Scale: Systems and Efficiency

*The hardware and software that make modern ML possible.*
Prerequisites: Vols 1, 5, 7 (8 helpful). Accent `424949`.

**Status:** COMPLETE. All nine chapters and their solutions are written,
chapter-edited and volume-edited (Ch 9 added later; Chs 1–8 re-audited for
calculation errors). Not committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references. 11 overfull boxes, the largest
8.6pt; none above 10pt.

**Size:** 387 PDF pages: 11 front matter (title, preface i–iv, contents
v–vii, How to Read viii–x), 317 main text (pp. 1–317), 59 solutions
(pp. 318–376).
**116 figures**: 112 numbered figures in the chapters
(13 / 10 / 13 / 12 / 13 / 11 / 12 / 14 / 14), 3 margin figures (Ch 2, 3, 6) and
the preface roadmap; plus Table 9.1 (the pattern catalogue). 69 figure
scripts in `figures/src/` produce 81 PDFs; the rest are inline TikZ. 15 code
listings in the chapters (plus solution code). 86 exercises, all with fully
worked solutions (one solutions section per chapter, each listed in the TOC
with a "Solutions: Chapter N" running head).

## Front matter

- **Preface** (`chapters/00-preface.tex`, 3 pp. with the figure): why the
  arithmetic has moved onstage, what the reader needs (Vols 1, 5, 7; Vol 8
  helpful), a guided tour in four parts (one GPU 1–3, fitting the job 4–5,
  the workloads that matter 6–8, production systems 9) with a TikZ roadmap
  (roofline chapter highlighted; threads: low-bit numbers 3→7, KV cache 6→7,
  cost per token 7→9), and what comes next (the questions that outlast the
  hardware; Vol 13 turns to the experimental craft).
  Ends by handing off to Ch 1's video-game opening.
- Shared *How to Read This Book* (`../shared/howto.tex`). TOC depth 1.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Why GPUs? | 1–37 | Latency vs throughput; CPU vs GPU; Amdahl; threads, warps, SIMT and divergence; latency hiding and occupancy; the memory hierarchy, coalescing and tiling; tensor cores and MMA; history from gaming to CUDA to AlexNet. |
| 2 | The Roofline: Compute vs. Memory | 38–67 | Two speeds (P, β); t = max(W/P, Q/β); intensity and the ridge point; counting intensity (matmul knee ~170 tokens, element-wise ops); tiling recap; kernel fusion; MFU and the roofline in the wild. |
| 3 | Numbers in Few Bits | 68–102 | Floating point in base two; rounding and relative error; stagnation, swamping and accumulation; fp16 vs bf16; loss scaling and mixed precision with master weights; fp8 (E4M3/E5M2) with per-tensor scaling, and fewer bits. |
| 4 | Fitting the Model: Memory Arithmetic | 103–135 | Where the bytes go; 16 bytes per parameter; activation memory (Korthikanti accounting, s² attention term); gradient checkpointing (√L); offloading and its break-even T*; a full memory budget for a 7B fine-tune. |
| 5 | Parallelism | 136–169 | Cluster and links (α–β model); data parallel, ring all-reduce and the data-parallel ridge T* = P/B; ZeRO/FSDP; Megatron tensor parallelism; pipelines and bubbles; 3D layout worked end to end; expert and sequence parallelism; topology. |
| 6 | Fast Attention | 170–202 | Standard attention is memory-bound; online softmax derived; FlashAttention tiling and IO count; backward, causal masking, FA2/FA3, Flash-Decoding; paged attention; sequence parallelism and ring attention. |
| 7 | Serving Models | 203–239 | What a token costs (TTFT, TPOT, throughput); prefill vs decode on the roofline; continuous and chunked batching; the KV-cache budget and Little's law; int8/int4 quantisation; GPTQ derived and AWQ; speculative decoding under load. |
| 8 | Smaller, Cheaper, Faster | 240–277 | Three currencies (bytes stored, bytes moved, FLOPs) plus energy; distillation and temperature; pruning (OBD/OBS, magnitude, N:M sparsity); lottery tickets; low-rank and LoRA; efficient designs (GQA, MoE, separable convs); the energy and cost bill. |
| 9 | ML Systems in Production: Architecture Patterns | 278–317 | The serving stack layer by layer and where products sit (managed endpoints, model-API platforms, self-hosted engines); cost per token vs utilisation, break-even u* and volume V*, pooling (√n); M/M/c queues and tails, autoscaling and cold starts; prefix cache, prompt-caching prices, cache-aware routing, response/semantic caches; multi-LoRA, cascades, disaggregated prefill/decode; batch inference, RAG and IVF indexes, feature stores, recommender funnel; rollouts, observability, retries and fallbacks; four reference architectures sized end to end; pattern catalogue table. |
| — | Solutions to the Exercises | 318–376 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

All checked against the neighbouring bridge and the chapter's actual content.

- **Preface → 1:** "We start where the story itself started: with a video game, a few million pixels …" Ch 1 opens with shading 2 million pixels per frame.
- **1 → 2:** "Chapter 2 turns that tension into a single picture, the *roofline* …" Ch 2 bridge: "What you can't yet do is predict how fast a particular operation will actually run."
- **2 → 3:** "The most direct way to [move fewer bytes] is to make every number smaller …" Ch 3 bridge: "Chapter 2 ended with a simple prescription: … move fewer bytes."
- **3 → 4:** "We have now seen how many bytes each kind of number needs … The next question is how many numbers there are." Ch 4 bridge: "you know what each bit of a 16-bit number buys you … does the job fit on the GPU at all?"
- **4 → 5:** "The way forward is to use many GPUs at once … matrix by matrix and layer by layer." Ch 5 bridge: "Chapter 4 … squeezed the job onto one GPU … cutting the model itself into pieces, matrix by matrix and layer by layer." (Ch 4's order was swapped to match Ch 5.)
- **5 → 6:** "Chapter 6 goes back inside a single GPU to look at attention through the roofline, and derives FlashAttention." Ch 6 bridge recaps roofline (Ch 2), tiling (Chs 1–2), the s² scores (Ch 4).
- **6 → 7:** "serving has its own economics … Chapter 7 looks at what it costs to serve a model …" Ch 7 bridge: "you've seen paged attention pack many KV caches into one GPU (Chapter 6)."
- **7 → 8:** "The last chapter … changes the model itself … distillation … pruning … lottery tickets … a sliver of the parameters … architectures …" Ch 8 bridge: "four answers (distillation, pruning, low-rank structure and efficient architectures)."
- **8 → 9:** "The last chapter of the volume steps back from the chip to the *system* around it …" Ch 9 bridge: "You can price a token on one GPU … (Chapter 7) … many small LoRA adapters (Chapter 8)." (Ch 8's old end-of-series closing was replaced; its bridge no longer calls itself the last chapter.)
- **9 → Vol 13:** closes the volume and hands off to Volume 13's experimental craft.

## Notation decisions (volume-wide)

- Roofline (Ch 2, reused everywhere): W FLOPs, Q bytes, P peak FLOP/s,
  β HBM bandwidth, I = W/Q, ridge I* = P/β. Ch 4 writes F for an *achieved*
  FLOP rate (now noted as distinct from P) and β_PCIe, β_CPU for link and
  CPU bandwidths.
- N = number of parameters (Chs 4, 5, 7, 8, as in Vol 8); T = tokens per
  step (Chs 4, 5). Ch 1's tiling uses T for tile size and N for matrix size;
  Ch 2 maps them to its b and n in a sidenote.
- Sequence length: s in Chs 4–5 (Korthikanti), n in Ch 6 (sidenote says
  so, following Vol 7). Batch/micro-batch b; width d; heads h; layers L.
- B is overloaded by design and each use is flagged: link bandwidth in
  Ch 5 and Ch 6's ring section (sidenotes), tile size in Ch 6, decode batch
  size in Ch 7 (where bandwidth is β).
- Running hardware: Ch 1 uses the 40 GB A100 (1,555 GB/s); Chs 2–8 the
  80 GB A100 (≈2 TB/s). Sidenotes in Ch 1 and Ch 2 reconcile them.
- KV cache: 0.5 MiB/token for the LLaMA-7B shape (Ch 6, Ch 7, both citing
  Vol 8 Ch 6); Ch 8's serving numbers use an explicitly named 8-KV-head
  variant.
- Ch 9 reuses Ch 7's running numbers (A100 80 GB, 312 TFLOP/s, 2.0 TB/s,
  13.4 GB weights, 66.6 GB free, 0.5 MiB or 128 KiB per token, X = 1,550
  tokens/s, $2/GPU-hour illustrative) and Ch 4's 25 GB/s effective PCIe;
  all cross-checked against Chs 4–7.
- Exercise labels use `exr:` (Ch 2) or `ex:`; no collisions.

## Volume-editor changes (this pass)

- **main.tex:** unique hyperlink anchors for chapter-numbered boxes,
  `\pagenumbering{Alph}` for the title page, TOC depth 1, `\chapterinput`
  so chapter labels survive a missing file (as in Vols 7–8).
- **Preface** written, with a roadmap figure.
- **Solutions:** Chs 2–8 sections now have TOC entries and
  "Solutions: Chapter N" running heads (Ch 1 already had them).
- **Consistency:** Ch 4 → 5 hand-off order matched to Ch 5's bridge; Ch 6
  bridge credits tiling to Chs 1 and 2 (Ch 1 teaches it); Ch 6 whybox title
  uses `\ref{ch:02}`; Ch 4's F explicitly distinguished from peak P; Ch 8's
  MoE paragraph points to Ch 5's expert parallelism; Ch 8's Optimal Brain
  Damage paragraph acknowledges Ch 7's history box instead of re-introducing
  it cold; Ch 8 solutions use `\seevol{8}{Chapter 3}`.
- **Layout:** Ch 7's GPTQ geometry figure moved so it no longer splits the
  "two correlated weights" intuition box.
- Checked: every bridge against the previous hand-off; every forward
  `\ref{ch:..}` claim (all point at the right chapter); exercise and
  solution counts match in every chapter; no banned phrases; no plain-text
  in-volume chapter numbers left.

## Known limitations

- **Length:** chapters run 30–38 pages, above the 20–30 guideline. Chapter
  editors report prose at about 8,750 (Ch 1), 8,500 (Ch 3), 8,400 (Ch 5) and
  about 9,000 (Ch 8) words; Chs 1 and 8 are over the 8,500 cap.
- Code listings over the 25-line guideline: Ch 2 (26 lines), Ch 8
  distillation listing (26–27 lines).
- Ch 2: a blank quarter page before §2.3.1. Ch 3: the IEEE history box
  breaks across pages. Ch 7: the Little's-law figure sits one page before
  its subsection, and the GPTQ geometry figure now sits just above the
  §7.6 heading.
- Ch 4: the ZeRO-Offload gradient-to-CPU detail is from the editor's memory
  (moderate confidence); hardware numbers are approximate.
- No chapter has an epigraph (optional).
- Vol 11 pointers (`\seevol{11}{Chapter 2}` for LoRA) follow SERIES_PLAN;
  that volume is not finalised.
