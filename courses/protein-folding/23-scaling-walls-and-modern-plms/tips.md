## When to choose what

A practical decision guide for picking a PLM in 2026, given the
landscape this module describes.

### For embeddings and representations

- **Default: ESMC 300 M** (`biohub/ESMC-300M`). It matches ESM-2 650 M quality
  at roughly half the size, runs faster, and is **MIT-licensed** since the
  Biohub acquisition — there is no longer a licensing reason to prefer
  anything else.
- **Want a well-understood baseline: ESM-2 650 M.** Also MIT, extremely
  well-supported in HuggingFace, and what every number in this course was
  checked against.
- **Want the best representation available: ESMC 6 B** (`biohub/ESMC-6B`),
  now open weights rather than API-gated. The 600 M → 6 B gain is real and
  small; the 300 M → 6 B gain is larger but still not proportionate to the
  twenty-fold size increase — which is this module's whole thesis showing up
  inside one model family.

### For fitness prediction (zero-shot variant effects)

- **Default: a structure- or retrieval-aware model.** The ProteinGym leaders
  are AIDO Protein-RAG and VenusREM at ρ 0.518, with ProSST (110 M) close
  behind at 0.507; VespaG, a tiny head on frozen ESM-2 650 M, is the top
  sequence-only entry at 0.458. Any of them beats a larger sequence-only PLM.
- **If you have a deep MSA and can afford the inference cost: an
  MSA-conditioned PLM** like PoET or E1. These typically out-score
  sequence-only models when good MSAs are available.
- **If you have to use sequence-only and can't afford structure
  inference**, stop at ESM-2 650 M / ESMC 300 M. Going bigger does not
  reliably help fitness benchmarks.

### For generation (de novo design, sampling)

- **ESM3** when you want multimodal conditioning. `esm3-sm-open-v1` is the
  full 1.4 B model and is now MIT-licensed; the 7 B and 98 B remain gated.
- Otherwise **ESM-2 + fine-tuning** (evotuning, g-DPO, module 22) is
  still the workhorse. The scaling wall hurts transfer more than it
  hurts generation; ESM-2 at 650 M – 3 B remains useful for sampling.

### A short reminder

Bigger is no longer the safe default for protein language models, and
neither is sequence-only training. Choose the smallest model with the
right modalities for your task, fine-tune it carefully, and put the
saved compute into curating data instead.

## Common confusions

### "Did ESM-2 stop being useful?"

No. ESM-2 is still the MIT-licensed open baseline, the model most
implementations target, and a reasonable choice for representation work
and generation. What changed is that you should no longer assume "use
the biggest ESM-2 you can fit" is the best move. The 650 M model has
become the practical sweet spot and ESMC 300 M is the modern equivalent.

### "Does the scaling wall also apply to AlphaFold3 / Boltz-2?"

The scaling wall as described here is specifically about
**sequence-only PLMs trained with the MLM objective**. Structure
prediction models like AlphaFold3 and Boltz-2 have their own scaling
behaviour, which is dominated by data quality (number of high-resolution
PDB structures, diversity of complexes) and architectural choices, not
by parameter count alone. Module 24 covers this in more detail.

### "Why does ProSST peak at 110 M when ESM-2 keeps improving to 3 B?"

Two reasons. First, ProSST's training corpus is ~19 M AlphaFold DB
structures — much smaller than the ~65 M unique sequences ESM-2 sees from
UniRef50. With less data, the optimal model size is smaller. Second, ProSST's effective
input dimensionality is higher (sequence + structure + position tokens),
which gives more bits per residue and saturates earlier on parameter
count.

### "What about Profluent's E1 / ProGen3 / other proprietary models?"

These are real and competitive, but most are gated or commercial-only.
For self-driven learning the open ProteinGym leaderboard is the most
useful reference because every entry has an open paper and most have
weights you can run. Commercial models will out-score open ones on some
benchmarks; the *architecture lessons* from the open work transfer
either way.

### "Is the scaling wall going to be 'unbroken' eventually?"

Possibly, with better data, multimodal training, or curriculum-style
scaling. The current consensus is that *under the current MLM-on-UniRef
recipe* the wall is real. Under a different recipe — much more diverse
data, structure tokens, function tokens — the wall might move, but
those recipes are exactly what ESM3, ProSST, and PoET are exploring,
and they don't need 10 B+ parameters to work.

## Going deeper

- **Alex Rogozhnikov — *State of the wall in protein language models in 2026*** — [https://arogozhnikov.github.io/2026/02/01/protein-lms.html](https://arogozhnikov.github.io/2026/02/01/protein-lms.html). Comprehensive review of the scaling wall and the structure-aware / MSA-conditioned alternatives. Excellent reading-list anchor for this module.
- **Pascal Notin — *Have we hit the scaling wall for protein language models?*** — [pascalnotin.substack.com](https://pascalnotin.substack.com/p/have-we-hit-the-scaling-wall-for). The May 2025 essay that crystallised the framing for the field, drawing on the ProteinGym leaderboard.

  **Pitfall:** both of the above are excellent and both are **syntheses of
  leaderboard observations**, not published scaling-law results. For a course
  that cites primary literature everywhere else, it is worth being explicit
  about that — and about the fact that the peer-reviewed version below now
  exists and says the same thing.
- **EvolutionaryScale — ESM Cambrian 600 M (HuggingFace)** — [https://huggingface.co/EvolutionaryScale/esmc-600m-2024-12](https://huggingface.co/EvolutionaryScale/esmc-600m-2024-12). The official release page for ESMC 600 M, with the 300 M variant linked alongside. Includes the "ESMC 300 M matches ESM-2 650 M" benchmark plot.
- **ProteinGym leaderboard** — [https://www.proteingym.org/](https://www.proteingym.org/). The standardised benchmark every model in this module is evaluated against. Worth scrolling through to see which architectures actually dominate.
- **Li et al., NeurIPS 2024 — *ProSST: Protein Language Modeling with Quantized Structure and Disentangled Attention*** — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3ed57b293db0aab7cc30c44f45262348-Abstract-Conference.html) ([preprint](https://www.biorxiv.org/content/10.1101/2024.04.15.589672)). The structure-token PLM with separate attention over sequence and structure.
- **Fournier et al., 2024 — *Protein Language Models: Is Scaling Necessary?* (AMPLIFY)** — [biorxiv 2024.09.23.614603](https://www.biorxiv.org/content/10.1101/2024.09.23.614603). The data-quality-over-quantity counterpoint, and the source of the 350 M-beats-15 B result.
- **Understanding language model scaling for protein fitness prediction** — *Nature Computational Science* (2026), [s43588-026-01010-z](https://www.nature.com/articles/s43588-026-01010-z). The peer-reviewed measurement of the decline, and the right thing to cite instead of a blog post.
- **ProteinGym leaderboard** — [github.com/OATML-Markslab/ProteinGym](https://github.com/OATML-Markslab/ProteinGym). The summary CSVs are the primary source for every ranking in this module, and they move.
- **Marquet et al., 2024 — *Expert-guided protein language models enable accurate and blazingly fast fitness prediction* (VespaG)** — *Bioinformatics* 40(11), [doi:10.1093/bioinformatics/btae621](https://doi.org/10.1093/bioinformatics/btae621). The "tiny head on ESM-2 beats huge sequence-only models" approach.
- **Truong & Bepler, 2023 — *PoET: A generative model of protein families as sequences-of-sequences*** — [https://arxiv.org/abs/2306.06156](https://arxiv.org/abs/2306.06156). The original MSA-conditioned PLM.
- **Profluent E1** — see Profluent Bio's release notes and the
  Rogozhnikov review above for the current published numbers.

## Things to try after

- Pick one of the ProteinGym benchmark splits, download the
  predictions for ESM-2 650 M, ESMC 300 M, and ProSST, and compute the
  Spearman correlations yourself. The relative rankings tend to match
  the leaderboard headline numbers, and reading the per-dataset spread
  is the fastest way to build intuition for which models excel where.
- Replace ESM-2 in module 18 (ESMFold) or module 22's evotuning step
  with ESMC 300 M and re-run. Most code paths transfer cleanly —
  EvolutionaryScale's API mirrors HuggingFace conventions.
- Read the Rogozhnikov post in full and try to articulate, in one
  paragraph, why a 110 M ProSST beats a 15 B ESM-2 at variant-effect
  prediction. The exercise sharpens intuition for the modality
  argument.
