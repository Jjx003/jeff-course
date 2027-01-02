Earlier you compared model confidence on **one example**. What evidence would justify a claim about performance across many tasks? A **benchmark** is a common collection of test cases with a scoring rule. Two scores are comparable only if you know what each test counted.

One score you’ll see is **Spearman correlation**. It measures agreement in ranking. If three runners finish in the order you predicted, the rank correlation is +1, even if every time you predicted was wrong. Reversing the order gives −1. A correlation of 0.5 does **not** mean 50% of predictions were correct. Keep that distinction in mind when comparing studies.

## The scaling wall

Across several PLM families, **fitness-prediction performance plateaus around
1 B parameters and declines past about 5 B**. Sequence-only models trained with
the standard MLM objective on UniRef tend to *lose* downstream transferability
beyond a billion parameters — the very large ones start assigning near-uniform
likelihoods that stop tracking the fitness landscape at all.

That last observation now has a peer-reviewed anchor: *Understanding language
model scaling for protein fitness prediction*, **Nature Computational Science
(2026)**, which measures the decline directly on ProteinGym. A complementary
2025 study using yearly UniRef100 snapshots from 2011 to 2024 finds that *data*
scaling is non-monotonic too, with no clear saturation point, and that
unsupervised models have not consistently surpassed supervised baselines.

Two observations sharpen the picture:

- Methods combining MSA and structural information beat billion-parameter
  sequence-only PLMs on most ProteinGym splits.
- **Every model actually running production structure prediction and design is
  sub-billion-parameter.** AlphaFold2, AlphaFold3, Boltz-2 and ProteinMPNN are
  all under 1 B; ProteinMPNN is under 2 M.

**Pitfall (do not over-generalise this):** the wall is specific to *zero-shot
fitness and transfer*. It is not a claim that scaling protein language models
has stopped working in general. **ProGen3** (Profluent, 46 B sparse MoE) and
**xTrimoPGLM** (100 B, *Nature Methods* 2025) both argue scaling does pay — they
are measuring generation and understanding, which is a different task. The
honest summary is that extra *modalities* buy far more per parameter than extra
*parameters* do, on the benchmarks this module is about.

## ESM Cambrian (ESMC, December 2024)

EvolutionaryScale's response was **ESM Cambrian (ESMC)**, the
representation-focused sibling to ESM3 (module 15), in three sizes: **300 M**,
**600 M** and **6 B**.

The number worth memorising: **ESMC 300 M matches ESM-2 650 M**. Same
downstream quality at roughly half the parameters, faster inference, a cleaner
data and training recipe. The 600 M and 6 B push further and return much less
per parameter than the 300 M ↔ 650 M jump did — which is the scaling wall
showing up inside a single model family.

> **Warning (the licensing changed and the old pages are still live):**
> EvolutionaryScale was **acquired by Chan Zuckerberg Biohub in November 2025**.
> The whole ESM line is now **MIT-licensed**, commercial use included, and every
> size — **including the 6 B** — is open weights at
> [huggingface.co/biohub](https://huggingface.co/biohub) as `biohub/ESMC-300M`,
> `-600M` and `-6B`. **The Forge API has moved, not died**: it now lives at
> biohub.ai, `forge.evolutionaryscale.ai` redirects there, and the client
> classes still say "Forge". Since the weights are open, you no longer need it
> for ESM C at all.
>
> The trap: the Cambrian Non-Commercial and Cambrian Open licence pages remain
> online at evolutionaryscale.ai and still say non-commercial. They are
> superseded. Check the repository's `LICENSE.md`, not the policy pages. Biohub
> does now apply biosecurity guardrails that block sequences and keywords
> matching controlled pathogens and toxins.

So for new representation work in 2026, ESMC 300 M is the drop-in replacement
for ESM-2 650 M with no licensing reason to hesitate. ESM-2 remains a perfectly
good, well-understood baseline, and it is what this course's exercises use
because every module's numbers were checked against it.

## Structure-aware PLMs that lead ProteinGym

The top of the [ProteinGym](https://www.proteingym.org/) zero-shot DMS
substitution leaderboard is dominated by models that add structure or MSA
retrieval on top of a language model, not by the largest sequence-only PLMs.

The current leaders are **AIDO Protein-RAG (16 B)** and **VenusREM**, both at
average Spearman **0.518**, followed by **ProSST (K=2048)** at **0.507**.

**Key idea:** read that carefully, because it cuts both ways. The *modality*
argument holds — every model in the top ten uses structure or MSA retrieval.
The *size* argument is softer than this module's thesis suggests, since the
joint leader is a 16 B model. The defensible version: **extra modalities buy
far more per parameter than scale does.** Not: scale has stopped working.

- **ProSST** (~110 M) tokenises each residue's local structural
  neighbourhood into discrete **structure tokens**, then runs separate
  attention over sequence, structure and relative position, pretrained on
  roughly 19 M AlphaFold DB structures. Its quality *peaks* at 110 M and drops
  past it — the scaling wall again, at a different number. It is currently
  around rank 3, not the leader.
- **RSALOR** (ρ 0.465) deserves its own line, because its paper is titled
  *"Residue conservation and solvent accessibility are (almost) all you need"*
  and it beats most billion-parameter PLMs with no deep learning at the core.
  If this module has a single most deflating data point, it is that one.
- **SaProt** (650 M, ρ 0.457) is the Foldseek-3Di-token model this course's
  theory section once listed as a *future* direction. It already exists and is
  benchmarked.
- **S3F / S2F-MSA** (0.496 / 0.488), **Protriever** (0.479) and **ESCOTT**
  (0.476) fill out the structure- and retrieval-augmented middle.
- **SaESM-2** and **SaAMPLIFY** add structure to existing sequence PLMs by
  CLIP-style contrastive alignment against a structure GNN, plus an auxiliary
  structure-token head.
- **AMPLIFY** is sequence-only, trained on carefully curated **UniRef100**
  snapshots (2011–2024) plus OAS and SCOP. Its headline is the cleanest
  statement of this module's thesis available: **AMPLIFY 350 M outperforms
  ESM-2 15 B with 43× fewer parameters, 17× fewer training FLOPs and 24–29×
  higher inference throughput.**
- **VespaG** is a tiny projection on frozen ESM-2 embeddings trained to mimic
  MSA-based GEMME scores. It sits at rank 16 overall, ρ 0.458, and is the
  highest-placed **sequence-only** entry on the board — which tells you how far
  back sequence-only has fallen. It too peaks on the 650 M backbone.

**Pitfall:** ProteinGym is a live leaderboard and everything above is a
snapshot. Check the current
[summary CSV](https://github.com/OATML-Markslab/ProteinGym) before quoting any
of these numbers; the ordering changes, the conclusion so far has not.

## MSA-conditioned PLMs

A separate line of work brings the MSA back to the input side.

**PoET** recast MSA conditioning as in-context learning: instead of a dedicated
MSA axis, it feeds homologues to an autoregressive transformer as a
sequence-of-sequences. (It did not invent conditioning a transformer on an MSA
— **MSA Transformer**, Rao et al. 2021, did that, and this course cites it in
module 18. PoET's contribution is the autoregressive, retrieval-augmented
framing.)

**MSA Pairformer** is a **111 M-parameter** model that beats ESM-2 15 B on
unsupervised contact prediction by 6 points — with two orders of magnitude
fewer parameters — and beats MSA Transformer by 24 points at protein–protein
interfaces. Preprint August 2025, published in *Cell* July 2026.

**Profluent E1** caps at around 600 M and reports strong fitness numbers.

The trade-offs are real:

- You still need an MSA at inference time, which means database search
  and alignment overhead — exactly what ESMFold (module 18) was trying
  to avoid.
- Long, deep MSAs are quadratic in attention cost, so very large MSAs
  are expensive.
- The alignment is implicit (the model attends across the homologs
  freely) rather than explicit (like AlphaFold2's column attention),
  which is more flexible but harder to interpret.

In practice MSA-conditioned PLMs are excellent at zero-shot fitness
prediction when MSAs are available and unnecessary when they aren't.

## What this means for the course

```mermaid
flowchart TB
    seq["Sequence-only PLMs<br/>(ESM-2, ESMC)"]
    struc["Structure-aware PLMs<br/>(ProSST, SaESM-2, VespaG)"]
    msa["MSA-conditioned PLMs<br/>(PoET, MsaPairformer, E1)"]
    gen["Generation tasks<br/>(de novo design, sampling)"]
    rep["Representation / embeddings<br/>(predictors, retrieval)"]
    fit["Fitness prediction<br/>(zero-shot variant effects)"]
    seq --> rep
    seq --> gen
    struc --> fit
    struc --> rep
    msa --> fit
```

Modules 9-15 are still the right conceptual ladder for getting to grips
with PLMs: tokenisation, attention, masked language modelling,
embeddings, scale, multimodality. What has changed is the practical
default at each rung:

- For **embeddings and representations**, ESMC 300 M is the new ESM-2
  650 M.
- For **fitness prediction**, a structure-aware model like ProSST or an
  ESM-2-based VespaG beats any sequence-only billion-parameter PLM.
- For **generation**, sequence-only PLMs are still useful — that's
  ESM-2's remaining strength, since "fluency under the natural
  distribution" doesn't suffer from the scaling wall in the same way.
- For **multimodal conditioning**, ESM3 (module 15) is still the most
  capable open option, with the caveat that the 6 B size is gated.

Sequence-only billion-parameter models are a research dead-end for
transfer tasks. They remain a sensible base for de novo generation and
the well-trodden 8 M – 650 M region of ESM-2 is still where most
practical work lives.

## Recap

- **The scaling wall is real, and it is specific.** Sequence-only PLM
  performance on *fitness prediction* plateaus around 1 B and declines past
  5 B. Generation is a different story; ProGen3 and xTrimoPGLM are the
  counter-case.
- **ESMC 300 M ≈ ESM-2 650 M**, and as of November 2025 the whole ESM line is
  **MIT-licensed and open**, including the 6 B, at `huggingface.co/biohub`.
  The Forge API moved to biohub.ai, and open weights mean you rarely need it.
- **Structure- and retrieval-aware models lead ProteinGym.** AIDO Protein-RAG
  and VenusREM at 0.518, ProSST at 0.507. AMPLIFY 350 M outperforming ESM-2
  15 B is the single cleanest statement of the thesis; RSALOR reaching 0.465
  with almost no deep learning is the most deflating one.
- **MSA-conditioned PLMs** — PoET, MSA Pairformer, Profluent E1 — trade
  ESMFold's no-database-search advantage back for stronger fitness prediction.
- The course's framing in modules 9-15 still holds; only the choice of
  which checkpoint to actually run has changed.

The next module continues the 2024-2026 tour, this time on the
structure-prediction and protein-design side: AlphaFold3, Boltz-2,
LigandMPNN, RFdiffusion3, and an update on the Cradle pipeline from
module 26.
