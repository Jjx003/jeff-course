Everything so far has trained on one modality: letters. ESM-2 knows about
structure only as an accident of predicting letters well. This module is about
what happens when you stop making the model infer structure and function, and
simply show them to it.

**Definition:** a *modality* is a kind of data, with its own format. For an
abstract example, a weather record might have three modalities: a text
forecast, a temperature series, and a satellite image. Each describes the same
day in a different form. Here the modalities are the amino-acid letters
(sequence), the 3D shape (structure), and labels describing what the protein
does (function). A *multimodal* model takes several modalities as input and
can predict any of them.

## The von Neumann ceiling

In 1948 John von Neumann gave a series of lectures on self-replicating
machines. One of his core observations: any self-reproducing system
needs a **separate, generic instruction tape** that describes how the
machine should be built — what we'd today call DNA. Without that, the
machine has to *be* its own description, which is a contradiction.

Hayduk's framing of why pure-sequence PLMs hit a ceiling adapts this
argument to protein modelling:

> **DNA is the instruction tape, but the instructions are not
> universal.** They specify what amino acids to chain in what order;
> they say nothing directly about *what shape* or *what function* the
> protein should have. To learn function or shape from sequence alone,
> a model has to invert biology — recover the structure / function
> implied by the sequence — without ever being told what those things
> are.

ESM-2 (modules 11-14) is exactly this kind of model. Its training
data is sequence-only; everything it knows about structure and
function is implicit, downstream of the MLM objective. This works
remarkably well, but it's a **lossy compression** of biology:

- Two sequences with very different sequence patterns might fold to
  the same shape (homology beyond the twilight zone).
- Two sequences with very similar patterns might do completely
  different things in different organisms.
- Function annotations (active sites, post-translational modifications,
  ligand binding) are encoded in patterns the MLM objective only
  sometimes recovers.

The fix: train on **all three modalities at once** — sequence,
structure, and function — and let the model learn the joint
distribution.

## ESM3's idea, in one sentence

ESM3 is the flagship model from **EvolutionaryScale** — the company
Alex Rives and most of the rest of the original Meta FAIR protein
team founded after leaving Meta in 2023. Its central idea:

> **Tokenise structure and function into discrete sequences, stuff them
> through the same transformer that consumes amino-acid tokens, and
> apply a unified masked-language-model objective across all three
> modalities.**

```mermaid
flowchart TB
    seq["Amino-acid sequence<br/>(20 + special tokens)"] --> tok["Multimodal<br/>token stream"]
    struc["Structure<br/>discretised local geometry"] --> tok
    func["Function annotations<br/>InterPro / GO / SS labels"] --> tok
    tok --> esm3["ESM3<br/>masked transformer"]
    esm3 --> seq_out["Sequence<br/>completion"]
    esm3 --> struc_out["Structure<br/>completion"]
    esm3 --> func_out["Function<br/>completion"]
```

At inference, you can mask **any subset** of the three streams and
ask the model to fill in the rest. Concrete examples:

- Mask all of structure and function, give it the sequence → "predict
  what this protein looks like and does" (similar to ESMFold +
  function-prediction in one model).
- Mask all of sequence and function, give it a structure → "design a
  sequence that folds into this shape" (the *inverse folding*
  problem; module 23 covers a focused tool, ProteinMPNN, for this).
- Mask sequence and structure, give it function → "design a protein
  that does this thing" (the holy grail of de novo design).
- Mask **most** of all three → free-form generation.

## Tokenising structure

You can't feed raw 3D coordinates into a token-based transformer
directly. ESM3's solution: train a separate **VQ-VAE** (vector-quantised
variational autoencoder) on local 3D neighbourhoods of every residue.

For each residue $i$:

1. Collect the local geometric context — the relative positions of
   the nearest $k$ residues, their backbone angles, distances, etc.
2. Encode this into a continuous vector with a small encoder network.
3. Quantise the vector to the **nearest codebook entry** out of a
   discrete codebook of size 4096 (or so).
4. The codebook index becomes the **structure token** for residue $i$.

The result: a structure is now a sequence of integer tokens, exactly
the same shape as the amino-acid sequence. A 200-residue protein is
200 sequence tokens + 200 structure tokens. The transformer doesn't
know they're "different kinds of input" — it just sees a longer
sequence with a wider vocabulary.

The codebook is learned. As a hypothetical illustration (these entry numbers
and meanings are invented, not read off the real model), codebook entry 1742
might correspond to "residue is in an alpha-helix at position $i+4$ from the
start of the helix"; codebook entry 893 might be "residue is at a
beta-turn with $i+1$ pointing into the page". The model effectively
learns its own structural alphabet.

## The seven tracks, precisely

"Sequence, structure and function" is the headline, and it undersells the actual
design. ESM3 models **seven** tracks:

| Track | What it carries |
|---|---|
| Amino-acid sequence | the twenty letters, as usual |
| Structure tokens | VQ-VAE codes, above |
| Structure coordinates | the raw backbone, as a separate conditioning channel |
| SS8 secondary structure | eight-state DSSP assignment per residue |
| Quantised SASA | solvent-accessible surface area, discretised per residue |
| Function keyword tokens | a **hashed** vocabulary derived from InterPro free-text descriptions and their associated GO terms |
| InterPro annotations | binary residue-level flags |

**Pitfall:** the function channel is not a set of ontology vocabularies. There
is no separate GO-molecular-function vocabulary, no GO-biological-process
vocabulary, no EC-number vocabulary — and any source quoting term counts for
those ("~40,000 GO MF terms", "~6,000 EC entries") has invented them. What ESM3
actually does is hash InterPro descriptions and their GO terms into a keyword
vocabulary, which is a looser and more robust thing: it generalises across
phrasing rather than requiring an exact ontology match.

That distinction matters when you go to *use* the model. You prompt it with
function keywords, not with a controlled-vocabulary identifier, and what you get
back depends on how the keyword was distributed in the training text.

## The unified MLM objective

Training looks roughly like:

1. For every protein in the training set (UniRef + PDB + AFDB +
   InterPro), produce the three streams: sequence, structure, function.
2. **Randomly mask** a fraction of tokens *across all three streams*.
   The masking strategy varies the proportion: sometimes mostly
   sequence is masked, sometimes mostly structure, sometimes a
   roughly even mix.
3. Train the transformer to predict the masked tokens, with a
   per-token cross-entropy loss summed over all three modalities.

The model learns to reason across modalities. To predict a masked
amino-acid token, it can attend to *both* nearby amino-acid tokens
(sequence context) *and* the corresponding structure tokens
(structural context). Same in reverse for predicting structure tokens.

## The esmGFP case study

EvolutionaryScale's ESM3 paper showcased the model's design power
with **esmGFP**, a generated fluorescent protein.

The setup:

- **Function prompt:** "this is a green fluorescent protein with
  the standard chromophore at residues 65-67".
- **Structure prompt:** the canonical GFP $\beta$-barrel fold, given
  as structure tokens.
- **Sequence:** mostly masked.

The model fills in the sequence to satisfy both prompts.

The headline result: **esmGFP differs by 96 mutations over 229 residues — 58 %
identity — from tagRFP, the closest known fluorescent protein**, and it still
folds into the expected β-barrel and **fluoresces green in the lab**.

Two caveats that get dropped in the retelling and are worth holding on to.
First, tagRFP is an *engineered* variant of eqFP578, not a natural protein — so
"58 % identity to the nearest natural fluorescent protein" overstates it
slightly. Second, natural fluorescent proteins span an enormous identity range:
above 90 % within a clade, down to roughly 20 % across clades. The claim is not
that 58 % is unusually distant in absolute terms; it is that 58 % puts esmGFP
well outside the cluster it was prompted from.

Using GFPs' natural diversification rate as a clock, EvolutionaryScale estimate
that divergence at **roughly 500 million years** of natural evolution — hence
the paper's title.

**Pitfall:** keep three kinds of evidence apart. A *generated* sequence is a
model output — synthetic, a hypothesis. The claim that it folds and fluoresces
is *observed* evidence, reported by the authors for the designs they tested,
not something the model itself can establish. The "500 million years" figure is
neither: it is an *estimate* from an assumed evolutionary clock, so it inherits
that assumption's uncertainty. And one successful design is a single example,
not a measured success rate across many prompts.

![Green fluorescent protein beta barrel, PDB ID 1EMA](/courses/protein-folding/gfp-1ema.png)

*Natural GFP forms a beta barrel around its chromophore. ESM3's esmGFP result
is striking because the generated sequence keeps this family-level structural
solution while moving far from natural GFP sequences. Structure image from
PDBe/RCSB PDB, PDB ID `1EMA`.*

![Crystallized green fluorescent protein](https://upload.wikimedia.org/wikipedia/commons/b/bb/Crystalized_green_fluorescence_protein_%28GFP%29.jpg)

*Crystallized GFP glowing under light. Image from Wikimedia Commons,
Honestresearcher, CC BY-SA 4.0.*

In von Neumann's framing: the model has compressed enough of biology's
joint distribution to design a *new* member of an existing protein
family, even though the family is sparse in its training data.

## Why this is a big deal

Three downstream consequences:

1. **Lead optimisation gains a new substrate.** The Cradle pipeline
   from Magnus Ross's blog (module 26) currently uses sequence-only
   PLM fine-tuning. A multimodal model lets you condition on
   structural constraints (active-site geometry, binding-pocket shape)
   directly, instead of trying to bake them into the sequence-only
   objective.
2. **Function design becomes possible.** Pure-sequence PLMs are
   frustratingly bad at "give me a sequence that does X" because X
   isn't in the training data. ESM3 has a dedicated channel for
   function tokens, so generating *de novo* protein binders for a
   target — once you can express the target as a function token — is,
   in principle, a single inference call. What comes out is still a
   candidate: a model score is synthetic evidence, and whether a design
   actually works can only be settled by observation.
3. **Structure prediction has a co-equal partner.** ESMFold (module
   18) goes sequence → structure with a structure decoder bolted on
   top of ESM-2. ESM3 can go either direction at any depth.

## Limitations

ESM3 isn't magic. Some honest caveats:

- The structure tokenisation is **lossy**. A 4096-entry codebook
  can't capture every nuance of side-chain rotamer placement; the
  model emits a tokenised approximation that is then refined by a
  decoder. Coordinate accuracy is comparable to ESMFold but not
  better.
- The function vocabulary is **biased toward what's in InterPro and
  GO**. Anything experimentally novel — e.g. a recently-discovered
  enzyme family — can't be requested as a function token until the
  databases are updated and the model is retrained.
- Like ESM-2, ESM3's behaviour on rare protein families remains
  weaker than on well-sampled ones. The compressed-database analogy
  from module 10 still applies.
- esmGFP is a beautiful demo, but designing a *novel-function*
  protein (rather than a known-function variant) is much harder. The
  field is moving in that direction; we are not there yet.

## Sizes, weights and licences, as of 2026

ESM3 ships at **1.4 B, 7 B and 98 B** parameters. `esm3-sm-open-v1` is the full
1.4 B model — not a demo or a cut-down variant, which the documentation has
sometimes implied. The 7 B and 98 B have no public weights; they are reachable
only through Biohub's hosted API (see the warning below on where that API now
lives).

**ESM Cambrian (ESMC)**, released December 2024, is the representation-focused
sibling: three sizes at **300 M, 600 M and 6 B**, aimed at embeddings and
transfer rather than generation. ESMC 300 M matches ESM-2 650 M at half the
parameters, which makes it the sensible default for new representation work.
Reach for ESM3 when you genuinely need multimodal conditioning.

> **Warning (the licensing has changed, and the old pages are still up):**
> EvolutionaryScale was **acquired by Chan Zuckerberg Biohub in November 2025**.
> The entire ESM line is now **MIT-licensed**, commercial use included, and the
> weights live at [huggingface.co/biohub](https://huggingface.co/biohub) —
> including the 6 B ESMC, which is no longer gated. **The Forge API has moved**:
> `forge.evolutionaryscale.ai` now redirects to `biohub.ai`, and the client
> classes still carry "Forge" in their names. Old instructions pointing at the
> EvolutionaryScale endpoint for a non-commercial token are obsolete twice over
> — wrong host, and no non-commercial restriction to gate.
>
> The trap: the old Cambrian Non-Commercial and Cambrian Open licence pages are
> *still live* on evolutionaryscale.ai and still say non-commercial. They are
> superseded. Trust the repository's `LICENSE.md`, not the policy pages. Biohub
> does now apply biosecurity guardrails that block sequences and keywords
> matching controlled pathogens and toxins.

Module 28 covers the wider 2024–26 landscape.

## Recap

- **Pure-sequence PLMs hit a ceiling** because they have to recover
  structure and function as side-effects of the MLM loss.
- **ESM3 trains on three modalities at once** — sequence, structure,
  function — by tokenising all of them into the same transformer.
- **Structure is tokenised via a VQ-VAE** on local geometric
  neighbourhoods, producing a discrete structural alphabet.
- **Function is tokenised by lifting existing biological labels**
  (DSSP, InterPro, GO) into per-residue / per-protein vocabularies.
- **The unified MLM objective** lets the model condition on any
  subset of the three streams at inference time — sequence-to-structure,
  structure-to-sequence, function-conditioned generation.
- **esmGFP** demonstrates the regime: 96 mutations over 229 residues from
  tagRFP, the nearest known fluorescent protein — 58 % identity, an estimated
  500 million years of natural evolutionary distance — and the authors report
  that it still folds and fluoresces when tested. One reported success is an
  existence proof, not a success rate.

This is the end of Part 3 (protein language models). In the next two
modules we go deep on the AlphaFold2 architecture — the precursor
model that ESM3 partly mimics, with explicit MSA inputs and the
Evoformer block. Module 16 covers row-column attention; module 17
covers the outer-product-mean operation that bridges sequence space
to pair space.
