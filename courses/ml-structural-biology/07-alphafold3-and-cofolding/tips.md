# Study guide

## The argument to be able to run both ways

The AF2 → AF3 transition is the seminar's best case study in inductive bias, and
you should be able to argue either side convincingly.

*For the bitter lesson:* a hand-built equivariant decoder with frames, IPA and a
custom loss was replaced by a generic diffusion model plus rotation augmentation,
and accuracy improved while generality improved enormously. The prior was
compensating for a data shortage that no longer existed.

*Against the simple version:* the triangle updates stayed, at cubic cost. The
pair representation stayed. The tokenization scheme is a hand-designed hierarchy.
What was dropped was the prior in the *decoder*, which is the component with the
most supervision per parameter. The lesson is about where priors pay, not that
they do not.

Write both in three sentences each. If you can only write one, you are not ready
to discuss the paper.

## Retrieval prompts

- Why can a frame-based representation not express a small-molecule ligand?
- What survived from the Evoformer into the Pairformer, and what was cut?
- How does AF3 achieve rotational invariance without an equivariant
  architecture?
- What is the hallucination problem in disordered regions, why is it specific to
  generative decoders, and what is cross-distillation?
- How does AF3 tokenize a protein–ligand complex, and why does that keep the
  cubic term manageable?
- What is ipTM and what is it used for?

## Common traps

- **"AlphaFold3 proved inductive bias doesn't work."** It kept the most expensive
  prior in the model. The claim needs to be about the decoder specifically.
- **Reading "beats docking" as method-level superiority.** It is a statement
  about a particular benchmark whose difficulty is contested (module 26).
- **Assuming a generative decoder's sample spread is a conformational ensemble.**
  It is not calibrated to Boltzmann weights and was not trained to be.
- **Treating low confidence as disorder in AF3 the way you would in AF2.** The
  generative decoder changed that relationship, and cross-distillation patched
  the appearance rather than the underlying behaviour.
- **Ignoring MSA pairing when thinking about complex prediction.** For
  heteromers, pairing quality often matters more than architecture.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Pairformer blocks | 48 |
| MSA module blocks | 4, front-end only |
| Tokenization | 1 token per standard residue/nucleotide, 1 per non-standard atom |
| Diffusion steps at inference | 200 (the ~20-step rollout is training-time only) |
| ipTM triage convention | $>0.8$ confident interface, $<0.6$ unreliable |
| AF3 availability | code released Nov 2024 (CC BY-NC-SA 4.0); weights on request, non-commercial organisations only |
| AF3-class alternatives (late 2026) | Boltz-1/Boltz-2 (MIT licence), Chai-1 (Apache 2.0), Protenix v1 (Apache 2.0), OpenFold3 (Apache 2.0) |

## Productive extension

Take one complex from a recent paper and predict it with an open AF3-class model
using 5 samples and again with 100 samples, ranking by ipTM. Compare best-of-N
against top-1. The gap you measure is the same quantity that makes AF3's
antibody results sample-dependent, and having measured it yourself is worth more
than reading about it. It also gives you a concrete sense of how much of
"cofolding works" is generation and how much is ranking.
