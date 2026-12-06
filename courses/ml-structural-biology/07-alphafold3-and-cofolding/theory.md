## Tokenization in an all-atom model

AF3's tokenization scheme is the mechanism that makes "all-atom" tractable, and
it is a nice piece of design.

The rule: a **standard amino acid or nucleotide is one token**; anything else —
a ligand, a modified residue, an ion — is **one token per atom**. So a
300-residue protein bound to a 30-atom ligand with two zinc ions produces
$300 + 30 + 2 = 332$ tokens, not 2,400.

Each token carries an associated set of atoms, and the model maintains both a
token-level representation (where the expensive $O(n^3)$ pair operations run) and
an atom-level representation (where the diffusion decoder operates). Transitions
between the two levels happen through cross-attention modules that aggregate
atoms into tokens and broadcast tokens back to atoms.

Why this matters: the pair representation is $n_{\text{tokens}}^2$, and the
triangle updates are $n_{\text{tokens}}^3$. Tokenizing at the residue level for
polymers keeps the cubic term at protein scale rather than atom scale — a factor
of roughly $8^3 = 512$ saving for a typical protein. The atom-level detail that
matters is pushed into the decoder, where cost is linear-ish in atom count.

This is the same hierarchical trick as byte-level tokenization in language
models: expensive global computation on a coarse sequence, cheap fine-grained
computation at the edges.

## What "augmentation instead of equivariance" costs

The AF3 decoder achieves approximate rotational invariance by training on random
rotations rather than by construction. Two consequences that a seminar should
notice.

**Pitfall:** Approximate is not exact. An equivariant network gives identical
predictions for a rotated input, to floating-point precision. An
augmentation-trained network gives *similar* predictions. The residual variation is small but nonzero,
and it means the model's output depends slightly on the arbitrary frame in which
you supply the input. For most applications this is irrelevant. For anything
where you compare two predictions quantitatively — a design loop scoring
candidates, for instance — it is a source of noise worth knowing about.

**It costs data and compute.** Learning a symmetry that could have been assumed
consumes capacity. The trade paid off here because AF3 has vastly more training
signal per decoder parameter than AF2's structure module did — the diffusion
objective supervises at every noise level, effectively multiplying the dataset.
That is the actual reason the trade worked, and it is what you should check
before generalising the lesson to a smaller-data setting.

There is a third, quieter point. AF3 augments not just at the data level but
*within* the diffusion process, re-randomising the frame at each step. This is a
form of test-time averaging over orientations, which recovers approximate
invariance at inference as well as training.

## Diffusion in this specific setting

Module 12 covers diffusion properly. The AF3-specific details worth carrying
forward:

- The noise schedule operates on **Cartesian atom coordinates**, with the
  structure centred and scaled. Because proteins have a characteristic size, the
  noise scale can be set in absolute Ångströms rather than in normalised units.
- The decoder runs **200** denoising steps at inference — the supplement's
  schedule steps $t$ uniformly over $[0, 1]$ with step size $1/200$. Hundreds,
  not the thousands used in unconditional image diffusion, and the reason it can
  be that few is that the conditioning from the trunk is extremely strong: this
  is conditional generation with a nearly determined answer, not open-ended
  sampling. Do not confuse this with the ~20-step **mini-rollout** used *during
  training* to produce structures for the confidence heads, which the supplement
  explicitly describes as using a larger step size than normal. Twenty is a
  training-time shortcut; two hundred is what inference costs.
- The diffusion loss is a weighted mean-squared error on the denoised
  coordinates, aligned to the ground truth. This replaces FAPE entirely. Note
  that a coordinate MSE after alignment is exactly the kind of loss that
  AlphaFold2's designers avoided because it is dominated by global error — the
  difference is that the diffusion setting supervises at every noise level, so
  the near-clean levels provide the local signal FAPE was designed to give.

## Multimer, and the entity problem

Before AF3, complex prediction was handled by **AlphaFold-Multimer** (Evans et
al. 2022): AlphaFold2 retrained on complexes, with chains concatenated and a
relative position encoding modified to distinguish within-chain from
between-chain pairs. The MSA construction changes too — for a heteromer you need
*paired* MSAs, where homologs of chain A and chain B from the same organism are
aligned as a unit, so that inter-chain coevolutionary signal survives.

MSA pairing is a surprisingly deep problem. For bacterial genomes, operon
structure gives a good pairing heuristic. For eukaryotes with paralogs, deciding
which copy of chain A corresponds to which copy of chain B is genuinely
ambiguous, and errors inject noise into exactly the inter-chain pairs you care
about. Much of the observed difficulty of eukaryotic complex prediction traces
here rather than to the architecture.

AF3 inherits this. Its stronger single-representation handling helps, but the
fundamental information problem — inter-chain coevolution requires correct
pairing — does not go away.

## Reading the AF3 results tables critically

A checklist for this paper, most of which transfers to any cofolding paper:

1. **What is the test set's relationship to training?** AF3 uses a cutoff date
   and additional filtering. Ask whether homologs of test complexes appear in
   training, not merely whether the exact complex does.
2. **How many samples per target, and how were they ranked?** If accuracy is
   reported as best-of-N or as top-1-after-confidence-ranking, those are very
   different claims. AF3's antibody results are explicitly sample-count-dependent.
3. **What is the baseline's budget?** Comparisons against docking programs should
   give the docking program a comparable amount of sampling and, ideally, the
   same knowledge of the binding site.
4. **Is the metric the one the application needs?** Pose RMSD under 2 Å is the
   docking community's convention; it is not affinity, and pose accuracy does
   not imply the model can rank binders (module 26).
5. **What fraction of predictions are chemically valid?** For a generative
   all-atom decoder this is a real question, not a formality.

## Where cofolding leaves the field

The strategic picture after AF3 is worth stating, since several later modules
assume it.

A single class of model now takes an arbitrary set of molecular entities and
produces a joint structure. That model is generative, so it can be sampled, and
because it is a denoiser it can be **guided** — you can steer sampling with an
external signal at inference time without retraining. This last property is what
CryoBoltz (module 20) exploits with density maps, what classifier guidance does
in image diffusion, and what makes the cofolding model a general-purpose
substrate rather than a fixed predictor.

The remaining structural gaps are the ones the rest of this track addresses:
these models still produce *a* structure rather than a Boltzmann-weighted
ensemble (module 25), still inherit the PDB's biases (module 3), still have
confidence heads calibrated on natural rather than designed molecules
(module 16), and still leave the question of what they have actually learned
largely unexamined (module 23).
