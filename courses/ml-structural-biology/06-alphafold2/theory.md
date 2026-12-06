## Compute and memory, concretely

Numbers make the architecture's constraints legible. Take $L = 384$, $s = 512$
clustered MSA sequences, $c_m = 256$, $c_z = 128$, 48 blocks.

**Tensor sizes (bf16):**

| Tensor | Elements | Bytes |
|---|---|---|
| MSA $\mathbf{m}$ | $512 \times 384 \times 256 \approx 5.0\times10^7$ | ~100 MB |
| Pair $\mathbf{z}$ | $384^2 \times 128 \approx 1.9\times10^7$ | ~38 MB |
| Triangle intermediate | $384^3 \times c \approx 5.7\times10^7 c$ | large, transient |

**Per-block cost, dominant terms.** Counted in *multiply-adds*, which is the
natural unit here; double each figure for FLOPs under the usual convention that
one multiply-add is two floating-point operations. The drill in module 9 asks for
FLOPs and carries the factor of 2 explicitly, so keep track of which unit you are
quoting.

| Operation | Scaling | Multiply-adds at $L=384$, $s=512$ | As FLOPs |
|---|---|---|---|
| MSA row attention | $O(s L^2 c)$ | $\sim 1\times10^{10}$ | $\sim 2\times10^{10}$ |
| MSA column attention | $O(L s^2 c)$ | $\sim 1.3\times10^{10}$ | $\sim 2.5\times10^{10}$ |
| Outer product mean | $O(s L^2 c^2/\ldots)$ | $\sim 5\times10^{9}$ | $\sim 10^{10}$ |
| Triangle multiplicative | $O(L^3 c_z)$ | $\sim 7\times10^{9}$ | $\sim 1.5\times10^{10}$ |
| Triangle attention | $O(L^3 c_z)$ | $\sim 7\times10^{9}$ | $\sim 1.5\times10^{10}$ |

The $L^3$ terms are modest at 384 residues and brutal at 1500: cubic growth
means a fourfold increase in length is a 64-fold increase in that term. This is
why AlphaFold2 on long chains needs chunking, gradient checkpointing, and
sometimes fails outright on a consumer GPU, and it is the single number that
drives most engineering work in AF-class implementations.

Practical inference figures on an A100 for a 400-residue monomer, from community
benchmarks rather than the paper: order a minute or two of network time for the
default three recycles across five models, and often tens of minutes of MSA
search beforehand. Treat both as rules of thumb — they depend heavily on database
choice and hardware, and neither is a published figure. The ratio is the durable
part. **The database search usually dominates
wall-clock time.** This is a fact that gets lost in comparisons against MSA-free
methods, where the speed claim is largely about the search, not the network.

## Frames, and why they are the right state

The choice to make each residue a rigid frame rather than a set of coordinates is
worth dwelling on, because it recurs in RFdiffusion, FrameDiff, FoldFlow, and
most SE(3) generative work.

A protein backbone has near-rigid local geometry: the $N$–$C_\alpha$–$C$ bond
lengths and angles barely vary, and the peptide bond is planar. The only real
degrees of freedom are the $\phi$, $\psi$ torsions between residues. So a
residue's backbone is fully specified by a position and an orientation — an
element of SE(3) — plus fixed internal geometry.

This gives three benefits:

1. **Correct dimensionality.** $6L$ parameters instead of $3 \times 4L$ for
   backbone atoms, with the chemistry that would otherwise have to be learned
   built in.
2. **Bond geometry is exact by construction.** No possibility of predicting a
   1.7 Å peptide bond.
3. **A natural place to attach side chains.** Side-chain conformation becomes up
   to four torsion angles $\chi_1..\chi_4$ per residue, predicted in the local
   frame, rather than free-floating atom positions.

The cost is that the representation assumes ideal local geometry, so genuinely
strained conformations cannot be expressed. This is almost always the right
trade for proteins, and almost always the wrong trade for ligands — which is one
of the reasons AlphaFold3 had to move to an all-atom representation (module 7).

## The auxiliary losses

FAPE is the headline loss but not the only one. The full objective is

$$\mathcal{L} = 0.5\,\mathcal{L}_{\text{FAPE}} + 0.5\,\mathcal{L}_{\text{aux}} + 0.3\,\mathcal{L}_{\text{dist}} + 2.0\,\mathcal{L}_{\text{msa}} + 0.01\,\mathcal{L}_{\text{conf}} + \ldots$$

with roughly these roles:

- $\mathcal{L}_{\text{aux}}$: FAPE plus torsion loss applied to *every*
  intermediate structure-module iteration, not just the last. Deep supervision;
  it stabilises the 8-layer recurrent decoder.
- $\mathcal{L}_{\text{dist}}$: a distogram cross-entropy head on the pair
  representation. This is AlphaFold1's objective, retained as an auxiliary task;
  the ablation shows removing it costs only a little ("surprisingly small", in
  the authors' words) — a superseded method surviving as a mild regulariser.
- $\mathcal{L}_{\text{msa}}$: BERT-style masked prediction over the input MSA.
  Note the weight of 2.0, the largest in the list. AlphaFold2 is, in part, a
  masked language model over alignments — a bridge to module 22.
- $\mathcal{L}_{\text{conf}}$: the pLDDT prediction head, trained to predict the
  model's own lDDT. Deliberately down-weighted so the confidence head does not
  influence the structure.
- Additional terms for structural violations (bond lengths, clashes) and for
  experimentally resolved atoms.

Two structural notes. First, **the confidence head is trained on the model's own
errors**, which is why pLDDT is calibrated for AF2's own failure modes and not
transferable as a general structure-quality metric. Second, the violation loss
exists because FAPE alone does not forbid atoms overlapping — a learned
coordinate loss has no notion of excluded volume.

## Chirality and why the loss must see it

A subtle point that catches people designing their own losses.

Suppose your loss is a function only of pairwise distances — a distogram loss, or
a distance-based RMSD variant. Reflect the entire structure through a plane.
Every pairwise distance is unchanged. The loss is identical. So a
distance-only objective cannot distinguish a protein from its mirror image, and
mirror-image proteins have left-handed $\alpha$-helices, which do not exist.

FAPE avoids this because it evaluates atoms in *oriented* frames: reflection
flips the handedness of each frame, and the local coordinates change. Similarly,
IPA's geometric term is invariant to rotation and translation but not to
reflection, which is exactly the right symmetry group.

If you take one transferable lesson from AlphaFold2's design, this is a good
candidate.

**Key idea:** Match the invariance group of your loss and architecture to the
symmetry group of the physical problem, and no larger. Over-invariance loses
real information.

## MSA subsampling as an accidental ensemble tool

AlphaFold2 subsamples the MSA down to a working set. Del Alamo, Sala, Mchaourab
and Meiler (eLife 2022) and others noticed that if you subsample *aggressively*
— to 16 or 32 sequences instead of 512 — and run many times with different random
subsets, the predictions vary, and the variation is not random noise: for
proteins with known alternative conformations, such as transporters that alternate
between inward- and outward-facing states, the different subsamples produce
different states.

The interpretation is that a deep MSA contains signal for multiple conformations
at once, and the full alignment averages them into the dominant one. Subsampling
breaks the average.

This matters for three later modules. It is the heuristic that AlphaFlow
(module 13) was built to replace with something principled. It is the baseline
that ensemble-generation methods must beat. And it is the mechanism CryoBoltz
(module 20) improves on by using experimental density instead of random
subsampling to select the state.

## What AlphaFold2 does not do

Worth listing explicitly, since seminar discussion tends to converge here:

- **It does not predict the effect of mutations on structure reliably.** A point
  mutation usually changes the MSA negligibly, so the prediction barely moves,
  even when the mutation is known to be destabilising.
- **It does not model ligands, ions, cofactors, or post-translational
  modifications.** The 2021 model predicts apo protein only. AlphaFold3 fixes
  this.
- **It does not give a Boltzmann ensemble.** One structure per run, no weights,
  and the sampling variation across seeds is not a calibrated posterior.
- **It does not reliably predict complexes out of the box.** AlphaFold-Multimer
  (2022) retrained for that setting; the original model was single-chain.
- **It does not extrapolate to designed sequences confidently.** De novo designed
  proteins have no MSA, so the single-sequence failure mode applies — which is
  precisely why hallucination-based design methods (module 16) exploiting AF2's
  confidence are both possible and treacherous.
