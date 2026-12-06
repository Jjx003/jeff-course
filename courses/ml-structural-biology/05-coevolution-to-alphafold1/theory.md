## Effective sequence count, precisely

$N_{\text{eff}}$ appears in every MSA-based paper and is worth defining, because
the raw sequence count is nearly meaningless — an alignment of 10,000 sequences
that are all 95% identical to each other carries roughly the information of one.

> **Definition (effective sequence count):** Downweight each of the $N$
> aligned sequences $s_n$ by the size of its cluster at an identity threshold
> $\theta$ (commonly 0.8):
>
> $$N_{\text{eff}} = \sum_{n=1}^{N} \frac{1}{m_n}, \qquad m_n = \left|\{ n' : \mathrm{seqid}(s_n, s_{n'}) > \theta \}\right|$$
>
> where $m_n$ counts the sequences (including $s_n$ itself) more than
> $\theta$ identical to $s_n$.

A sequence with no close relatives contributes 1; a cluster of 50 near-identical
sequences contributes 1 in total. Papers also report $N_{\text{eff}}/\sqrt{L}$ or
$N_{\text{eff}}/L$ to make the number comparable across protein lengths.

Rough guide to what a given depth supports:

| $N_{\text{eff}}$ | Regime |
|---|---|
| $< 30$ | Essentially no coevolutionary signal; MSA-based methods fail |
| $30$–$100$ | Marginal; AlphaFold2 often still works, DCA does not |
| $100$–$1000$ | Good; accuracy rises steeply through this range |
| $> 1000$ | Saturated; extra sequences add little |

AlphaFold2's robustness at low depth relative to DCA is one of its
underappreciated results, and it is the correct baseline for judging the claim
that language models remove the MSA requirement (module 22): the comparison is
not "MSA versus no MSA" but "how much does each method degrade as $N_{\text{eff}}$
falls".

## Average product correction

A small but essential piece of DCA machinery, and a good example of the kind of
background correction that gets buried in supplementary methods.

Raw coupling scores $S_{ij}$ (typically the Frobenius norm of $J_{ij}$ after
zero-sum gauge fixing) carry a column-specific background: highly variable
columns produce large scores against everything, conserved columns produce small
scores against everything. The correction subtracts the outer product of row and
column means:

$$S_{ij}^{\text{APC}} = S_{ij} - \frac{S_{i\cdot} S_{\cdot j}}{S_{\cdot\cdot}}$$

where $S_{i\cdot}$ is the mean over $j$, and $S_{\cdot\cdot}$ the global mean.
This routinely improves contact precision by a large margin — often more than
the choice of DCA algorithm does. It is a useful reminder that a substantial
fraction of the gains in this literature came from noise-model corrections
rather than from the headline method.

## The distogram as a potential, in detail

AlphaFold1's conversion from probability to energy repays attention because the
same move — treat a learned distribution as an energy and optimise — recurs in
hallucination methods (module 16) and in guided sampling (module 20).

The network outputs $P_{ij}(d)$ over 64 bins. Setting
$V_{ij}(d) = -\log P_{ij}(d)$ directly leaves the generic prior over distances in
proteins in the potential — most residue pairs in any protein are far apart, so
$P_{ij}$ is dominated by that background. Senior et al. divide it out with a
**reference distribution** $P^{\text{ref}}(d)$, produced by a second network
trained on the same crops but *not conditioned on the sequence*, so it models
$P(d_{ij} \mid \text{length})$ alone:

$$V_{ij}(d) = -\log \frac{P_{ij}(d)}{P^{\text{ref}}(d)}$$

which is a log-odds — how much more likely is this distance for *this* pair than
for a generic pair. This is the same normalisation idea as pointwise mutual
information, and the same idea that makes a Potts model's couplings meaningful.

The full potential added:

- a torsion term from a predicted distribution over $(\phi, \psi)$, expressed via
  a von Mises basis so it is smooth on the torus;
- a steric/excluded-volume term, since the learned potential has no notion of
  atoms overlapping;
- gradient descent over torsions from many random initialisations, keeping the
  best-scoring result, followed by Rosetta relaxation for physical plausibility.

One honest qualification about how much of this machinery mattered. The paper's
own ablations report that removing the torsion potential, the reference
correction, or the smoothed steric term each degraded accuracy only slightly. The
distogram itself is what carries the result.

**Key idea:** Keep the reference correction in your mental model because the
*idea* — divide out the background before treating a probability as an energy —
recurs everywhere, not because dropping it broke AlphaFold1.

Note the shape of the failure this design allows: because the distogram is fixed
before optimisation, a confidently wrong prediction cannot be revised. AlphaFold2
fixes this with recycling — the structure module's output feeds back into the
Evoformer, so the pair representation *can* be revised in light of a partial
structure.

## Why crops of the pair map work

AlphaFold1 trained on $64 \times 64$ crops of the $L \times L$ distogram, and
AlphaFold2 trains on crops too (256 residues). This is not merely a memory
convenience; it has consequences worth understanding.

Cropping means the network never sees a whole protein during training, which
forces it to make each prediction from local context and imposes an implicit
translation invariance along the sequence. It also lets the same network handle
any length at inference, since the architecture is fully convolutional (AF1) or
attention-based with relative position encoding (AF2).

The cost is that genuinely global constraints — total volume, overall
compactness, the fact that a domain must close on itself — are never directly
supervised. Some of the characteristic failure modes of predicted structures,
such as domains predicted correctly but arranged wrongly relative to each other,
trace to this. AlphaFold2's PAE output (module 6) exists precisely to expose
inter-domain uncertainty that the per-residue confidence hides.

## Timeline worth having in your head

| Year | Development |
|---|---|
| 1994 | CASP begins |
| 2011–12 | EVfold and mfDCA show DCA contacts can fold small proteins |
| 2013 | plmDCA and GREMLIN improve fitting by pseudo-likelihood |
| 2014 | CCMpred makes pseudo-likelihood DCA fast on a GPU |
| 2016 | CASP12: RaptorX-Contact wins the contact category with deep residual networks over the pair map (published 2017) |
| 2018 | CASP13: AlphaFold1 wins with distograms plus gradient descent |
| 2019 | trRosetta adds orientations; NEMO explores differentiable simulation |
| 2020 | CASP14: AlphaFold2 reaches median GDT_TS around 92 |
| 2021 | AlphaFold2 and RoseTTAFold released open source; AlphaFold DB launched |
| 2022 | ESMFold: MSA-free prediction at scale |
| 2024 | AlphaFold3: all-atom cofolding with a diffusion decoder |

The gap between 2018 and 2020 is the interesting one. Two years separate
"learned potential plus optimiser" from "end-to-end coordinates", and almost
nothing in AlphaFold1 survived into AlphaFold2 except the pair representation
and the use of MSAs. That is unusual, and it is why the ablation table in the
AlphaFold2 supplement is the most-read table in the field.
