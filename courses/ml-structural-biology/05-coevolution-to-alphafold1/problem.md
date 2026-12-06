# The signal that made learned prediction possible

Between 2011 and 2020, structure prediction was reorganised around a single
observation: **evolution records contacts**. If two residues touch in the folded
protein, a mutation at one that destabilises the interaction creates selective
pressure for a compensating mutation at the other. Over hundreds of millions of
years and thousands of homologous sequences, that leaves a statistical
fingerprint — pairs of alignment columns that covary.

Assemble enough homologs into a multiple sequence alignment, find the covarying
column pairs, and you have a noisy contact map. Get a contact map and the
structure prediction problem becomes something like distance geometry, which is
tractable.

![Diagram showing homologous sequences aligned into columns, covariation between two columns, the resulting contact map, and the folded structure that explains it](/courses/ml-structural-biology/05-coevolution-contacts.svg)

*The chain of inference the pre-AlphaFold2 field was built on. Each step is
lossy, and each step is where a method could improve.*

Everything in this module is about the two hard parts of that chain: separating
direct couplings from indirect ones, and turning a noisy contact or distance
prediction into coordinates.

## Learning objectives

By the end of this module you should be able to:

- explain why raw mutual information between MSA columns is a poor contact
  predictor, and what direct-coupling analysis does about it;
- describe how AlphaFold1 (Senior et al. 2020) turned a distance distribution
  into a differentiable folding potential;
- explain what trRosetta added by predicting orientations as well as distances;
- state what the differentiable simulator (Ingraham et al. 2019) was trying to
  do and why it is a road the field did not take;
- name the specific failure of this generation that AlphaFold2 addressed.

## Direct versus indirect coupling

Start with the naive approach. For alignment columns $i$ and $j$, compute mutual
information between the amino-acid distributions:

$$\mathrm{MI}(i,j) = \sum_{a,b} f_{ij}(a,b) \log \frac{f_{ij}(a,b)}{f_i(a) f_j(b)}$$

where $f_i(a)$ is the frequency of amino acid $a$ in column $i$ and $f_{ij}(a,b)$
the joint frequency. High MI means the columns covary.

This works badly, for a reason that is structural rather than statistical.
Suppose residue $i$ contacts $k$, and $k$ contacts $j$, but $i$ and $j$ are far
apart. Coupling is transitive through $k$, so $i$ and $j$ will show substantial
mutual information anyway. In a protein with a well-connected core, this chaining
produces far more spurious high-MI pairs than true ones.

You can see both the problem and its cure in the smallest possible example:
three positions in a chain $i - k - j$, with real couplings only along the two
edges. Model each column as a standardised Gaussian variable — a continuous
stand-in for amino-acid identity — so everything is computable by hand.

> **Derivation (indirect correlation, and how a global model removes it):** Let
> the two true contacts each have correlation $\rho_{ik} = \rho_{kj} = 0.6$, and
> let $i$ and $j$ interact only through $k$. Then $i$ and $j$ inherit a
> correlation $\rho_{ij} = \rho_{ik}\rho_{kj} = 0.36$. For Gaussian variables
> $\mathrm{MI} = -\tfrac12\ln(1-\rho^2)$, so
>
> $$\mathrm{MI}_{ik} = -\tfrac12\ln(0.64) = 0.22\ \text{nats}, \qquad \mathrm{MI}_{ij} = -\tfrac12\ln(1-0.1296) = 0.07\ \text{nats}.$$
>
> The non-contact scores a third of a true contact. With a dozen such paths
> through a protein core, spurious pairs outrank real ones.
>
> Now fit a *joint* model instead. For a Gaussian the analogue of the Potts
> couplings is the inverse covariance (precision) matrix, and inverting
>
> $$C = \begin{pmatrix} 1 & 0.6 & 0.36 \\ 0.6 & 1 & 0.6 \\ 0.36 & 0.6 & 1 \end{pmatrix} \quad\text{gives}\quad C^{-1} = \begin{pmatrix} 1.5625 & -0.9375 & 0 \\ -0.9375 & 2.125 & -0.9375 \\ 0 & -0.9375 & 1.5625 \end{pmatrix}.$$
>
> The $(i,j)$ entry is exactly zero: once $k$ is accounted for, $i$ and $j$ carry
> no information about each other. Mean-field DCA does precisely this — it
> estimates $J_{ij} \approx -(C^{-1})_{ij}$ from the alignment's covariance
> matrix — which is why it separates direct from indirect coupling and raw MI
> cannot.

**Direct-coupling analysis (DCA)** solves this with a global statistical model
instead of pairwise statistics. Fit a Potts model — a Markov random field over
the sequence:

$$P(\mathbf{a}) = \frac{1}{Z}\exp\left(\sum_i h_i(a_i) + \sum_{i<j} J_{ij}(a_i, a_j)\right)$$

with single-site fields $h_i$ and pairwise couplings $J_{ij}$, fitted so that the
model's marginals match the observed MSA frequencies. Because the model explains
*all* the covariation jointly, indirect correlation gets accounted for by the
chain of direct couplings that produces it, and the fitted $J_{ij}$ for a
non-contacting pair goes toward zero.

Fitting is intractable exactly ($Z$ is a sum over $20^L$ sequences), so the
methods that mattered used approximations: mean-field inversion of the
covariance matrix (mfDCA, EVfold), pseudo-likelihood maximisation (plmDCA,
GREMLIN, CCMpred). Scores are then summarised per pair with a Frobenius norm of
$J_{ij}$ plus average-product correction to remove per-column background.

The result was a genuine breakthrough around 2011–2012: for proteins with deep
alignments, DCA contact maps were good enough to fold small proteins. The
qualifier matters. DCA needs roughly

$$N_{\text{eff}} \gtrsim 5L$$

sequences to work well — a few thousand homologs for a typical domain. Proteins
with shallow alignments got nothing, and that limitation defined the field's
difficulty distribution until protein language models (module 22) attacked it
from a different direction.

**Pitfall:** Confusing the two sequence counts. In the primary literature the
$5L$ rule of thumb is usually quoted against the **raw** number of aligned
sequences, while $N_{\text{eff}}$
— the reweighted count, which downweights near-identical homologs by cluster size
— is strictly smaller, sometimes by an order of magnitude for a redundantly
sampled family. The two are routinely conflated, including in this track's drill,
where the arithmetic is what is being practised. When it matters, ask which count
a paper means: $5L$ raw sequences from a redundant family can be worth far less
than $5L$ effective ones.

It is worth seeing where that depth requirement comes from, because it is not a
tuning constant — it is parameter counting. Before opening the box, count the
Potts model's parameters for $q = 21$ states (20 amino acids plus a gap) and
compare them with the number of residues an alignment of $N$ sequences supplies.

> **Derivation (why the depth requirement grows with length):** Fields contribute
> $Lq$ parameters and couplings $\binom{L}{2}q^2$. At $L = 300$ that is
> $300 \times 21 = 6{,}300$ fields against $44{,}850 \times 441 \approx 2.0\times10^7$
> couplings. The alignment supplies $NL$ observed residues, so the ratio of
> parameters to observations is
>
> $$\frac{\binom{L}{2}q^2}{NL} = \frac{(L-1)\,q^2}{2N}.$$
>
> Keeping that ratio fixed as proteins get longer requires $N \propto L$: a
> depth requirement that scales linearly with length, which is the shape of the
> $5L$ rule. Even at $N = 5L = 1{,}500$ the ratio is $299 \times 441 / 3{,}000 \approx 44$
> parameters per observed residue, so DCA only works because it is heavily
> regularised and because almost all true couplings are near zero.

![Two log-scale plots: the number of Potts-model parameters against chain length, split into single-site fields and pairwise couplings; and the number of parameters per observed residue for several alignment depths, with a reference line at one parameter per observation](/courses/ml-structural-biology/05-dca-parameters.svg)

*A pairwise model over 21 states has $\binom{L}{2}q^2$ couplings, which is about
$2\times10^7$ parameters at $L=300$. The alignment has to pay for all of them.
Figure computed from the closed forms above; regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

The same threshold effect survived into AlphaFold2, which is the cleanest
published evidence that the MSA is where the structural information lives:

![Scatter plot of AlphaFold2 backbone accuracy, measured as lDDT-Cα, against median per-residue effective sequence number on a logarithmic axis, with separate smoothed curves for chains with high and low template coverage](/courses/ml-structural-biology/af2-fig5a-msa-depth.png)

*Accuracy against alignment depth, from Jumper et al. 2021, Figure 5a (CC BY 4.0).
Accuracy falls off sharply below roughly 30 effective sequences and gains little
above about 100 — a threshold, not a smooth trade-off. The two curves are
disjoint groups rather than a split: templates covering more than 60% of the
chain (n = 6,743) and less than 30% (n = 1,596), coverage measured at 30%
sequence identity. Leaving a gap between the groups is what makes the comparison
clean.*

## Supervised contact prediction

The next step was to stop treating DCA as the answer and treat it as a *feature*.
Train a supervised network on (MSA-derived features → known contact map) pairs
from the PDB. RaptorX-Contact (Wang, Xu and colleagues; CASP12 in 2016,
published 2017) and others used deep
residual convolutional networks over the $L \times L$ coupling map, which let the
network learn to denoise DCA output using the statistics of what real contact
maps look like — they are not arbitrary binary matrices, they contain helices as
near-diagonal bands, sheets as off-diagonal stripes, and so on.

This was the moment structure prediction became a supervised learning problem
with an image-shaped output, and it is worth pausing on how natural the
$L \times L$ pair tensor is. It is invariant to rigid motion, it is exactly where
distance information lives, and it makes a convolutional or attention-based
architecture applicable. Every model in this track from here on keeps a pair
representation.

## AlphaFold1: distances instead of contacts

Senior et al., *Improved protein structure prediction using potentials from deep
learning* (Nature 2020), reported the CASP13 system. Three changes mattered.

**1. Predict a distance distribution, not a binary contact.** For each residue
pair, the network outputs a distribution over 64 distance bins spanning roughly
2–22 Å — a "distogram". A binary contact at an 8 Å cutoff throws away almost
everything; a distribution retains both the estimate and its uncertainty, and the
latter turns out to matter for the optimisation that follows.

**2. Turn the distogram into a differentiable potential.** Take the negative log
of the predicted distance distribution for each pair, and you have a smooth
energy as a function of that distance:

$$V_{ij}(d) = -\log P_{ij}(d) + \text{reference correction}$$

Sum over pairs, add a torsion term from a separately predicted backbone-angle
distribution and a simple steric term, and you have a total potential
$V(\boldsymbol{\phi}, \boldsymbol{\psi})$ over backbone torsion angles.

**3. Minimise it with gradient descent.** Parameterise the structure by its
backbone torsions, compute coordinates by forward kinematics, evaluate the
potential, and backpropagate to the torsions. Repeat from many random restarts.
No fragment assembly, no Monte Carlo over discrete moves — just L-BFGS or
gradient descent on a learned smooth energy.

The architecture producing the distogram was a deep dilated residual
convolutional network — 220 blocks — over an $L \times L$ input built from MSA
features, and it was trained on cropped $64 \times 64$ regions of the pair map, a
detail that let it handle proteins of any length.

At CASP13 this was the top system by a clear margin, achieving high accuracy on
substantially more free-modelling targets than any competitor. The framing
"learned potential plus gradient descent" was, for about eighteen months, what
everybody thought the future looked like.

## trRosetta: orientations, not just distances

Yang et al. (PNAS 2020) made a small change with a large effect. A distance
between two residues does not determine their relative geometry — two side chains
6 Å apart can be arranged in many ways. trRosetta predicted, in addition to the
$C_\beta$–$C_\beta$ distance, three *types* of **inter-residue orientation**
angle describing how the two residues' local frames sit relative to each other: a
dihedral $\omega$, a dihedral $\theta$, and a planar angle $\varphi$.

Count the outputs rather than the types, because the asymmetry matters. $\omega$
is symmetric in $i$ and $j$, but $\theta$ and $\varphi$ are not — the angle from
residue $i$'s frame to residue $j$ is a different number from the angle back. So
trRosetta predicts **six** values per pair: $d$, $\omega$, $\theta_{12}$,
$\theta_{21}$, $\varphi_{12}$, $\varphi_{21}$. That asymmetry is the point. A
distance matrix is symmetric and therefore cannot say which way round a pair is
arranged; an asymmetric orientation prediction can.

These extra predictions constrain the fold much more tightly, and they went into
Rosetta's energy function as restraints. trRosetta was more accurate than
AlphaFold1 on many targets while being far smaller and faster.

**Key idea:** The representation of pairwise geometry is a design choice with
large consequences. Contacts → distances → distances plus
orientations was a steady increase in the information content of the pair
representation, and AlphaFold2's pair tensor is the continuation of that
trajectory — an unconstrained learned vector per pair instead of a hand-chosen
set of geometric quantities.

## The differentiable simulator: the road not taken

Ingraham, Riesselman, Sander and Marks, *Learning Protein Structure with a
Differentiable Simulator* (ICLR 2019), took a different approach that is worth
reading precisely because it did not win.

The idea: rather than predicting geometry and then optimising, make the *entire
folding simulation* differentiable and train end to end. The model — the Neural
Energy Modeling and Optimization (NEMO) framework — combines a learned energy
function with an unrolled Langevin dynamics sampler, so that a structure is
produced by simulating, and gradients flow back through the simulation into both
the energy function and the sampler's parameters. Training used a loss on the
resulting structures, letting the energy and the dynamics co-adapt.

Why it is interesting:

- It is the most direct attempt to answer folding question 2 (kinetics) with
  learning, not just question 3.
- It internalises the optimiser rather than treating it as a fixed post-process,
  which is conceptually cleaner than AlphaFold1's two-stage pipeline.
- It anticipates ideas that returned later — unrolled samplers, learned dynamics,
  and simulation-as-a-layer are now standard in diffusion models.

Why it did not become the mainline: unrolling a long simulation is expensive and
the gradients are badly behaved, accuracy at the time was well below
distogram-based methods, and the whole approach was overtaken within two years
by AlphaFold2's demonstration that you can get to coordinates without simulating
anything. Reading it in 2026 is a useful corrective to the sense that the field's
trajectory was obvious.

## What this generation could not do

By the end of CASP13 the recipe was clear and the limits were clear too.

| Limitation | Why it mattered |
|---|---|
| **Two-stage pipeline** | The network never saw the final structure; it optimised distogram likelihood, not accuracy. Errors in the distogram had no way to be corrected downstream. |
| **Hand-designed geometric targets** | Someone had to decide that distances plus three angles was the right description. Any information not in that list was discarded. |
| **MSA processed into summary statistics** | Covariance matrices and DCA scores are lossy summaries. The raw alignment contains more — which sequences are close relatives, which columns are gapped in which subfamilies — and all of it was thrown away before the network saw anything. |
| **Shallow-MSA collapse** | Below a few hundred effective sequences, accuracy fell off a cliff. |
| **No calibrated confidence** | You got a structure with no reliable per-residue statement about which parts to believe. |

AlphaFold2 addressed every one of these. It processed the raw MSA rather than
statistics of it, produced coordinates end to end with a loss on the final
structure, learned its own pair geometry rather than being told what to predict,
and emitted a per-residue confidence that turned out to be well calibrated
enough to be used as a filter in real pipelines. Module 6 takes it apart.

## Recap

- Coevolution between alignment columns encodes spatial contacts; mutual
  information conflates direct with indirect coupling, and direct-coupling
  analysis fits a global Potts model to separate them.
- DCA needs roughly $5L$ aligned sequences (a raw count, usually; fewer if
  measured as $N_{\text{eff}}$), which defined the field's difficulty
  distribution.
- Supervised networks over the $L \times L$ pair map turned contact prediction
  into an image-like learning problem, establishing the pair representation that
  every later model keeps.
- AlphaFold1 predicted a distance *distribution*, converted it to a smooth
  differentiable potential, and minimised over backbone torsions.
- trRosetta showed that adding inter-residue orientations to distances tightened
  the constraints substantially.
- The differentiable simulator attempted end-to-end learned folding dynamics; it
  was overtaken but anticipated ideas now central to generative modelling.
- The generation's limits — two-stage pipelines, hand-chosen geometry, summarised
  MSAs, shallow-alignment collapse, no confidence — are exactly AlphaFold2's
  contribution list.

Next: AlphaFold2 itself.
