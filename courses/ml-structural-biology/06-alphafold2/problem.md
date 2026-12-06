# AlphaFold2

At CASP14 in late 2020, AlphaFold2 reached a median GDT_TS of about 92 across
all domains — a score in the range where the prediction disagrees with the
experimental structure by about as much as two independent experimental
determinations of the same protein disagree with each other. The margin over the
field is best quoted with the numbers CASP itself reported: a summed z-score of
244.0 against 90.8 for the next group, a median backbone accuracy of 0.96 Å
against 2.8 Å, and — on the eight hardest free-modelling targets — a median
GDT_TS of 88.5 against 66. In a field where CASP progress had been measured in
single points per biennium, this was a discontinuity.

This module reads the paper as a seminar would: what each component does, what
the ablations say about which components mattered, and what the design implies.

![Block diagram of AlphaFold2 showing inputs, the Evoformer stack with MSA and pair representations, the structure module with invariant point attention, recycling, and the confidence heads](/courses/ml-structural-biology/06-alphafold2-architecture.svg)

*Two representations, coupled in both directions, feeding a geometric decoder,
with the whole thing recycled three times for four passes in total. Nothing here
is a post-process — the loss is on the final coordinates.*

Compare that schematic with the paper's own, which is worth studying because the
arrows carry information the prose does not:

![AlphaFold2 model architecture from the paper: input sequence feeding genetic and structure database searches, producing an MSA representation and a pair representation, both passed through the Evoformer, then the structure module, with a recycling path returning the outputs to the inputs](/courses/ml-structural-biology/af2-fig1e-architecture.png)

*Jumper et al. 2021, Figure 1e (CC BY 4.0). Note what the recycling arrow feeds
back — not just the structure, but both representations — and that the
"single representation" handed to the structure module comes from the first row
of the MSA representation, through a learned linear projection to 384 channels
rather than as a straight copy. The figure highlights that row, which is the
detail the caption is reading off.*

## Learning objectives

By the end of this module you should be able to:

- describe the MSA and pair representations and the four operations that couple
  them;
- explain the triangle updates as a geometric prior and say what constraint they
  encode;
- describe invariant point attention and why frames rather than coordinates are
  the right decoder state;
- write down the FAPE loss and explain what each of its properties buys;
- explain recycling and self-distillation and quantify what the ablations say
  they contributed;
- interpret pLDDT and PAE correctly, including what each cannot tell you.

## Inputs

Three things go in:

1. The **query sequence**, length $L$.
2. A **multiple sequence alignment**, built by searching genetic databases
   (UniRef90, BFD, MGnify) with JackHMMER and HHblits. AlphaFold2 subsamples to
   a working set of a few hundred to 512 sequences, with a "cluster" and "extra"
   split for efficiency.
3. **Templates**, optionally — up to four structures of detectable homologs, fed
   in as pair features.

The MSA is fed in *raw*, as a categorical tensor of residues, not as covariance
statistics. This is the first departure from the previous generation and it is
significant: the network is free to learn whatever summary of the alignment is
useful, including which sequences are near relatives, where subfamily-specific
gaps sit, and how conservation varies along the chain.

## The two representations

| Tensor | Shape | Meaning |
|---|---|---|
| MSA representation $\mathbf{m}$ | $(s, L, c_m = 256)$ | one feature vector per (sequence, residue) |
| Pair representation $\mathbf{z}$ | $(L, L, c_z = 128)$ | one feature vector per residue pair |

Here $s$ is the number of MSA sequences in the working set and $L$ the chain
length.

**Key idea:** The pair representation is the load-bearing object. It is where
geometry lives: by the end of the Evoformer it encodes, implicitly, the
distances and relative orientations of every residue pair.

It is also the direct descendant of the
distogram and the DCA coupling matrix from module 5 — the same $L \times L$ shape,
but with a learned 128-dimensional vector per entry instead of a hand-chosen
scalar or distance histogram.

## The Evoformer block

48 blocks, each running four kinds of operation.

**1. MSA row attention, biased by the pair representation.** Within each aligned
sequence, every position attends to every other. The attention logits receive an
additive bias $b_{ij} = \mathbf{w}^\top \mathbf{z}_{ij}$ derived from the pair
representation. This is the pair → MSA channel: "the geometry says $i$ and $j$
are close, so let them exchange information."

**2. MSA column attention.** Down each alignment column, across sequences. This
is where evolutionary relatedness is processed — which sequences are similar to
which, which are outliers.

**3. Outer product mean.** The MSA → pair channel. For each pair of columns
$(i,j)$, project each sequence's features at $i$ and at $j$ to a small dimension,
take the outer product, and average over sequences:

$$\mathbf{o}_{ij} = \frac{1}{s}\sum_{k=1}^{s} \mathrm{proj}(\mathbf{m}_{ki}) \otimes \mathrm{proj}(\mathbf{m}_{kj})$$

flattened and added into $\mathbf{z}_{ij}$. This is a learned, differentiable
generalisation of the covariance computation at the heart of DCA — the average
over sequences of a product of per-column features is exactly the shape of a
covariance, and the network learns which projections to correlate.

**4. Triangle updates on the pair representation.** Four operations — two
multiplicative updates and two attention operations — that enforce consistency
among triples of residues.

## Triangle updates as a geometric prior

This is the component most worth understanding, because it is where AlphaFold2
puts real geometric knowledge into the architecture.

![Diagram of the triangle inequality constraint on three residues, showing how the edge between i and j is updated from the two edges through an intermediate residue k](/courses/ml-structural-biology/06-triangle-update.svg)

*If $i$ is 5 Å from $k$ and $k$ is 6 Å from $j$, then $i$ and $j$ are at most
11 Å apart. The pair representation must respect this for every triple, and the
triangle operations give it the machinery to do so.*

The multiplicative update for edge $(i,j)$ aggregates over all intermediates $k$:

$$\mathbf{z}_{ij} \mathrel{+}= \sum_{k} \mathbf{a}_{ik} \odot \mathbf{b}_{kj}$$

with $\mathbf{a}, \mathbf{b}$ learned projections of the pair representation. The
"outgoing" version uses edges $(i,k)$ and $(j,k)$; the "incoming" version uses
$(k,i)$ and $(k,j)$. Triangle *attention* does the analogous thing with attention
weights rather than a plain sum, attending along the row or the column of the
pair tensor with a bias from the third edge.

Why this is the right prior: an $L \times L$ matrix of arbitrary numbers is not
a distance matrix. Real distance matrices satisfy the triangle inequality and are
embeddable in three dimensions — a strong constraint that eliminates almost all
of the space. Triangle updates give the network a mechanism to propagate
information along these constraints without ever computing coordinates.

That expressiveness has a price you can read straight off the update formula.
Count the work before opening the box.

> **Derivation (the cubic cost):** There are $L^2$ edges $(i,j)$. Each update
> sums over $L$ intermediates $k$, and each term is an elementwise product of two
> $c_z$-vectors, so one triangle multiplicative update costs
>
> $$L^2 \times L \times c_z = L^3 c_z\ \text{multiply-adds}.$$
>
> Triangle attention has the same shape: for each of the $L$ rows, an
> $L \times L$ attention over $(j,k)$ with per-head width $c$. At $L = 384$ and
> $c_z = 128$ that is $384^3 \times 128 \approx 7.2\times10^9$ multiply-adds
> (about 14.5 GFLOP) per update; at $L = 1{,}500$ it is
> $(1500/384)^3 \approx 60$ times larger.

The $O(L^3 c_z)$ term dominates the Evoformer for long sequences. It is why
AlphaFold2's cost grows so quickly with length — together with the $L^2$
activations the triangle operations keep around — and why every AF-class model
since has spent engineering effort here.

![Two plots: pair-tensor memory in megabytes against chain length on log axes, with a line for one tensor and a line for one retained copy per block, and a bar chart comparing quadratic memory growth with cubic triangle-update growth relative to a 300-residue chain](/courses/ml-structural-biology/06-evoformer-cost.svg)

*The two scaling laws that shape every AlphaFold-class engineering decision.
Computed from $L^2c_z$ and $L^3c_z$ with $c_z = 128$; regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

The paper's own architecture figure sets out the four operations and the
structure module together, and repays a slow read:

![AlphaFold2 architectural details from the paper: the Evoformer block with row-wise and column-wise gated self-attention, outer product mean and the four triangle operations; the pair representation drawn as a graph; the four triangle update variants; the structure module with invariant point attention; the residue gas representation; and frame-aligned point error](/courses/ml-structural-biology/af2-fig3-architecture-details.png)

*Jumper et al. 2021, Figure 3 (CC BY 4.0). Panel a is the Evoformer block, panel
c is the four triangle operations laid out as graphs, panel d is the structure
module, and panel f is FAPE. Panel e is the "residue gas" — every residue as a
free-floating frame, with no chain constraint enforced.*

## The structure module

After 48 Evoformer blocks you have $\mathbf{z}$ and a single representation
$\mathbf{s} \in \mathbb{R}^{L \times c_s}$ (the first row of the MSA
representation). The structure module turns these into coordinates.

The key representational choice: each residue is a **rigid body frame**, an
element of SE(3) — a rotation $R_i$ and a translation $t_i$ — placed on the
backbone $N$–$C_\alpha$–$C$ atoms. Side chains hang off the frame via predicted
torsion angles. So the network predicts $L$ frames, not $3L$ coordinates.

All frames start at the origin with identity rotation — the "black hole"
initialisation — and are updated over 8 shared-weight iterations of **invariant
point attention (IPA)**.

IPA is attention with three additive contributions to the logits:

1. A standard content-based query–key dot product from $\mathbf{s}$.
2. A bias from the pair representation $\mathbf{z}_{ij}$.
3. A **geometric term**: each residue emits query points and key points in its
   own local frame; these are mapped to global coordinates, and the squared
   distance between residue $i$'s query points and residue $j$'s key points
   enters the logit negatively.

$$a_{ij} \propto \underbrace{\frac{q_i^\top k_j}{\sqrt{c}}}_{\text{content}} + \underbrace{b(\mathbf{z}_{ij})}_{\text{pair}} - \underbrace{\frac{\gamma}{2}\sum_p \left\| T_i \circ \vec{q}_i^{\,p} - T_j \circ \vec{k}_j^{\,p} \right\|^2}_{\text{geometry}}$$

Here $T_i = (R_i, t_i)$ is residue $i$'s frame, $T_i \circ \vec{q}$ maps a point
from local to global coordinates, $\vec{q}_i^{\,p}$ and $\vec{k}_j^{\,p}$ are the
$p$-th query and key points, and $\gamma$ is a learned per-head weight. Why is the
geometric term unchanged when the whole molecule is moved?

> **Derivation (IPA's invariance):** Move the molecule by a global rigid motion
> $G$, so every frame becomes $G \circ T_i$. The points the network emits are in
> local coordinates and do not change, so each global point becomes
> $G \circ T_i \circ \vec{q}_i^{\,p}$. A rigid motion preserves distances:
>
> $$\left\| G \circ T_i \circ \vec{q}_i^{\,p} - G \circ T_j \circ \vec{k}_j^{\,p} \right\| = \left\| T_i \circ \vec{q}_i^{\,p} - T_j \circ \vec{k}_j^{\,p} \right\|.$$
>
> The content and pair terms never saw coordinates at all. So every logit, hence
> every attention weight, is unchanged; and because the update to each frame is
> computed in that frame's own local coordinates and then composed with it, the
> updated frames move with $G$ — equivariance.

So the attention weights are invariant, the frame updates are equivariant, and
the whole module respects SE(3) by construction rather than by augmentation. (A
mirror reflection also preserves distances, but it is not a proper rigid motion
and cannot be written as a frame; theory notes, "Chirality".)

Conceptually IPA is a message-passing scheme in which residues communicate about
where they are relative to each other, in a way that does not depend on where the
whole molecule sits.

## FAPE: the loss that made end-to-end training work

The Frame Aligned Point Error is the loss on coordinates, and it is more
carefully designed than it first appears.

> **Definition (FAPE):** For every ordered pair of a frame $i$ and an atom $j$,
> express the predicted atom position $\vec{x}_j$ in the predicted frame $T_i$'s
> local coordinates, do the same for the true atom $\hat{\vec{x}}_j$ in the true
> frame $\hat{T}_i$, and measure the distance. Average over all pairs, with a
> clamp:
>
> $$\mathcal{L}_{\text{FAPE}} = \frac{1}{Z}\cdot\frac{1}{N_{\text{frames}} N_{\text{atoms}}} \sum_{i,j} \min\left( d_{\text{clamp}},\ \left\| T_i^{-1} \circ \vec{x}_j - \hat{T}_i^{-1} \circ \hat{\vec{x}}_j \right\| \right)$$

Here $d_{\text{clamp}} = 10$ Å — applied to backbone frames in 90% of
mini-batches and to side chains always — and $Z = 10$ Å, a length-scale
normaliser that makes the loss dimensionless so it can be summed against the
cross-entropy terms with fixed weights. The $Z$ is easy to drop when quoting the
formula from memory and is the reason the loss is on the order of 1 rather than
on the order of Ångströms.

Four properties, each earning its place:

- **Invariance.** Evaluated in local frames, so it does not depend on global
  placement. No superposition step is needed, unlike RMSD.
- **It penalises local *and* global error.** RMSD after global superposition can
  be dominated by one badly placed domain, hiding excellent local geometry.
  FAPE, by evaluating every atom in every frame, sees both.
- **Clamping bounds the gradient.** Early in training, predictions are far from
  correct; without a clamp, the loss is dominated by hopeless atoms and the
  gradients are enormous. The clamp makes the far-field flat, so the network
  works on what is nearly right.
- **Chirality sensitivity.** Because it uses oriented frames rather than
  distances, FAPE distinguishes a structure from its mirror image. A purely
  distance-based loss does not, and would happily produce left-handed helices.

## Recycling

The whole network — Evoformer and structure module — is run **four** times, with
the outputs of each pass (the pair representation, the single representation, and
the predicted $C_\beta$ coordinates) added into the inputs of the next. Gradients
are taken only through the final pass, so the memory cost is one pass, not four.

**Pitfall:** The off-by-one. The paper's own figure says "Recycling (three
times)" and the code says `num_recycle = 3`. Three *recyclings* means one
initial pass plus three more: `Ncycle = 4` in Algorithm 2. You can read
the four straight off Figure 4b, whose x-axis runs over 192 Evoformer blocks —
48 blocks, four times through.

This is the fix for the failure mode of module 5's two-stage pipelines: the
geometry inferred so far can revise the pair representation. First pass produces
a rough fold; later passes refine it and can correct confident early errors.

## Self-distillation

AlphaFold2 was trained in two stages. First, supervised on PDB structures
released before 30 April 2018, with chains sampled in inverse proportion to the
size of their 40%-sequence-identity cluster — the paper gives the sampling rule
but not a cluster count, so do not quote one. Then, a second network was trained
on a mixture of PDB structures and
**350,000 predicted structures** of unlabelled Uniclust30 sequences, keeping only
regions the first model was confident about.

A point of order that is easy to garble: the BERT-style masked-MSA objective is
not part of the distillation stage. It runs throughout training, as a standard
auxiliary loss, and it has its own bar in the ablation figure — a large one,
concentrated on shallow MSAs. Self-distillation and the masked-MSA loss are two
separate ways of getting value out of unlabelled sequence, and the paper credits
both.

The point: labelled structures are the scarce resource (module 1's thousandfold
gap). Self-distillation converts abundant sequence data into pseudo-labels,
letting the network see many more folds and many more shallow-MSA cases than the
PDB contains.

## What the ablations say

Figure 4a of the paper — a dot plot, not a table, with the methodology in
Supplementary Methods 1.13 — is the reason to read the paper rather than a
summary. Each ablation is scored twice: GDT on the 87 CASP14 domains, and
lDDT-C$\alpha$ on 2,261 recent PDB chains restricted to $\le 30\%$ template
coverage. Two conventions matter before you read it. The baseline is the model
trained **without** self-distillation, so self-distillation appears as a bar that
*adds* accuracy rather than one that removes it. And hyperparameters were not
re-tuned for any ablation, which the authors note can make an ablation look worse
than a properly tuned model would.

| Change from baseline | Effect |
|---|---|
| No IPA **and** no recycling together | by far the largest, and far worse than either alone |
| No recycling | large, and roughly uniform across MSA depths |
| No triangles, biasing or gating (use axial attention) | large |
| No end-to-end structure gradients | large |
| With self-distillation (added, not removed) | large gain |
| No auxiliary masked MSA head | substantial, and concentrated on shallow MSAs |
| No raw MSA (replaced by pairwise frequency features) | a real drop, but "not catastrophic" in the authors' words |
| No IPA alone | small — on the PDB set, close to nothing |
| No auxiliary distogram head | "surprisingly small" |
| No templates | small |

Read the table carefully, because three of its rows contradict the summaries you
will hear.

**There is no single-sequence ablation.** The MSA-related bar is *No raw MSA*,
which replaces the alignment with its first- and second-order statistics — a
Potts-style summary rather than nothing. The model still sees coevolution; it
just cannot attend over individual sequences. The paper reports that this hurts
and says explicitly that it is not catastrophic. "AlphaFold2 collapses without an
MSA" is true of the *deployed* system on hard targets, but it is not what this
figure measures.

**Removing IPA on its own barely matters.** The authors flag this as a surprise:
IPA is where all the equivariance lives, and taking it out leaves "still a very
accurate structure prediction network". Only when recycling goes as well does the
model fall apart. This is the strongest evidence in the paper for the reading
that module 7's AlphaFold3 later acts on — the equivariant decoder is replaceable
in a way the pair-representation machinery is not.

**The distogram head is nearly free to remove.** It is an auxiliary output, not a
load-bearing one.

Two readings are worth arguing about in a seminar. The **architecture reading**:
the triangle updates, end-to-end gradients and recycling are what made this work,
and the figure supports it — those are the large bars. The **data reading**:
self-distillation and the masked-MSA objective are also large bars, and both are
ways of extracting more from unlabelled sequence, which is what the authors
themselves conclude. Notice that the honest version of the data reading is *not*
"the MSA is the biggest term" — Figure 4a does not say that.

**Pitfall:** A caution the authors raise that transfers to any ablation study
you read: components with overlapping roles can each look optional alone and be
essential together. The IPA-and-recycling pair is the paper's own dramatic
example.

Module 7 provides evidence for both sides. AlphaFold3 dropped IPA and the
equivariant decoder and got better; it kept the pair representation and the
triangle updates. ESMFold (module 22) dropped the MSA and lost several points.

## pLDDT and PAE

Two confidence outputs, measuring different things, and routinely confused.

**pLDDT** is a per-residue predicted lDDT-Cα, in $[0,100]$, produced by a small
head on the single representation. It is a *local* confidence: how well is this
residue placed relative to its neighbours?

| pLDDT | Interpretation |
|---|---|
| $> 90$ | High accuracy including side chains |
| 70–90 | Backbone likely correct |
| 50–70 | Low confidence, treat with caution |
| $< 50$ | Usually should not be interpreted as structure; often a genuine signal of disorder |

That last row is a genuinely useful accident: low pLDDT correlates well with
intrinsic disorder, so AlphaFold2 became a widely used disorder predictor.

The reason anyone trusts pLDDT at all is that it was shown to be calibrated
against the thing it claims to predict:

![Two scatter plots with insets: predicted lDDT-Cα against true lDDT-Cα for around eleven thousand protein chains, and predicted TM-score against true TM-score, both hugging the diagonal with least-squares fits printed on each panel](/courses/ml-structural-biology/af2-fig2cd-confidence-calibration.png)

*Jumper et al. 2021, Figure 2c,d (CC BY 4.0). This is what "calibrated" means
operationally — the predicted value tracks the realised value across the whole
range, not merely correlating with it. Read the fitted lines rather than
eyeballing the clouds, because the two panels lean in opposite directions:
lDDT-C$\alpha$ = $0.997 \times$ pLDDT $- 1.17$, so pLDDT runs about a point
**optimistic**, while TM-score = $0.98 \times$ pTM $+ 0.07$, so pTM is
**conservative**. Both are excellent calibration; neither is a free pass, and the
direction of the residual is exactly what you want to know before deciding
whether a 90 pLDDT region is safe to build on. The insets zoom on the
high-confidence corner, where most predictions live and where miscalibration
would do the most damage.*

**PAE** — the predicted aligned error — is an $L \times L$ matrix. Entry $(i,j)$
is the expected positional error at residue $j$ when the prediction and the true
structure are aligned on residue $i$. It is the *relative* confidence, and it is
the only way to answer "are these two domains correctly positioned with respect
to each other?"

Both heads are easier to trust once you know what they compute. Neither
outputs a number directly; each predicts a *distribution* over binned errors,
and the confidence is that distribution's mean.

> **Derivation (what the confidence heads compute):** **pLDDT.** For residue $i$
> the head outputs probabilities $p_i(b)$ over 50 bins of lDDT-C$\alpha$, each
> 2 points wide with centres $v_b = 1, 3, \dots, 99$. Training uses
> cross-entropy against the *realised* lDDT-C$\alpha$ of the model's own
> prediction, and the reported score is the expectation
> $\mathrm{pLDDT}_i = \sum_b p_i(b)\,v_b$.
>
> **PAE.** Define the aligned error exactly as in FAPE: put residue $j$'s
> $C_\alpha$ into residue $i$'s frame in both prediction and truth,
> $e_{ij} = \| T_i^{-1}\circ\vec{x}_j - \hat{T}_i^{-1}\circ\hat{\vec{x}}_j \|$.
> The head predicts a distribution $p_{ij}(b)$ over 64 bins of $e_{ij}$, 0.5 Å
> wide, and $\mathrm{PAE}_{ij} = \sum_b p_{ij}(b)\,c_b$ with $c_b$ the bin
> centres. It is not symmetric: aligning on $i$ and reading $j$ is a different
> question from the reverse.
>
> **pTM** reuses the same distribution. Pass each possible error through the
> TM-score kernel $f(e) = 1/(1 + (e/d_0)^2)$ (module 8), average over $j$, and
> take the best alignment frame:
> $\mathrm{pTM} = \max_i \frac{1}{L}\sum_j \sum_b p_{ij}(b)\,f(c_b)$.
> ipTM restricts $j$ to residues on other chains than $i$, which is why it
> scores interfaces.

**Pitfall:** Reading high pLDDT as a correct arrangement. A two-domain protein
can have pLDDT above 90 everywhere and a PAE matrix showing two confident blocks
with high error between them. Both domains are right; their relative arrangement
is unknown. Anyone using predicted structures for interface analysis needs PAE.

## Recap

- AlphaFold2 maintains an MSA representation and a pair representation, coupled
  by pair-biased row attention (pair → MSA) and the outer product mean
  (MSA → pair), across 48 Evoformer blocks.
- Triangle updates impose an approximate triangle-inequality consistency on the
  pair tensor, at $O(L^3)$ cost — the field's clearest example of a geometric
  inductive bias in an architecture.
- The structure module represents each residue as an SE(3) frame and updates
  frames with invariant point attention, which is exactly rigid-motion
  invariant.
- FAPE is invariant, sensitive to both local and global error, clamped for
  trainability, and chirality-aware.
- Recycling lets inferred geometry revise the pair representation; self-
  distillation converts unlabelled sequences into 350,000 extra training targets.
- pLDDT is local confidence; PAE is relative confidence between positions. They
  answer different questions and a high pLDDT does not imply a correct domain
  arrangement.

Next: what happened when the structure module was replaced by a diffusion
decoder.
