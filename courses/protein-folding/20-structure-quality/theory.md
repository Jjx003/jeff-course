# Structure Quality Metrics

## RMSD: the deceptively simple metric

For two structures with $N$ atom pairs, RMSD is the root-mean-square
deviation of corresponding atom positions:

$$\text{RMSD} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \lVert p_i - q_i \rVert^2}$$

If the structures are not aligned, you first apply the optimal rigid
transformation (rotation + translation) that minimises this quantity.
The classical algorithm is **Kabsch alignment** (Kabsch 1976):

1. Translate both structures so their centroids are at the origin.
2. Compute the cross-covariance matrix $\mathbf{H} = \sum_i p_i q_i^\top$.
3. SVD: $\mathbf{H} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^\top$.
4. The optimal rotation is $\mathbf{R} = \mathbf{V} \mathbf{D} \mathbf{U}^\top$ where $\mathbf{D} = \text{diag}(1, 1, \det(\mathbf{V}\mathbf{U}^\top))$ (the determinant correction prevents reflection).

After applying $\mathbf{R}$ to one structure, RMSD is computed
directly. Most production tools (PyMOL's `align`, `lddt`, `tmscore`)
do Kabsch internally.

For our toy exercise we skip Kabsch because the structures are
already aligned and the additional refinement would change the RMSD
by < 0.02 Å — a small effect that adds a lot of code without
improving pedagogy.

### RMSD's pitfalls

RMSD is the most-used structural metric and the most-criticised:

1. **Sensitive to outliers.** A single residue 20 Å off the rest
   dominates the average. The "RMSD = 5 Å" headline can hide
   "structure is mostly perfect except this one floppy loop".
2. **No size normalisation.** RMSD = 5 Å on a 50-residue protein is
   a disaster; on a 1000-residue protein it's reasonable.
3. **Implicit one-to-one correspondence.** If you misnumber residues
   between two structures, RMSD becomes meaningless. Sequence
   alignment must precede coordinate alignment.
4. **Doesn't capture topology.** Two structures with identical
   sequence but completely different folds can have RMSD = 5 Å
   (after alignment) just because the alignment found a partial
   match.

These caveats motivated the development of more robust metrics like
TM-score and lDDT.

## TM-score: the size-normalised cousin

Zhang & Skolnick, 2004, introduced TM-score:

$$\text{TM-score} = \max_{\text{align}} \frac{1}{L_{\text{target}}} \sum_{i=1}^{L_{\text{aligned}}} \frac{1}{1 + (d_i / d_0(L_{\text{target}}))^2}$$

where:

- $L_{\text{target}}$ is the target structure's length (the
  reference, not the prediction).
- $d_0(L) = 1.24 \cdot (L - 15)^{1/3} - 1.8$ is a length-dependent
  scale parameter that grows slowly with protein size.
- $d_i$ is the distance between aligned atom $i$ in the two
  structures.
- The maximum is over all alignments (sequence-based, structural, or
  both — depends on the exact tool).

Properties:

- **Bounded in $[0, 1]$**, with 1 = identical structures.
- **Roughly comparable across protein sizes** because $d_0$ scales
  with $L$.
- **Robust to outliers**, because the per-atom contribution
  saturates at 1 even for $d_i = 0$ and asymptotes to 0 for large
  $d_i$.

The Zhang/Skolnick rule of thumb:

- TM-score > 0.5: same fold, statistically significant.
- TM-score > 0.8: very similar (typically same family).
- TM-score < 0.17: random / unrelated.

For our toy exercise we use a fixed $d_0 = 2.0$, which is *much*
smaller than the real $d_0$ would be for any real-world protein.
This makes the metric more sensitive to small deviations in our
toy — a good pedagogical choice but not directly comparable to
published TM-scores.

## GDT_TS: the CASP standard

The long-standing primary metric in CASP — still primary today — is **GDT_TS**
(Global Distance Test, Total Score):

$$\text{GDT\_TS} = \frac{1}{4}\!\left[\frac{n_1}{L} + \frac{n_2}{L} + \frac{n_4}{L} + \frac{n_8}{L}\right] \times 100$$

where $n_d$ is the number of residues whose CA atoms are within
$d$ Å of the true position after optimal alignment. So GDT_TS
ranges 0-100; it averages the fraction of residues within 1, 2, 4,
8 Å of true position.

GDT_TS discriminates better than RMSD at the high-quality end: AlphaFold2's
CASP14 median GDT_TS was **92.4** (module 4), in the low 90s rather than saturated,
while RMSD keeps inching down without saying much. CASP's conventional "this
prediction is essentially correct" threshold is GDT_TS above 90.

GDT_TS isn't included in the exercise but you'll see it in any
AlphaFold2 / ESMFold / RoseTTAFold paper.

## lDDT: the local metric

Mariani et al, 2013, introduced **lDDT** (Local Distance Difference
Test):

$$\text{lDDT}_i = \text{average}\!\left[\,\mathbb{1}[\, |D_{ij}^{\text{pred}} - D_{ij}^{\text{ref}}| < \tau \,]\,\right]_{j: D_{ij}^{\text{ref}} < R, \tau \in \{0.5, 1, 2, 4\}}$$

In words: for each residue $i$, look at all other residues $j$
within reference radius $R = 15$ Å. For each such pair, count it
"good" if the difference between predicted and reference distances
is within $\tau$. Average over $\tau \in \{0.5, 1, 2, 4\}$ Å.

lDDT is **superposition-free**: it never needs a Kabsch alignment, because it
compares pairwise distances rather than absolute positions. That makes it robust
to inter-domain motion — a hinged protein whose two halves are each perfect but
whose relative orientation is wrong gets a **high lDDT and a high RMSD**.

That divergence is the single most useful fact about these metrics, and it is
worth seeing measured rather than asserted:

![Four panels. Three synthetic 120-residue backbones drawn against the same native: one with every atom about one angstrom off, one with two perfect rigid halves at a thirty-degree hinge, one with a perfect fold and a twenty-residue tail flung away. The fourth panel gives RMSD in angstroms above, and GDT-TS, TM-score and lDDT below, for all three.](/courses/protein-folding/19-structure-metrics.svg)

**Key idea:** read the third case. A structure with a perfect fold and one loose
tail scores **4.16 Å RMSD** — which sounds like a failed prediction — and
**0.94 lDDT**, which is nearly perfect. Both numbers are correct. They are
answering different questions, and only one of them is the question you usually
mean.

The hinge case is the mirror image: RMSD condemns it, lDDT is relatively
forgiving, because every local neighbourhood is intact and only the relationship
between the two halves is wrong.

**pLDDT** (AlphaFold / ESMFold) is the model's prediction of what
lDDT would be against the (unknown) ground truth. Calibrated
during training so that the predicted score matches the actual
expected accuracy.

## RMSD vs TM-score vs lDDT: when to use which

| Metric | Best for | Worst for |
|---|---|---|
| RMSD | Quick comparison after alignment | Multi-domain flexibility, outliers |
| TM-score | Cross-protein comparison, fold classification | Hinge-bend within same fold |
| lDDT | Local structural quality, hinge-bend handling | Computing ranks across many predictions |
| GDT_TS | High-quality prediction discrimination (CASP) | Low-quality predictions, fast triage |

In ML papers benchmarking structure prediction:

- AlphaFold-family papers report GDT_TS prominently.
- ESMFold and recent papers report TM-score and lDDT.
- For per-residue analysis, pLDDT is the standard.

## Why fixed $d_0$ in our toy

For real proteins the length-dependent $d_0$ is the whole point of TM-score: it
is what makes the metric comparable across sizes. With
$d_0(L) = 1.24 \sqrt[3]{L - 15} - 1.8$:

| $L$ | $d_0$ (Å) |
|---|---|
| 50 | 2.26 |
| 100 | 3.65 |
| 200 | 5.27 |
| 500 | 7.94 |
| 1000 | 10.54 |

Even at $L = 50$, $d_0$ is only about 2.3 Å — a tight tolerance, which is why
short proteins are punished hard by TM-score. Below $L = 15$ the formula returns
negative, meaningless values, so implementations clamp $d_0$ to a floor of 0.5.

![Two panels. Left, the d-zero curve against chain length from 20 to 1000 residues, with markers and values at L equals 50, 100, 300 and 800. Right, the TM-score a uniform three-angstrom error would receive at each length, rising from below 0.2 for a short peptide to above 0.8 for a large protein, with reference lines at the same-fold threshold of 0.5 and the random-structure value of 0.17.](/courses/protein-folding/19-tm-score-d0.svg)

**Key idea:** the right-hand panel is the argument for the whole metric. RMSD
would report exactly 3.0 Å at every point on that curve. TM-score says a 3 Å
error destroys a 40-residue peptide and is a good model of a 600-residue
protein — which is the truth, and is why CASP reports GDT_TS and TM-score
rather than ångströms.

For this module's five-residue toy the formula gives nonsense, so the exercise
fixes $d_0 = 2.0$. The metric still behaves — bounded in $[0, 1]$, same
functional form — but its absolute values are not comparable to published
TM-scores.

## Reading pLDDT distributions

Tools like AlphaFold's confidence viewer plot pLDDT vs residue
index. Common shapes:

- **Globular protein**: high pLDDT throughout (often 80-95), with
  small dips at flexible loops and termini.
- **Multi-domain protein**: high pLDDT within each domain, sharp
  drops at inter-domain linkers.
- **IDR (intrinsically disordered region)**: long stretches of
  pLDDT < 50, often at the N- or C-terminus.
- **Membrane protein**: high pLDDT in the transmembrane core, lower
  in the loops.

For a downstream consumer of predicted structures, the basic
quality filter is "drop residues with pLDDT < 70". For a strict
filter, "drop entire predictions with mean pLDDT < 70". These rules
of thumb are model-agnostic — they work for AlphaFold2, ESMFold,
RoseTTAFold, and AlphaFold3 alike.

## Beyond this module

Real structure-evaluation pipelines use packages like:

- **lDDT** — [SWISS-MODEL's calculator](https://swissmodel.expasy.org/lddt), or
  OpenStructure's `compare-structures`.
- **`tmtools`** — a Python wrapper for TM-align: superposition plus TM-score.
- **`biotite.structure`** — production-quality, NumPy-native parsing and
  analysis.
- **OpenStructure** — [openstructure.org](https://openstructure.org/), from the
  Schwede group at the SIB and the Biozentrum in Basel. Comprehensive, and the
  thing CASP and CAMEO actually use to compute lDDT. (It has no connection to
  DeepMind, despite what you may read.)

For most ML applications you'll use these as black-box scoring
functions. The toy implementation in this module is to ensure you
understand what they're computing under the hood.
