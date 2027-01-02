You have already met two systems that output coordinates. In the AlphaFold2
modules and in *Running ESMFold locally on a short protein*, the jump from a
two-dimensional pair table to three-dimensional atoms happened inside a trained
structure module, so you never saw it as a separate step. In *Evaluating
predictions: pLDDT, TM-score, RMSD* you scored structures, but only after they
existed.

This module steps back to **AlphaFold1**, DeepMind's CASP13 system from 2018,
the one AlphaFold2 replaced. There the jump was a separate, hand-written step:
a network outputs a table of likely distances, and an ordinary optimiser has to
find 3-D coordinates that match it. You will build that step small enough to
watch: AlphaFold1's whole pipeline (distogram, spline potential, gradient
descent on torsion angles) on a 27-residue helical hairpin, in about 25 seconds
of CPU time. Nothing here uses a trained model. The "prediction" is a blurred
copy of a known answer (explained below).

## Words you will need, with toy pictures

Read this list once before the stages. Each term shows up in the output.

- **Backbone atoms N, CA, C.** Each residue adds three atoms to the chain:
  N–CA–C, then the next residue's N, and so on. "CA" (C-alpha) is the central
  carbon. Every distance in this module is between CA atoms.
- **Torsion (dihedral) angle.** Take four atoms in a row, A–B–C–D, and look
  straight down the B→C bond. The torsion is the angle between A and D in that
  view. Toy: put B at $(0,0,0)$, C at $(0,0,1)$ and A at $(1,0,0)$. If D sits
  at $(1,0,1)$ the torsion is 0° and A–D is 1.00 Å apart. Turn the bond
  half a revolution so D is at $(-1,0,1)$: the torsion is 180° and A–D is
  $\sqrt{2^2+1^2} \approx 2.24$ Å. The bond lengths and bond angles did not
  change. Only the twist did, and it still moved a distant atom. A protein
  backbone has three torsions per residue: **φ (phi)** about N–CA,
  **ψ (psi)** about CA–C, and **ω (omega)** about the peptide bond, which
  stays near 180°.
- **NeRF** (Natural Extension Reference Frame). A recipe that places atom D
  when you know A, B, C plus one bond length, one bond angle and one torsion.
  Repeat it along the chain and a list of angles becomes coordinates.
- **Distance matrix.** An $L \times L$ table whose entry $(i, j)$ is the CA–CA
  distance between residues $i$ and $j$. It is symmetric with zeros on the
  diagonal.
- **Distogram.** The same table, but each cell holds a *probability
  distribution* over distance bins, not a single number. Toy with four bins
  centred at 4, 5, 6 and 7 Å: one pair might read $p = [0.10, 0.60, 0.25,
  0.05]$, meaning "probably about 5 Å, possibly 6".
- **Entropy (nats).** How spread out a distribution is, $-\sum p \ln p$. All
  the probability in one bin gives 0. Spread evenly over 40 bins gives
  $\ln 40 = 3.689$. Roughly, $e^{\text{entropy}}$ is the number of bins the
  probability is spread over, so the 1.583 nats in stage 2 means about five
  bins, or 2.5 Å of fuzz.
- **Potential / energy.** A score where lower is better. Here energy comes
  from $-\log p$: likely distances get low energy and unlikely ones get high
  energy. It has nothing to do with physical energy in kcal/mol.
- **Cubic spline.** A smooth curve through the 40 bin values, so the energy
  and its slope exist at 7.31 Å as well as at the bin centres.
- **Gradient / finite difference.** The gradient says which way to nudge each
  angle to lower the energy. A finite difference checks it numerically. Toy:
  for $f(x) = x^2$ at $x = 3$, $(f(3.001) - f(2.999)) / 0.002 = 6.000$, which
  matches the exact slope $2x = 6$.
- **L-BFGS.** A standard downhill optimiser that uses the gradient and a
  short memory of recent steps. It finds the nearest valley, not necessarily
  the deepest one.
- **Restart.** One optimisation from a different starting point. Eight
  restarts means eight chances to land in the right valley.
- **Kabsch superposition, RMSD, TM-score.** *Evaluating predictions* computed
  RMSD and a TM-like score on two toy structures that were already lined up.
  Here the structures come out of the optimiser in arbitrary positions and
  orientations, so they have to be superposed first: slide both centroids to
  the origin, then find the best *rotation* (Kabsch). A 2-D toy: reference
  points $(0,0), (2,0)$ and model points $(0,0), (0,2)$. Compared as they
  stand, the distances are 0 and $\sqrt 8$, so RMSD $= \sqrt{8/2} = 2$ Å.
  After centring, the reference is $(-1,0),(1,0)$ and the model is
  $(0,-1),(0,1)$. A 90° clockwise turn of the model lands it exactly on the
  reference, so RMSD $= 0$. It was the same shape all along. This module uses
  the full TM-score with the length-dependent $d_0$, not the fixed $d_0 = 2$
  toy from *Evaluating predictions*.
- **Radius of gyration.** The root-mean-square distance of the CA atoms from
  their centroid: one number for how compact the chain is.
- **Chirality / mirror image.** A left hand and a right hand have identical
  internal distances, but no rotation turns one into the other. Kabsch is
  restricted to rotations (it never reflects), so a mirror image keeps a
  nonzero RMSD.

## What to build

Six stages, in order:

1. **Place atoms from torsion angles.** Write the NeRF construction that turns
   $(\phi, \psi, \omega)$ into backbone coordinates, and use it to build a
   helix–loop–helix target.
2. **Bin the distances.** Turn the target's CA–CA distance matrix into a
   *distogram*: for every residue pair, a probability distribution over 40
   distance bins spanning 2–22 Å.
3. **Check the gradient.** Verify the provided analytic torsion gradient
   against finite differences.
4. **Fold.** Convert the distogram into a smooth pairwise potential and
   minimise it over the torsion angles with L-BFGS, from eight perturbed
   starting points.
5. **Pick a model.** Choose the best structure by energy alone — you are not
   allowed to look at the RMSD — and then check how good that choice was.
6. **Mirror it.** Compute the energy of the native fold and of its mirror
   image.

### The order to work in

The starter has five TODOs, and their numbers do not follow the stage numbers.
Stage 3 checks the energy gradient, and that gradient only exists once TODO 5
is written. Work in this order:

| Do | Then check | Why this order |
|---|---|---|
| TODO 1–2 (NeRF, walk the chain) | Stage 1 distances: 3.80 / 5.23 / 6.40 Å | Every later stage builds coordinates this way |
| TODO 3 (distogram) | Stage 2 entropy ≈ 1.58 nats | The potential is built from it |
| TODO 5 (potential and energy) | Stage 3 error around $10^{-6}$ | Until this is done, energy and gradient are both zero, so stage 3 is meaningless and L-BFGS never moves |
| TODO 4 (Kabsch, RMSD, TM) | RMSD/TM columns in stages 4–6 | Used only to *report* results. The optimiser never sees them |

TODO 4 can come before TODO 5 if you like. Before it is written, the RMSD
and TM columns just print zeros.

**Key idea:** the distogram is not a structure and it is not a contact map. It
is a *potential energy function*, delivered in tabular form. Once you read
$-\log p_{ij}(d)$ as an energy, folding stops being a search problem and
becomes an optimisation problem — one that an off-the-shelf quasi-Newton
minimiser can solve.

## Why torsion angles and not coordinates

You could optimise the $3L$ Cartesian coordinates directly. AlphaFold1 did not,
and neither will you, for a reason worth internalising:

**Intuition:** a protein backbone has almost no freedom in its bond lengths and
bond angles — they are fixed by chemistry to within a few hundredths of an
ångström and a degree or two. Essentially all of its conformational freedom
lives in the rotations about single bonds. Parameterising by $(\phi, \psi)$
gives you $2L$ numbers that are all *genuinely free*, instead of $3L$ numbers
that are mostly constrained. Every point in torsion space is a chemically valid
molecule; most points in Cartesian space are not.

The cost is that the map from torsions to coordinates is nonlinear and global —
turning one bond at residue 5 swings everything from residue 6 to the C-terminus.
That is exactly why the gradient needs the trick in stage 3.

The trick is plain circle geometry. Rotating a point $\mathbf r$ about an axis
with direction $\mathbf u$ through point $\mathbf p$ moves it, at first, along
$\mathbf u \times (\mathbf r - \mathbf p)$. Toy: spin $\mathbf r = (1,0,0)$
about the $z$ axis through the origin. $\mathbf u \times \mathbf r = (0,0,1)
\times (1,0,0) = (0,1,0)$: the point starts moving in $+y$, tangent to its
circle, as you would expect. One cross product per atom per bond gives the
whole gradient. That code is provided, and stage 3 only checks it.

## Simulating the two networks

AlphaFold1 had two trained networks: one predicting a distance distribution per
residue pair, one predicting a torsion distribution per residue. You have
neither, so you simulate both by **blurring the answer**:

- The *distogram* is a Gaussian of width $\sigma = 0.6$ Å centred on each true
  distance, discretised onto the 40 bins. This is a stand-in for a confident
  but imperfect prediction.
- The *torsion prior* is the true $(\phi, \psi)$ plus Gaussian noise with
  $\sigma = 45°$, used only to seed the eight restarts.

**Pitfall:** blurring the truth is a *simulation of a prediction*, not a
prediction. It gives you a distogram with realistic sharpness and no systematic
error, which is kinder than anything a real network produces. Treat the RMSDs
you get here as a floor — the best the pipeline could do on an unrealistically
well-behaved input — not as a benchmark result.

## The potential

For each scored pair, convert the predicted distribution into an energy:

$$V_{ij}(d) = -\log \frac{p_{ij}(d)}{p_{\text{ref}}(d)}$$

Toy, using the four-bin pair from the word list: $p = [0.10, 0.60, 0.25,
0.05]$. Then $-\ln p \approx [2.30, 0.51, 1.39, 3.00]$, so the energy
bottoms out in the 5 Å bin, and the optimiser is pushed to make that pair
about 5 Å apart. If the reference were uniform, $p_{\text{ref}} = [0.25, 0.25,
0.25, 0.25]$, then $V \approx [0.92, -0.87, 0.00, 1.61]$. The bottom is still
at 5 Å, because a uniform reference only shifts the curve. Now take a pair
whose $p$ happens to *equal* the reference: $V = 0$ in every bin, so the pair
exerts no force. That is the point of dividing by the reference: a pair that
says nothing beyond "typical" should not push.

The reference distribution $p_{\text{ref}}$ is the average of all the pair
distributions. Without it the potential is dominated by the generic fact that
most residue pairs in a compact chain are 10–20 Å apart, which tells you nothing
about *this* protein. Dividing it out leaves the part of the prediction that is
pair-specific. AlphaFold1 did the same thing, with a reference network trained
on the same structures but given no sequence or MSA input at all — only the
chain length.

$V_{ij}$ is defined at 40 bin centres, and the optimiser needs it at arbitrary
real distances with a usable derivative — so interpolate it with a **cubic
spline**. Score only pairs with $|i - j| \ge 3$ whose true distance is under
22 Å; anything further apart falls outside the binned range and contributes no
force.

## Expected output

```text
Stage 1 - ideal backbone from torsions
  Residues: 27 (22 helical, 5 loop)
  CA(i)-CA(i+1): 3.804 A
  CA(i)-CA(i+3): 5.227 A   (inside a helix)
  CA(i)-CA(i+4): 6.400 A   (inside a helix)
  Radius of gyration: 11.94 A
  Closest |i-j| >= 3 CA pair: 5.23 A

Stage 2 - simulated distogram
  Bins: 40 over [2.0, 22.0] A, width 0.500 A
  Scored pairs (|i-j| >= 3, d < 22 A): 215 of 300
  Mean per-pair entropy: 1.583 nats (uniform would be 3.689)

Stage 3 - gradient check
  Max relative error vs finite difference: 3.3e-06

Stage 4 - folding from the distogram
  restart    energy    RMSD      TM
        1    -487.4    1.69   0.690
        2    -502.4    1.07   0.867
        3    -516.1    0.19   0.969
        4    -490.8    1.30   0.842
        5    -453.0    2.68   0.573
        6    -516.0    0.19   0.970
        7    -516.1    0.19   0.970
        8    -497.0    1.23   0.763

Stage 5 - picking a model without knowing the answer
  Native energy at the true torsions: -514.7
  Lowest-energy restart: 7 (energy -516.1)
  Its RMSD: 0.19 A, TM-score 0.970
  Best RMSD available across restarts: 0.19 A
  RMSD cost of that choice: 0.00 A

Stage 6 - what the distogram cannot see
  Energy of the native fold:   -514.6867
  Energy of its mirror image:  -514.6867
  Difference: 0.0000
  RMSD between them: 3.53 A
```

L-BFGS is sensitive to the exact BLAS underneath it, so your energies and RMSDs
will differ in the last digit or two and the restarts may not rank identically.
The grader leaves the verdict pending for this module; check the shape of the
result, not the digits. Three of eight restarts reaching ~0.2 Å, and the
lowest-energy one being among them, is the outcome to look for.

## What the output is telling you

**Answer: why is the best restart's energy lower than the native's?** Because
binning and blurring moved the minimum. The potential's optimum is the structure
that best fits a *smoothed, discretised* description of the native — which is
near the native but not exactly it. Every distogram-based method inherits this:
the thing you minimise is never quite the thing you want. It is a small effect
here (0.19 Å) and a much larger one when the prediction is genuinely uncertain.

**Answer: why is the mirror image's energy identical?** Because reflection
preserves every pairwise distance. A distogram is blind to chirality, so on the
distance term alone a left-handed all-α protein is exactly as good as the real
thing. What keeps you out of that basin here is the torsion prior in your
initialisation — the second network, not the first. AlphaFold1 needed both, and
this is the cleanest demonstration of why.

## What you should learn

- **A distogram is a potential, not a picture.** $-\log p$ converts a
  prediction into something you can minimise.
- **Torsion space is the right coordinate system** for folding, because every
  point in it is a chemically valid molecule.
- **Rotating a bond has a one-line derivative**: $\partial \mathbf{r} /
  \partial\theta = \mathbf{u} \times (\mathbf{r} - \mathbf{p})$. This is what
  makes gradient-based folding cheap.
- **Energy is a usable model-selection signal.** You picked the best of eight
  structures without ever looking at the answer — which is the only thing you
  can do at prediction time. pLDDT, which you read in the ESMFold output, is
  the learned descendant of this idea. Like this energy, it is a score the
  method gives itself, not a measured coordinate error.
- **Distances do not determine a structure.** Chirality escapes them entirely.
