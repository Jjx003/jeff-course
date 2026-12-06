Every module so far has produced numbers *about* a protein — scores, embeddings,
probabilities, a matrix of pairwise distances. None of them has produced a
protein. There is a step missing, and it is a large one: a neural network emits
a two-dimensional table, and what you need is a set of three-dimensional
coordinates.

This module builds that step, at a scale you can watch. It is AlphaFold1's
entire pipeline — distogram, spline potential, gradient descent on torsion
angles — on a 27-residue helical hairpin, in about 25 seconds of CPU.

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
  can do at prediction time.
- **Distances do not determine a structure.** Chirality escapes them entirely.
