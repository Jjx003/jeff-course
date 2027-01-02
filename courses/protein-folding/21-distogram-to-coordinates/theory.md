## What AlphaFold1 actually was

It is easy, after AlphaFold2, to remember AlphaFold1 as a rough draft. It was
not. It was a coherent and rather elegant system that happened to be built out
of parts that AlphaFold2 later dissolved.

The CASP13 entry (Senior et al., *Nature* 2020) had three pieces:

1. **A distance-prediction network.** A deep dilated residual convolutional
   network over MSA-derived features — covariance statistics much like the DCA
   inputs discussed in *AlphaFold2: outer product mean and pair representation* — emitting, for every residue pair $(i, j)$, a
   distribution over 64 distance bins from 2 to 22 Å, with the final bin
   absorbing everything beyond 22 Å. This is the *distogram*. The published
   distances are between $\mathrm{C}\beta$ atoms ($\mathrm{C}\alpha$ for
   glycine); your version uses $\mathrm{C}\alpha$ throughout, which is the
   only simplification in the geometry.
2. **A torsion-prediction network,** sharing the same trunk, emitting a
   distribution over $(\phi, \psi)$ for every residue.
3. **A geometry stage** with no learning in it at all: turn those two
   distributions into a potential and minimise it with L-BFGS over the torsion
   angles, from many starting points.

**Key idea:** AlphaFold1's neural network never saw a coordinate. It predicted
*statistics about* a structure, and a completely separate, hand-written
optimiser turned those statistics into atoms. The whole story of AlphaFold2 is
the removal of that seam.

## The potential, in detail

The published potential had three terms. Yours has the first, and a simplified
form of it.

**The distance term.** For each pair, take the predicted distribution
$p_{ij}(d)$, take $-\log$, and you have an energy well whose minimum sits where
the network thinks the residues are. Summed over pairs:

$$V_{\text{dist}} = \sum_{i,\,j > i+\Delta} -\log p_{ij}\!\left(d_{ij}(\boldsymbol{\phi}, \boldsymbol{\psi})\right)$$

**The reference correction.** Left alone, $V_{\text{dist}}$ is dominated by the
generic shape of the distance distribution in *any* compact chain — a big hump
around 10–20 Å — rather than by what the network learned about this protein.
AlphaFold1 divided it out using a second, smaller copy of the same network
trained on the same structures with the sequence and MSA features *removed* —
it sees only the chain length and a glycine flag — giving a reference
distribution $p_{\text{ref}}(d \mid L)$ that captures the generic part only.
The corrected term is

$$V_{ij}(d) = -\log \frac{p_{ij}(d)}{p_{\text{ref}}(d)}$$

which is a log-odds: positive where this pair is *less* likely than a generic
pair to be at distance $d$, negative where it is more likely. Your version
approximates $p_{\text{ref}}$ by averaging the predicted distributions, which is
cheap and captures the same generic hump.

**Definition (spline interpolation of a binned potential):** the network gives
$V$ at 64 (here 40) bin centres. A cubic spline through those points is the
unique piecewise-cubic function that passes through all of them with continuous
first and second derivatives. (AlphaFold1 fitted its spline only to the first
51 bins — out to 18 Å — and held the potential constant beyond that, because
the far bins are both the least reliable and the least informative.)
Continuity of the *first* derivative is what the optimiser needs; continuity
of the second is what stops L-BFGS's curvature estimate from thrashing.

**The torsion term.** A smooth fit to the predicted $(\phi, \psi)$ distribution
per residue, keeping the chain in populated regions of the Ramachandran plot.
Your version folds this into the *initialisation* rather than the objective —
which is weaker, but demonstrates the same role, as stage 6 shows.

**The score term.** The published system added a soft steric-repulsion term
(a van der Waals penalty from Rosetta). With only 27 residues and a distogram
this sharp you do not need it; with a real, uncertain distogram you do.

## Why the derivative is one line

The expensive-looking part of this module is differentiating a 27-step
sequential construction with respect to 52 angles. It is not expensive, because
of a fact from rigid-body kinematics.

**Claim.** Let $\theta$ be a rotation about an axis with unit direction
$\mathbf{u}$ passing through a point $\mathbf{p}$. For any point $\mathbf{r}$
carried by that rotation,

$$\frac{\partial \mathbf{r}}{\partial \theta} = \mathbf{u} \times (\mathbf{r} - \mathbf{p})$$

**Proof.** Write $\mathbf{r}(\theta) = \mathbf{p} + R_{\mathbf{u}}(\theta)(\mathbf{r}_0 - \mathbf{p})$.
Rodrigues' formula gives
$R_{\mathbf{u}}(\theta)\mathbf{v} = \mathbf{v}\cos\theta + (\mathbf{u} \times \mathbf{v})\sin\theta + \mathbf{u}(\mathbf{u} \cdot \mathbf{v})(1 - \cos\theta)$.
Differentiate at general $\theta$ and collect:
$\frac{d}{d\theta} R_{\mathbf{u}}(\theta)\mathbf{v} = -\mathbf{v}\sin\theta + (\mathbf{u} \times \mathbf{v})\cos\theta + \mathbf{u}(\mathbf{u}\cdot\mathbf{v})\sin\theta$.
Using $\mathbf{u} \times (R_{\mathbf{u}}(\theta)\mathbf{v}) = (\mathbf{u} \times \mathbf{v})\cos\theta - \mathbf{v}\sin\theta + \mathbf{u}(\mathbf{u}\cdot\mathbf{v})\sin\theta$
— which follows because $\mathbf{u} \times$ annihilates the component along
$\mathbf{u}$ and rotates the perpendicular component by a further quarter turn
— the two expressions coincide. So the derivative is
$\mathbf{u} \times (\mathbf{r}(\theta) - \mathbf{p})$, evaluated at the current
configuration. $\blacksquare$

The practical consequence: you never differentiate through the NeRF recursion
at all. You build the chain once, read the current bond axes straight off it,
and the derivative of every downstream atom is a cross product. In the code:

```python
u = unit(CA[i] - N[i])                       # the phi_i rotation axis
g_phi[i-1] = sum(dE_dCA[i:] * cross(u, CA[i:] - CA[i]))
```

Torsion $\phi_i$ moves residues $i$ onward; $\psi_i$ moves residues $i+1$
onward. Everything before the bond is fixed by construction.

**Pitfall:** the gradient is per *radian*, because the derivative above is
taken with respect to an angle in radians. Your optimiser variables are in
degrees. Forgetting the $\pi/180$ factor gives a gradient that is 57× too
large, and L-BFGS will take one enormous step and then wander. This is the
single most common way to get this module wrong, which is why stage 3 exists.

## Distance geometry: what distances do and do not determine

**Claim.** A complete matrix of pairwise distances between $L$ points
determines those points up to rigid motion *and reflection*, and no further.

**Proof sketch.** Given the full distance matrix $D$, the Gram matrix of the
centred coordinates is recovered by double centring,
$G = -\tfrac{1}{2} J D^{(2)} J$ with $J = I - \tfrac{1}{L}\mathbf{1}\mathbf{1}^\top$.
Any factorisation $G = X X^\top$ gives valid coordinates, and two factorisations
differ exactly by an orthogonal transform $Q$ with $XQ$. Orthogonal transforms
split into rotations ($\det = +1$) and reflections ($\det = -1$), and the
distance matrix cannot distinguish them. $\blacksquare$

This is classical multidimensional scaling, and it is why stage 6 comes out the
way it does. It is also why the Kabsch routine in the starter carries a
determinant correction: without it the SVD will happily return a reflection and
report a mirror-image model as a perfect match.

**Aside (a real consequence).** Early distance-geometry NMR structure
determination hit exactly this and solved it the same way AlphaFold1 did — by
adding chirality restraints on top of the distances. The mirror-image problem
is older than protein machine learning by about thirty years.

Two further caveats that matter more in practice than the mirror:

- Your distogram is **truncated at 22 Å**. Pairs further apart contribute
  nothing, so the long-range shape of an extended protein is underdetermined.
  AlphaFold1 hit the same wall from the other side: its last bin was a
  catch-all for everything past 22 Å, and it fitted its potential only out to
  18 Å because longer distances were the hardest to predict. (The paper does
  not report accuracy broken down by how elongated a target is, so treat the
  consequence for extended folds as an inference from the geometry, not a
  published result.)
- Your distogram is **thresholded at $|i-j| \ge 3$**. Nearby pairs are
  determined by the fixed bond geometry anyway, so scoring them would only add
  a constant.

## Why multiple restarts

The objective is not convex, and the map from torsions to coordinates is wildly
nonlinear: two structures with nearly identical torsions can differ by 20 Å at
the far end of the chain. L-BFGS is a *local* method and will find the nearest
minimum to wherever you put it.

AlphaFold1's answer was brute force — 5,000 gradient-descent runs per chain
at CASP13, most of them restarted from the best structures found so far with
30° of torsion noise added, the rest sampled from the predicted torsion
distribution, keeping the lowest-energy result. Your eight restarts are the
same idea at toy scale, and the outcome is representative: several restarts
find the global basin, several
get stuck, and the energy tells you which is which *without knowing the answer*.

**Key idea:** the ability to rank your own models by a score that correlates
with accuracy is not a nicety, it is the whole game. At prediction time RMSD
does not exist. Everything downstream — AlphaFold2's pLDDT head, the pTM
estimator, ESMFold's confidence — is a descendant of this problem.

## What AlphaFold2 changed

Every piece of this module survives into AlphaFold2, but dissolved into the
network:

| AlphaFold1 | AlphaFold2 |
|---|---|
| Distogram as an explicit intermediate | Pair representation $\mathbf{z}_{ij}$ (see *AlphaFold2: outer product mean and pair representation*); a distogram head remains, but only as an auxiliary loss |
| Hand-written potential over distances | No potential; coordinates emitted directly by the structure module |
| L-BFGS over torsions, many noisy restarts | One forward pass, four recycling iterations |
| Separate torsion network | Torsions predicted by the structure module's per-residue head |
| Steric term from Rosetta | Violation losses during training, plus an optional Amber relax afterwards |
| Rigid geometry imposed by construction | Rigid geometry imposed by the frame representation (IPA) |

The speed difference is the headline — minutes on one GPU instead of hundreds
of CPU-hours spread across a cluster — but the accuracy difference came from
something subtler. In AlphaFold1, an error
in the distogram is *final*: the optimiser faithfully reproduces a wrong
constraint. In AlphaFold2 the structural hypothesis flows back into the trunk on
the next recycling pass and can be revised. The seam that this module makes you
build by hand is exactly the seam that end-to-end training removes.

## Recap

- A distogram is a stack of per-pair energy wells, one $-\log p$ away from a
  usable potential.
- Reference correction is what makes it pair-specific rather than generic.
- Torsion space is the right search space: $2L$ free parameters, all of them
  chemically valid.
- $\partial \mathbf{r}/\partial\theta = \mathbf{u} \times (\mathbf{r} - \mathbf{p})$
  makes the gradient cheap, so L-BFGS converges in a few hundred iterations
  rather than a few hundred thousand function evaluations.
- Distances determine a structure only up to reflection; something else has to
  supply the chirality.
- Ranking your own models by energy is the skill that generalises — its learned
  descendant is the pLDDT you met in *Evaluating predictions: pLDDT, TM-score,
  RMSD*.
