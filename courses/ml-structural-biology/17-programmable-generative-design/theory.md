## Polymer scaling, and the exponent the prior actually uses

The prior's covariance structure is derived from polymer physics, and the
distinctions it captures are worth being precise about.

An **ideal chain** — a random walk with no self-interaction — has

$$\langle R_g^2 \rangle = \frac{N b^2}{6}, \qquad R_g \propto N^{1/2}.$$

A **collapsed globule** — a chain in poor solvent, packing to constant density —
has volume proportional to $N$, so

$$R_g \propto N^{1/3}.$$

Real folded proteins sit between the two, closer to the globule. The well-known
empirical fit is $R_g \approx 2.2\,N^{0.38}$ Å, with the exponent above $1/3$
because proteins are finite and a substantial fraction of their residues are on
the surface.

**Chroma's prior uses $\nu = 2/5$**, so $R_g \propto N^{2/5}$ — not the $1/3$ of
an idealised constant-density globule. That choice is deliberate and it matters:
$0.4$ is essentially the empirically observed exponent, so the prior is fitted to
proteins rather than to a limiting case of polymer theory. If you take one thing
from this section, take the habit of asking which exponent a paper actually
implements, because $1/3$ and $2/5$ are close enough to be confused and far
enough apart to change the covariance at large $N$.

How big is the effect in practice? Work it out for a 300-residue protein before
reading on — you have both formulas and the virtual-bond length is 3.8 Å, the
$C_\alpha$–$C_\alpha$ spacing.

> **Derivation (how wrong white noise is, in numbers):** For an ideal chain of $N$ virtual bonds of length $b$, $\langle R_g^2\rangle = Nb^2/6$. With $N = 300$ and $b = 3.8$ Å,
> $$R_g = 3.8\sqrt{300/6} = 3.8\sqrt{50} = 3.8 \times 7.07 = 26.9\ \text{Å}.$$
> The empirical protein fit $R_g \approx 2.2\,N^{0.38}$ Å gives $2.2 \times 300^{0.38} = 2.2 \times 8.74 = 19.2$ Å.
>
> So the ratio of radii is $26.9/19.2 = 1.40$, and since volume goes as the cube, the ratio of volumes is $1.40^3 = 2.74$. **An unstructured prior starts every sample as a cloud about 1.4 times too wide and therefore about 2.8 times too voluminous.**
>
> That is a real discrepancy and worth building into the prior — but notice it is a factor of three in volume, not the order-of-magnitude gap it is sometimes described as. The honest statement of what the structured prior buys is "the model does not spend its early denoising steps contracting a coil and discovering that the chain is connected", not "white noise is hopeless".

Chroma's construction makes the noise correlated so that samples drawn from the
prior already have the right connectivity and the right density scaling. The
result is that the model's learned score only has to supply the difference
between "plausible compact polymer" and "real protein", which is a much smaller
gap than between "Gaussian noise" and "real protein".

## Symmetry conditioning, concretely

Symmetry is the cleanest conditioner and shows the mechanism clearly.

To generate a $C_n$ symmetric complex, you want structures satisfying
$\mathbf{x}^{(k)} = R_k \mathbf{x}^{(0)}$ for the $n$ rotations $R_k$ about a
common axis. Rather than adding a soft penalty, you can enforce it exactly by
**projection**: at every denoising step, symmetrise the update by averaging the
predicted updates over the symmetry orbit and re-applying them symmetrically.

$$\Delta \mathbf{x}^{(0)} \leftarrow \frac{1}{n}\sum_{k=0}^{n-1} R_k^{-1}\,\Delta\mathbf{x}^{(k)}, \qquad \Delta\mathbf{x}^{(k)} = R_k\,\Delta\mathbf{x}^{(0)}$$

The trajectory then stays exactly on the symmetric subspace for all $t$. This is
a hard constraint imposed by projection, not a guidance gradient, and it is
strictly better when the constraint is a linear subspace.

**Key idea:** Prefer projection to guidance whenever the constraint defines a
subspace or a manifold you can project onto. Projection is exact and holds at
every timestep; guidance is approximate, needs a weight you have to tune, and
can be overwhelmed by the prior. Fixed-coordinate substructure conditioning is
also a projection — overwrite the fixed coordinates each step with an
appropriately noised version — which is exactly why motif scaffolding is the
most reliable conditional task in the module while shape and text conditioning
are the fiddliest.

## Self-conditioning

RFdiffusion's most important architectural detail, and it generalises.

Standard diffusion sampling is Markovian: the update at step $t$ depends only on
$\mathbf{x}_t$. Self-conditioning breaks this by also feeding
$\hat{\mathbf{x}}_0^{(t+1)}$, the previous step's estimate of the clean structure:

$$\hat{\mathbf{x}}_0^{(t)} = f_\theta\!\left(\mathbf{x}_t,\ t,\ \hat{\mathbf{x}}_0^{(t+1)}\right)$$

During training, this is implemented by running the model twice on a fraction of
examples: once without self-conditioning to produce an estimate, then again with
that estimate fed in (with gradients stopped through the first pass).

Why it matters so much for proteins specifically: a protein's global topology is
a discrete-ish choice — which strands pair with which, the handedness of a
crossover — and a Markovian sampler can effectively re-litigate that choice at
every step, producing incoherent structures. Self-conditioning lets the model
commit and refine.

The same reasoning explains AlphaFold2's recycling. Both are mechanisms for
carrying a global commitment across iterations of a locally-operating network.

## Sampling temperature, and the diversity–quality curve

Design models expose a temperature-like control, usually as a scaling of the
noise added during reverse sampling:

$$\mathbf{x}_{t-1} = \boldsymbol{\mu}_\theta(\mathbf{x}_t,t) + \lambda\,\sigma_t\,\boldsymbol{\eta}$$

with $\lambda = 1$ giving the model's actual distribution and $\lambda < 1$
sharpening it.

The empirical curve is consistent across systems: as $\lambda$ falls,
designability rises and diversity falls, and the extreme is a model producing
essentially one idealised structure repeatedly. Papers reporting a single
designability number should also state $\lambda$, and the informative
presentation is the whole curve.

The connection to module 16's Goodhart problem: designability is measured by a
structure predictor, and low-temperature samples are exactly the ones predictors
are most confident about. Some of the designability gain at low temperature is
therefore a measurement artefact rather than a real improvement, and only
experimental validation distinguishes them.

## The helix problem

A persistent and diagnostic issue: unconditional protein generative models
over-produce all-$\alpha$ structures.

Why:

- **Helices are local.** A helix is determined by consecutive backbone torsions,
  so a model can produce one without any long-range coordination. $\beta$-sheets
  require pairing strands that may be far apart in sequence, in the right
  register and the right direction.
- **Predictors are confident about helices.** So helical designs score well on
  scTM, and any filter based on self-consistency selects for them.
- **The training distribution is not the problem.** The PDB has plenty of
  $\beta$-rich structures; the bias is introduced by the generation and filtering
  process, not inherited.

Consequences for reading a paper: check the secondary-structure composition of
the generated set. A design method that reports high designability on an
overwhelmingly helical output set has demonstrated less than the number suggests.
Explicit secondary-structure conditioning can force $\beta$ content, and the
useful question is what the designability rate is *conditional on* being
$\beta$-rich.

## Where this leaves de novo enzyme design

Worth a note because it is the goal that most obviously remains unsolved.

Scaffolding a catalytic motif is now routine — the geometry can be held to
sub-Ångström accuracy and the scaffold will express and fold. Designed enzymes
nonetheless remain far less active than natural ones, typically by orders of
magnitude in $k_{\text{cat}}/K_M$.

The gap is informative about what structure-based design can and cannot express.
Catalysis is not a static geometry; it requires stabilising a *transition state*,
which means the enzyme must have the right dynamics, the right electrostatic
preorganisation, and often conformational changes coupled to the reaction
coordinate. A model trained on ground-state structures from the PDB has no
representation of any of that.

This is the clearest example in the field of a place where the physics that was
abstracted away in modules 6 and 7 comes back. It connects directly to module 25:
if you want to design for dynamics, you need models of ensembles and free
energies, not of single structures.
