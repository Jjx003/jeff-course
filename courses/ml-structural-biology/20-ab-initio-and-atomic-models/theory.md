## The cost of exhaustive pose search

Worth quantifying, because it explains every algorithmic trick in this area.

Discretising $SO(3)$ at angular spacing $\Delta$ gives roughly

$$N_{\text{orient}} \approx \frac{8\pi^2}{\Delta^3}\ \text{(in radians)} \approx \frac{360^3 \cdot 8\pi^2}{(2\pi)^3 \Delta_{\deg}^3}$$

Put numbers through it rather than reaching for round powers of ten, because the
formula is doing real work: at 15° the spacing in radians is $0.262$, and
$8\pi^2/0.262^3 \approx 4.4\times10^3$. Then

| Angular spacing | Orientations |
|---|---|
| 15° | $\sim 4.4\times10^3$ |
| 7.5° | $\sim 3.5\times10^4$ |
| 3.75° | $\sim 2.8\times10^5$ |

Halving the angular step multiplies the count by 8, so the whole table is one
number and a factor.

Add in-plane translations — say a $\pm$10-pixel search at 1-pixel steps, so
$21^2 \approx 440$ shifts — and you have on the order of $10^7$ candidate poses
per particle if done naively, times $10^6$ particles, times tens of iterations.
Impossible without structure.

The tricks that make it tractable:

- **Frequency-limited search.** Correlate using only low-frequency components
  first. The landscape is smoother, the images are smaller, and the correct pose
  is localised to a region that can then be refined at higher frequency. This is
  a coarse-to-fine strategy and it is the single biggest saving.
- **In-plane rotation and translation by FFT.** Translational correlation over all
  shifts is one FFT-based cross-correlation rather than a loop over shifts, and
  in-plane rotation can be handled efficiently in polar coordinates.
- **Branch and bound.** Bound the achievable correlation for a region of pose
  space and prune regions that cannot contain the maximum.
- **Importance sampling across iterations.** After the first iterations, the pose
  posterior is concentrated, so subsequent searches are local.

CryoDRGN-AI's hybrid strategy sits inside this tradition: it keeps search where
search is needed and replaces the rest with gradients, rather than trying to make
everything differentiable.

## Why not make pose differentiable and backpropagate?

A natural machine-learning instinct, and it has been tried repeatedly. The
reasons it does not work on its own are instructive.

**The landscape is genuinely non-convex in the variable of interest.** Unlike
most deep-learning optimisation, where non-convexity in high dimensions turns out
to be benign, this is a low-dimensional problem (3 rotational degrees of freedom)
with real, well-separated local optima. In low dimensions, local minima are not
saved by high-dimensional geometry.

**Symmetry creates exact duplicates.** A $C_n$-symmetric molecule has $n$ exactly
equivalent orientations, and a pseudo-symmetric one has near-equivalent ones
separated by barriers.

**The noise dominates the gradient for a single particle.** At SNR 0.05, one
particle's correlation surface is mostly noise. The signal appears only in
aggregate, but pose is a per-particle variable, so there is no aggregate to
average over for that variable.

**Amortised pose prediction** — training an encoder that outputs pose from an
image, as cryoDRGN does for the conformational latent — has been explored and
runs into the symmetry problem: the encoder must output a distribution over
$SO(3)$ rather than a point, and representing multimodal distributions on $SO(3)$
is its own research problem.

**Key idea:** Differentiability is not the same as optimisability. A smooth
parameterisation of a rough objective buys you a gradient that exists and points
nowhere useful. The machine-learning reflex — make it differentiable and
backpropagate — works because high-dimensional non-convexity is usually benign,
and pose is the counterexample: three dimensions, real local optima, and a
per-particle variable with no aggregate to average the noise over.

## How ModelAngelo turns density into a sequence query

The protein identification result deserves unpacking, since it is the most novel
capability and the mechanism is not obvious.

Step one: build a backbone into the density without a sequence. The geometry —
$C_\alpha$ spacing of 3.8 Å, backbone dihedral preferences, secondary structure —
is enough to trace a chain even when you cannot read the residue types.

Step two: at each position, the network outputs a *distribution* over the 20
amino acids from the local density. At 3 Å, a tryptophan and a glycine are
clearly different in size and shape; a leucine and an isoleucine are not. So the
per-position distribution is informative but far from certain.

Step three: assemble those per-position distributions into a profile — formally
a hidden Markov model, the same object a sequence-profile search like HMMER
uses. Step four: search that profile against a sequence database.

The reason this works despite per-position uncertainty is the same reason profile
searches beat single-sequence searches: **uncertainty at individual positions
averages out over a long enough chain.** A 200-residue profile, even with modest
per-position information, is a highly specific query.

This is a genuinely new use of a density map, and it changes what a cryo-EM
experiment can be — from "determine the structure of this known protein" to
"determine what is in this sample and what it looks like".

## Guidance schedules, concretely

CryoBoltz's multiscale guidance is a specific instance of a general design
problem: how should guidance strength vary along the diffusion trajectory?

The reasoning:

- **Early** ($t$ near the noise end): the structure is a diffuse cloud with no
  meaningful local geometry. Fine-grained density fitting is meaningless. What is
  useful is a coarse constraint — put the mass roughly where the density is.
- **Late** ($t$ near data): the structure is nearly formed and local geometry is
  meaningful, so local density fitting can place side chains and refine backbone
  positions.

CryoBoltz implements this with two genuinely different objectives rather than one
objective at two blur levels — which is worth knowing, because "low-pass the map
early, use the full map late" is the obvious guess and not what the paper does.

**Global guidance** converts the map into a **point cloud** by $k$-means over
voxels weighted by density, and then matches the predicted atoms to that cloud
under a **Sinkhorn divergence** — an entropically regularised optimal-transport
cost. That is a shape-matching objective with no notion of which atom belongs
where, which is exactly right when the structure is still a diffuse cloud.
**Local guidance** takes over later and does something subtler than "score the
density where the atoms are": it *renders a simulated map* from the predicted
atoms — a Gaussian per atom, blurred by a B-factor — and takes the gradient of
the squared difference between that simulated map and the observed one. The
distinction matters, because scoring density at atom centres rewards an atom for
sitting on a peak while rendering-and-comparing also penalises density the model
*failed* to account for.

On experimental maps the trajectory runs in four phases: 100 unguided steps to
let the model establish a topology, 50 steps of global guidance, 25 of local
guidance, and 25 of relaxation with guidance withdrawn so the structure can
settle back onto the model's own distribution. (The paper's schedule for
synthetic maps is 125/25/25/25 — the real-data case needs the longer global
phase, which is itself a small piece of evidence about how much harder real maps
are.) The underlying predictor is Boltz-1.

Two points generalise. First, the unguided prefix matters — guiding from step
zero pushes the sampler off-distribution before it has anything to be pushed. So
does the relaxation suffix, for the same reason in reverse. Second, this mirrors
the coarse-to-fine progression diffusion sampling follows on its own, which is
why the schedule is natural rather than a hyperparameter to tune blindly.

The same pattern appears in the frequency-limited pose search above, and in
AlphaFold2's recycling. **Coarse-to-fine is the recurring structure of every
successful method in this section**, because the underlying problem — a rough
landscape at fine scales and a smooth one at coarse scales — is the same.

## Validation for a guided or automated model

Both routes in this module produce atomic coordinates that no human inspected
residue by residue. The validation question is therefore sharper than usual.

The standard tools, and what each catches:

| Check | Catches |
|---|---|
| Map-to-model FSC | Global agreement between model and density |
| Local density correlation per residue | Which regions the map actually supports |
| MolProbity score, Ramachandran and rotamer outliers | Chemical implausibility |
| Clashscore | Atoms overlapping |
| $Q$-score | Resolvability of each atom in the map |
| Held-out half-map validation | Whether the model was overfitted to one half |

The one that matters most for a guided model is **per-residue density
correlation**, because it is the only one that distinguishes evidence from prior.
A guided structure predictor will produce excellent MolProbity statistics
everywhere — its prior is a model trained on well-refined structures — so
chemical validity tells you nothing about whether a region was determined by the
experiment.

A reasonable standard, and one worth arguing for in a seminar: **any automatically
built or guided model should be deposited with a per-residue measure of density
support**, so downstream users can tell which parts are observations and which
are the model's expectations. This is the same request module 3 made about
resolution and B-factors, arriving in a new form because a new kind of prior is
now doing the interpolation.
