## CryoDRGN against NeRF: the differences that matter

The comparison is standard and mostly right, but the differences determine the
method's design.

| | NeRF | CryoDRGN |
|---|---|---|
| Field represents | Radiance and density at a 3-D point | Fourier coefficient of Coulomb potential at a 3-D frequency |
| Domain | Real space | Fourier space |
| Rendering | Nonlinear volume rendering integral along rays | A planar slice, by the Fourier slice theorem |
| View dependence | Yes — appearance depends on view direction | No — the object is the same from all sides |
| Occlusion | Yes | No — electrons pass through |
| Camera poses | Known from structure-from-motion | Unknown, must be estimated |
| SNR | High | 0.01–0.1 |
| Scene | One static scene | A continuum of scenes, one latent per observation |

The two rows that dominate: rendering is *linear and cheap* here, which is a
large simplification; and poses are *unknown* at terrible SNR, which is a large
complication. NeRF's hard part is rendering; cryoDRGN's hard part is inference
about the nuisance variables.

The shared part is the coordinate network with positional encoding, and it is a
genuine transfer of ideas from computer graphics into structural biology — one of
the clearest cases in this track of a technique crossing fields intact.

## Why spectral bias breaks coordinate networks

The result behind positional encoding, worth knowing because it explains the
choice of encoding bandwidth.

An MLP with standard activations, viewed through the neural tangent kernel, has
an effective kernel that decays quickly with frequency. Training such a network
to fit a target function converges rapidly for low-frequency components and
extremely slowly for high-frequency ones. Fit a network to a natural image with
raw pixel coordinates as input and you get a blurred image, no matter how long
you train.

Fourier feature mapping changes the kernel to be approximately stationary with a
bandwidth set by the frequencies included in $\gamma$. Roughly: **the encoding
determines what the network can represent, and the highest frequency in the
encoding sets the resolution ceiling.**

For cryoDRGN this gives a practical knob. Too few encoding frequencies and the
volume is blurry. Too many and the network overfits noise — which at SNR 0.05 is
a real hazard, and manifests as high-frequency texture in the decoded volumes
that changes randomly with the latent. Implementations therefore scale the
encoding bandwidth with the box size and the target resolution, and often ramp it
during training, fitting low frequencies first.

## Choosing the latent dimension

An underappreciated decision with a real effect on conclusions.

**Too small** (1–2 dimensions): distinct states get collapsed onto one axis, and
you may see a "continuous transition" that is actually two discrete states with
an interpolation artefact between them.

**Too large** (32+): the latent has capacity to encode nuisance variation, and it
will. Structure appears that corresponds to defocus or pose error.

**Typical practice** is 8–10 dimensions, with the visualisation done on the first
few principal components. A useful diagnostic is to fit at several latent
dimensions and check that the major features of the embedding are stable. Features
that appear only at high latent dimension are suspect.

Note the epistemics here: the latent dimension is a modelling choice that
constrains the conclusion, and it is chosen by the analyst. This is not a defect
unique to cryoDRGN — the number of classes in classical 3-D classification is the
same kind of choice — but it means "the data contains a continuum" is partly a
statement about the model.

## The relationship to classical 3-D classification

Worth being precise about, since the comparison is the natural baseline.

**3-D classification** (RELION, cryoSPARC) fits $K$ independent volumes and a
per-particle assignment, by expectation–maximisation. It is a mixture model.

**CryoDRGN** fits one volume-valued function of a continuous latent. It is a
latent-variable model with a continuous latent.

Consequences:

- For genuinely discrete heterogeneity — a subunit present or absent — 3-D
  classification is well matched, robust, and interpretable. CryoDRGN will also
  find it, appearing as separated clusters in the latent space.
- For continuous motion, 3-D classification must approximate a continuum by
  $K$ discrete bins, which wastes particles (each class gets $N/K$ of them) and
  imposes an arbitrary discretisation. CryoDRGN shares statistical strength
  across the continuum: every particle informs the whole function.
- 3-D classification produces $K$ independently refined maps whose resolution is
  established by the standard FSC procedure. CryoDRGN's decoded volumes are
  outputs of a fitted model, and assigning them a resolution is not
  straightforward — a real limitation when the map has to be deposited and
  interpreted.

That last point is why practical workflows often use cryoDRGN as a *discovery*
tool: find the states, extract the particles belonging to each, and refine them
conventionally to produce a deposited map with a defensible resolution estimate.

**The comparators to know by name**, since a paper in this area will be measured
against them: cryoSPARC's **3D variability analysis** (Punjani & Fleet, *J Struct
Biol* 2021), which fits a linear subspace of volumes rather than a neural field
and is correspondingly more interpretable and less expressive; **cryoDRGN2**
(ICCV 2021), which adds pose search so poses need not be supplied;
**cryoDRGN-AI** / DRGN-AI (*Nature Methods* 2025), the *ab initio* version that
module 20 takes up; and **RECOVAR** (*Nature Methods* 2025), which recovers a
covariance-based linear representation with uncertainty estimates. The honest
summary as of late 2026 is that the linear methods are easier to trust and the
neural ones see more, and serious papers run both.

## Amortised inference and its cost

**Definition (amortised inference):** fitting one network that maps an
observation to its posterior over latents, rather than running a separate
optimisation per observation. The cost of inference is paid once, at training
time, and *amortised* over every subsequent observation — hence the name.
CryoDRGN's encoder is exactly this.

The benefit is speed and scaling — a million particles is a million forward
passes rather than a million optimisations.

The cost is the **amortisation gap**: the encoder's output is not the optimal
latent for that particle, only a good approximation, and the gap can be
systematic. For particles that are unusual — a rare state, a poorly picked box —
the encoder may map them to a generic region of the latent space, hiding exactly
the rare states you were looking for.

**Key idea:** Amortised inference is biased toward the typical. An encoder is
trained to do well on average over the dataset, so it will spend its capacity on
the bulk of the distribution and map outliers to wherever the bulk lives — which
means the bias is worst precisely on rare states, the thing a heterogeneity
analysis exists to find. Any result of the form "we found no rare state" from a
purely amortised method is weak evidence. Methods
that combine amortised encoding with per-particle refinement of the latent get the
best of both, at more cost, and this is one of the directions the field has moved
since.

## What "continuous heterogeneity" is and is not

A caution about interpretation that recurs in every paper using these methods.

Observing a continuum in a latent space means the *dataset* contains particles
spanning a continuum of appearances. It does not by itself establish that the
molecule undergoes a continuous physical motion between the endpoints, and it
certainly does not establish the pathway or the free-energy profile.

What a cryo-EM dataset is: a snapshot of an equilibrium ensemble, frozen. The
population of each state should relate to its Boltzmann weight — which is a
genuinely exciting prospect, since it would make cryo-EM a route to free-energy
differences. But the relationship is corrupted by the freezing process itself
(the air–water interface can select conformations), by particle picking (which
may miss unusual-looking states), and by the reconstruction (which may fail to
align rare states).

So: a trajectory decoded from a latent space is a *visualisation of a continuum
of fitted volumes*, not a movie of a molecule moving. Papers are generally careful
about this in the text and produce movies anyway, which is how the
over-interpretation propagates. Module 25's free-energy discussion is the right
frame for what it would take to make the population claim quantitative.
