# What a cryo-EM dataset actually is

Cryo-EM reconstruction is the most machine-learning-shaped problem in structural
biology: a large dataset of noisy observations, a latent variable per observation,
and a shared underlying signal to recover. It is also the one where getting the
forward model right matters most, because every reconstruction method is
ultimately an inversion of that model.

This module builds the forward model — how a 3-D molecule becomes a 2-D image —
and states the four facts that define the inverse problem.

![Diagram of cryo-EM image formation showing a 3-D Coulomb potential, projection along the beam direction at an unknown orientation, modulation by the contrast transfer function, and addition of heavy noise](/courses/ml-structural-biology/18-cryoem-formation.svg)

*Each stage of the forward model is invertible in principle and lossy in
practice. Reconstruction has to undo all of them at once, without knowing the
orientation.*

## Learning objectives

By the end of this module you should be able to:

- write the image formation model in real and Fourier space;
- state and use the Fourier slice theorem;
- explain the contrast transfer function, why defocus is deliberate, and why
  multiple defocus values are collected;
- quantify the signal-to-noise problem and explain where the dose limit comes
  from;
- describe the joint pose–volume estimation problem and how classical methods
  attack it.

## The specimen and the dose limit

Purified sample is applied to a grid, blotted to a thin film, and plunged into
liquid ethane fast enough that water forms **vitreous ice** — a glass, not
crystalline ice, so there is no diffraction from the solvent and no ice crystal
damage to the molecules. The molecules are trapped in random orientations,
frozen in whatever conformations they occupied in solution.

Then they are imaged with a transmission electron microscope at an electron dose
of roughly **20–60 e⁻/Å²** over the whole exposure.

That number is the origin of every difficulty that follows. Electrons deposit
energy; a dose high enough to give a clean image of a single protein destroys it
long before the image is recorded. High-resolution information is lost first —
by a few e⁻/Å², detail beyond about 4 Å is already degraded. So the exposure is
kept low, each image is dominated by shot noise, and the signal is recovered by
**averaging over hundreds of thousands of particles**.

Return to the micrograph from module 3 and note what the individual particles
look like: barely distinguishable smudges. That is the input.

## The forward model

To a good approximation for a thin, weakly scattering specimen (the **weak phase
object approximation**), a recorded particle image is

$$I(\mathbf{r}) = \big[\mathrm{PSF} * P_{R}V\big](\mathbf{r} - \mathbf{t}) + \eta(\mathbf{r})$$

where

- $V: \mathbb{R}^3 \to \mathbb{R}$ is the molecule's **Coulomb potential** — the
  quantity electrons scatter from, the analogue of electron density in
  crystallography;
- $P_R$ is **projection** along the beam direction after rotating the molecule by
  $R \in SO(3)$: $[P_R V](x,y) = \int V(R^\top \mathbf{r})\,dz$;
- $\mathrm{PSF}$ is the microscope's point spread function;
- $\mathbf{t} \in \mathbb{R}^2$ is an in-plane translation (the particle is not
  perfectly centred in its box);
- $\eta$ is noise, dominated by shot noise plus contributions from the ice.

In Fourier space, convolution becomes multiplication and the model is cleaner:

$$\hat{I}(\mathbf{k}) = \mathrm{CTF}(\mathbf{k})\cdot \widehat{P_R V}(\mathbf{k})\cdot e^{-2\pi i \mathbf{k}\cdot\mathbf{t}} + \hat{\eta}(\mathbf{k})$$

This is the equation every reconstruction algorithm inverts, and it is the
equation cryoDRGN's decoder evaluates directly in the next module.

## The Fourier slice theorem

The result that makes 3-D reconstruction from 2-D images possible.

> The 2-D Fourier transform of a projection of a 3-D function equals a central
> planar slice through the 3-D Fourier transform of that function, taken
> perpendicular to the projection direction.

$$\widehat{P_R V}(k_x, k_y) = \hat{V}\!\left(R^\top (k_x, k_y, 0)^\top\right)$$

The proof is two lines: projecting along $z$ in real space is evaluating at
$k_z = 0$ in Fourier space, because
$\int V(x,y,z)\,dz = \hat{V}\text{-transform evaluated with }k_z = 0$ along that
axis.

The consequence reframes the whole problem. Each particle image, once you know
its orientation, gives you the values of $\hat{V}$ on one plane through the
origin. Collect enough images at enough orientations and you fill in $\hat{V}$
throughout Fourier space; inverse transform and you have the molecule.

Three practical facts follow immediately:

- **Orientation coverage is what matters.** If particles adopt a preferred
  orientation on the grid — extremely common — some regions of Fourier space are
  never sampled, and the reconstruction is anisotropically blurred in a
  characteristic way.
- **Low frequencies are oversampled.** Every slice passes through the origin, so
  the centre of Fourier space is covered by every image while the outer shells
  are covered sparsely. Resolution is limited at high frequency partly for this
  reason.
- **Working in Fourier space is natural.** This is why cryoDRGN's decoder outputs
  $\hat{V}$ rather than $V$: given a pose, generating an image is then evaluating
  the decoder on a rotated plane, with no integration.

## The contrast transfer function

The most counterintuitive part of the forward model, and the one that most
confuses people arriving from computer vision.

Proteins are almost transparent to electrons — they change the electron wave's
*phase*, not its amplitude. A perfectly focused image of a pure phase object has
almost no contrast at all. So microscopists **deliberately defocus**, which
converts phase differences into detectable intensity variations.

The cost is that this conversion is frequency-dependent and oscillatory:

$$\mathrm{CTF}(\mathbf{k}) = -\sqrt{1-A^2}\,\sin\chi(\mathbf{k}) - A\cos\chi(\mathbf{k}), \qquad \chi(\mathbf{k}) = \pi\lambda\,\Delta z\,|\mathbf{k}|^2 - \tfrac{\pi}{2}C_s\lambda^3|\mathbf{k}|^4$$

with $\lambda$ the electron wavelength (about 0.0197 Å at 300 kV), $\Delta z$ the
defocus, $C_s$ the spherical aberration, and $A$ the fractional amplitude
contrast (typically 0.07–0.10).

Two conventions to pin down before using this formula, both of which differ
between software packages and cause sign errors that are hard to spot:

- **$\Delta z$ is positive for underfocus here.** Underfocus is what
  microscopists actually use, so $\Delta z > 0$ throughout this module. Some
  packages take the opposite sign, which flips $\chi$ and inverts the contrast.
- **The overall sign is a choice.** The leading minus above puts the low-frequency
  transfer negative, which corresponds to protein appearing dark on a light
  background — the convention most cryo-EM images are displayed in.

Note also that the equation as written has no **envelope**. Real transfer decays
at high frequency from beam coherence, energy spread, specimen motion and
detector response, typically modelled as a Gaussian $\exp(-B k^2/4)$ in
amplitude. The plots below show the bare oscillation, which is the right thing
for seeing where the zeros are and the wrong thing for judging how much signal
survives at high frequency — that is what the FSC curves later in this module
are for.

What this does to the data:

- **It oscillates.** As $|\mathbf{k}|$ grows, $\sin\chi$ swings between $+1$ and
  $-1$. Information at frequencies where the CTF is positive is recorded with one
  sign; where negative, with inverted contrast.
- **It has zeros.** At every crossing, $\mathrm{CTF}(\mathbf{k}) = 0$ and the
  information at that spatial frequency is *destroyed* — not attenuated, absent.
- **The zero locations depend on defocus.** This is why datasets are collected
  across a range of defocus values (commonly 0.5–3 µm): a frequency lost in one
  image is recorded in another.
- **It is visible in the data.** The power spectrum of a micrograph shows
  concentric rings — **Thon rings** — which are the CTF's oscillations. Fitting
  them is how $\Delta z$ is estimated per micrograph, and it is a solved
  preprocessing step.

![Two plots: the contrast transfer function against spatial frequency for defocus values of 0.5, 1 and 2 micrometres, oscillating between plus and minus one with zeros at different places for each; and the resolution of the first zero against defocus, with a square-root approximation overlaid](/courses/ml-structural-biology/18-ctf-curves.svg)

*Evaluated directly from the equation above at 300 kV. Read two things off the
left panel: the zeros of the three curves land in different places, which is the
whole justification for collecting across a defocus range; and higher defocus
oscillates faster, so it buys low-frequency contrast at the cost of losing
high-frequency information sooner. Regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

Reconstruction handles the CTF by including it in the forward model and letting
the fit account for it (a Wiener-filter-like weighting), rather than trying to
divide it out — division blows up at the zeros.

Two consequences for anyone building a learned method here: **you must model the
CTF explicitly**, because a network asked to learn it from data would be learning
a known physical function; and **each particle has its own CTF parameters**, since
defocus varies across a micrograph and with the specimen's tilt.

## The signal-to-noise problem

Concretely: at typical dose, the SNR of a single particle image is on the order
of $0.01$–$0.1$ as a ratio of **powers** — signal variance over noise variance.
In amplitude that is a factor of 3 to 10, not 10 to 100.

Fix that convention before doing any arithmetic here, because the two gain rules
belong to different ones. Averaging $N$ aligned images multiplies the **power**
SNR by $N$ and therefore the **amplitude** SNR by $\sqrt{N}$; both are correct,
and quoting "SNR improves as $\sqrt{N}$" alongside "SNR is 0.01" silently mixes
them. This track uses the power convention for stated SNR values and the
$\sqrt{N}$ rule for gains, which is the usual practice in the field — so when you
compute how many particles you need to reach a target, work in amplitude and
square at the end. It is why datasets contain $10^5$–$10^6$ particles. It is also why 2-D classification — clustering
particles by appearance and averaging within clusters — is the standard first
look at a dataset: a class average of a thousand particles is the first point in
the pipeline where you can see what the molecule looks like.

This is what all that averaging buys — a density map, which is the actual output
of a reconstruction:

![A cryo-EM density map of the Plasmodium falciparum 80S ribosome rendered as an isosurface, showing a dense mass of resolved RNA and protein backbone traces, with a small red patch marking the bound emetine molecule](/courses/ml-structural-biology/map-ribosome-emetine-emd2660.png)

*EMDB entry EMD-2660: the 3.2 Å map of the Plasmodium falciparum 80S ribosome
bound to the antiprotozoan drug emetine (Wong, Bai, Brown, Fernandez, Hanssen,
Condron, Tan, Baum and Scheres, 2014). The red patch is the drug. Note what a map
is and is not — a scalar field sampled on a grid, not a set of atoms. Turning it
into atoms is module 20's problem.*

The SNR problem interacts badly with the next one. You need to align particles to
average them, and you need to average them to see them well enough to align.

## Unknown pose: the hard part

For each particle image the following are unknown:

| Unknown | Dimensions |
|---|---|
| Orientation $R \in SO(3)$ | 3 |
| In-plane translation $\mathbf{t}$ | 2 |
| Defocus (fitted per micrograph, refined per particle) | 1 |
| Conformational state, if heterogeneous | unknown, possibly continuous |

So the estimation problem is: recover a 3-D volume from $10^6$ images, each with
5+ unknown nuisance parameters, at SNR below 0.1. **The volume and the poses must
be estimated jointly**, because the pose is only meaningful relative to a volume
and the volume can only be assembled once poses are known.

The classical approach is alternating optimisation, and modern implementations
(RELION, cryoSPARC) formulate it as maximum *a posteriori* estimation solved by
expectation–maximisation:

- **E-step**: for each image, compute a posterior distribution over poses given
  the current volume — in practice by correlating the image against projections
  of the current volume over a grid of orientations.
- **M-step**: update the volume by inserting each image's Fourier slice at its
  pose, weighted by the posterior and by the CTF.

This works, and its weakness is the same as any alternating scheme: it needs a
starting volume, and it converges to whatever basin that starting volume sits in.
A bad initial model produces a confidently wrong reconstruction, and the
literature contains famous examples. **Ab initio** reconstruction — starting with
no initial model — is therefore a distinct and harder problem, which module 20
takes up.

## Heterogeneity

The final complication, and the one modules 19 and 20 are about.

Standard reconstruction assumes every particle is the same molecule in the same
conformation, and averages accordingly. Real samples are not like that:

- **Compositional heterogeneity** — a subunit or ligand present in some particles
  and absent in others.
- **Discrete conformational heterogeneity** — two or three distinct states.
- **Continuous conformational heterogeneity** — a domain that swings through a
  continuum of positions.

Averaging across states blurs exactly the regions that move, which are usually
the functionally interesting ones. Classical treatments — 3-D classification into
$K$ discrete classes, or multi-body refinement of rigid subunits — impose a model
of the heterogeneity in advance.

The continuous case is where learned methods entered, and cryoDRGN is the
canonical answer.

## Recap

- Low dose is forced by radiation damage, giving single-particle SNR of 0.01–0.1
  and requiring averaging over $10^5$–$10^6$ particles.
- The forward model is: rotate, project, multiply by the CTF in Fourier space,
  add noise.
- The Fourier slice theorem makes each image a central plane of the volume's
  Fourier transform, so reconstruction is filling Fourier space — and orientation
  coverage determines what gets filled.
- Defocus is deliberate because proteins are phase objects; the resulting CTF
  oscillates and has zeros, so multiple defocus values are collected and the CTF
  is modelled rather than divided out.
- Pose is unknown per particle, so volume and poses must be estimated jointly;
  expectation–maximisation solves this but depends on a starting volume.
- Real samples are heterogeneous, and averaging over states blurs the parts that
  move.

Next: what happens when you replace the volume with a neural network and the
conformational state with a latent variable.
