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
Grant and Grigorieff's critical-exposure measurements put the dose at which 4 Å
information has decayed to $1/e$ at about 5 e⁻/Å², so a few electrons per
square Ångström is already enough to degrade detail at that scale. So the
exposure is kept low, each image is dominated by shot noise, and the signal is
recovered by **averaging over hundreds of thousands of particles**.

**Key idea:** Every hard thing about cryo-EM descends from the dose limit. You
cannot have a good image of one particle, ever, at any price — so the method
must be statistical, which forces the large datasets, which forces the
pose-estimation problem, which is what makes the field
machine-learning-shaped. Read the rest of this module as consequences of one
number.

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

**Theorem (Fourier slice):** The 2-D Fourier transform of a projection of a 3-D
function equals a central planar slice through the 3-D Fourier transform of that
function, taken perpendicular to the projection direction:
$$\widehat{P_R V}(k_x, k_y) = \hat{V}\!\left(R^\top (k_x, k_y, 0)^\top\right).$$

It is a one-line proof once you write both transforms out, and it is worth doing
rather than reading, because the whole of cryo-EM reconstruction is this
statement.

> **Derivation (Fourier slice theorem):** Take $R = I$ without loss of generality (rotating $V$ rotates $\hat V$ the same way). The projection along $z$ is $p(x,y) = \int V(x,y,z)\,dz$. Its 2-D transform is
> $$\hat p(k_x,k_y) = \iint p(x,y)\,e^{-2\pi i (k_x x + k_y y)}\,dx\,dy = \iiint V(x,y,z)\,e^{-2\pi i (k_x x + k_y y)}\,dx\,dy\,dz.$$
> Now write down the 3-D transform of $V$ and set $k_z = 0$:
> $$\hat V(k_x,k_y,0) = \iiint V(x,y,z)\,e^{-2\pi i (k_x x + k_y y + 0\cdot z)}\,dx\,dy\,dz.$$
> The two right-hand sides are **the same triple integral**, character for character, because $e^{-2\pi i \cdot 0 \cdot z} = 1$. So $\hat p(k_x,k_y) = \hat V(k_x,k_y,0)$, and the general $R$ follows by rotating coordinates.
>
> Note where the content is. Projection integrates away $z$; evaluating at $k_z = 0$ integrates away $z$ with a weight of exactly 1. **Losing a dimension in real space and sampling a plane in Fourier space are literally the same operation**, which is why no approximation enters anywhere and why the theorem holds for any $V$ with a transform at all.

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

with $\lambda$ the electron wavelength (0.0197 Å at 300 kV, from the
relativistic de Broglie relation), $\Delta z$ the defocus, $C_s$ the spherical
aberration (about 2.7 mm on a Titan Krios), and $A$ the fractional amplitude
contrast (typically 0.07–0.10). $\chi$ is the **wave aberration function**: the
phase, in radians, that the lens adds to a ray leaving the specimen at spatial
frequency $|\mathbf{k}|$ relative to one leaving along the axis.

Where does the first zero sit, and what sets it? That one number is the whole
practical content of the formula — it is the frequency above which the image
starts recording with alternating sign. Try to get it from $\chi$ before opening
the box; you only need to ask when $\sin\chi$ first vanishes.

> **Derivation (the first CTF zero, and why Scherzer defocus is not what cryo-EM uses):** Set $A = 0$ and ignore the $C_s$ term for a moment, so $\mathrm{CTF} \propto \sin\chi$ with $\chi = \pi\lambda\Delta z\,k^2$. The transfer is zero when $\chi = \pi$ (the $\chi = 0$ crossing at $k=0$ is the DC term), so
> $$\pi\lambda\,\Delta z\,k^2 = \pi \;\;\Longrightarrow\;\; k = \frac{1}{\sqrt{\lambda\,\Delta z}} \;\;\Longrightarrow\;\; d = \frac{1}{k} = \sqrt{\lambda\,\Delta z}.$$
> At 300 kV, $\lambda = 0.0197$ Å. A 1 µm defocus is $10^4$ Å, so $d = \sqrt{0.0197 \times 10^4} = \sqrt{197} = 14.0$ Å. At 0.5 µm it is 9.9 Å, at 2 µm 19.9 Å, at 3 µm 24.3 Å. **Every frequency coarser than $d$ is transmitted with a single sign; beyond it the CTF oscillates**, and higher defocus pushes that boundary to coarser resolution — which is exactly the trade: more low-frequency contrast for an earlier onset of oscillation.
>
> *How much did dropping $C_s$ cost?* At $\Delta z = 1$ µm the full $\chi$ reaches $0.997\pi$ at the $C_s$-free zero, so the approximation is off by 0.3%. The $C_s$ term grows as $k^4$ against the defocus term's $k^2$, so it is 3% of the defocus term at 4 Å and 13% at 2 Å: negligible for locating the *first* zero at normal defocus, not negligible for the high-frequency zeros that matter at atomic resolution. That is why CTF-fitting software keeps the term even though hand calculations drop it.
>
> *The Scherzer condition, for contrast.* High-resolution electron microscopy picks the defocus that makes the $C_s$ term cancel the defocus term over the widest possible band, $\Delta z_{\text{Sch}} = \sqrt{1.5\,C_s\lambda}$. With $C_s = 2.7$ mm $= 2.7\times10^7$ Å, that is $\sqrt{1.5 \times 2.7\times10^7 \times 0.0197} = 893$ Å, or **0.09 µm**. Cryo-EM runs at 0.5–3 µm, five to thirty times further out. The reason is the one above: Scherzer optimises the *transfer band*, and cryo-EM needs the low-frequency contrast that lets you find a particle in a field of noise at all, and will pay for it with zeros it can fill in from other images.

Two conventions to pin down before using this formula, both of which differ
between software packages and cause sign errors that are hard to spot:

- **$\Delta z$ is positive for underfocus here.** Underfocus is what
  microscopists actually use, so $\Delta z > 0$ throughout this module. Some
  packages take the opposite sign, which flips $\chi$ and inverts the contrast.
- **The overall sign is a choice.** The leading minus above puts the low-frequency
  transfer negative, which corresponds to protein appearing dark on a light
  background — the convention most cryo-EM images are displayed in.

**Definition (spatial frequency and resolution):** A spatial frequency
$k$ has units of inverse length, and the resolution it corresponds to is simply
$d = 1/k$. So "signal out to 3 Å" means "signal out to $k = 0.333$ Å⁻¹", and
every statement in this module can be read in either language. Two conversions
worth automating: a pixel size $p$ puts the Nyquist limit at $d = 2p$, and a
$B$-factor envelope $\exp(-Bk^2/4)$ attenuates by $\exp(-B/4d^2)$ at
resolution $d$.

Note also that the CTF equation as written has no **envelope**. Real transfer
decays at high frequency from beam coherence, energy spread, specimen motion and
detector response, typically modelled as a Gaussian $\exp(-B k^2/4)$ in
amplitude. The decay is severe where it matters: with $B = 100$ Å², amplitude is
multiplied by 0.78 at 10 Å, 0.21 at 4 Å and 0.06 at 3 Å. The plots below show
the bare oscillation, which is the right thing for seeing where the zeros are
and the wrong thing for judging how much signal survives at high frequency —
that is what the FSC curves in this module's theory notes are for.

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
Taking square roots, the corresponding **amplitude** SNR is 0.1–0.3, meaning the
noise amplitude exceeds the signal amplitude by a factor of 3 to 10 — not by 10
to 100, which is what the power figures look like if you forget to take the
root.

**Pitfall:** Fix the power-versus-amplitude convention before doing any
arithmetic here, because the two gain rules belong to different ones. Averaging
$N$ aligned images multiplies the **power** SNR by $N$ and therefore the
**amplitude** SNR by $\sqrt{N}$. Both statements are correct, and quoting "SNR
improves as $\sqrt{N}$" alongside "SNR is 0.01" silently mixes them — the first
is an amplitude rule and the second a power figure. This track states SNR values
as powers and gains as $\sqrt{N}$, which is the field's usual practice, so to
work out how many particles reach a target: convert both SNRs to amplitudes,
take the ratio, and square it.

That quadratic cost is why datasets contain $10^5$–$10^6$ particles. It is also
why 2-D classification — clustering particles by appearance and averaging within
clusters — is the standard first look at a dataset: a class average of a
thousand particles is the first point in the pipeline where you can see what the
molecule looks like.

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
