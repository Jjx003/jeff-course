## What the Fourier slice theorem buys a generative model

The theorem itself is proved in the main article; what follows is the
consequence that actually shapes the architecture of every learned
reconstruction method in modules 19 and 20.

**Why this makes generative modelling of images cheap.** To render an image from
a volume model at pose $R$, you do not integrate along a ray. You evaluate
$\hat{V}$ on the rotated plane, multiply by the CTF, and inverse transform. If
$\hat{V}$ is a neural network taking a 3-D frequency coordinate, that is one
batched forward pass over the pixels of the plane. This is precisely cryoDRGN's
decoder, and the reason it is in Fourier space rather than real space.

## Sampling: pixel size, box size, Nyquist

The arithmetic every cryo-EM practitioner has memorised.

**Nyquist.** With pixel size $p$ Å, the highest representable spatial frequency
is $1/(2p)$, so the finest resolvable detail — the **Nyquist limit** — is $2p$ Å.
A 1.0 Å/pixel image can support at best a 2.0 Å reconstruction.

**Box size.** The particle must fit in its box with room for delocalised signal:
defocus spreads information away from the particle by roughly
$\Delta z \lambda |\mathbf{k}|$, so at high defocus the box must be noticeably
larger than the particle. A rule of thumb is a box 1.5–2× the particle diameter.

**Cost.** Memory and compute scale as the box volume, $D^3$ for a $D^3$ voxel
grid. Doubling the box is 8× the memory. Practical box sizes run 128 to 512.

**Downsampling.** Early processing stages routinely downsample to a coarse pixel
size — say 4 Å/pixel — because alignment only needs low-frequency information and
the cost saving is large. Heterogeneity analysis is often done at coarse
sampling for the same reason, with a final refinement at full sampling.

Worked example: a 200 Å particle, pixel size 1.5 Å, box 256. Box side is
$256 \times 1.5 = 384$ Å — comfortably twice the particle. Nyquist is 3.0 Å, so
this dataset cannot support a 2.5 Å map without re-extracting at a finer pixel
size.

## Why the CTF has the form it does

The phase shift $\chi(\mathbf{k})$ comes from the optical path difference for a
wave scattered through an angle corresponding to spatial frequency $\mathbf{k}$.

Two contributions:

- **Defocus** contributes $\pi\lambda\,\Delta z\,|\mathbf{k}|^2$. Quadratic in
  frequency, and linear in defocus.
- **Spherical aberration** contributes $-\tfrac{\pi}{2}C_s\lambda^3|\mathbf{k}|^4$.
  Quartic, and fixed by the lens ($C_s \approx 2.7$ mm on a current uncorrected
  high-end instrument such as a Titan Krios, near
  zero on aberration-corrected ones).

The recorded contrast is then $\sin\chi$ for the phase-contrast part plus
$\cos\chi$ for the small amplitude-contrast part.

**Reading the first zero in both languages.** The main article derives
$d = \sqrt{\lambda\,\Delta z}$, which is 14 Å at 300 kV and 1 µm defocus. Note
how to say what that means, because this is the easiest mistake to make in the
whole topic. A 1 µm defocus image transmits every spatial frequency *coarser*
than 14 Å with the same sign, and oscillates in sign at frequencies finer than
that. Say it in resolution and the word is "coarser"; say it in spatial
frequency and the word is "below" — $d = 1/k$, so the two conventions run in
opposite directions, and swapping them mid-sentence inverts the claim.

This is the trade-off in choosing defocus. **High defocus** gives strong
low-frequency contrast — particles are easy to see and align — but the first zero
moves to low frequency and the oscillations are dense at high frequency.
**Low defocus** preserves high-frequency information cleanly but makes particles
nearly invisible. Datasets therefore span a range, and modern workflows push
toward lower defocus as detectors and alignment improve.

## Motion correction and per-particle refinements

Two preprocessing steps that matter because they set the resolution ceiling
before any reconstruction algorithm runs.

**Beam-induced motion.** The specimen physically moves during exposure — the ice
deforms as electrons deposit energy. The direct-electron counting detectors that
arrived in 2012–13 — the hardware change Kühlbrandt named the "resolution
revolution" in *Science* in 2014 — record the exposure as a movie of many frames
rather than one integrated image, and motion correction estimates and removes
the drift, locally as well as globally. Without it, the image is a blurred
average over the motion and high-resolution information is gone.

**Dose weighting.** Because high-resolution information is destroyed first,
later movie frames contribute less at high frequency. Dose weighting filters each
frame by an exposure-dependent function before summing, so early frames dominate
the high-frequency content.

**Per-particle CTF and higher-order aberrations.** Defocus varies across a
micrograph, particles sit at different heights in the ice, and beam tilt
introduces odd aberrations. Refining these per particle or per optics group is
routinely worth several tenths of an Ångström.

The point for a methods-minded reader: a substantial fraction of the "resolution
revolution" was preprocessing and detector physics, not reconstruction
algorithms. A new reconstruction method should be compared against a modern
pipeline with all of this applied, and comparisons against unmotion-corrected
data are not informative.

## Preferred orientation, and what it does to a map

Particles frequently adopt preferred orientations at the air–water interface.
The consequence in Fourier space is direct: the slices cluster, so some regions
are densely sampled and others are empty.

Symptoms in a reconstruction: smearing along one direction, secondary-structure
elements that look fine in one view and stretched in another, and an FSC curve
that is optimistic relative to the map's usable quality (because FSC is a global
average over shells, and a shell can be well-determined in most directions and
empty in a few).

It is worth knowing what an FSC curve looks like and how a single resolution
number is extracted from one, precisely so that you can see how much the number
throws away.

**Definition (Fourier shell correlation):** split the particles into two halves,
reconstruct each independently, and for each shell of spatial frequency compute
the normalised complex correlation between the two half-maps' coefficients in
that shell. The result is a curve from 1 at low frequency to 0 at high. The
reported resolution is the frequency at which the curve falls through a threshold
— and that threshold is **0.143**, which looks arbitrary until you work out
where it comes from.

> **Derivation (why 0.143):** Let $\mathrm{SSNR}$ be the spectral signal-to-noise ratio in a shell. For two independent half-maps with the same signal and independent noise, the standard relation is
> $$\mathrm{FSC}_{1/2} = \frac{\mathrm{SSNR}_{1/2}}{1 + \mathrm{SSNR}_{1/2}} \;\;\Longleftrightarrow\;\; \mathrm{SSNR}_{1/2} = \frac{\mathrm{FSC}_{1/2}}{1 - \mathrm{FSC}_{1/2}}.$$
> Now note what you actually deposit: not a half-map but the **full** map, built from twice as many particles. Noise variance falls as $1/N$ while signal is unchanged, so $\mathrm{SSNR}_{\text{full}} = 2\,\mathrm{SSNR}_{1/2}$.
>
> Rosenthal and Henderson (2003) then asked what full-map quality you want to declare as the resolution limit, and chose the frequency at which the full map correlates with the *true* structure at 0.5 — the same half-correlation standard crystallography had long used. The correlation of a noisy map with the noise-free signal is
> $$C = \sqrt{\frac{\mathrm{SSNR}_{\text{full}}}{1 + \mathrm{SSNR}_{\text{full}}}}.$$
> Set $C = 1/2$ and solve backwards. $C^2 = 1/4$ gives $\mathrm{SSNR}_{\text{full}} = 1/3$, so $\mathrm{SSNR}_{1/2} = 1/6$, so
> $$\mathrm{FSC}_{1/2} = \frac{1/6}{1 + 1/6} = \frac{1}{7} = 0.1429.$$
>
> **0.143 is exactly $1/7$.** And the old 0.5 half-map criterion, read through the same chain, corresponds to a full-map-versus-truth correlation of $\sqrt{2/3} = 0.82$ — far stricter than anyone intended, which is why maps judged at FSC 0.5 were being reported at a resolution noticeably worse than the data supported. The two criteria are not two opinions about the same quantity; they are the same standard applied to two different maps.

![Two plots: Fourier shell correlation between half-maps against spatial frequency for three envelope B-factors, each crossing the 0.143 criterion at a different resolution; and the resolution at that crossing against the number of particles averaged, improving from about 9 Å at a thousand particles to about 3 Å at a million](/courses/ml-structural-biology/18-fsc-resolution.svg)

*A model rather than a measurement — spectral SNR taken as
$40\,(N/10^5)\exp(-Bk^2/2)$, and $\mathrm{FSC} = \mathrm{SSNR}/(1+\mathrm{SSNR})$,
which is the standard relationship between the two. Two conventions worth noting:
the 40 is an arbitrary scale chosen to put the crossings in a realistic range and
carries no physics; and the exponent is $Bk^2/2$ rather than the more familiar
$Bk^2/4$ because SSNR is a ratio of intensities, while the Rosenthal–Henderson
$\exp(-Bk^2/4)$ is the corresponding envelope on *amplitudes*. The right panel is
why particle counts climbed into the millions and then stopped being the binding
constraint: the returns are logarithmic. Regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

Diagnostics and fixes: directional FSC or a sphericity measure to quantify the
anisotropy; tilting the stage during collection to break the orientation
distribution; adding detergent or altering the buffer to change surface
behaviour.

Why this matters for learned methods: a network trained or fitted on such a
dataset will happily fill the missing directions with whatever its prior
suggests, producing a map that looks better than the data supports. **The
strongest argument for explicitly modelling the physics in a learned
reconstruction method is that it makes such extrapolation visible rather than
invisible.**
