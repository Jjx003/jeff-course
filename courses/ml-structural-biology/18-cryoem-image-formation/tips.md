# Study guide

## Do the sampling arithmetic

A 180 Å particle imaged at 1.2 Å/pixel in a 320-pixel box, at 300 kV
($\lambda = 0.0197$ Å) with 1.5 µm defocus. Compute:

- Nyquist resolution → $2 \times 1.2 = 2.4$ Å.
- Box side in Å → $320 \times 1.2 = 384$ Å, about 2.1× the particle. Fine.
- First CTF zero → $\sqrt{0.0197 \times 15000} \approx 17$ Å.

Then repeat with 0.5 µm defocus and watch the first zero move to about 10 Å.
These three numbers are the ones to be able to produce on demand; the drill in
module 21 makes them automatic.

## Retrieval prompts

- Write the image formation model in Fourier space and name every factor.
- State the Fourier slice theorem and give its one-line proof.
- Why is defocus deliberate rather than a defect?
- What happens to information at a CTF zero, and how is that addressed?
- What is the SNR of a single particle image, how does averaging help, and which
  of the two gain rules goes with which convention?
- Why does cryo-EM defocus 5 to 30 times further out than the Scherzer
  condition?
- List the unknowns per particle in the joint estimation problem.
- What is the difference between compositional and continuous conformational
  heterogeneity?

## Common traps

- **Treating cryo-EM images as pictures.** They are CTF-modulated projections at
  SNR below 0.1. Pixel-space intuition from natural images misleads badly.
- **Trying to divide out the CTF.** It has zeros. Model it in the forward pass
  instead.
- **Assuming isotropic resolution.** Preferred orientation is common and the
  global FSC hides it.
- **Forgetting that pose is unknown.** This is what makes the problem hard, and
  it is the thing that distinguishes it from image reconstruction tasks in
  computer vision where cameras are calibrated.
- **Comparing a new method against unpreprocessed data.** Motion correction, dose
  weighting and per-particle CTF refinement set the ceiling before reconstruction
  starts.
- **Confusing electron density with Coulomb potential.** Electrons scatter from
  the Coulomb potential; X-rays from electron density. The maps look similar and
  charged groups behave differently between them.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Total dose | 20–60 e⁻/Å² |
| Single-particle SNR | 0.01–0.1 as a power ratio (0.1–0.3 in amplitude) |
| Particles per dataset | $10^5$–$10^6$ |
| Electron wavelength at 300 kV | 0.0197 Å |
| Typical defocus range | 0.5–3 µm |
| Amplitude contrast | 0.07–0.10 |
| Spherical aberration, Titan Krios | $C_s \approx 2.7$ mm |
| 4 Å critical exposure | ~5 e⁻/Å² (Grant & Grigorieff 2015) |
| First CTF zero | $d = \sqrt{\lambda \Delta z}$ — 10 Å at 0.5 µm, 14 Å at 1 µm, 24 Å at 3 µm |
| Scherzer defocus, by contrast | $\sqrt{1.5 C_s \lambda} = 0.09$ µm — 5–30x below what cryo-EM uses |
| Resolution and spatial frequency | $d = 1/k$ |
| Nyquist resolution | $2 \times$ pixel size |
| Box size rule of thumb | 1.5–2× particle diameter |

## Productive extension

Simulate the forward model yourself: take a PDB structure, build a voxelised
potential, project it at a random orientation, multiply by a CTF in Fourier
space, and add noise until the SNR is 0.05. Look at the result next to the real
micrograph from module 3.

Then try to recover the orientation by correlating against projections at a grid
of poses, and see how many particles you need to average before the answer is
reliable. An afternoon of this teaches more about why reconstruction is hard than
any amount of reading, and it produces exactly the simulator that cryoDRGN-style
methods are validated on.
