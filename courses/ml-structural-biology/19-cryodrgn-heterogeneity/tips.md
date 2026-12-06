# Study guide

## Write the forward pass

From memory, write the sequence of operations from a particle image to its
contribution to the loss. Nine steps:

```text
image -> encoder -> mu, sigma -> sample z
frequency grid on the central plane -> rotate by R
positional-encode the rotated coordinates
concatenate z -> decoder -> Fourier coefficients
multiply by CTF, apply translation phase shift
compare to observed image FFT -> squared error
add beta * KL(q || N(0,I))
```

If you can also say which of those steps involves no learned parameters — the
rotation, the CTF, the phase shift — you have the paper's central design
argument, which is that the physics belongs in the forward model.

## Retrieval prompts

- Why is the decoder a function of frequency rather than a voxel grid?
- Why Fourier space rather than real space?
- What is spectral bias and how does positional encoding fix it?
- What sets the resolution ceiling of a coordinate network?
- Name five nuisance factors a latent space can encode instead of conformation,
  and a check for each.
- Why is UMAP cluster separation not evidence of discrete states?
- What is the amortisation gap and which particles does it hurt most?
- Derive the objective as an ELBO. What does $\beta$ correspond to physically,
  and what does raising it do to your conclusions?

## Common traps

- **Treating the latent embedding as the result.** The decoded volumes are the
  result. An embedding is a navigation aid.
- **Believing UMAP islands are states.** UMAP exaggerates local structure by
  design.
- **Skipping the nuisance-variable colouring.** It is the single highest-value
  check and it takes minutes.
- **Reading a latent trajectory as a movie of the molecule.** It is a path
  through fitted volumes.
- **Assuming cluster populations give Boltzmann weights.** Freezing, picking and
  alignment all bias the populations.
- **Choosing a large latent dimension for safety.** Extra capacity gets used for
  nuisance variation.
- **Treating $\beta$ as a free hyperparameter.** It is $2\sigma^2/|D|$ — an
  assumption about the noise level. Tuning it upward is declaring the data
  noisier, which buys homogeneity by assumption.
- **Quoting a resolution for a decoded volume.** Model outputs are not
  independently refined half-maps, and the FSC criterion does not straightforwardly
  apply.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Typical latent dimension | 8–10 |
| Voxel grid equivalent | $256^3 \approx 1.7\times10^7$ values |
| Particles in a typical analysis | $10^5$–$10^6$ |
| Minimum credible cluster size | thousands of particles, not hundreds |

## Productive extension

Take a published cryoDRGN analysis with deposited particle metadata and reproduce
the nuisance-variable check: colour the latent embedding by defocus, by
micrograph index, and by pose. Most published analyses survive this, and the
exercise teaches you what a clean result looks like — which is what makes a
compromised one recognisable.

If you want the harder version, train the same dataset at latent dimension 2, 8
and 32 and compare which features of the embedding survive. Features that appear
only at 32 are the ones to be suspicious of, and seeing that instability firsthand
is worth more than the warning.
