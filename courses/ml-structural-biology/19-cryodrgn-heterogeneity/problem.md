# CryoDRGN

Classical reconstruction assumes one molecule in one conformation and averages
accordingly. CryoDRGN replaces that assumption with a latent variable: each
particle image gets its own coordinate in a continuous conformational space, and
the "structure" being fit is a *function* from that space to volumes.

Zhong, Bepler, Davis and Berger introduced the method at ICLR 2020
(*Reconstructing continuous distributions of 3D protein structure from cryo-EM
images*) and reported its application to real datasets in Nature Methods 2021.
It is the cleanest
example in this track of a machine-learning method that succeeds by taking the
physics of the forward model seriously rather than by replacing it.

![Architecture diagram of cryoDRGN showing an image encoder producing a latent conformational variable, and a coordinate-based decoder evaluating Fourier coefficients on the rotated central slice, followed by CTF modulation and comparison to the observed image](/courses/ml-structural-biology/19-cryodrgn.svg)

*The decoder is not a volume. It is a network mapping a 3-D frequency coordinate
and a conformational latent to one Fourier coefficient, evaluated on the plane
the Fourier slice theorem specifies.*

## Learning objectives

By the end of this module you should be able to:

- explain why the decoder is a coordinate network in Fourier space;
- explain why positional encoding is required and what happens without it;
- write the training objective and identify each term's role;
- describe how a latent space is analysed and what conclusions it supports;
- list the ways a cryoDRGN latent space can be misleading, and the checks that
  catch them.

## The representation choice

A conventional reconstruction represents the volume as a voxel grid — say
$256^3 \approx 1.7\times10^7$ numbers. To model a continuum of conformations you
would need a grid per conformation, which is impossible.

CryoDRGN represents the volume as a **neural field**: a small MLP

$$V_\theta:\ (\mathbf{k},\ \mathbf{z}) \mapsto \hat{V}(\mathbf{k}\mid\mathbf{z}) \in \mathbb{C}$$

taking a 3-D frequency coordinate and a low-dimensional latent (typically 8–10
dimensions), and returning the Fourier coefficient of the volume at that
frequency for that conformation.

Three properties follow.

**Continuous resolution.** The field can be queried at any frequency, not just
grid points, and rendering at a different box size is just a different set of
query points.

**Conformation is a coordinate.** Changing $\mathbf{z}$ changes the volume
smoothly. A continuum of structures is represented by a continuous latent space
rather than by an enumeration.

**Fourier space is the right domain.** By the Fourier slice theorem, generating
the image for a particle at pose $R$ means evaluating $\hat{V}$ on the rotated
central plane. That is a batched forward pass over the plane's pixels — no ray
integration, no differentiable renderer of the kind NeRF needs. The physics
hands you the cheap version.

This last point is why the comparison to neural radiance fields, while
historically apt — both are coordinate networks fitted to 2-D observations of a
3-D scene — understates how much simpler the cryo-EM case is. Electron
microscopy has no occlusion, no view-dependent appearance, and no nonlinear
volume rendering integral. It is a *linear* inverse problem with a known forward
operator. What it has instead is unknown poses and appalling noise.

## Positional encoding

Feed raw coordinates $\mathbf{k}$ to an MLP and it will produce a blurry volume.
The reason is spectral bias: standard networks learn low-frequency functions
first and high-frequency ones very slowly.

The fix is to expand the input coordinate in sinusoids of geometrically
increasing frequency before the first layer. The specific geometric encoding
below is NeRF's (Mildenhall et al., 2020); Tancik et al. (2020) is the paper that
explained *why* it works, analysing random Fourier features through the neural
tangent kernel and showing that the encoding controls the spectral bias directly.
Cite the one you mean:

$$\gamma(\mathbf{k}) = \left[\sin(2^0\pi \mathbf{k}),\ \cos(2^0\pi \mathbf{k}),\ \ldots,\ \sin(2^{L-1}\pi \mathbf{k}),\ \cos(2^{L-1}\pi \mathbf{k})\right]$$

This makes high-frequency variation representable by a smooth function of the
encoded input, and it is the difference between a recognisable protein and a
blob.

There is a cryo-EM-specific subtlety. The network is fitting Fourier
*coefficients*, and $\hat{V}(\mathbf{k})$ for a real-valued volume is Hermitian —
$\hat{V}(-\mathbf{k}) = \overline{\hat{V}(\mathbf{k})}$ — so only half of
frequency space needs to be modelled, with the other half implied. And the
dynamic range across frequencies is enormous: low-frequency coefficients are
orders of magnitude larger than high-frequency ones. Implementations handle this
with frequency-dependent scaling, and getting it wrong produces a model that fits
the low frequencies and ignores everything else.

## The objective

For each particle image $I_i$ with known pose $R_i$, translation
$\mathbf{t}_i$ and CTF parameters:

1. Encode: $q_\phi(\mathbf{z}\mid I_i) = \mathcal{N}(\boldsymbol{\mu}_\phi(I_i), \boldsymbol{\sigma}_\phi(I_i))$,
   sample $\mathbf{z}_i$ by reparameterisation.
2. Decode: evaluate $V_\theta(\mathbf{k},\mathbf{z}_i)$ on the central slice
   determined by $R_i$.
3. Apply the forward model: multiply by the CTF, apply the translation phase
   shift.
4. Compare to the observed image's Fourier transform.

The loss is the standard VAE objective:

$$\mathcal{L} = \underbrace{\frac{1}{|D|}\sum_{\mathbf{k}}\left|\hat{I}_i(\mathbf{k}) - \mathrm{CTF}_i(\mathbf{k})\,V_\theta(R_i^\top\mathbf{k},\mathbf{z}_i)\,e^{-2\pi i\mathbf{k}\cdot\mathbf{t}_i}\right|^2}_{\text{reconstruction, in Fourier space}} + \beta\, D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid I_i)\,\|\,\mathcal{N}(0,I)\right)$$

Why *that* loss, and not some other reasonable-looking combination of a
data-fit term and a regulariser? It is worth seeing that both terms and their
relative weight fall out of one quantity, because the answer tells you what
$\beta$ is actually doing.

> **Derivation (the cryoDRGN objective is an ELBO):** The model is $p(\hat I_i, \mathbf{z}) = p(\hat I_i \mid \mathbf{z})\,p(\mathbf{z})$ with prior $p(\mathbf{z}) = \mathcal{N}(0, I)$. We want to maximise $\log p(\hat I_i)$, which requires the intractable integral $\int p(\hat I_i\mid\mathbf{z})p(\mathbf{z})\,d\mathbf{z}$. Introduce any distribution $q_\phi(\mathbf{z}\mid \hat I_i)$ and apply Jensen's inequality:
> $$\log p(\hat I_i) = \log \mathbb{E}_{q_\phi}\!\left[\frac{p(\hat I_i\mid\mathbf{z})p(\mathbf{z})}{q_\phi(\mathbf{z}\mid \hat I_i)}\right] \;\ge\; \underbrace{\mathbb{E}_{q_\phi}\big[\log p(\hat I_i\mid \mathbf{z})\big] - D_{\mathrm{KL}}\big(q_\phi \,\|\, p(\mathbf{z})\big)}_{\text{the ELBO}}.$$
> Now put the physics into the likelihood. Assume the noise in each Fourier component is independent complex Gaussian with variance $\sigma^2$, which module 18's shot-noise argument justifies to first order. Then
> $$\log p(\hat I_i \mid \mathbf{z}) = -\frac{1}{2\sigma^2}\sum_{\mathbf{k}}\Big|\hat I_i(\mathbf{k}) - \mathrm{CTF}_i(\mathbf{k})\,V_\theta(R_i^\top\mathbf{k},\mathbf{z})\,e^{-2\pi i\mathbf{k}\cdot\mathbf{t}_i}\Big|^2 + \text{const},$$
> which is the squared-error term above, up to the factor $1/2\sigma^2$ and a constant independent of $\theta,\phi$. Maximising the ELBO is therefore minimising $\mathcal{L}$ with $\beta = 2\sigma^2/|D|$.
>
> **So $\beta$ is not a free knob — it is an assumption about the noise level.** Raising $\beta$ is declaring the images noisier, which tells the model to trust the prior over the data and pushes toward posterior collapse: one average structure, and the false conclusion that the sample is homogeneous. Lowering it declares the images cleaner than they are, and the latent starts absorbing anything that varies. The reason $\beta$ gets tuned by hand in practice is that the true per-image noise variance is not known and the Gaussian-independence assumption is only approximate.

Two further things to notice.

**The physics is in the loss, not the network.** The CTF and the pose are applied
analytically. The network never has to learn them, and they cannot be fitted away
— which is what keeps the latent space interpretable as conformation rather than
as a mixture of everything that varies.

**The KL term controls the latent geometry.** As module 11's theory notes
described, too much weight gives posterior collapse; too little gives a latent
space you cannot interpolate through. In practice cryoDRGN uses a modest latent
dimension — 8 or 10 — which itself acts as a capacity constraint, and the
dimension does work that $\beta$ would otherwise have to do.

## Reading a latent space

Once trained, the analysis workflow is:

1. **Embed every particle.** Run the encoder over the dataset to get
   $\{\mathbf{z}_i\}$.
2. **Visualise.** PCA for a linear view, UMAP for a nonlinear one.
3. **Sample and decode.** Pick points — cluster centres from $k$-means, or points
   along a path — and decode each to a volume.
4. **Look at the volumes.** This is the actual result. The latent space is a
   navigation aid; the volumes are the science.
5. **Traverse.** Decode along a path through the latent space to produce a
   trajectory showing a continuous motion.

The Nature Methods paper's demonstrations are the reference cases: ribosome
assembly intermediates separating into distinct states corresponding to which
subunits are present, and continuous flexing in the spliceosome that classical
3-D classification had averaged away.

## How to be wrong about a latent space

This is the part that matters most, because the failure mode looks exactly like
success: a clean, structured, clustered latent space that means nothing
biological.

**The latent encodes whatever varies.** It has no way to know that you care about
conformation. Candidates for what it will happily encode instead:

| Nuisance factor | How it appears |
|---|---|
| Pose estimation error | Latent axes correlating with orientation |
| Junk particles, ice contamination, edges | A separate cluster of garbage |
| Defocus | A latent direction tracking the CTF |
| Ice thickness / background intensity | A smooth gradient with no structural meaning |
| Particle-picking offsets | Latent structure correlating with translation |

**The checks that catch these:**

- **Colour the latent embedding by every nuisance variable you have.** Pose,
  defocus, micrograph index, translation, per-image intensity. If an axis lines
  up with one of them, that axis is not conformation.
- **Look at the decoded volumes, not the embedding.** A latent difference is only
  real if the volumes differ in a way you can point at.
- **Check that clusters are populated.** A cluster of 200 particles out of a
  million is not a state; it is noise or junk.
- **Re-refine poses per cluster.** If an apparent state disappears when its
  particles are re-aligned against their own volume, it was a pose artefact.
- **Look for the expected symmetry.** If the molecule has $C_2$ symmetry and the
  latent space contains two mirror-image clusters, you are seeing a pose
  ambiguity, not two conformations.

**Pitfall:** UMAP is not a measurement. Its cluster separation and
inter-cluster distances are not faithful to the latent geometry — the algorithm
is designed to exaggerate local structure, so a UMAP plot showing three tidy
islands is fully consistent with an underlying continuum. Counting islands in a
UMAP and reporting that number of states is the single most common error in
papers using these methods. Use PCA alongside it, and treat the volumes as the
evidence.

**Key idea:** An unsupervised model tells you that something varies, not what
varies. That is module 11's principle in a concrete setting, and it is why the
checks above are not optional hygiene but the actual scientific work — the
attribution step is the one that converts "this axis exists" into a claim about
a molecule, and no amount of better plotting substitutes for it.

## Recap

- CryoDRGN represents the volume as a coordinate network mapping (frequency,
  latent) to a Fourier coefficient, so a continuum of conformations is a
  continuous latent space rather than an enumeration of grids.
- Working in Fourier space makes image formation a plane evaluation via the
  Fourier slice theorem, far cheaper than a volumetric renderer.
- Positional encoding is essential to overcome spectral bias; Hermitian symmetry
  and frequency-dependent scaling are cryo-EM-specific implementation details.
- The objective is a VAE loss with the CTF and pose applied analytically, so the
  physics is in the forward model rather than learned.
- Analysis means embedding, visualising, decoding volumes, and traversing — and
  the volumes are the result, not the embedding.
- A structured latent space can encode pose error, defocus, junk, or ice.
  Colouring by nuisance variables, inspecting volumes, checking cluster
  populations and re-refining poses are the checks that distinguish real
  heterogeneity from artefact.

Next: what happens when you do not have poses at all, and what happens after the
map, when someone has to build an atomic model into it.
