# Volume 10: Making Things: Generative Models

*How machines learned to imagine: from autoencoders to diffusion.*
Prerequisites: Vols 3, 5, 6 (7 helpful). Accent `C2185B`.

**Status:** all eight chapters and their solutions are written,
chapter-edited and volume-edited. Nothing is committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references, no duplicate PDF destinations.
The largest overfull box is 5.7pt; none is above 10pt.

**Size:** 349 PDF pages: 11 front-matter pages (title, preface i–iv,
contents v–vii, How to Read viii–x), 289 pages of main text (pp. 1–289) and
49 pages of solutions (pp. 290–338).
**100 figures:** 99 in the chapters (14 / 12 / 12 / 12 / 12 / 11 / 13 / 13,
counting margin figures) plus the preface roadmap. 63 figure scripts are in
`figures/src/`; the rest are inline TikZ. 72 exercises, each with a fully
worked solution. The solutions have one section per chapter, each listed in
the TOC with a running head "Solutions: Chapter N".

## Front matter

- **Preface** (`chapters/00-preface.tex`, about 3.5 pages with its figure):
  from judging to making; the VAE → GAN → AR/flow → diffusion story; why
  generative modelling matters for all of modern AI (language models are
  generative models too); what the reader needs (Vol 3 above all, Vol 4 Ch 7
  for the ELBO, Vols 5–6, Vol 7 for cross-attention); a guided tour; a TikZ
  chapter-dependency figure (`fig:preface-roadmap`); what comes next (Vols 11
  and 12). Ch 1's own map (Fig. 1.12) shows how the model families relate, so
  the preface figure shows reading order instead.
- Shared *How to Read This Book*. TOC shows chapters and sections only.

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | The Generative Modelling Problem | 1–37 | Feynman's "what I cannot create"; 256^12288 possible images; discriminative vs generative; maximum likelihood and bits per dimension; evaluating vs sampling as two superpowers; latent variables and PPCA; the manifold hypothesis and high-dimensional shells; a map of the families; judging samples and what metrics ignore. |
| 2 | Autoencoders and Variational Autoencoders | 38–71 | The two-number phone game; autoencoders and PCA; why a latent space with holes can't imagine; the VAE derived from the ELBO; the reparameterisation trick; what a trained VAE learns; why samples are blurry; β-VAE, posterior collapse and VQ-VAE. |
| 3 | Generative Adversarial Networks | 72–110 | Faces that don't exist; the forger–detective game (Goodfellow's bar story); optimal discriminator and JS divergence; watching a 1-D GAN learn; vanishing gradients and mode collapse; Wasserstein GANs and Kantorovich–Rubinstein; DCGAN, StyleGAN, BigGAN; why GANs faded and where they live on. |
| 4 | Exact Likelihoods: Autoregressive Models and Flows | 111–145 | WaveNet and Parallel WaveNet; the chain rule as a network; MADE and PixelCNN masks (and the blind spot); WaveNet's dilations; change of variables and flows; coupling layers (NICE/RealNVP/Glow); MAF and IAF as the meeting point; dequantisation and the trade-offs of exact likelihood. |
| 5 | Diffusion Models | 146–181 | Ink in water run backwards; the forward noising schedule and its closed form; the Gaussian reverse step; the ELBO becomes the ε-prediction loss; ancestral sampling; U-Nets, schedules and DDPM in practice; Sohl-Dickstein 2015 and Ho et al. 2020. |
| 6 | Scores, SDEs, and Flow Matching | 182–220 | A blindfolded walk on an island; the score; Langevin dynamics; denoising score matching and Tweedie; diffusion as a VP/VE SDE and its reverse; the probability-flow ODE, exact likelihoods and DDIM; flow matching and rectified flow. |
| 7 | Steering Generation: Conditioning and Guidance | 221–252 | Why sampling the true conditional gives muddy pictures; conditional diffusion; classifier guidance from Bayes' rule on scores; classifier-free guidance and the fidelity–diversity trade-off; latent diffusion (Stable Diffusion); cross-attention for text; SDEdit, inpainting, ControlNet; video and audio. |
| 8 | Judging Generators and the Road Ahead | 253–289 | "3.17 what?"; why pixel distance fails; the Inception Score; the Fréchet distance and FID (theorem with proof sketch, finite-sample bias); precision and recall with k-NN balls; human studies; memorisation and copying; VAEs, diffusion and AR models as one family of corruptions; model collapse and the road ahead. |
| — | Solutions to the Exercises | 290–338 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

Each hand-off was checked against the next chapter's bridge and opening.

- **1 → 2:** "how do you train a latent variable model when its likelihood is
  an integral nobody can compute?" Ch 2's bridge picks up the "beautiful model
  and ugly integral", the autoencoder, the ELBO and the reparameterisation
  trick.
- **2 → 3:** the VAE's blur comes from a per-pixel likelihood that rewards
  hedging, so Ch 3 forgets the likelihood and trains against a second network.
  Ch 3's bridge: keep the push-forward generator, drop likelihoods.
- **3 → 4:** the VAE settled for a bound and the GAN for a game; Ch 4 asks
  whether we must give up exact likelihoods at all (chain rule, change of
  variables). Ch 4's bridge repeats exactly that contrast.
- **4 → 5:** exactness bought with structure (an order, invertibility);
  diffusion takes a third route of many small denoising steps. Ch 5's bridge
  lists the three families met so far and builds the fourth from Ch 2's ELBO.
- **5 → 6:** the noise predictor is secretly a scaled score (a Ch 5
  sidenote); Ch 6 takes this seriously: scores, Langevin, SDEs, the
  probability-flow ODE, flow matching. Ch 6's bridge quotes the same
  sidenote, and §6.3 settles it.
- **6 → 7:** you can't yet say *what* to generate; by Bayes, conditional
  scores are sums, and turning up one term is guidance. Ch 7's bridge recalls
  the score view and opens with Bayes' rule on scores.
- **7 → 8:** guidance was judged by eye and with toy measures that need the
  true density; Ch 8 builds real report cards and the unifying view. Ch 8's
  bridge says exactly this.
- **8 → Vol 11:** the autoregressive Transformer is the most consequential
  generative model; Vol 11 turns a pretrained mimic into an assistant.

## Volume-editor changes

- `main.tex`: unique hyperref anchors for chapter-numbered tcolorbox counters
  and the title page (removed 57 duplicate-destination warnings); TOC depth 1.
- Each solutions file now adds a TOC entry and a "Solutions: Chapter N"
  running head.
- Notation: a gotcha note in Ch 6 (§6.4) flags that α_t changes meaning from
  Ch 5's one-step factor 1−β_t to the total signal √ᾱ_t; a sidenote in Ch 8
  flags that φ is a feature map there, not Ch 2's encoder parameters.
  Ch 3 already flags D (discriminator vs dimension); Ch 6 flags s and q vs p_t.
- Ch 5's DDPM history box used "FID" before it is defined; it now points
  forward to Ch 8 and says lower is better.
- Ch 3's timeline TikZ label "Chapters 5–7" now uses `\ref`.
- Bridges, hand-offs, forward/back references and duplication were checked
  across all chapters. Overlaps that remain are deliberate short callbacks
  with back-references (Tweedie in Ch 5 sidenote → derived in Ch 6 → used
  in Ch 7; FID named in Ch 1 → built in Ch 8; DDPM's FID 3.17 in Ch 5 →
  Ch 8's opening puzzle; Carlini's copies in Ch 1 pitfall → Ch 8 history).

## Known limitations

- Several chapters exceed the style bible's ~20–30 page guide (Ch 3 39 pp,
  Ch 6 39 pp, Ch 1/8 37 pp, Ch 5 36 pp, Ch 4 35 pp, Ch 2 34 pp), although
  prose stays within the 6,000–8,500-word range; Ch 1 is close to the cap
  (~8,300 words).
- All image-like figures use synthetic stand-ins (font-rendered digits,
  procedurally drawn scenes, Gaussian blobs); captions disclose this.
- Historical claims were checked from editors' knowledge without internet
  access.
- Ch 4 has no MAF/IAF diagram (only Table 4.2); Ch 7's SDEdit "sketches" are
  single points; Ch 8's pipeline and k-NN figures are plain.
- Ch 3's main listing splits across pages; a few pages end with white space
  before a float or heading; the preface roadmap sits on its own float page.
- `ch06_reflow.py` takes about 65 s (slightly over the ~60 s guide).
- Ch 5 has no Summary section (optional in the style bible).
