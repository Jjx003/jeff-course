# From no starting model to an atomic structure

Module 19 assumed poses were known. Module 18 explained that they are not, and
that the standard remedy — expectation–maximisation from an initial volume —
converges to whatever basin the initial volume occupies. This module covers the
two ends the pipeline still needed: getting started without an initial model, and
finishing with an atomic structure rather than a map.

![Pipeline diagram from particles through ab initio reconstruction to a density map, then to an atomic model by direct building or by density-guided structure prediction](/courses/ml-structural-biology/20-cryoem-pipeline.svg)

*Three papers, three stages. CryoDRGN-AI removes the need for a starting model in
the **heterogeneous** case — homogeneous ab initio reconstruction has been
routine since cryoSPARC in 2017, and the unsolved part was doing it while the
particles are also conformationally varying. ModelAngelo builds an atomic model
directly from the map, and CryoBoltz steers a structure predictor with the map
instead.*

## Learning objectives

By the end of this module you should be able to:

- explain why ab initio reconstruction is harder than refinement, and why
  gradient descent alone fails on pose;
- describe cryoDRGN-AI's hybrid search-plus-gradient strategy;
- describe ModelAngelo's three information sources and how it identifies unknown
  proteins;
- explain density guidance of a structure predictor and why it suits
  heterogeneous maps;
- compare the two routes from map to model and say when each is appropriate.

## Why ab initio is hard

The optimisation landscape over pose is the problem.

Consider a single particle image and a candidate volume. Correlate the image
against projections of the volume across orientations, and the resulting function
on $SO(3)$ is extremely rough: sharply peaked at the correct orientation, with
many comparable local peaks elsewhere, and — at SNR below 0.1 — noise comparable
to the peak height for any individual particle.

Gradient descent on pose therefore fails. The gradient at a random starting
orientation points nowhere useful, because the correlation surface is essentially
flat with local texture until you are close to the answer. This is why classical
refinement does an *exhaustive* search over a discretised $SO(3)$ grid in its
E-step rather than a local optimisation.

But exhaustive search is expensive. A reasonable angular sampling of $SO(3)$ —
say every 5° with in-plane rotation — is on the order of $10^5$ orientations, and
you need translations too, for every one of $10^6$ particles, at every iteration.
Classical implementations manage this with branch-and-bound, frequency-limited
search (align at low resolution first, where the landscape is smoother), and
progressive refinement of the sampling.

The additional difficulty in the heterogeneous case: pose and conformation are
confounded. A molecule in a different conformation, viewed from the right angle,
can resemble the reference in its original conformation viewed from another. So
a method that estimates poses assuming homogeneity, then analyses heterogeneity
given those poses, can bake a systematic error into everything downstream.

## CryoDRGN-AI

Levy et al. (Nature Methods 2025) address exactly this: **ab initio
reconstruction of heterogeneous datasets**, with no starting model and no
assumption of homogeneity during pose estimation.

The key methodological idea is a **hybrid strategy**: search to find the right
basin, gradients to polish once you are in it.

- **Pose** gets search *first*. The orientation landscape is non-convex and
  multimodal, so each particle's orientation is located by a hierarchical grid
  search — evaluate a coarse discretised set, keep the best candidates, refine
  the grid around them — in the spirit of classical projection matching but
  integrated into the learned framework. Those poses are then refined by
  stochastic gradient descent along with everything else. So poses get both
  treatments; what search supplies is the initialisation that gradients cannot
  find for themselves.
- **Volume and conformation** get gradients only. The neural representation from
  module 19 is differentiable and its parameters are fitted by stochastic
  gradient descent, jointly with the latent conformational variables.

**Key idea:** The division is not "search for pose, gradients for everything
else" — it is **search where the landscape is rough, gradients once you are
close**. That reading is the transferable one. It applies wherever a model has a
few badly-conditioned nuisance parameters alongside many well-behaved ones, and
it is better than either pure search (too expensive to run to convergence) or
pure gradient descent (converges to the nearest wrong basin).

The reported capabilities are the interesting part:

- **Conformational states recovered from large existing datasets** without the
  homogeneous-pose-estimation step that could have biased them.
- **Reconstruction from unfiltered datasets** — that is, without the careful
  particle curation that conventional pipelines require, which is significant
  because curation is where human judgement and its biases enter.
- **Ab initio reconstruction from in-situ data**, where the molecules were imaged
  inside cells by cryo-electron tomography rather than purified. This is the
  direction the field is heading, since it removes purification — the step that
  most distorts what you are looking at.

The claim to scrutinise, as always with unsupervised discovery: a state that
appears in a new analysis of old data is a hypothesis until it survives the
module 19 checks and, ideally, independent validation.

## ModelAngelo: from map to atomic model

Having a map is not having a structure. Someone has to place every atom, and this
was traditionally weeks of expert work in graphical software, guided by
chemistry, by the sequence, and by judgement about what the density supports.

Jamali et al. (Nature 2024) automate it. ModelAngelo combines **three sources of
information**, which is the design insight:

1. **The density map**, processed by a 3-D convolutional network around each
   candidate residue position — what does the local density look like?
2. **The sequence**, if known — a language-model-style representation of the
   protein's sequence, providing a strong prior on what residue should be where
   and how residues connect.
3. **Geometry**, through a graph neural network over the growing model — what
   arrangements are chemically possible, which residues are neighbours.

The architecture builds a backbone trace first, then refines residue identity and
side-chain placement, iterating between the density evidence and the sequence
constraint. On maps at roughly 3.5–4 Å or better it builds most of the deposited
residues — up to 80% in regions at 3.5–4 Å local resolution — in a fraction of
the expert's time. Beyond that range the paper itself recommends manual
inspection, which is the right way to quote the result: it is an expert-speed
tool inside a resolution window, not a replacement for judgement outside it.

![Three stages inside a grey density isosurface: isolated predicted residue positions as dots; those dots joined into a graph with nearest-neighbour edges and then optimised into a connected chain; and finally a post-processed all-atom model with side chains threading through the density](/courses/ml-structural-biology/modelangelo-fig1a-pipeline.png)

*Jamali et al. 2024, Figure 1a (CC BY 4.0). The three steps are worth naming
separately: a convolutional network proposes residue positions from density
alone, a graph network turns that point cloud into a connected polypeptide, and
post-processing produces the atomic model. The orange residue is highlighted to
follow one position through all three stages.*

The three information sources are not fused loosely — they are three explicit
modules the residue features pass through in sequence, once per layer:

![The ModelAngelo graph neural network: a cryo-EM module using convolutional networks on rectangles sampled along edges and a cube sampled on the residue centre, a sequence module attending to an ESM-1b sequence embedding, and an invariant point attention module, each followed by an add-and-layer-norm step and feeding heads for position shifts, torsion angles, confidence and residue identity](/courses/ml-structural-biology/modelangelo-fig1b-gnn.png)

*Jamali et al. 2024, Figure 1b (CC BY 4.0). Note the IPA module: the paper
describes it as **inspired by** AlphaFold2's invariant point attention (module 6)
rather than as a copy of it, and the differences are real — ModelAngelo's version
drops the dot-product attention term and the pair-representation bias, keeping
only the geometric point term, because there is no pair representation here to
supply a bias. The transferable idea, not the module, is what moves across. Note
also that the residue-identity head is read out at every layer, which is what
makes the sequence-free mode possible.*

The genuinely novel capability is **protein identification**. Suppose you have a
map of a complex pulled from a cell and you do not know what all the chains are.
ModelAngelo can build a model without a sequence, read off the most likely
residue identity at each position from density alone, assemble that into a
profile, and search sequence databases with it. In effect, **the density map
becomes a query for a sequence search**.

**Key idea:** A density map can be a *query*, not only an answer. Once you can
read a per-position distribution over residues out of density, you have
something a profile search accepts, and cryo-EM stops being "determine the
structure of this known protein" and becomes "determine what is in this sample".
That is the capability the in-situ direction cryoDRGN-AI points at needs, since
when you image a region of a cell you do not know in advance what is in it.

## CryoBoltz: guidance instead of building

Raghu, Levy, Wetzstein and Zhong (NeurIPS 2025) take the other route. Rather than
building a model into the map, they **steer a structure predictor with the map**.

The setup uses everything from module 12. A pretrained AF3-class model (Boltz) is
a diffusion model over atomic coordinates conditioned on sequence. Sampling
follows the score, and guidance adds a term:

$$\nabla\log p(\mathbf{x}\mid \text{map}) = \underbrace{\nabla\log p(\mathbf{x}\mid\text{sequence})}_{\text{the pretrained model}} + \underbrace{\nabla\log p(\text{map}\mid\mathbf{x})}_{\text{fit to density}}$$

No retraining. The structure predictor supplies everything it knows about protein
geometry and chemistry; the density supplies the experimental evidence about
which conformation this particular molecule is in.

**"Multiscale" refers to using both global and local constraints**: a coarse
term that places domains correctly within the overall density envelope, and a
finer term that fits local geometry into local density. Applied with the right
schedule — global guidance early in the trajectory when the structure is still
diffuse, local guidance later when it is nearly formed — this matches the
diffusion process's own coarse-to-fine progression. As module 12's theory notes
described, the guidance is computed on the model's running clean-structure
estimate rather than on the noisy sample.

**Why this is well suited to heterogeneous maps.** A map from a flexible complex
may be at 3 Å in the rigid core and 6 Å at a mobile domain. Direct model building
struggles where density is weak. A guided predictor does not: where the density is
informative, it dominates; where it is not, the model's learned prior fills in
plausible geometry. The prior degrades gracefully in exactly the regions that
break a density-driven builder.

**Pitfall:** The graceful degradation and the hazard are the same property seen
from two sides. In weak-density regions the output reflects the model's prior
rather than the experiment, and **the coordinates do not announce which**. Worse,
the prior-filled regions will look *better* than the evidence-driven ones by
every chemical criterion, because the prior was trained on well-refined
structures. Any structure produced this way needs a per-region statement of how
much density support it had — the same demand module 3 made of resolution
reporting, and a good subject for seminar argument.

## Two routes, compared

| | ModelAngelo | CryoBoltz |
|---|---|---|
| Approach | Build atoms into density | Guide a generative predictor with density |
| Needs sequence | Optional — can identify it | Yes, it conditions the predictor |
| Best when | Density is good and uniform | Density is heterogeneous or locally weak |
| Failure mode | Cannot build where density is weak | Fills weak regions with prior, not evidence |
| Extra capability | Protein identification from density | Samples multiple conformations consistent with the map |
| Prior used | Learned local chemistry and sequence | An entire structure-prediction model |

They are complements. The practical workflow that seems to be emerging uses
automated building where density supports it and guided prediction where it does
not, with an explicit record of which regions came from which.

## Recap

- Ab initio reconstruction is hard because the pose landscape is rough and
  multimodal at low SNR, so gradients fail and exhaustive search is expensive;
  pose and conformation are confounded in heterogeneous samples.
- CryoDRGN-AI locates poses by hierarchical search and then refines everything —
  poses, volume and conformation — by gradient descent, enabling ab initio
  heterogeneous reconstruction, use of unfiltered datasets, and in-situ data.
  Search to find the basin, gradients to polish.
- ModelAngelo builds atomic models by combining density, sequence and geometry,
  and can identify unknown proteins by turning a density-derived profile into a
  sequence database query.
- CryoBoltz guides a pretrained diffusion-based structure predictor with density,
  at global and local scales, with no retraining — well suited to maps whose
  quality varies across the molecule.
- The two map-to-model routes fail in opposite ways, and both need per-region
  reporting of how much the experiment constrained the answer.

Next: a drill on the cryo-EM arithmetic, then the sequence-model half of the
field.
