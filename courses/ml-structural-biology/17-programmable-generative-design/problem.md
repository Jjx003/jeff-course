# Stating a design goal as a sampling problem

Modules 15 and 16 covered the two ends of a pipeline: sequences for a given
backbone, and optimisation toward a binding objective. This module is about the
middle — generating the backbone itself, and doing it in a way that lets you
*specify* what you want.

The central claim of this generation of work is that a wide range of design goals
can be expressed as conditional sampling from one unconditional generative model
over protein structure, using guidance at inference time rather than a
purpose-trained model per goal.

![Diagram of a generative protein model with a stack of conditioners applied at sampling time, including symmetry, substructure, shape, and class constraints, each contributing a gradient to the denoising update](/courses/ml-structural-biology/17-conditioners.svg)

*One trained model, many goals. Each conditioner adds a term to the sampling
update, so constraints compose without retraining.*

## Learning objectives

By the end of this module you should be able to:

- explain why a structured prior beats white noise for protein generation;
- describe the conditioner framework and why constraints compose additively;
- describe motif scaffolding and why it is the workhorse task;
- explain RFdiffusion's construction and the role of self-conditioning;
- evaluate a claim about "designable" generated backbones.

## Chroma's structured prior

Ingraham et al., *Illuminating protein space with a programmable generative
model* (Nature 2023). Two ideas make it work, and the first is the prior.

Module 13 introduced the harmonic prior: instead of independent Gaussian noise
per atom, put a Gaussian on differences between consecutive residues, giving
samples that look like ideal polymer chains. Chroma extends this to a
**correlated diffusion process** whose prior encodes more of what proteins are:

- **Chain connectivity**, as in the harmonic prior.
- **Realistic global density.** Real globular proteins are compact objects, not
  ideal random coils: an ideal chain scales as $R_g \propto N^{1/2}$, a
  constant-density globule as $N^{1/3}$, and folded proteins sit between at about
  $N^{0.38}$ empirically. Chroma's prior implements $R_g \propto N^{2/5}$ —
  matched to the observed exponent rather than to the idealised $1/3$, a detail
  worth getting right because the two are easy to conflate.
- **Excluded volume**, approximately: chains should not pass through themselves.

The practical effect is large. With white noise, early denoising steps are spent
discovering that proteins are connected compact chains — a fact known in advance.
With a structured prior, every sample starts as a plausible polymer and the
model spends its capacity on the part that is actually uncertain.

The second idea is **efficiency**: a graph neural network over residues with a
random-graph neighbourhood structure that avoids the full $O(L^2)$ attention,
giving sub-quadratic scaling. This is why Chroma can generate very large
complexes where an Evoformer-style model would exhaust memory — a reminder that
the $L^3$ triangle term from module 6 is a choice, not a necessity, when you do
not need that particular inductive bias.

Chroma also produces **all-atom** output, but read the order of operations
carefully, because the figure below states it plainly and the phrase "jointly"
would not. Diffusion generates the *backbone*; a separate **design network** then
runs on that finished backbone to predict sequence and side-chain conformations.
The two stages are trained together and shipped as one system, which is what
distinguishes Chroma from a pipeline that hands its backbone to an external
inverse-folding tool — but the design network is downstream of the diffusion, not
interleaved with it.

![A left-to-right sequence of structures from a collapsed polymer through progressively more organised states to a folded protein complex backbone, then a separate arrow to an all-atom complex produced by a design network, with the training direction marked as the reverse](/courses/ml-structural-biology/chroma-fig1a-correlated-diffusion.png)

*Ingraham et al. 2023, Figure 1a (CC BY 4.0). Notice what the leftmost state is:
a collapsed polymer, not a Gaussian cloud of independent points. That is the
structured prior doing its work — the process never has to discover that proteins
are connected and compact.*

## Conditioners

The programmability claim rests on the guidance mechanism from module 12. The
whole framework stands on one identity, and it is two lines of Bayes' rule —
worth writing out yourself before opening the box, because once you have seen
where the additivity comes from you will never be confused about why
conditioners compose.

$$\nabla \log p(\mathbf{x}\mid\mathbf{y}) = \nabla\log p(\mathbf{x}) + \nabla\log p(\mathbf{y}\mid\mathbf{x}),$$

> **Derivation (guidance is a sum of scores):** Bayes' rule gives
> $$p(\mathbf{x}\mid\mathbf{y}) = \frac{p(\mathbf{x})\,p(\mathbf{y}\mid\mathbf{x})}{p(\mathbf{y})}.$$
> Take logs, and the product becomes a sum:
> $$\log p(\mathbf{x}\mid\mathbf{y}) = \log p(\mathbf{x}) + \log p(\mathbf{y}\mid\mathbf{x}) - \log p(\mathbf{y}).$$
> Now differentiate with respect to $\mathbf{x}$. The last term is a constant in $\mathbf{x}$ — it is the marginal probability of the condition, with no $\mathbf{x}$ in it — so its gradient vanishes, leaving the identity above. **The normalising constant you cannot compute is exactly the term that differentiating removes**, which is why score-based sampling can condition on things whose posteriors are intractable.
>
> Two consequences. First, $k$ independent conditions multiply in probability, so their scores add: $\nabla\log p(\mathbf{x}\mid \mathbf{y}_1,\dots,\mathbf{y}_k) = \nabla\log p(\mathbf{x}) + \sum_j \nabla\log p(\mathbf{y}_j\mid\mathbf{x})$. Composability is not an engineering feature of Chroma; it is what addition does.
>
> Second, **classifier-free guidance** is the same identity rearranged. Rather than train a separate $p(\mathbf{y}\mid\mathbf{x})$, train one network on both conditional and unconditional inputs and read the condition's score off the difference: $\nabla\log p(\mathbf{y}\mid\mathbf{x}) = \nabla\log p(\mathbf{x}\mid\mathbf{y}) - \nabla\log p(\mathbf{x})$. Scaling that difference by $w$ and adding it back gives the usual guided score $(1+w)\,\nabla\log p(\mathbf{x}\mid\mathbf{y}) - w\,\nabla\log p(\mathbf{x})$, which for $w > 0$ oversamples the condition — sharper adherence, less diversity. Note that $w > 0$ is no longer sampling from any Bayesian posterior; it samples from one with the likelihood raised to the power $1+w$.

So any differentiable statement about a structure can be added as a term. Chroma
packages these as **conditioners**, and the important property is that they
compose: applying two conditioners means adding two gradients, which corresponds
to sampling from the product of the constraints.

| Conditioner | The constraint |
|---|---|
| Symmetry | Sample a $C_n$ or $D_n$ symmetric oligomer by projecting updates onto the symmetric subspace |
| Substructure | Hold specified residues fixed at given coordinates; generate the rest around them |
| Shape | Match a target volume or surface — the demonstration case being proteins shaped like arbitrary 3-D forms |
| Secondary structure | Specify per-residue helix, sheet or loop |
| Class / annotation | Bias toward a fold class or a functional annotation |
| Natural language | A text-conditioned model biases generation toward a described property |

The composability is the point. "A $C_3$ symmetric trimer, each subunit
containing this catalytic motif, with an overall radius of gyration under 25 Å"
is three conditioners stacked, and no retraining is involved.

![Left, a noisy structure passed through a random graph neural network producing confidence-weighted predicted inter-residue geometries, then an equivariant geometry solver producing a denoised structure; right, a diagram adding a time-dependent prior to time-dependent conditioners for symmetry, substructure, shape and semantics to give a time-dependent posterior](/courses/ml-structural-biology/chroma-fig1bc-conditioners.png)

*Ingraham et al. 2023, Figure 1b,c (CC BY 4.0). Panel c is the equation above
drawn as a picture: prior plus conditioner equals posterior, at every timestep.
Panel b is worth noting separately — the network predicts inter-residue
**geometries** and a separate solver turns them into coordinates, which is the
same division of labour as AlphaFold2's pair representation and structure
module.*

**Pitfall:** The derivation above is exact for the *true* score and the *true*
likelihood. In practice you have a learned score and a cheap differentiable
surrogate for $p(\mathbf{y}\mid\mathbf{x}_t)$ evaluated on a noisy structure,
and the identity's exactness does not survive either substitution. Adding
gradient terms samples from something close to the product of the constraints,
not exactly it, and a strongly weighted conditioner pushes samples off the data
manifold — the failure mode from module 12's toy experiment, where the sample
satisfies the constraint and is no longer a protein. And a conditioner can only
express what you can write down differentiably, which is why "bind this target
with nanomolar affinity" is not in the table.

## Motif scaffolding

The single most useful conditional task, and the one that carries most real
applications.

**The problem.** You have a functional motif — a catalytic triad, a metal-binding
site, a viral epitope with the geometry that a neutralising antibody recognises,
a binding loop. In its natural context it is part of a large protein that may be
hard to produce, unstable, or otherwise unsuitable. You want a new, small,
stable protein that holds those residues in exactly the right relative geometry
and nothing else.

**As a sampling problem:** fix the motif residues' coordinates, sample the rest
of the structure conditioned on them. That is the substructure conditioner, or
in RFdiffusion the equivalent inpainting setup.

**Why it is the right benchmark.** It has an unambiguous success criterion —
motif RMSD in the generated scaffold, plus whether the scaffold is designable —
and it is directly what applications need. Vaccine immunogen design is motif
scaffolding of an epitope. De novo enzyme design is motif scaffolding of an
active site. Much of binder design is motif scaffolding of an interface.

**How it is evaluated:** motif RMSD below ~1 Å, scaffold self-consistency, and
diversity across generated solutions. Then, for the papers that do it properly,
experimental expression and function.

A note on the self-consistency criterion, because it varies by paper and the
variation matters. Module 15 introduces scTM $> 0.5$, which is the loose,
fold-level version. RFdiffusion explicitly does **not** use it: its success
criterion is AlphaFold2 pAE $< 5$ together with self-consistency **RMSD** below
2 Å, plus motif RMSD below 1 Å. Backbone RMSD is a far stricter test than
TM-score at this scale — a design can clear TM $> 0.5$ while being several
Ångströms off — so success rates quoted under the two criteria are not
comparable. Always check which one a paper used before comparing numbers.

## RFdiffusion

Watson et al. (Nature 2023) built the other main system in this space, and its
construction is instructive.

**Fine-tune a structure predictor into a denoiser.** RoseTTAFold, already trained
to produce structures, is fine-tuned to take a noised backbone and predict the
denoised one. This is the same move AlphaFlow makes (module 13), and it is a
recurring pattern: a strong predictor contains most of what a generator needs,
so fine-tuning it beats training a generator from scratch.

**Diffuse on SE(3).** Residue frames diffuse with translations in $\mathbb{R}^3$
and rotations on $SO(3)$, using the manifold machinery from module 12's theory
notes.

**Self-conditioning is essential.** At each denoising step, the model is given
its own previous-step prediction of the clean structure as additional input. The
ablation is dramatic — without it, quality drops sharply. The intuition is that
it lets the model commit to a global topology early and refine it, rather than
re-deciding the fold at every step. It is recycling (module 6) in a diffusion
setting.

![Three stacked diagrams: a generic forward noising and reverse generative process between Gaussian noise and a protein structure; a comparison of RoseTTAFold's inputs with RFdiffusion's, where the sequence is masked and the template slot carries the previous prediction; and a single RFdiffusion step showing the previous prediction fed back in as self-conditioning](/courses/ml-structural-biology/rfdiffusion-fig1a-self-conditioning.png)

*Watson et al. 2023, Figure 1a (CC BY 4.0). The middle panel is the clearest
statement of the trick: RFdiffusion keeps RoseTTAFold's architecture and changes
what occupies each input slot. The sequence is masked out entirely, and the
template slot — which used to hold homologous structures — now holds the model's
own previous prediction.*

**Conditioning is where the applications live.** The same trained denoiser covers
several apparently different design problems by changing only what is held fixed
during sampling:

![A grid showing five conditioning modes: unconditional generation from noise, symmetric noise producing symmetric oligomers, a fixed binding target producing a binder, a fixed functional motif producing a scaffold around it, and a symmetric motif producing symmetric scaffolding](/courses/ml-structural-biology/rfdiffusion-fig1b-conditioning-modes.png)

*Watson et al. 2023, Figure 1b (CC BY 4.0). Each row differs only in what is
supplied alongside the noise. This is the same argument as Chroma's conditioners
made a different way — the generative prior is the reusable asset, and the design
problem is a choice about conditioning.*

**Experimental validation at scale.** RFdiffusion was validated across motif
scaffolding, symmetric oligomers, and binder design, with **cryo-EM and
negative-stain electron microscopy** structures of designs matching their
intended geometry closely — no crystal structures in that paper, which is worth
knowing when you compare it against Chroma, whose experimental evidence includes
deposited crystal structures (`8TNM` at 1.10 Å and `8TNO` at 2.36 Å, both within
about 1 Å backbone RMSD of their design models). Structural validation of a
design is the strongest form of evidence available in the field, and it is what
separated both from prior generative-model papers reporting only *in silico*
metrics.

Read the resolutions rather than the method names, though, because the two
papers' evidence is closer than "EM versus crystallography" suggests.
RFdiffusion's cryo-EM reconstruction of its influenza binder bound to
haemagglutinin is at 2.9 Å and the paper describes the result as nearly
identical to the design model — comparable evidence to Chroma's 2.36 Å
structure. What *is* coarse is the negative-stain work on the symmetric
oligomers: 2-D class averages at tens of Ångströms confirm shape and symmetry,
not a fold. One paper's structural evidence can span both regimes, so the
question to ask is always "at what resolution, on which design", never "did
they solve a structure".

## What "designable" means, and how to read it

Design papers report that some fraction of generated backbones are "designable".
The standard definition is the scTM protocol from module 15: design sequences,
refold them, check agreement. Alongside it come:

- **Diversity** — number of distinct clusters among designable outputs, usually
  by TM-score clustering. High designability with low diversity means the model
  found one comfortable solution and repeats it.
- **Novelty** — maximum TM-score to any PDB structure. Low novelty means the
  model is retrieving folds it memorised, which is not necessarily bad but is a
  different claim.

The triangle among these three is where the actual argument lives.

**Key idea:** Each of the three metrics is trivially maximised on its own, and
each by a *degenerate* method: designable by emitting idealised all-helical
bundles, which every predictor is confident about; diverse by emitting nonsense;
novel by emitting structures nothing recognises. So a single number from this
set carries no information about the model — only the joint position does.
Report all three or the number is uninterpretable, and be suspicious of any
design paper whose generated structures are overwhelmingly helical, because that
is the known easy region of the space.

## Recap

- A structured prior encoding chain connectivity, compact $N^{2/5}$ density
  scaling and excluded volume lets the model spend capacity on what is actually
  uncertain.
- Conditioners express design goals as differentiable terms added to the sampling
  update; they compose because guidance is additive in the score, with the caveats
  that composition is approximate and strong guidance leaves the manifold.
- Motif scaffolding is the workhorse conditional task and the right benchmark,
  with applications in vaccine, enzyme and binder design.
- RFdiffusion fine-tunes RoseTTAFold into an SE(3) denoiser; self-conditioning —
  feeding the previous clean-structure estimate back in — is essential.
- Experimental structures of designs matching intent are the strongest evidence
  available, and both systems provide them.
- Designability, diversity and novelty must be reported together; each alone is
  trivially gameable.

Next: the other half of the field — recovering structures from experimental
images rather than generating them.
