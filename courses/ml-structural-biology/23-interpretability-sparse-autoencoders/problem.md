# What is in the weights

Module 22 ended with the question worth asking: a protein language model clearly
contains evolutionary statistics, but what else is in there, and can we find out?

This matters for more than curiosity. If a model has learned features
corresponding to real biology — binding sites, structural motifs, functional
classes — then those features are a scientific resource, and the model becomes an
instrument for annotating proteins rather than a black box that emits numbers.
And if the features are *not* interpretable, that is worth knowing before anyone
uses model confidence to make a decision.

Simon and Zou's InterPLM (Nature Methods 2025) applies the sparse autoencoder
methods developed for large language models to ESM-2, and the result is the most
substantial answer available.

## Learning objectives

By the end of this module you should be able to:

- state the superposition hypothesis and why it makes individual neurons
  uninterpretable;
- write the sparse autoencoder objective and explain each term;
- describe how features are matched against annotations and what F1 against
  Swiss-Prot measures;
- explain why causal intervention is the necessary complement to correlational
  matching;
- state the evaluation problem that makes interpretability claims hard to check.

## Why individual neurons do not work

The obvious approach to understanding a network is to look at what makes each
neuron fire. Do this on a protein language model and you find some neurons that
look interpretable — one fires on cysteines, another on transmembrane segments —
and many that fire on unrelated-looking mixtures.

The explanation is **superposition**. A model needs to represent far more
features than it has dimensions. A residue representation of a few hundred to a
few thousand dimensions — 320 in ESM-2-8M, 1280 in the 650 M model — cannot
allocate one dimension per concept when the number of relevant concepts —
every structural motif, every ligand-binding pattern, every functional family,
every physicochemical property in every context — runs into the tens of
thousands.

The resolution, described by Elhage et al. for language models, is that features
are stored as **directions in activation space rather than as individual
neurons**, and that many more directions can be packed into $d$ dimensions than
$d$ if you accept that only a few are active at once. In high dimensions there
are exponentially many almost-orthogonal directions, and if features are sparse —
any given input activates only a handful — the interference between them stays
tolerable.

Two consequences:

- A single neuron participates in many features, so it looks polysemantic.
- A feature is a linear combination of neurons, so finding features means finding
  the right directions, not the right neurons.

## Sparse autoencoders

The tool for finding those directions. A sparse autoencoder is trained to
reconstruct the model's activations through a **wider but sparse** bottleneck.

Given a residue's hidden activation $\mathbf{h} \in \mathbb{R}^{d}$ from some
layer of ESM-2:

$$\mathbf{f} = \mathrm{ReLU}\!\left(W_{\text{enc}}(\mathbf{h} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}\right), \qquad \hat{\mathbf{h}} = W_{\text{dec}}\mathbf{f} + \mathbf{b}_{\text{dec}}$$

with $\mathbf{f} \in \mathbb{R}^{m}$ and $m \gg d$ — an expansion factor of 8 to
32 is typical. Note which ESM-2 the numbers in a paper refer to: InterPLM's main
results are on **ESM-2-8M**, whose hidden dimension is 320, so a 32× expansion
gives 10,240 features. Run the same recipe on the 650 M model's 1280 dimensions
and you get 40,960. The 8 M model is the sensible starting point for
interpretability work — small enough to sweep, large enough to have learned
something worth reading.

The objective has two terms:

$$\mathcal{L} = \underbrace{\left\|\mathbf{h} - \hat{\mathbf{h}}\right\|_2^2}_{\text{reconstruction}} + \underbrace{\lambda \left\|\mathbf{f}\right\|_1}_{\text{sparsity}}$$

![Diagram of a sparse autoencoder expanding a dense polysemantic activation into a wide sparse feature layer and reconstructing it, with individual features corresponding to interpretable biological concepts](/courses/ml-structural-biology/23-sae.svg)

*The dictionary is overcomplete and the code is sparse. Each column of the
decoder is a candidate feature direction; the hope is that these align with
concepts the model actually uses.*

The $\ell_1$ penalty is doing the essential work. Without it, an overcomplete
autoencoder trivially reconstructs its input and learns nothing. With it, the
model must explain each activation using few features, which pushes it toward a
dictionary whose elements correspond to *reusable* components rather than
arbitrary directions.

The central hyperparameter is the reconstruction-sparsity trade-off. Too sparse
and reconstruction degrades, meaning you are discarding information the model
uses. Too dense and features become polysemantic again. Reported as a curve
between reconstruction loss and $\ell_0$ (average active features per input), with
practical settings often landing at tens of active features per residue.

## What the features turn out to be

InterPLM trains SAEs on ESM-2 activations across layers and then asks what the
features correspond to.

**The matching procedure.** Swiss-Prot — the manually curated part of UniProt —
annotates residues with properties: this residue is a metal-binding site, part of
a particular domain, a signal peptide, a disulfide partner, in a transmembrane
helix. For each SAE feature and each annotation type, treat the feature's
activation as a classifier and compute the best achievable F1 score against that
annotation across a large set of proteins.

**The result.** Thousands of features achieve high F1 against specific
annotations — far more than can be found by examining individual neurons the same
way. Concrete examples of what features detect: particular binding-site types,
structural motifs, periodic patterns corresponding to secondary structure,
family-specific sequence signatures, and positional or compositional properties.

**Features vary by layer**, in a pattern familiar from language models. Early
layers carry local, physicochemical, sequence-level features; middle layers carry
structural and motif-level features; later layers carry more abstract functional
and family-level features.

**Most features have no matching annotation.** This is the finding that cuts both
ways and deserves the most seminar attention. It could mean the model has learned
biology that Swiss-Prot does not record — genuinely new structure worth
investigating. Or it could mean those features are artefacts of the SAE, or
correspond to statistical regularities with no biological content. **Swiss-Prot's
coverage is the ceiling on what this evaluation can validate**, and a large
fraction of features sitting above that ceiling is simultaneously the most
exciting and least verifiable part of the result.

InterPLM's response is to use a language model to generate natural-language
descriptions of unannotated features from the proteins and positions that
activate them, producing hypotheses that a human can then evaluate. This is a
reasonable scaling strategy and it inherits the reliability of the describing
model, which is a real caveat rather than a formality.

## Correlation is not enough

A feature that correlates with an annotation might be something the model
*computes* and *uses*, or something that merely co-varies with what it uses. The
distinction requires intervention.

**Steering.** Clamp a feature's activation to a high value during a forward pass
and observe what changes in the model's output distribution. If a feature
identified as "this position is in a transmembrane helix" is causally used, then
amplifying it should shift the model's residue predictions toward hydrophobic
residues characteristic of membrane environments.

**Ablation.** Zero a feature and check whether the corresponding capability
degrades.

Interventions of this kind are what distinguish an interpretability result from a
probing result. Module 22's contact-from-attention experiment was correlational —
it showed contact information is decodable, not that the model uses it that way.
Steering closes part of that gap.

The demonstrated capability of steering also opens an application. If features
correspond to biological properties and can be manipulated, then generation can be
steered by feature rather than by prompt or by gradient: turn up the feature for
a binding-site type and sample sequences. This is a third route to conditional
design, alongside module 16's optimisation and module 17's conditioners, and it is
early enough that its usefulness is genuinely open.

## The evaluation problem

Worth stating plainly, because it applies to all interpretability work and this
field has an unusually sharp version of it.

**There is no ground truth for "the model's features".** You cannot check the
answer, only accumulate evidence: does the feature match an annotation, does
steering do what the description predicts, is the feature stable across SAE
training runs, does it appear at a sensible layer.

**Annotation coverage bounds validation.** Only features corresponding to things
already recorded can be scored, which biases the evaluation toward confirming
known biology and cannot certify the novel part.

**SAEs have their own failure modes.** Feature splitting — one concept fracturing
into many near-duplicate features as the dictionary widens — and dead features
that never activate are both common, and both distort feature counts. Reported
numbers of "interpretable features" should be read with the expansion factor and
the sparsity setting in hand.

**Reproducibility across seeds is the minimum bar** and is not always reported.
If two SAEs trained with different seeds on the same activations find different
dictionaries, the features are properties of the training run rather than of the
model.

None of this makes the work unpersuasive. It means the standard of evidence is
accumulation across independent checks, and the honest way to read such a paper
is to ask which checks were run.

## Recap

- Superposition: models pack more features than dimensions by storing them as
  sparse, nearly-orthogonal directions, which makes individual neurons
  polysemantic.
- A sparse autoencoder learns an overcomplete dictionary with an $\ell_1$ penalty,
  trading reconstruction against sparsity, to recover those directions.
- InterPLM finds thousands of ESM-2 features matching Swiss-Prot annotations, far
  more than neuron-level analysis, with a layer-wise progression from local to
  abstract.
- Most features have no matching annotation, which is both the most interesting
  result and the least verifiable one, since annotation coverage bounds the
  evaluation.
- Steering and ablation provide the causal evidence that correlational matching
  cannot, and open a feature-level route to conditional generation.
- Interpretability claims have no ground truth, so they rest on accumulated
  independent checks — annotation match, causal intervention, cross-seed
  stability, layer plausibility.

Next: the same modelling ideas applied one level down, to genomes.
