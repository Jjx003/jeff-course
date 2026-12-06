# Designing something that binds

Designing a protein that folds is largely solved. Designing a protein that binds
a specific target with high affinity is not, and the gap between the two is the
most economically important open problem in the field — binders are therapeutics,
diagnostics, biosensors, and research reagents.

![Ribbon rendering of the SARS-CoV-2 receptor binding domain in orange bound to the human ACE2 receptor in green, with glycans shown as coloured blocks](/courses/ml-structural-biology/struct-rbd-ace2-6m0j.png)

*The shape of the problem. Given the green target and a chosen patch on its
surface, produce a new chain that sits against it with the right geometry and
chemistry. Structure image from PDBe/RCSB PDB, PDB ID `6M0J`.*

Why binding is harder than folding:

- **The objective is a difference, not a state.** Affinity depends on the free
  energy of the bound complex *relative to* both free partners, including the
  entropy each loses on binding and the water displaced from both surfaces.
- **Specificity is a negative design problem.** A binder must bind its target and
  not the thousands of other proteins in the same compartment. Nothing in a
  single-complex objective expresses this.
- **The epitope is a choice.** Which patch of the target to bind is a design
  decision that strongly determines success, and it is usually made by hand.
- **There is no dense training data.** The PDB contains a limited number of
  protein–protein complexes, heavily biased toward antibodies and toward
  interactions that were stable enough to crystallise.

Two papers frame the current state: BindCraft, which gets remarkable
experimental results with an optimisation loop and no new generative model, and
Proteina-Complexa, which unifies that optimisation with a learned prior and
scales it with test-time compute.

## Learning objectives

By the end of this module you should be able to:

- explain hallucination — backpropagating through a structure predictor into its
  input — and what makes it work;
- describe BindCraft's loss composition and pipeline, and read its success rates
  correctly;
- explain what a generative prior adds that pure optimisation lacks;
- describe how synthetic pretraining data can be manufactured from monomer
  structures;
- explain what test-time compute means in a design context.

## Hallucination

The idea predates BindCraft and is worth stating in its general form.

You have a differentiable structure predictor $f$ mapping sequence to structure
and confidence. You want a sequence whose predicted structure has some property.
So define a loss on the *output* and take gradients with respect to the *input*:

$$\mathbf{s}^{*} = \arg\min_{\mathbf{s}} \mathcal{L}\left(f(\mathbf{s})\right)$$

The sequence is the optimisation variable. Because amino acids are discrete, the
optimisation is done over a continuous relaxation — a soft distribution over the
20 types at each position — which is annealed toward one-hot as optimisation
proceeds.

This is exactly the mechanism behind adversarial examples, applied
constructively. Instead of finding an input that fools a classifier, you find an
input that satisfies a structural objective.

**Key idea:** Hallucination is adversarial-example generation pointed at a
useful target, so it inherits the property that makes adversarial examples
possible: an optimiser pushed hard against a learned judgement finds the regions
where that judgement is wrong. Every design choice in BindCraft that looks
fussy — the filter battery, the ProteinMPNN redesign step, the hydrophobicity
cap — is there because of this one fact. How well hallucination works is
entirely a question of how hard the predictor is to fool.

Earlier work (Anishchenko et al., Norn et al.) established that this produces
novel folds. BindCraft's contribution is making it work for binding, and
demonstrating it experimentally at scale.

## BindCraft

Pacesa et al. (Nature 2025) run the hallucination loop through AlphaFold2-Multimer
with a composite loss, then clean up and filter.

![Two approaches to binder design: an optimisation loop that backpropagates a composite loss through a structure predictor into the binder sequence, and a generative model that samples binders from a learned prior with inference-time optimisation](/courses/ml-structural-biology/16-binder-design.svg)

*Hallucination searches the input space of a predictor. A generative prior
proposes candidates from a learned distribution. The current frontier combines
both.*

**The loss** is a weighted combination of terms, each expressing something a
good binder should satisfy. The default weights are worth seeing, because their
relative sizes say what the pipeline actually cares about:

| Term | Weight | What it enforces |
|---|---|---|
| Contacts within the binder | 1.0 | The binder is a folded object, not a spread-out chain |
| Contacts across the interface | 1.0 | Interface residues actually touch the chosen epitope |
| pAE within the binder | 0.4 | The binder's own geometry is confidently determined |
| Radius of gyration | 0.3 | The binder is compact |
| Helicity control | $-0.3$ | Adjustable bias toward or away from all-helical solutions |
| pLDDT | 0.1 | Per-residue confidence |
| pAE across the interface | 0.1 | The two chains' relative placement is determined |
| Termini distance | 0.1 (off) | Keeps the chain ends where a fusion could be attached — the weight is set, but `use_termini_distance_loss` is `false` in the default settings, so the term contributes nothing unless you switch it on |
| ipTM | 0.05 | Interface confidence, as a small nudge |

**Hydrophobicity is not in this list, and that is the interesting part.** It is
enforced *after* generation, as a hard filter: the binder's average **surface**
hydrophobicity must come in below 0.35, alongside filters on shape
complementarity ($\ge 0.6$), i_pTM ($\ge 0.5$), i_pAE ($\le 0.35$), buried
surface area, Rosetta $\Delta G$, and unsatisfied interface hydrogen bonds
($\le 4$).

Three things follow, and they are each worth carrying:

- **The quantity constrained is the binder's whole surface, not its interface.**
  Interface hydrophobicity is, if anything, *rewarded* in BindCraft's metrics —
  buried greasy surface is how binding works. What you must not have is a greasy
  molecule, because that aggregates and sticks to everything.
- **A filter is not a loss.** A penalty term would steer the optimiser away from
  greasy solutions; a filter lets it walk there and then throws the result away.
  That is a deliberate and slightly uncomfortable design choice — it means the
  objective the optimiser maximises is known to be wrong in a specific way, and
  the correction is applied downstream.
- **It tells you what the predictor's confidence does not track.** Left to
  itself, the optimiser discovers that big hydrophobic interfaces produce high
  predicted confidence, because AlphaFold's confidence is a learned correlate of
  "looks like a real complex" and carries no notion of aggregation.

**The pipeline**: hallucinate a binder sequence and structure against the chosen
epitope; redesign the sequence with ProteinMPNN while keeping the backbone
(module 15); re-predict and apply the filter battery above; order what survives.

**The results** are what made the paper notable. Across a range of targets —
cell-surface receptors, allergens, de novo designed proteins, and multi-domain
nucleases — binders were obtained with experimental success rates that ran from
about 10% to essentially all tested designs, without any experimental affinity
maturation.
Compared with earlier campaigns that screened thousands of designs for a handful
of hits, this is a large change.

**How to read those numbers.** Success rate is per *tested* design, and the
funnel matters: how many were generated, what fraction passed *in silico*
filters, how many were ordered. Work out what a headline rate can and cannot
pin down before reading the explanation — take two campaigns that both report
"30% of tested designs bound" and ask whether they are the same achievement.

> **Derivation (what a success rate does and does not fix):** Write the funnel as three numbers: $G$ designs generated, $T$ of them tested, $H$ of those binding. The reported rate is $r = H/T$. Two campaigns with the same $r$:
>
> *Campaign A.* $G = 10^6$ generated, filters pass one in $10^4$, so $T = 100$ tested and $H = 30$ bind. Per tested design, $30\%$. Per *generated* design, $30/10^6 = 3\times10^{-5}$, so $10^6/30 \approx 33{,}000$ designs generated per hit.
>
> *Campaign B.* $G = 300$ generated, all of them tested, $H = 90$ bind. Per tested design, $30\%$ again. Per generated design, also $30\%$ — and $300/90 = 3.3$ designs generated per hit.
>
> Identical headline, four orders of magnitude apart in $G/H$. The reason is structural: $r = H/T$ is a conditional probability given that a design survived the filters, so it says nothing at all about the filters, and the filters are where almost all of the selection happens. Campaign A's real achievement is a filter with a $3\times10^{-5}$ base rate pushed to $0.3$ — a $10^4$-fold enrichment. Campaign B's is a generator that is right one time in three.
>
> The quantity that is comparable across papers is therefore $G/H$, **designs generated per experimental success**, or equivalently $r$ quoted together with the filter pass rate. Neither is recoverable from $r$ alone, which is why a success rate reported without a funnel is not a number you can use.

The paper is reasonably transparent about this, and the honest summary is that
the filters do a great deal of work — which is itself the finding, since
filtering with a predictor is cheap and testing is not.

The variance across targets is also the interesting part. Some targets work
easily and some barely at all, and the properties that make a target hard —
flat epitopes, polar interfaces, conformational flexibility, glycan coverage —
are the same ones that make targets hard for every method, including antibodies
raised in animals.

## What a generative prior adds

Hallucination has a structural weakness: it optimises from a random
initialisation against a model's confidence, with nothing telling it what a
realistic protein–protein interface looks like. It will happily walk to a
sequence that the predictor loves and physics does not.

A generative model trained on real complexes has a **prior over interfaces** —
it knows the distribution of real binding modes, shape complementarity, and
interface composition. Sampling from it produces candidates that are plausible
before any optimisation happens.

The obvious combination is to do both: sample from the prior, then optimise. This
is what Didi et al.'s **Proteina-Complexa** formalises — *Scaling Atomistic
Protein Binder Design with Generative Pretraining and Test-Time Compute* (ICLR
2026) — and it frames the two established approaches, conditional generative
modelling and hallucination, as endpoints of one method rather than
alternatives.

Its components:

**A fully atomistic flow-based generator.** Built on the Proteina line of
flow-matching protein generators, extended to generate the binder atomistically
rather than at backbone-frame resolution. All-atom matters for interfaces
specifically: side-chain chemistry is what binding is made of, and a
backbone-only design defers the entire question to a downstream sequence-design
step.

Note what is and is not generated. The **target is fixed conditioning** — its
structure is supplied and held, and only the binder is sampled. That is the same
setup as motif scaffolding in module 17, with the target playing the role of the
motif, and it is why the method can lean on a target structure you already
trust.

**Synthetic pretraining data — Teddymer.** The clever part, and the direct
answer to the data-scarcity problem. Experimental protein–protein complexes are
scarce; *predicted monomer structures* are abundant. But a multidomain monomer
contains a domain–domain interface, which is structurally a protein–protein
interface that happens to be covalently linked. Cut the linker, treat the two
domains as a binder–target pair, and you have manufactured a training example.
Done at scale over predicted structures, this yields a large synthetic dataset
for pretraining, with real experimental multimers used for fine-tuning.

Whether domain–domain interfaces are distributed like genuine intermolecular
interfaces is the obvious objection and a good seminar question. They differ in
that the linker constrains geometry and that they never had to be independently
soluble. The empirical answer in the paper is that pretraining on them helps
substantially, which is evidence they are similar enough — but "helps as
pretraining" is a weaker claim than "is the same distribution".

**Inference-time optimisation with the prior.** A hallucination-style objective
is applied *inside* the generative process, keeping the samples on the manifold
of realistic structures while pushing them toward the design objective. This is
the unification: hallucination without a prior leaves the manifold, sampling
without optimisation ignores the objective, and steered sampling does both.

The steering is worth being precise about, because "guidance" in module 12 means
something narrower. Proteina-Complexa does not differentiate a reward through the
denoiser and add its gradient to the score. It uses **reward-guided search** over
the sampling process — Best-of-N, beam search over partial trajectories,
Feynman–Kac steering, and Monte Carlo tree search — all of which need only to
*evaluate* the reward, never to differentiate it. That distinction is the whole
reason the approach can use rewards like a Rosetta energy or a filter pass rate,
which have no usable gradient at all.

## Test-time compute in design

The paper's title names test-time compute, and the concept transfers directly
from language models with one important difference.

In both settings, the recipe is: sample many candidates, score them, keep the
best. Quality improves with the number of samples, and the improvement is
predictable enough to plot.

The difference is the verifier. In mathematics or code you can often check an
answer exactly. In binder design the "verifier" is another learned model —
predicted ipTM, interface energy, self-consistency — and it is imperfect and
correlated with the generator. So scaling test-time compute improves your score
under the verifier, and the relationship between that score and experimental
success degrades as you push further out on the sampling distribution.

**Pitfall:** This is Goodhart's law with a compute knob attached, and the
dangerous part is that the curve still looks healthy. More samples genuinely do
raise the *in silico* score, monotonically and smoothly, so the plot in the
paper is real. What the plot cannot show is that the correlation between that
score and experimental success is weakening as you move into the tail where the
verifier's errors live. A scaling curve measured entirely in verifier units is
evidence about the verifier, not about the molecules.

The practical consequences:

- Reported gains from more sampling should always be accompanied by whether the
  *experimental* success rate improved, not just the *in silico* metric.
- Verifier diversity helps — several uncorrelated filters are much harder to
  game than one.
- The honest frontier metric for the whole field is designs-tested-per-success,
  and it is the number worth tracking across papers.

## Recap

- Binding is harder than folding because the objective is a free-energy
  difference, specificity is a negative design problem, epitope choice is manual,
  and training data is scarce and biased.
- Hallucination optimises a sequence by backpropagating a loss through a
  structure predictor — constructive adversarial examples, with the corresponding
  hazard of finding the model's errors.
- BindCraft composes contact, pAE, pLDDT, compactness, helicity and ipTM terms
  into its loss, redesigns with ProteinMPNN, and then applies a filter battery —
  including binder surface hydrophobicity below 0.35, which is a filter and not a
  loss term — reporting experimental success rates from ~10% to near-total
  depending on target.
- A generative prior supplies realistic interface structure that pure
  optimisation lacks; Proteina-Complexa unifies the two by reward-guided *search*
  over sampling trajectories — Best-of-N, beam, Feynman–Kac, MCTS — which needs
  only to evaluate the reward, not differentiate it.
- Teddymer manufactures binder–target training pairs by splitting domain–domain
  interfaces out of predicted monomers.
- Test-time compute scaling works, but the verifier is a learned model correlated
  with the generator, so *in silico* gains and experimental gains can diverge.

Next: design where the goal is stated as a constraint on the structure itself.
