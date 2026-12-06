# Protein language models

Module 5 established the field's central resource: evolution has already run an
enormous experiment, and its results are recorded in sequence databases. Every
method up to this point extracted that signal *per protein*, by building an
alignment of one family's homologs.

Protein language models make a different bet. Train one model on all known
sequences at once, with a self-supervised objective, and the evolutionary
statistics that alignments capture explicitly will be learned implicitly — in a
form that transfers to sequences whose families are too small for an alignment.

![Diagram of a masked protein language model, showing a sequence with a masked position, the model's distribution over amino acids at that position, and how the log-odds against the wild type gives a zero-shot variant effect score](/courses/ml-structural-biology/22-plm-zero-shot.svg)

*The same trained distribution serves three purposes: scoring mutations,
producing representations, and — with a folding head attached — predicting
structure.*

## Learning objectives

By the end of this module you should be able to:

- state the masked language modelling objective for proteins and what it learns;
- explain zero-shot variant effect prediction and the scoring formula;
- explain what ESMFold gave up and what it gained relative to AlphaFold2;
- describe the grammaticality-versus-semantic-change model of viral escape;
- state the argument about whether scale substitutes for alignment, on both
  sides.

## Masked language modelling on sequences

The objective, from Rives et al. (PNAS 2021) and the ESM line that followed: take
a protein sequence, mask a fraction of positions (~15%), and train a transformer
to predict the masked residues from the rest.

$$\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log p_\theta\!\left(x_i \mid x_{\setminus \mathcal{M}}\right)$$

Rives et al. trained on **UniParc**: 250 million sequences, 86 billion residues,
uncurated and unclustered. The later ESM models moved to UniRef — ESM-1b on
UniRef50, ESM-1v on UniRef90 — because clustering controls the family-frequency
skew discussed in the theory notes. The distinction matters when you read a
scaling claim, since the effective diversity of the two corpora differs a great
deal at the same nominal size. In every case: no structures, no alignments, no
labels.

What the model must learn to do this well:

- **Amino-acid chemistry.** Substituting a leucine for an isoleucine is usually
  tolerable; for an aspartate it is not. Predicting masked residues forces the
  model to represent physicochemical similarity, and the learned embeddings
  recover the standard groupings without being told them.
- **Local structural propensity.** Helices have characteristic hydrophobicity
  periodicity (module 2's theory notes); the model learns those patterns because
  they predict residues.
- **Long-range contacts.** This is the important one. A residue's identity is
  constrained by its spatial neighbours, and for a masked position the model gets
  a better prediction by attending to positions that are far away in sequence and
  close in space. **Coevolutionary structure is learnable from single sequences
  in aggregate**, because the model sees millions of family members across
  training even though it processes one sequence at a time.

That last point is the conceptual core. An MSA presents a family's variation
explicitly, as rows of a matrix. A language model sees the same variation spread
across its training set and stores it in weights. Rao et al. showed that
attention maps from these models contain contact information that can be read out
with a simple learned projection — the model built something like a contact map
without ever being asked to.

## Zero-shot variant effect prediction

The first result that made the field pay attention, because it required no
task-specific training at all.

**The question:** given a protein and a point mutation, is it deleterious?
Traditionally answered with alignment conservation, or with a supervised model
trained on labelled variants.

**The language model answer:** mask the position, ask the model for its
distribution over amino acids, and score the mutation by the log-odds against
the wild type:

$$\text{score}(x_i^{\text{mt}}) = \log p_\theta(x_i = \text{mt}\mid x_{\setminus i}) - \log p_\theta(x_i = \text{wt}\mid x_{\setminus i})$$

A large negative score means the model finds the mutant much less likely in this
context than the wild type, predicting a deleterious effect.

Why a *difference* of log-probabilities, and not simply the mutant's
probability? And what do you do when the variant has five mutations rather than
one, given that a masked model never gives you a sequence likelihood at all?

> **Derivation (log-odds, and the pseudo-log-likelihood for multi-mutants):** A masked language model does not define a joint distribution over sequences. What it gives you is a set of conditionals $p_\theta(x_i \mid x_{\setminus i})$ — one per position, each conditioned on everything else.
>
> *Why the difference.* The quantity you want is a ratio of likelihoods, $p(\text{mutant})/p(\text{wild type})$, and the two sequences differ at exactly one position $i$ while sharing the context $x_{\setminus i}$. So the shared context cancels:
> $$\log\frac{p_\theta(\text{mt}\mid x_{\setminus i})}{p_\theta(\text{wt}\mid x_{\setminus i})} = \log p_\theta(x_i = \text{mt}\mid x_{\setminus i}) - \log p_\theta(x_i = \text{wt}\mid x_{\setminus i}).$$
> The subtraction is what makes the number **comparable across positions**: a buried site has low entropy and every residue there scores low in absolute terms, so a raw $\log p(\text{mt})$ ranks positions by burial rather than variants by effect. The log-odds removes the position's baseline. This is why it is called the **masked-marginal** score: mask position $i$, read the marginal, take the difference.
>
> *Multiple mutations.* There is no joint likelihood to appeal to, so the field uses a **pseudo-log-likelihood**: the sum of per-position conditionals over all positions,
> $$\mathrm{PLL}(x) = \sum_{i=1}^{L} \log p_\theta\!\left(x_i \mid x_{\setminus i}\right),$$
> and scores a variant by $\mathrm{PLL}(\text{mutant}) - \mathrm{PLL}(\text{wild type})$. For a single mutation at $i$ this does *not* reduce exactly to the log-odds above, because mutating $x_i$ also changes the context for every other position's conditional — the two scores agree in ranking but not in value.
>
> **The honest caveat is that a PLL is not a log-probability.** The conditionals are not guaranteed to be consistent with any single joint distribution, so their sum does not normalise and cannot be compared across sequences of different length. That is fine for ranking variants of one protein, which is the only thing anyone uses it for, and it is why you cannot use these scores to do the Boltzmann reweighting of module 25.

This correlates well with deep mutational scanning experiments across many
proteins, with no training on any fitness data. The physical reason it works
traces back to module 2: proteins are only marginally stable, so destabilising
substitutions are strongly selected against, so they are rare in the training
data, so the model assigns them low probability.

**Key idea:** The model has learned a correlate of fitness by learning a
distribution over sequences, and it did so because *selection already did the
labelling*. Every sequence in UniProt is a survivor, so the training
distribution is a record of what evolution tolerated — which is why a
density-estimation objective with no fitness labels anywhere produces a fitness
predictor. The same observation explains the limits: wherever selection was
weak, or the family is absent from the database, there is nothing to have
learned.

Practical notes: the masked-marginal formulation above is the standard, and
alternatives exist (mutant-marginal, pseudo-likelihood of the full mutated
sequence) with different cost and accuracy trade-offs. Performance degrades for
proteins with few homologs in training, which is the same failure mode as
alignment-based methods arriving by a different route — a fact that matters for
the argument below.

## ESMFold

Lin et al. (Science 2023) scaled the language model to 15 billion parameters
(ESM-2) and attached a folding head, producing structure predictions **from a
single sequence** — no MSA, no templates, no genetic database search. Note that
the released **ESMFold uses the 3 B model**, not the 15 B one; the 15 B is the
top of the scaling series, and the folding system trades a little of that for
tractability.

The architecture: ESM-2 produces per-residue representations, which a "folding
trunk" — a simplified Evoformer operating on sequence and pair representations
rather than an MSA — processes, before an AlphaFold2-style structure module
produces coordinates. ESM-2's *attention maps* can also be fed in as a pair
initialisation, and this is often described as how ESMFold works, but the
released configuration has that path switched off by default: the language
model's contribution is its residue representations.

The trade:

| | AlphaFold2 | ESMFold |
|---|---|---|
| Input | Sequence + MSA + templates | Sequence only |
| Preprocessing | Database search, minutes to an hour | None |
| Accuracy, CAMEO | TM 0.88 | TM 0.83 |
| Accuracy, CASP14 | TM 0.85 | TM 0.68 |
| Speed | Minutes plus search | ~6× faster network at 384 residues; far more end to end |
| Weakness | Shallow MSAs | Sequences unlike its training distribution |

**Pitfall:** Both of the quantitative rows in that table are routinely reported
in a way that misleads, and in opposite directions — the accuracy gap quoted at
its smallest, the speedup quoted at its largest. Read both rows, in both
columns, before repeating either.

**The accuracy gap is not one number.** On CAMEO — recent PDB depositions, mostly
with relatives in the databases — the gap is five TM-score points. On CASP14's
hard targets it is seventeen. Quoting the CAMEO figure alone makes the methods
look far closer than they are on exactly the problems where MSA-free prediction
was supposed to help.

**The speed claim has two halves.** The network really is faster — roughly 6× at
384 residues, up to about 60× on short sequences, since a single-sequence trunk
does far less work than an Evoformer over 512 aligned sequences. On top of that,
most of AlphaFold2's *wall-clock* time is the MSA search, which ESMFold removes
entirely. The second effect is the larger one, and collapsing the two into "an
order of magnitude faster" hides which is which.

**What it enabled:** the ESM Metagenomic Atlas, over 600 million predicted
structures of metagenomic sequences. These are exactly the sequences with no
usable alignments — organisms nobody has cultured, protein families with few
known members — so an MSA-free method is not merely faster there, it is the only
option.

**The scaling evidence:** perplexity on held-out sequences improves smoothly with
model size, and structure prediction accuracy improves alongside it. This is the
paper's strongest argument — that structural understanding emerges as a
by-product of better sequence modelling, on a predictable curve.

## Viral escape: grammaticality and semantic change

Hie, Zhong, Berger and Bryson (Science 2021) applied language modelling to a
question with a genuinely linguistic shape.

**The problem.** A virus escapes immunity by mutating its surface protein so
antibodies no longer recognise it, while remaining a functional virus. Which
mutations will do that?

**The analogy.** Escape requires two things simultaneously, and they correspond to
two properties of a sentence:

- **Grammaticality** — the mutant must still be a viable protein. In language
  terms, the sentence must remain well-formed. Measured **per position**: the
  model's predicted probability of the substituted residue at the mutated site,
  given the wild-type context — not a likelihood over the whole sequence. That
  choice makes the score comparable across candidate mutations of the same
  protein, which is exactly what a ranking needs.
- **Semantic change** — the mutant must look different to the immune system. In
  language terms, the meaning must change. Measured by the distance between the
  model's embeddings of the wild-type and mutant sequences.

Neither alone predicts escape. A mutation with high semantic change and low
grammaticality breaks the virus. High grammaticality and low semantic change
leaves it recognisable. **Escape lives in the corner where both are high**, and
ranking mutations by a combination of the two recovered known escape mutations
in influenza, HIV and SARS-CoV-2.

Why this matters beyond the application: it is a case where the linguistic
analogy did real work rather than decorating a method. The model was never
trained on escape data, or on antibodies, or on immunology. The two axes came
from taking seriously the idea that a sequence model has both a likelihood and a
semantics, and that the biology requires both.

The caveat worth raising: "semantic change" is operationalised as embedding
distance, and embedding distance measures whatever the model's representation
encodes, which is not specifically antigenicity. That it correlates with escape is
an empirical finding about the representation, not a mechanism.

## Does scale replace alignment?

The argument to be able to run in both directions.

**For.** Perplexity improves smoothly with scale and structural accuracy follows;
the model works on orphan sequences where no alignment exists; a single forward
pass replaces an hour of database search; and the same model serves variant
effect prediction, representation learning, and structure prediction. This is the
bitter lesson applied to evolutionary information.

**Against.** ESMFold remains less accurate than MSA-based methods where MSAs are
available, and the gap is largest exactly on the hard cases. Performance degrades
for sequences with few relatives — the *same* failure mode as alignment methods,
which suggests the model is retrieving family information from its weights rather
than reasoning from single-sequence physics. And AlphaFold3 kept the MSA, in a
reduced role; if language models had subsumed it, they would not have.

**Key idea:** A protein language model is a *compressed, amortised* alignment.
It stores the same evolutionary statistics in weights instead of computing them
per query, which buys speed, coverage of families too small to align, and
transfer — and which cannot conjure information about a family that was not in
the training data. That one sentence predicts both the successes and the failure
modes, and it predicts that the failure modes coincide with alignment methods',
because the underlying information is the same.

This reframing suggests where the interesting questions are. Not "MSA or no MSA",
but: what *else* is in the weights beyond alignment statistics, and can we find
out? That is module 23.

## Recap

- Masked language modelling on UniParc and UniRef learns amino-acid chemistry, local
  structural propensity, and long-range contact information, with no structures
  or alignments.
- Zero-shot variant effect prediction scores a mutation by the masked log-odds
  against wild type, and works because marginal stability makes deleterious
  substitutions rare in the training distribution.
- ESMFold attaches a folding trunk and structure module to ESM-2, predicting
  structure from a single sequence: less accurate than AlphaFold2, far faster end
  to end, and the only option for metagenomic sequences.
- Viral escape requires high grammaticality and high semantic change together,
  and ranking by both recovers known escape mutations without escape training
  data.
- Language models are best understood as compressed, amortised alignments: same
  information, different storage, coinciding failure modes.

Next: what is actually inside those weights.
