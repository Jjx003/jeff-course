Read this case study as a question about **evidence**. A prediction is what a model expects. A measurement is what someone observed under particular conditions. A comparison is fair only if you know what was measured and which cases were counted.

As you read, label each reported number as a prediction, a measurement, or a summary of several measurements. Which claims would still hold if the model were confidently wrong?

Every piece so far — representations, transformers, ESM-2, ESMFold,
AlphaFold2, inverse folding, fitness scoring — has been a part. None of them on
its own produces a better protein. What produces a better protein is a loop
that runs for months, costs real money per iteration, and is bottlenecked on
something no model can speed up: the wet lab.

This module walks through one real version of that loop — Cradle's *Logiter*
lead-optimisation pipeline, as written up by Magnus Ross in
"[An idiot's guide to lead optimisation for proteins](https://magnusross.github.io/posts/protein-lead-optimisation-1/)"
— naming the module each component came from.

## The lead optimisation problem

Lead optimisation is the step in drug-style protein design where you
take a molecule that *works a bit* and try to make it *work a lot*.
You start with a template — could be a hit from a previous campaign,
a *de novo* design, or a natural protein — and you propose
**changes** that improve its properties (binding affinity,
expression yield, thermostability, specificity, ...). You test the
candidates in the lab, integrate the results, and iterate.

![SARS-CoV-2 main protease with inhibitor, PDB ID 6LU7](/courses/protein-folding/sars-cov-2-main-protease-6lu7.png)

*Lead optimisation often lives at interfaces like this: a protein target,
a bound molecule, and a small set of residues where better chemistry matters.
Structure image from PDBe/RCSB PDB, PDB ID `6LU7`.*

The classical alternative is **directed evolution**: random
mutations + selection + iterate. It works but is slow. Modern
ML-based pipelines use protein language models to **propose
informed changes** instead of random ones — typically with
substantially fewer wet-lab rounds for the same improvement.

## The Cradle logiter pipeline

Here's the full flow we'll walk through:

```mermaid
flowchart TD
    P["Pretraining corpus<br/>~65M natural proteins"]
    BASE["Base PLM<br/>masked language model<br/>(modules 9-11)"]

    T["Template sequence<br/>(starting protein)"]
    MSA["MSA search<br/>find homologs"]
    EVO["Evotuned model<br/>fine-tuned on family"]

    LAB["Wet-lab assay<br/>96-well plates<br/>seq -> activity, stability"]

    G["g-DPO<br/>grouped pref. learning"]
    LOGITER["Logiter<br/>per-position logits<br/>over amino acids"]

    REP["Evotuned embeddings<br/>(module 12)"]
    PRED["Predictor<br/>regression head<br/>seq -> assay"]

    MASK["Masking model<br/>which positions<br/>to modify?"]
    GEN["Candidate sequences"]

    P --> BASE --> EVO
    T --> MSA --> EVO
    EVO --> REP
    EVO --> G
    LAB --> G
    G --> LOGITER

    LAB --> PRED
    REP --> PRED

    LOGITER --> GEN
    MASK --> GEN
    PRED --> GEN

    GEN --> LAB
```

The arrow from `Wet-lab assay` back to `g-DPO` and `Predictor` (via
the `LAB` node) closes the loop: every round of wet-lab data
re-trains the logiter and predictor. Generation uses the *current*
versions of these models to propose the next batch of candidates.
The inner cycle runs as long as time and reagents permit.

The same thing, drawn as the loop it is:

![A block diagram of the lead-optimisation campaign. A pretraining corpus feeds a base protein language model; a template sequence and that base model feed an evotuned model; the evotuned model feeds a logiter and a predictor, which together with a masking model feed a generation step proposing ninety-six sequences. Those go to a wet lab, whose assay data flows back in amber arrows to retrain both the logiter and the predictor.](/courses/protein-folding/22-lead-optimisation-loop.svg)

**Key idea:** exactly one arrow in that diagram carries ground truth — the one
coming out of the wet lab. Everything else is a model of it. Every design
decision in the pipeline follows from that asymmetry, and from the fact that
the arrow is slow and expensive while all the others are fast and free.

## Reading the diagram bottom-up

Let's start at the *bottom*, where the actual goal lives:

### Generation — proposing the next 96 sequences

The bottom row is the only row that *makes new molecules*. Three
pieces feed it:

- The **logiter** — a fine-tuned PLM that outputs the next-token
  distribution over amino acids at every position. Module 11's
  ESM-2 + evotuning + module 22's PLL scoring all
  rolled into one model. We sample from this to propose changes.
- The **predictor** — a regression head trained on the wet-lab
  assay data to estimate function values from sequence. Module
  12's embeddings + a small MLP. We use it to **rank and filter**
  proposals.
- The **masking model** — decides *which* positions to modify
  in each sample. Cradle's pipeline keeps this model deliberately
  conservative early in a campaign (small mutations near the
  active site) and more aggressive later (broader-scope edits).

Generation produces a batch of, say, 96 candidate sequences. The
batch goes to the wet lab.

### The wet lab — the only source of ground truth

Every other model in the pipeline is *learned* from data. The lab
provides the data. Cradle's setup uses 96-well plates, with one
sequence per well and an assay measurement per well. Critical
practical points:

- **Multi-objective.** A single assay measures several properties
  (e.g. activity *and* stability). The pipeline must trade them off.
- **Batch effects.** Plate-position artefacts mean adjacent wells
  are not independent. Edge wells often misbehave. Models must be
  robust to these systematic offsets.
- **Imperfect proxies.** What you can measure in vitro is rarely
  what you ultimately care about (e.g. binding to a purified target
  vs in-cell function). The pipeline optimises the assay, not the
  truth.
- **Throughput.** A single round of wet-lab tests is days to weeks.
  Each iteration is precious; you can't afford to throw experiments
  at noisy proposals. Hence the importance of the predictor's
  filtering step.

The output is a **sequence-measurement table**:

```text
Sequence                          Activity   Stability
─────────────────────────────────────────────────────
M K T A Y G L S E R N ...           0.82       54.1
M K T A Y G L T E R N ...           0.79       53.8
M K S A Y G L S E R N ...           0.91       52.4
M R T A Y G L S E R N ...           0.44       55.0
```

This table feeds back into both the logiter (via g-DPO) and the
predictor (via supervised regression).

### The base PLM — pretrained on UniRef

At the top of the diagram is the **base model**: a transformer-based
masked language model, trained on tens of millions of natural protein
sequences (UniRef50 is the standard corpus; ESM-2 sees about 65 M unique
sequences, as module 10 sets out). This is an off-the-shelf
ESM-2 (module 11) or comparable model.

What does pretraining buy us?

- **Knowledge of natural sequence space.** The model has implicitly
  learned that tryptophan-at-conserved-aromatic-positions is good,
  proline-in-the-middle-of-an-alpha-helix is bad, and so on.
- **A free fitness baseline.** Module 22's PLL is a zero-shot
  variant-effect predictor that comes "for free" — we don't even
  need any wet-lab data yet.
- **A representation library.** Module 12's per-residue embeddings
  capture sequence semantics and are a starting point for the
  predictor.

But the base PLM is too general. It knows about proteins; it
doesn't know about *our specific protein family* in detail. That's
where evotuning comes in.

### Evotuning — focusing on the family

Cradle starts evotuning by collecting an MSA for the template
protein:

1. **MSA search**: find all sequences in a giant database
   (e.g. UniRef50, MGnify) that look evolutionarily related to the
   template. Tools: HHblits, jackhmmer, MMseqs2.
2. **Align** the homologs to a common length. This produces an
   $S \times L$ matrix of conserved + variable positions.
3. **Fine-tune the base PLM** on this MSA. Same MLM objective as
   pretraining, but on a much smaller, family-specific corpus.

After evotuning the model is *biased toward* the natural variation
of the target family. Suggestions are now relevant — they look
like other members of the family — rather than just plausible
proteins in general.

This is the same family-level signal that AlphaFold2's Evoformer (modules 16
and 17) extracts from an MSA explicitly. Evotuning is the cheap single-pass
route to it: fine-tune on the family's sequences and let the weights carry what
the Evoformer would have computed.

### g-DPO — squeezing the assay data into preferences

The evotuned model knows about the *natural* sequence space. The
wet-lab assay tells us which sequences in *our specific assay*
score higher than others. We need to merge the two.

DPO (Direct Preference Optimisation, originally for LLM
alignment) is the standard way to fine-tune a model to prefer one
output over another. The objective is:

$$\mathcal{L}_{\text{DPO}}(x_w, x_l) = -\log \sigma\!\left(\beta \log \frac{p_\theta(x_w)}{p_\text{ref}(x_w)} - \beta \log \frac{p_\theta(x_l)}{p_\text{ref}(x_l)}\right)$$

where $x_w$ is the "winner" (higher-fitness sequence), $x_l$ is the
"loser", $p_\theta$ is the model being optimised, $p_\text{ref}$ is
a frozen reference (typically the model before DPO), $\beta$ is a
temperature, and $\sigma$ is the sigmoid. Done correctly, this
pushes the model to prefer winners without losing the prior
knowledge from pretraining.

In the LLM setting, "winner" and "loser" come from human
preference labels. In Cradle's setting they come from
**thresholded assay measurements**. But the mismatch is awkward:

- LLM responses pair naturally — each prompt has multiple completions.
- Protein assays don't pair naturally — you've got 96 measurements,
  not 96 pairs.

Cradle's solution is **g-DPO** (grouped DPO):

1. **Cluster** sequences by similarity. (BLOSUM-based or embedding-
   based.)
2. **Form pairs within each cluster** — so the winner and loser
   differ only at a few positions, not wholesale.
3. Apply DPO on these "local" pairs, so the model learns
   subtle position-specific preferences instead of overfitting on
   coarse "this whole sequence is good" signal.

The intuition: comparing very different sequences teaches the
model coarse statistics it already knows from pretraining;
comparing similar sequences teaches it the local fitness landscape
that's specific to our assay.

The output of g-DPO is the **logiter**: an evotuned + DPO-aligned
PLM whose per-position softmax gives the model's preference for
each amino acid at each position. The name comes from "outputs
**logit**s, the raw scores before softmax".

### The predictor — supervised regression on embeddings

In parallel with g-DPO, the same wet-lab data trains a **predictor**:
a small regression head on the evotuned model's embeddings.

Architecture:

```
sequence -> evotuned PLM (frozen) -> per-residue embeddings
                                       |
                                       v
                                pool to single vector
                                       |
                                       v
                                 small MLP (~2 layers)
                                       |
                                       v
                                  predicted assay values
```

We freeze the evotuned model's weights and train just the head on
the assay data. This is the cheapest possible supervised model on
top of a learned representation — module 12's embeddings provide
the features, and a few hundred *thousand* parameters of head map them to
fitness.

Why split logiter (generative) from predictor (discriminative)?

- The **logiter** answers "what's a plausible mutation?" — it
  generates candidates.
- The **predictor** answers "how good is this candidate?" — it
  scores them.

We could in principle merge them into a single model, but the
two-model setup is more flexible: the predictor can use richer
features (multi-objective, structure-aware) than the logiter
naturally outputs, and the logiter can sample creatively without
being limited by the predictor's narrower signal.

### The masking model — what to change

The logiter answers "given that I want to change position $i$,
what amino acid should I put there?" — but it doesn't choose $i$.
That's the **masking model's** job.

Cradle hasn't published full details on the masking model; the
likely options are:

- **Entropy / conservation-based**: don't modify highly conserved
  positions (which the MSA in module 7 identifies). Modify
  variable positions where the model has uncertainty.
- **PLL-based**: positions where the wild-type residue's PLL is
  low (module 22) are candidates for mutation — the model is
  saying "this position isn't optimised already".
- **Predictor-gradient-based**: backpropagate through the
  predictor to find positions whose mutation would most improve
  the assay value.

In practice it's a mix, and the masking strategy can be tuned
adaptively over a campaign. Early rounds: conservative (small,
local edits). Later rounds: bolder (broader-scope explorations).

## How the pieces connect to earlier modules

| Pipeline component | Built on |
|---|---|
| Base PLM | Module 9 (tokenization), Module 10 (transformers), Module 11 (ESM-2) |
| Pretraining objective | Module 11 (MLM), Module 18 (implicit co-evolution) |
| MSA | Module 7 covered how to read an alignment, not how to search for one. |
| Evotuning | New in this reading. It is not the column-counting exercise from module 7. |
| Embeddings -> predictor | Module 12 (per-residue embeddings) |
| g-DPO | Module 22 (PLL ranking, scoring sequences) |
| Inverse-folding (alt-generation) | Module 23 (ProteinMPNN) |
| Forward-fold validation | Module 19 (ESMFold), Module 20 (RMSD/TM-score/pLDDT) |

## Why proteins are special: the "no instruction modality" problem

In LLM post-training, RLHF takes a base model that just does
next-token prediction and turns it into a model that *follows
instructions*. The instruction modality — natural language
prompts — is universal. You can ask Claude to "write a poem", or
"translate this", or "summarise that".

For proteins, **there is no equivalent instruction modality**. We
can't say "write me a protein that catalyses ester hydrolysis at
pH 8 with kcat > 100/s". The closest analogue would be ESM3's
function tokens (module 15) — InterPro / GO labels — but those
are coarse and don't cover novel functions.

So Cradle's pipeline replaces "instruction" with "**reference
template + assay data**". The model learns "what should I do?"
implicitly from:

- The starting template (this is what we want to *improve*).
- The assay data (this is what *better* means in our context).

It's narrower than LLMs but more concrete. Module 15 hints at the
direction Cradle and others are heading toward — multi-modal models
that can be steered by structural and functional tokens — but as
of 2026 we're still in the "template + assay" regime for serious
campaigns.

## What the whole apparatus is actually buying you

It is worth being blunt about where the value comes from, because it is not
where people assume.

![Two panels. Left, best-variant activity against round for two campaigns of eight ninety-six-well plates each: random mutagenesis at a one percent hit rate, and model-proposed variants at eighteen percent, with an annotation showing how few rounds the guided campaign needs to pass eight random ones. Right, best variant after eight rounds against the hit rate on a log scale, rising steeply at low rates and flattening as the rate grows; arrows mark that going from one to five percent multiplies the result by about three, while going from twenty to thirty-five percent multiplies it by about one and a half.](/courses/protein-folding/22-campaign-rounds.svg)

Both panels come from the same stated model rather than measured data — each
well improves with some probability, the gain is exponential with mean 0.12,
the best variant carries forward, 400 campaigns averaged. Take the shape, not
the values.

**Key idea:** the pipeline's entire contribution is **raising the fraction of
proposed variants that actually improve**. It does not test more wells; the
plate is the plate. If evotuning and g-DPO do not move that hit rate on *your*
target, every model in the diagram is decoration.

And note where the right-hand curve is steepest. Because improvements compound
round on round, the fair way to compare two hit rates is as a multiplier on the
final variant, which is why that panel has a log axis. Read that way, going from
1 % to 5 % roughly triples the best variant (about 2× to about 6×), while going
from 20 % to 35 % raises it by less than half again (about 17× to about 24×). In
raw "×-starting-activity" units the second step adds more, but it starts from a
base that is already eight times larger.

> **Derivation (why the curve bends):** with $n = 96$ wells and hit rate $p$, a
> plate holds about $np$ hits. The largest of $k$ exponential gains with mean
> $g$ averages $g\,(1 + \tfrac12 + \dots + \tfrac1k) \approx g\,(\ln k + 0.58)$,
> so each round multiplies activity by roughly $1 + g(\ln(np) + 0.58)$. The hit
> rate enters through a logarithm: every doubling of $p$ adds the same
> $g \ln 2$ to the per-round factor, whether you go from 1 % to 2 % or from 20 %
> to 40 %. A fixed number of extra percentage points is therefore worth most
> where $p$ is small.

The first improvements to a proposal distribution are worth far more than the
last ones — which is an argument for getting a mediocre model into the loop
early rather than a good one late.

## What Cradle has shown

Cradle's published results across multiple pharma partnerships
(Novo Nordisk, Bayer, J&J) report:

- Successful campaigns for binding affinity, thermostability, expression yield
  and substrate specificity.
- Wet-lab cycle times of weeks rather than months.
- **4–7× faster than rational design**, measured in wet-lab rounds — the
  sourced figure, from the CRADLE-1 preprint below. (A "5–10× speed-up over
  directed evolution" also circulates; this course could not source it, so
  treat the 4–7× number as the citable one.)

The system isn't magic — humans still design assays, choose
starting templates, and curate data. But the pipeline as a whole
is a real validation that ML-based protein engineering is now
production-ready for industrial campaigns.

### Update: CRADLE-1 paper (March 2026)

When this module was first written, the clearest public description of
Cradle's pipeline was Magnus Ross's blog. The Cradle team's own
preprint, **CRADLE-1** (bioRxiv, March 2026), is now available and
reports 90-95 % target-product-profile success rates across dozens of
commercial campaigns, 4-7× faster than rational design measured in
wet-lab rounds, with validations on VHHs, scFvs, IgGs, peptides,
enzymes, CRISPR components, and vaccine antigens. The **g-DPO**
objective also now has its own paper on OpenReview, formalising the
sequence-space cluster construction and showing 1.8-3.7× faster
convergence than vanilla DPO. The pipeline architecture above is
unchanged; the evidence base is stronger. Module 29 covers this
update along with the rest of the 2024-2026 frontier.

## Two things this pipeline does not do

**It optimises one structure.** Every model in the diagram returns a single
conformation, and the sequence-to-function map you are trying to improve very
often depends on motion — a cryptic pocket that opens, a loop that closes over
a substrate, an equilibrium between two states. This is now treated as the
central limitation of the whole family of methods. **BioEmu** (Microsoft,
*Science*, July 2025) is the state of the art in doing better: it emulates
equilibrium *ensembles* rather than structures, produces thousands of
independent conformations per hour on one GPU, was trained on more than 200 ms
of molecular dynamics, reaches relative free energies accurate to about
1 kcal/mol, and captures cryptic pockets and local unfolding — up to 100,000×
faster than running the simulation. If your target's function is conformational,
a single predicted structure is the wrong object.

**It is dual-use, and the field now treats that seriously.** A *Science* paper
in October 2025 showed that open protein-design tools could generate 76,089
variants of 72 proteins of concern that **evaded the biosecurity screening used
by DNA synthesis providers**. Patches were deployed globally after a ten-month
confidential disclosure. This is why Biohub now runs pathogen and toxin
guardrails on ESM, and it is the reason a module about actually making proteins
should say so out loud. A pipeline that proposes sequences for synthesis is a
pipeline with a screening obligation attached to it.

## Recap

- Lead optimisation is the iterative wet-lab + ML loop that
  improves a starting template's function.
- Cradle's **logiter** is the resulting fine-tuned PLM that
  proposes mutations; the **predictor** is a regression head that
  scores candidates; the **masking model** decides where to
  mutate.
- The pipeline chains pretraining (modules 9–11) → evotuning on the family
  → g-DPO from assay pairs → generation → wet lab → back to
  evotuning. Every component reuses ideas from earlier modules.
- Its whole contribution is **raising the hit rate** — the fraction of proposed
  variants that improve. Nothing else about it matters if that number does not
  move.
- Wet-lab data is the only source of ground truth; everything
  else is interpolation. The masking + predictor + logiter triple
  exists to make the most of every plate of measurements.
- The "no universal instruction modality" point connects back to
  module 15 — proteins lack a generic prompt language, so
  Cradle's "template + assay" pattern is the natural substitute.

## Where to next

This is the final reading module of the course. To take what
you've learned further:

1. Read [the Magnus Ross post](https://magnusross.github.io/posts/protein-lead-optimisation-1/) in full,
   plus its forthcoming Part 2 (covering generation in detail).
2. Read the [Cradle whitepaper](https://www.cradle.bio/whitepaper) for
   the company-side perspective.
3. Build a tiny version yourself: take ESM-2 (module 11), evotune
   it on a small homolog set, train a predictor head
   (module 12 → MLP), and see if you can predict held-out PLL
   variants (module 22). The toy version captures the architecture
   in maybe 200 lines of code.

Thanks for completing the course. The frontier from here is
multimodal models (ESM3, AlphaFold3), better fine-tuning recipes
(DPO variants, latent flow models), and tighter ML-lab integration
than even Cradle's loop. Plenty more to do.
