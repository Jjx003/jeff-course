## Why sequence recovery had to go

Recovery is the obvious metric for inverse folding: take a solved structure,
hide its sequence, ask the model to reconstruct it, count matches.
ProteinMPNN's headline 52.4 % against Rosetta's 32.9 % is exactly this. It is
also the metric the field spends most of its time warning people about.

**Claim.** Recovery is bounded above by something well below 100 %, and the
gap is not model error.

**Argument.** A backbone does not determine a sequence. Estimates of the number
of sequences compatible with a given fold are enormous, and the wild type is
one member of that set — selected by evolution under pressures that have
nothing to do with the backbone: expression level in a particular host, codon
usage, protease resistance, immune evasion, allosteric regulation, and
historical accident. An inverse-folding model conditioned only on coordinates
cannot see any of that, so it cannot be expected to reproduce those choices.
Worse, a model that *did* score 100 % would be memorising, not designing.

**Intuition:** recovery treats one arbitrary member of a huge solution set as
the answer key. Scoring 30 % against it is compatible with being wrong, and
also with being right in a different way, and the metric cannot tell you which.

Two further problems:

- **Recovery is dominated by the buried core.** Buried positions have few
  compatible residues and surface positions are nearly unconstrained:
  ProteinMPNN's own recovery runs from 90–95 % in the deep core down to about
  35 % on the surface. A single whole-protein number mostly reports the burial
  composition of your test set.
- **For de novo backbones it is undefined.** There is no wild type. This is
  the normal case in design, and it is fatal for recovery as a design metric.

## The self-consistency protocol

The replacement, now standard:

1. Take a backbone $X$ — designed, hallucinated, or diffused.
2. Sample $N$ sequences $s_1 \ldots s_N$ for it with an inverse-folding model
   (ProteinMPNN, ESM-IF1, LigandMPNN).
3. Fold each one with a structure predictor (ESMFold, AlphaFold2 single-
   sequence) to get $\hat{X}_i$.
4. Score $\text{scRMSD}(X, \hat{X}_i)$ or $\text{scTM}(X, \hat{X}_i)$.
5. The **designability** of $X$ is the fraction passing.

**Definition (designability).** The fraction of designed sequences whose
refolded structure matches the target backbone within a stated threshold. It
is a property of the *backbone*, reported per backbone and averaged over a
generated set.

Typical conventions: $N$ of 8 to 100, scRMSD < 2 Å or scTM > 0.5, and — very
often — a pLDDT floor on the refolded structure as well, since a predictor that
is not confident has not really made a claim.

## The two thresholds are not the same test

This is what the exercise measures, and it is worth stating plainly because
the two are used interchangeably in the literature.

TM-score normalises by $d_0 = 1.24\sqrt[3]{L-15} - 1.8$. At $L = 50$ that is
2.26 Å. A structure whose residues are *all* displaced by exactly $d_0$ scores
0.5. So scTM = 0.5 corresponds, for a uniform error, to a typical deviation
around $d_0$ — which at this length is already above the 2 Å RMSD line, and at
$L = 200$ ($d_0 = 5.27$ Å) is far above it.

**Key idea:** the scTM criterion gets *more* permissive relative to the scRMSD
criterion as proteins get longer, because $d_0$ grows and 2 Å does not. Two
papers reporting "designability" on proteins of different lengths with
different criteria are not comparable, and the direction of the bias is
predictable.

The exercise also shows the correspondence is error-shape dependent. Under
uniform torsion noise, scTM 0.5 lands at scRMSD 3.02 Å. Under a hinge error —
most residues exact, one segment swung out — the same scTM corresponds to a
much better RMSD on the correct part and a much worse one overall. There is no
universal conversion.

## The circularity problem

**Pitfall:** self-consistency evaluates a design using a model trained on the
same data, with the same biases, as the model that produced it. When
ProteinMPNN and ESMFold agree, that agreement is evidence about the models'
shared inductive bias as much as about the molecule.

The concrete failure modes:

- **Shared training distribution.** Both are trained on the PDB. A backbone
  that looks like common PDB folds will be designed confidently and refolded
  confidently whether or not the specific sequence works.
- **Idealised-backbone bias.** Structure predictors are unusually good at
  regular secondary structure. Designed proteins are overwhelmingly idealised
  helical bundles — which is partly a *consequence* of optimising against this
  metric, since irregular backbones score worse whether or not they would fold.
- **No thermodynamics anywhere.** Self-consistency says nothing about folding
  free energy, aggregation, expression or solubility. A sequence can be
  perfectly self-consistent and insoluble.
- **Optimising the metric degrades it.** Once designability is the objective —
  as in hallucination methods that backpropagate through the predictor — you
  are explicitly searching for inputs the predictor is confident about, which
  is the textbook setup for adversarial examples.

**Aside.** The honest framing is that self-consistency is a cheap *filter*,
not a measurement. It removes obvious failures before you spend money on
synthesis. What the published binder campaigns describe is a funnel rather
than a comparison: BindCraft samples hundreds to thousands of design
trajectories, of which 16.8–62.7 % clear its AlphaFold2 confidence gate; of
the ProteinMPNN-redesigned candidates from those, 0.6–65.9 % clear the final
in-silico filters. Its authors recommend accumulating a hundred passing
designs and ordering ten of the top twenty by interface pTM; across the twelve
benchmark targets 10–100 % of the designs actually tested bound, 46.3 % on
average. Clearing the filter is what earns a design a place in the queue; it
is not evidence that it works. Module 22 is about what you do after the
filter.

## What a good backbone looks like

Designability varies enormously between backbones, and the pattern is
consistent:

| Property | Designable | Not |
|---|---|---|
| Secondary structure | Regular helices and strands | Long irregular loops |
| Packing | Compact, clear hydrophobic core | Extended, little burial |
| Loops | Short, standard turn geometry | Long, unconstrained |
| Topology | Common (bundles, Rossmann-like) | Rare or knotted |

The target in this exercise is deliberately at the easy end: three ideal
helices, a compact core (radius of gyration 9.15 Å against a 9.73 Å globular
reference for 50 residues), 63 long-range contacts, and burial ranging from 9
to 28 neighbours. That burial spread is what gives the designer a signal to
work with — which is why the modal sequence comes out 100 % hydrophobic at the
twelve most buried positions and 0 % at the twelve most exposed.

An extended backbone with uniform burial gives the designer nothing to
condition on, and its designs are correspondingly arbitrary. **Designability is
measuring the backbone, not the designer.**

## Beyond scRMSD: what people also report

- **scTM with a pLDDT floor.** Requiring refolded pLDDT > 70 or > 80 alongside
  the structural match. Cheap and catches a lot.
- **Perplexity** of the designed sequence under the inverse-folding model.
  A better-behaved continuous signal than recovery, and it needs no refolding
  step at all.
- **Diversity and novelty.** A method that emits the same designable bundle
  every time scores perfectly and is useless. The usual triple is
  designability / diversity / novelty, the last measured as maximum TM-score to
  anything in the PDB.
- **Multi-predictor agreement.** Refold with ESMFold *and* AlphaFold2
  single-sequence and require both. Reduces, but does not remove, the shared
  bias.

## Recap

- Recovery measures agreement with evolution; for de novo backbones it is not
  even defined.
- Self-consistency measures whether your sequence encodes your shape.
- scRMSD < 2 Å and scTM > 0.5 are different tests, and the gap grows with
  length.
- RMSD is set by the worst residues, TM-score by the best; the hinge case is
  where that matters.
- Designability is a property of the backbone.
- The whole protocol is circular, and is a filter rather than a measurement.
