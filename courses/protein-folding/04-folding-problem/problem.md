> **Given an amino-acid sequence, predict the 3-D structure of the folded
> protein.**

One sentence to state. Fifty years to answer. From Anfinsen's ribonuclease
experiment to AlphaFold2's CASP14 result, this was *the* grand challenge of
computational biology — the one the field organised itself around, held a biennial
contest for, and then quite suddenly stopped needing to.

This module is the history. It is the shortest path to understanding why everyone
who was in the room in December 2020 still talks about it that way.

> **Before you start:** this leans on Anfinsen and Levinthal from *Folding
> thermodynamics and Anfinsen's dogma*, and on ångström distances and alpha
> carbons from *Protein structure: primary to quaternary*. Model names
> (AlphaFold2, ESMFold, ESM3) appear here as history; later modules build them.

## Why anyone cared

**Function follows from structure.** The structure tells you which residues are on
the surface, what the active site looks like, and where a drug might bind. Sequence
on its own tells you very little of that directly.

**Experiments are slow.** A crystal structure is months of work and tens of
thousands of dollars, and plenty of proteins simply refuse to crystallise. Five
decades of intense global effort produced on the order of 200,000 experimentally
solved structures.

**Sequences are cheap.** UniProt holds hundreds of millions of protein sequences,
and metagenomic databases (sequences read in bulk from environmental samples such
as soil or seawater) hold billions more. Until 2021 the structure was known
for well under 0.1 % of them.

**Drug discovery needs structures.** No structure, no structure-based design. The
gap above is a very large amount of biology nobody could work on.

![Ribbon view of ribonuclease A, a kidney-shaped domain of twisted beta sheet folded around three short helices](/courses/protein-folding/ribonuclease-a-7rsa.png)

*The molecule Anfinsen made his argument on. Structure image from PDBe/RCSB PDB,
PDB ID `7RSA`.*

## A timeline

```mermaid
flowchart TB
    a1961["1961: Anfinsen refolds ribonuclease<br/>in vitro — sequence determines structure"]
    a1968["1968: Levinthal's paradox<br/>folding must be biased, not a search"]
    a1971["1971: the Protein Data Bank is founded<br/>with seven structures"]
    a1994["1994: CASP1<br/>the blind prediction contest begins"]
    a2000["2000s: homology modelling<br/>Rosetta, I-TASSER, Modeller"]
    a2010["2010s: co-evolution methods<br/>DCA, PSICOV, GREMLIN, EVfold"]
    a2018["CASP13, 2018: AlphaFold1 wins<br/>decisively but not shockingly"]
    a2020["CASP14, 2020: AlphaFold2 reaches<br/>near-experimental accuracy"]
    a2021["2021: AlphaFold2 open-sourced,<br/>the EBI database goes live"]
    a2022["2022: ESMFold drops the MSA"]
    a2024["2024: AlphaFold3 and ESM3;<br/>Nobel Prize in Chemistry"]
    a2026["2025-26: open AF3-class models<br/>Boltz, Chai, Protenix, OpenFold3"]
    a1961 --> a1968 --> a1971 --> a1994 --> a2000 --> a2010 --> a2018 --> a2020 --> a2021 --> a2022 --> a2024 --> a2026
```

> **History (the first structure):** Kendrew's 1958 myoglobin model was the first
> protein structure ever solved, and it won him a Nobel. It was not the first thing
> in the PDB — the archive was founded in 1971 with seven structures, and myoglobin
> entered it as `1MBN` in 1976.

## CASP: why we can believe the result

The reason anyone can say AlphaFold2 "solved" this, rather than "scored well on a
benchmark", is the **Critical Assessment of Structure Prediction** — a community
contest run every two years since 1994.

The protocol is the whole point:

1. Organisers collect sequences whose structures have *just* been determined
   experimentally and **not yet released**.
2. Predictor groups get a few weeks to submit.
3. The experimental structures are released and predictions are scored.

**Key idea:** CASP is temporally held out by construction. You cannot have trained
on the answer, because the answer did not exist in public when you trained. Almost
every accuracy number in this field that is *not* from CASP or a similarly
time-split benchmark deserves suspicion — a great many published numbers are
measuring memorisation.

The headline metric is **GDT_TS**, roughly the fraction of residues whose alpha
carbons land within a few ångströms of the truth after optimal **superposition**
(sliding and rotating the prediction to lie as closely as possible on the
experimental structure), out of 100. Concretely: if 50 %, 70 %, 85 % and 95 % of
alpha carbons land within 1, 2, 4 and 8 Å, GDT_TS is the average,
$(50 + 70 + 85 + 95)/4 = 75$. *Evaluating predictions: pLDDT, TM-score, RMSD*
defines it properly and shows you why it exists.

You will also meet **lDDT**, which checks whether each residue's distances to its
neighbours match the true structure. It needs no superposition and is quoted
either on 0–1 or on 0–100; higher is better on both.

## The pre-AlphaFold era, and why it plateaued

From CASP1 through CASP12, nothing came close to consistent high-quality
prediction. Three families of method dominated. Two of them rest on **homology**:
proteins that descend from a common ancestor are **homologs**, and homologs keep
similar folds long after their sequences drift apart. The usual measure of
relatedness is **sequence identity**, the share of lined-up positions with the same
letter:

```text
query     M K T A Y I A K
relative  M K S A Y L A K
          | |   | |   | |    6 of 8 identical = 75 % identity
```

Lining sequences up properly, with gaps, is *Pairwise alignment and edit
distance*; here the rows are already aligned.

**Homology modelling.** If your sequence has a close relative whose structure is
known, copy that fold and fix up the side chains. Excellent above ~40 % sequence
identity, poor below it, useless for a genuinely novel fold. *Modeller*,
*I-TASSER*.

**Fragment assembly.** Chop the sequence into ~9-residue windows, look up PDB
structures whose sequences match those windows, and glue the fragments together by
sampling backbone angles. *Rosetta*, from David Baker's lab, is the canonical
example — and the same codebase later became the design tool everything in Part 5
descends from.

**Co-evolution.** Stack many homologs into a **multiple sequence alignment**
(MSA), one row per species, lined up so each column is the same position:

```text
         1 2 3 4 5 6
species1 M K E A L R
species2 M K K A V E
species3 M R E A V R
species4 M R K A L E
```

Column 3 and column 6 change together: wherever 3 is `E` (`−`), 6 is `R` (`+`);
wherever 3 is `K` (`+`), 6 is `E` (`−`). The salt bridge survives by swapping
sides, a hint that positions 3 and 6 touch in 3-D. Column 5 varies with no
partner. Real analyses use thousands of rows, not four.

So: build a deep alignment of homologues and ask which pairs of
columns vary together. A pair that co-varies is likely in physical contact, because
a destabilising mutation at one position gets rescued by a compensating mutation at
the other. Feed the predicted contacts to a folding routine. *DCA*, *PSICOV*,
*GREMLIN*, *EVfold*. These were the first methods that worked from sequence alone
for novel folds, and they are the direct conceptual ancestors of everything in
modules 16 and 17.

On hard CASP targets — the ones with no usable homolog — the best of these reached
GDT_TS around 30–40. Useful. Not a solution.

## Levinthal, with the numbers

Before going on, it is worth seeing the arithmetic that made everyone think this
was impossible in the first place.

![Two panels. Left, a log-scale plot of the time to exhaustively search three-to-the-N conformations at 0.1 picoseconds each against chain length, crossing the age of the universe at sixty-five residues, with a green band marking where real proteins actually fold. Right, the same chain simulated as a biased random walk, showing that a weak four-to-one preference for forming native contacts makes the number of steps grow only linearly with chain length instead of exponentially.](/courses/protein-folding/04-levinthal.svg)

Give each residue three accessible backbone conformations and sample one every
0.1 ps ($10^{-13}$ s). A forty-residue peptide has $3^{40} \approx 1.2 \times 10^{19}$
conformations, which takes about two weeks to visit. Every extra residue triples
that, so by sixty-five residues the search outlasts the age of the universe.
Real proteins five times that length fold in milliseconds.

> **Derivation (where the crossing sits):** the universe is about
> $13.8 \times 10^9$ years $\approx 4.35 \times 10^{17}$ s old. At $10^{-13}$ s
> per conformation that buys $4.35 \times 10^{30}$ conformations. Solve
> $3^N = 4.35 \times 10^{30}$: $N = \ln(4.35 \times 10^{30}) / \ln 3 \approx 70.6 / 1.10 \approx 64.2$,
> so the first whole chain length past the line is $N = 65$, the red dot in the figure.

**Key idea:** Levinthal's paradox was never about the number. It was about the
assumption that produces the number — that the chain samples blindly. Give it even
a weak downhill bias and the whole thing collapses, as the right-hand panel shows.
The same lesson applies to the *prediction* problem: you do not search the
conformation space, you learn a map into it.

## CASP14, December 2020

AlphaFold2 scored a median **GDT_TS of 92.4** across all targets. On the
free-modelling targets — the hard ones, no usable homolog — it scored 87 to 93,
with a median of 88.5, while the next-best group's predictions on those targets
ranged from 43 to 76.

That is not a normal benchmark improvement. It is a different regime.

> **Aside (on "experimental quality"):** you will read everywhere, including in
> earlier drafts of this course, that GDT_TS above 90 is "comparable to the
> agreement between two independent experimental determinations of the same
> protein". It is a reasonable-sounding claim and it is repeated constantly, but
> the primary measurement behind it is hard to find. Treat it as the field's
> folklore about its own metric rather than as a number you can cite. What is
> solid: at CASP14 the assessors, who are not given to hyperbole, said the
> single-domain problem was essentially done.

The 2024 Nobel Prize in Chemistry followed. It is usually miscited, so: one half
went to **David Baker**, "for computational protein design", and one half jointly
to **Demis Hassabis and John Jumper**, "for protein structure prediction". Baker's
half is for design — the Rosetta lineage that leads to ProteinMPNN and RFdiffusion
— not for prediction.

## What AlphaFold2 actually does

One paragraph, since modules 16 and 17 spend themselves on the details.

> AlphaFold2 takes a sequence, searches enormous databases to build a **multiple
> sequence alignment** of evolutionary relatives, and feeds both through a
> transformer-based trunk called the **Evoformer**. The Evoformer maintains two
> tensors — an MSA representation and an $L \times L$ **pair representation** that
> encodes the geometric relationship between every pair of residues — and lets them
> talk to each other. A **structure module** then reads out backbone frames and
> atom coordinates directly.

The MSA carries most of the signal. Run AlphaFold2 on a single sequence with no
alignment and CASP14 accuracy drops to about 0.37 lDDT, against 0.85 with the full
pipeline.

**Pitfall:** that number is often quoted as though it were the paper's ablation. It
is not. AlphaFold2's own ablation replaces the raw MSA with its first- and
second-order statistics and finds the loss real but not catastrophic; the largest
single ablation in the paper is removing the structure module's invariant point
attention together with recycling. "Without the MSA the model collapses" is true of
the deployed system on hard targets, and is not an architectural fact.

The catch with MSAs is cost. Building a good one means searching databases of
billions of sequences and running alignment — minutes per protein, sometimes hours,
and it dwarfs the network forward pass.

## ESMFold, 2022: delete the alignment

If a language model could hold the same evolutionary signal *in its weights*, you
would not need to search anything at inference time. That is ESMFold's whole idea:
take **ESM-2 3B**, a protein language model trained only on individual sequences,
and feed its internal representations to a folding trunk in place of an MSA.

It works. Not as well as AlphaFold2 with a real alignment — CASP14 mean lDDT 0.68
against 0.85 — but far faster, and it degrades much more gracefully when
evolutionary signal is thin. Modules 11 through 18 build this idea from the ground
up.

**Pitfall:** a claim you will meet, including in earlier versions of this course,
is that ESMFold *beats* AlphaFold2 on proteins with shallow MSAs. It does not. It
falls off more slowly, which is a different and less exciting statement. What it
does beat is AlphaFold2 run in single-sequence mode, 0.68 against 0.37 — an
apples-to-apples comparison that is genuinely the point.

## ESM3, 2024: more than one modality

**ESM3** integrates sequence, structure and function into one multimodal
transformer. Rather than sequence → structure, you can condition on any partial
combination of the three and generate the rest.

The demonstration that got the attention: ESM3 designed a novel fluorescent
protein, **esmGFP**, differing by 96 mutations over 229 residues from the closest
known fluorescent protein — 58 % identity — and it fluoresced brightly when
expressed. Module 15 takes the model apart and is careful about what that number
does and does not mean.

## Where this leaves things

- The **AlphaFold Protein Structure Database** holds predicted structures for over
  200 million proteins, against roughly 200,000 solved experimentally in the whole
  history of the field.
- **Drug discovery** can now start from a structure for essentially any target.
- **Function annotation** goes from "unknown gene product" to "probably a kinase,
  with this active site" in seconds.
- **Protein design** uses structure prediction as its scoring step: design a
  sequence, fold it, check it came out the shape you wanted. Part 5 of this course
  is about exactly that loop — and module 29 is about how much you should trust it.

The rest of the course is the machinery behind all of this, and how to run it
yourself.

## Recap

- The **folding problem** — 3-D structure from sequence — was stated in the 1960s
  and answered, for single-domain proteins, in 2020.
- **CASP** is the blind benchmark that makes the claim credible. Prefer
  temporally-held-out numbers to everything else.
- Pre-AlphaFold methods plateaued around GDT_TS 30–40 on hard targets.
- **AlphaFold2** reached a median GDT_TS of 92.4 by combining MSAs, a transformer
  trunk and a geometric structure module.
- **ESMFold** swaps the MSA for a language model's weights: faster, less accurate
  on well-aligned targets, more graceful when alignments are thin.
- **ESM3** adds structure and function as generation-time modalities.

Biology background done. From here it is hands-on, starting with Biopython.
