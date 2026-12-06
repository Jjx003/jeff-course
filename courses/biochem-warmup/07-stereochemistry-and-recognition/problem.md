## Why shape is not just a drawing detail

Biochemistry happens in three dimensions. A molecule is not only a list of
atoms and bonds; it is also an object with a particular spatial arrangement.
That arrangement can decide whether an enzyme binds it tightly, ignores it,
or treats it as an inhibitor.

The most important idea is **chirality**: some molecules come in left- and
right-handed forms that have the same connectivity but cannot be placed on
top of each other by rotation.

![Alanine enantiomers as mirror images](/courses/biochem-warmup/alanine-enantiomers.svg)

```mermaid
flowchart LR
    formula["Same formula<br/>same bonds"] --> stereo["Different 3D arrangement"]
    stereo --> biology["Different biological behavior"]
```

Your hands are the usual analogy. The left hand and right hand have the same
parts in the same order, but a left glove does not fit a right hand. Enzyme
active sites are much more like gloves than like flat diagrams.

## Chiral centers

**Definition (stereocenter):** a tetrahedral atom attached to four different
groups, so that swapping any two of them gives a non-superimposable mirror
image. It is the commonest source of chirality, and is also called a
**chiral center**.

For an amino acid, the alpha carbon is usually chiral because it is attached
to:

- an amino group,
- a carboxyl group,
- a hydrogen,
- and a side chain.

Glycine is the exception: its side chain is another hydrogen, so the alpha
carbon does not have four different substituents.

## Enantiomers and diastereomers

Two stereoisomers can be related in different ways:

- **Enantiomers** are non-superimposable mirror images. Every chiral center is
  inverted between the pair.
- **Diastereomers** are stereoisomers that are not mirror images. At least one
  stereocenter changes, but not all of them.

Enantiomers often have identical physical properties in an achiral
environment: same melting point, same solubility, same NMR pattern in a
simple solvent. Biology is not achiral. Proteins, nucleic acids, sugars, and
membranes are built from chiral monomers, so they can strongly distinguish
between enantiomers.

## L/D is not the same as R/S

You will see two stereochemical naming systems:

- **R/S** assigns absolute configuration using Cahn-Ingold-Prelog priority
  rules.
- **L/D** is a historical biochemical convention that compares a molecule's
  configuration to glyceraldehyde.

**Pitfall:** do not mentally translate "L" into "left-handed" or "S". The
systems answer different questions. Most protein amino acids are
**L-amino acids**, and most of them are **S** by R/S rules — but cysteine is
the famous exception: the sulfur in its side chain changes the priority
ordering, so L-cysteine is **R**.

For this course, the key practical fact is simpler: ribosomal proteins are
built almost entirely from L-amino acids, and that shared handedness makes
regular folds possible.

## Biological specificity

A protein binding pocket is chiral because it is made from chiral amino acids.
When a ligand enters the pocket, many weak interactions must line up at once:
hydrogen bonds, hydrophobic contacts, electrostatic contacts, and steric fit.

If an enantiomer is flipped, some atoms that should donate a hydrogen bond may
point away, and atoms that should tuck into a hydrophobic patch may collide
with polar groups. The molecule can have the right formula and still present
the wrong 3D pattern.

This is why two enantiomers of a drug can have different potency, metabolism,
or toxicity. One may fit a target protein well; the other may bind weakly,
bind a different protein, or be cleared differently.

## Four molecules where handedness is the whole story

Nothing makes chirality concrete faster than cases where the two mirror images
are handed to a human being and behave differently.

**Carvone — you can taste the difference.** One enantiomer of carvone smells of
spearmint. Its mirror image smells of caraway and rye bread. Identical formula,
identical bonds, identical boiling point, identical everything a bulk
measurement can see. Your olfactory receptors are built from L-amino acids, so
they are chiral, so they bind one form and not the other. Chew a mint and a
piece of rye bread and you are running a stereochemistry assay.

**Limonene** does the same trick: one form is orange peel, the other is more
lemon and turpentine.

**Ibuprofen — the body does the sorting.** It is sold as a 50:50 racemic
mixture, and only the S form inhibits cyclooxygenase. That would waste half the
dose, except that an enzyme, arylpropionyl-CoA epimerase, converts the inactive
R form into the active S form *in vivo*. So the racemate works — by accident of
metabolism rather than by design.

**Thalidomide — the case usually told wrong.** The standard telling is that one
enantiomer treated morning sickness and the other caused severe birth defects,
and that the manufacturer should have sold the single good enantiomer. The
first half is right. The conclusion is not: thalidomide **racemises in the
body**, its stereocentre is next to a carbonyl and interconverts with a
half-life of hours in blood, so administering the pure safe enantiomer would
have produced the harmful one anyway.

**Key idea:** the real lesson is more useful than the folk one. Chirality
matters enormously, *and* a stereocentre is only worth separating if it is
configurationally stable under the conditions of use. Both halves are part of
the same discipline.

> **Regulators now assume the two are different drugs.** Since the FDA's 1992
> policy statement, a racemate is treated as a mixture of two compounds, each of
> which needs its own pharmacology and safety data. That single administrative
> decision is why a large fraction of modern small-molecule drugs are marketed
> as single enantiomers, and why asymmetric synthesis became a central problem in
> industrial chemistry — the 2001 Nobel Prize in Chemistry went to exactly that.

## Why proteins care

Proteins care about stereochemistry for three linked reasons:

1. **Backbone geometry**: L-amino acids favor the ordinary right-handed alpha
   helices and beta-sheet arrangements used by natural proteins.
2. **Side-chain packing**: stereochemistry determines where side chains point
   as the chain folds.
3. **Recognition**: enzymes and receptors read a molecule's 3D pattern, not
   just its 2D connectivity.

Stereochemistry is therefore not an advanced naming nuisance. It is one of
the reasons a sequence can fold into a reproducible structure and recognize
specific partners.

## Recap

- Chiral molecules have non-superimposable mirror-image forms.
- Enantiomers are mirror-image stereoisomers; diastereomers are stereoisomers
  that are not mirror images.
- L/D and R/S are different labeling systems.
- Biological macromolecules are chiral, so they can distinguish enantiomers.
- Protein folding and molecular recognition depend on consistent 3D geometry.

Next, we will zoom from side-chain handedness to the peptide bond and the
restricted geometry of the protein backbone.
