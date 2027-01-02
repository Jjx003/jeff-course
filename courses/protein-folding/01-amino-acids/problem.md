Every protein in every organism on Earth — the insulin in your blood, the keratin
in your fingernails, the enzymes digesting your lunch, the antibodies patrolling
your cells — is a chain built from the same twenty small molecules. Twenty. That
is the entire parts list.

This is the fact the rest of the course runs on. A fixed, small vocabulary means
a protein can be written as a string of letters, exactly like a sentence, and
once something is a string you can do machine learning to it.

> **Before you start:** you need Python strings and lists, nothing more. No
> chemistry is assumed. Three words carry most of this module: an **atom** (C, H,
> N, O, S), a **molecule** (atoms joined by **covalent bonds**, where atoms share
> electrons — strong, the chain's permanent skeleton) and **charge** (an atom that
> has lost or gained a proton or electron carries `+` or `−`; opposites attract).
> Water, `H2O`, is slightly negative at the oxygen and slightly positive at the
> hydrogens, which is why it grabs onto charged and polar things and ignores
> greasy ones.

## A protein is a word in a twenty-letter alphabet

Myoglobin, the oxygen-shuttling protein in your muscles, looks like this:

```text
MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASE
DLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKH
PGDFGADAQGAMNKALELFRKDMASNYKELGFQG
```

![Ribbon view of insulin, a small two-chain hormone, with its helices packed against each other](/courses/protein-folding/insulin-4ins.png)

*Insulin is one of the smallest proteins that does a serious job, and it is spelled
from the same alphabet as everything else here. Structure image from PDBe/RCSB PDB,
PDB ID `4INS`.*

One character per amino acid. By convention the twenty standard residues take the
letters `ACDEFGHIKLMNPQRSTVWY` — every letter except `B`, `J`, `O`, `U`, `X` and
`Z`, which are reserved for ambiguity and for two rare non-standard residues.
Theory.md has the full table if you want it; nobody memorises it.

![Ribbon view of myoglobin, eight alpha helices wrapped around a central heme pocket](/courses/protein-folding/myoglobin-1mbn.png)

*The sequence above, folded. Structure image from PDBe/RCSB PDB, PDB ID `1MBN`.*

**Key idea:** This text representation is the whole reason machine learning on
proteins looks so much like machine learning on natural language. BLAST, ESM-2 and
AlphaFold2's MSA stack all ultimately operate on these strings.

## The backbone never changes; the side chain always does

![The shared amino-acid backbone with its amino group, carboxyl group and variable R side chain, drawn as a zwitterion](/courses/protein-folding/wiki-amino-acid-zwitterions.svg)

*Image from Wikimedia Commons, Tim Vickers / YassineMrabet, CC BY-SA 3.0.*

Every amino acid is the same molecule with one part swapped out:

```text
        H
        |
  H2N — Cα — COOH
        |
        R
```

An **amino group** (`H2N–`, basic: it tends to pick up a proton, `H+`, and become
`+`) at one end, a **carboxylic acid** (`–COOH`, acidic: it tends to give up a
proton and become `−`) at the other, a central **alpha carbon** (`Cα`), and hanging off it the
**side chain** `R` — the only thing that differs between the twenty.

Link two of them — the carboxyl of one reacting with the amino of the next,
releasing a water molecule — and you get a **peptide bond**. A chain of these is a
**polypeptide**; once it has a stable folded shape, it is a **protein**.

![Two amino acids joining, with a water molecule released and a peptide bond forming between them](https://upload.wikimedia.org/wikipedia/commons/4/44/Peptide_bond_formation.svg)

*Peptide-bond formation. Image from Wikimedia Commons, Yikrazuul, public domain.*

**Notation:** Once bonded into a chain, an amino acid is called a **residue** — the
part of the molecule that *remains* after the water left. You will meet this word
constantly: "residue 47", "co-evolving residues", "per-residue embedding". It just
means one amino acid in its place in the chain.

## How residues hold on to each other

The class table below names interactions by shorthand. Four of them are weak and
reversible (**non-covalent**), which is what lets a chain fold and unfold; one is
a real covalent bond.

| Interaction | What it is | Tiny example | Rough reach |
|---|---|---|---|
| **Hydrogen bond** | A hydrogen on `N` or `O` leans toward another `N` or `O` | Serine's `–OH` to a backbone `C=O` | ≈ 3 Å between the `N`/`O` atoms |
| **Salt bridge** | A `+` side chain next to a `−` one | Lysine `K` (`+`) near glutamate `E` (`−`) | ≲ 4 Å |
| **van der Waals** | Any two atoms touching but not overlapping attract faintly | Neighbouring core carbons | ≈ 3.5–4 Å |
| **Hydrophobic effect** | Not a pull between greasy groups: water pushes them together (see below) | Leucine `L` beside valine `V` in the core | — |
| **Disulfide bond** | A covalent `S–S` bond between two cysteines | `C` … `C` far apart in sequence, stapled | ≈ 2 Å |

One ångström, `Å`, is $10^{-10}$ m — roughly the size of an atom — and is the unit
every structure file uses.

## Twenty side chains, two axes

The side chain is where all the personality lives, and almost all of it is captured
by two numbers: how much the side chain dislikes water, and how big it is.

![Two panels. Left, a scatter of all twenty amino acids with Kyte-Doolittle hydropathy on the x-axis and mean residue volume, backbone included, on the y-axis, coloured by class, with glycine, proline, cysteine and tryptophan annotated. Right, the same hydropathy values as a sorted bar chart split at zero into a core-seeking half and a surface-seeking half.](/courses/protein-folding/01-side-chain-space.svg)

Five rough classes cover the plot:

| Class | Letters | What it buys the protein |
|---|---|---|
| Hydrophobic (greasy) | `A V L I M F W` | Buried in the core, away from water |
| Polar (water-loving) | `S T N Q Y` | Hydrogen bonds on the surface |
| Positively charged | `K R` (and `H`, sometimes) | Salt bridges, DNA binding |
| Negatively charged | `D E` | Salt bridges, active-site acids |
| Structural oddballs | `G P C` | Bends, kinks and staples |

Those last three break the "every residue is the same except for R" pattern badly
enough to be worth knowing by name:

- **Glycine (`G`)** has no side chain at all — just a hydrogen. It is the most
  flexible residue, and the only one that fits into the tightest turns.
- **Proline (`P`)** has a side chain that loops back and bonds to its own backbone
  nitrogen. It is the *least* flexible residue: it pins the chain at a fixed angle
  and usually breaks a helix.
- **Cysteine (`C`)** carries a thiol (`–SH`) that can form a covalent **disulfide
  bond** with another cysteine. These are staples, pinning distant parts of the
  chain together.

![Structural formula of glycine, whose side chain is a single hydrogen atom](https://commons.wikimedia.org/wiki/Special:Redirect/file/Glycin_-_Glycine.svg)

*Glycine. Image from Wikimedia Commons, NEUROtiker, public domain.*

![Structural formula of L-proline, whose side chain loops back to bond with the backbone nitrogen](https://commons.wikimedia.org/wiki/Special:Redirect/file/L-Prolin_-_L-Proline.svg)

*Proline. Image from Wikimedia Commons, NEUROtiker, public domain.*

![Structural formula of cystine, two cysteine residues joined by a disulfide bond](https://commons.wikimedia.org/wiki/Special:Redirect/file/%28R%2CR%29-Cystine_BLUE_Structural_Formulae.svg)

*Cystine: two cysteines, stapled. Image from Wikimedia Commons, Jü, public domain.*

Most of what a protein language model "learns" is which side chains tend to turn up
in which contexts. The chemistry above is why those patterns exist at all.

## If you remember one thing: water hates grease

Proteins fold in water. The hydrophobic side chains (`A V L I M F W`) huddle
together in the **core** where water cannot reach them; the polar and charged ones
line the **surface**, where they are perfectly happy.

**Key idea:** This single thermodynamic preference is the dominant driving force of
protein folding. Hydrogen bonds, salt bridges, tight packing — all of it is
fine-tuning on top of "get the grease out of the water". *Folding thermodynamics
and Anfinsen's dogma* does the arithmetic.

## Reading a sequence cold

Here is a made-up eleven-residue peptide — not a fragment of any real protein, just
eleven letters to practise on:

```text
M K T A Y G L S E R N
```

Before reading on: which of these would you bet are on the surface, and which in
the core?

> **Answer:** `M` (methionine, hydrophobic) — a very common residue 1, since
> translation starts there. `K` (lysine, `+`) — surface. `T` (threonine, polar) —
> surface, hydrogen-bonding. `A` (alanine, small and mildly hydrophobic) — happy
> anywhere. `Y G L` — aromatic, flexible, hydrophobic, so `L` at least is a core
> candidate. `S E R` — polar, negative, positive: almost certainly all surface.
> `N` (asparagine, polar) — surface.
>
> That is already a structural hypothesis from text alone. A protein language model
> is a very much more sophisticated version of exactly this reasoning, trained on
> hundreds of millions of sequences.

## Recap

- Proteins are chains built from a fixed alphabet of **20 standard amino acids**,
  one letter each.
- Every amino acid shares the same backbone; only the **side chain** varies.
- Side chains run from hydrophobic through polar to charged, plus three structural
  oddballs (`G`, `P`, `C`).
- **Hydrophobic side chains go to the core, polar and charged ones to the surface.**
  That is the dominant force in folding.
- An amino acid inside a chain is a **residue**.

Next: what happens when those residues start folding into shapes.
