## Torsions: seven where a protein has two

A protein backbone has φ, ψ and a fixed ω. A nucleic acid backbone has six
torsions per residue — α through ζ around P–O5′–C5′–C4′–C3′–O3′–P — plus the
glycosidic angle χ that rotates the base relative to the sugar, plus the sugar
ring pucker.

That should make the conformational problem hopeless, and it would be if the
torsions were independent. They are not. Real structures cluster into a small
number of **rotamer families**; the RNA community's standard classification
(the "suitename" rotamers) lists on the order of fifty conformers covering the
overwhelming majority of observed residues.

Two consequences:

- Validation of a nucleic acid structure leans heavily on rotamer outliers, the
  way protein validation leans on Ramachandran outliers.
- A generative model over nucleic acid backbones has a much larger nominal
  degree-of-freedom count than a protein model, but a comparably small effective
  one — provided it learns the clustering rather than the raw torsions.

**Sugar pucker** is the compact summary of much of this. The five-membered ring
cannot be planar, and it puckers into one of two families: C2′-endo, which gives
B-form DNA with a 3.4 Å rise, or C3′-endo, which gives A-form with about 2.6 Å
rise and a fatter helix. The 2′-OH biases RNA toward C3′-endo, which is why RNA
duplexes are A-form. One substituent, one pucker preference, one helix type.

## The grooves, and why they are the interface

Because the two glycosidic bonds of a base pair are not diametrically opposite,
the backbone strands are unevenly spaced around the helix. The result is a wide
**major groove** (about 22 Å across in B-DNA) and a narrow **minor groove**
(about 12 Å).

The distinction matters because it determines what a protein can read. Each base
pair presents a pattern of hydrogen-bond donors, acceptors, methyl groups and
hydrophobic surface to each groove:

| Groove | A·T | T·A | G·C | C·G |
|---|---|---|---|---|
| Major | A, D, A, M | M, A, D, A | A, A, D, H | H, D, A, A |
| Minor | A, H, A | A, H, A | A, D, A | A, D, A |

(A = hydrogen-bond acceptor, D = donor, M = thymine's methyl group,
H = a plain C–H hydrogen. Each row reads across the groove floor; for A·T the
major-groove atoms are adenine N7, adenine N6–H, thymine O4 and the thymine
methyl.)

The major-groove patterns are all distinct — each of the four possible pairs
looks different from the major groove. The minor groove can tell A·T from G·C
only by guanine's amino group (the D), and cannot tell A·T from T·A or G·C
from C·G at all.

**Key idea:** sequence-specific DNA-binding proteins read the major groove,
and that is not a convention — it is the only place the full identity of the
base pair is exposed. Minor-groove binders exist and read shape rather than
identity.

A-form RNA inverts this: its major groove is deep and narrow, too narrow for a
protein helix to enter, and its minor groove is shallow and wide. Proteins bind
RNA mostly through shape, loops, and single-stranded regions rather than by
reading a duplex groove, which is one reason RNA-binding specificity is a
different kind of problem from DNA-binding specificity.

## Nearest-neighbour thermodynamics

Duplex stability is predicted by summing over dinucleotide steps:

$$
\Delta G^\circ_{37} = \Delta G_{\text{init}} + \sum_{\text{steps}} \Delta G^\circ_{37}(\text{step})
$$

Here $\Delta G^\circ_{37}$ is the standard free energy of forming the duplex at
37 °C, $\Delta G_\text{init}$ a fixed penalty for starting a helix, and the sum
runs over each adjacent pair of base pairs. The SantaLucia unified parameters
give values from about −2.4 kJ/mol (−0.58 kcal/mol) for a 5′-TA-3′ step to
about −9.4 kJ/mol (−2.24 kcal/mol) for 5′-GC-3′, with terminal-AT and
initiation penalties on top. The melting temperature $T_m$ — where half the
strands are paired — follows from the summed enthalpy $\Delta H^\circ$ and
entropy $\Delta S^\circ$, with $C_T$ the total strand concentration (for two
non-self-complementary strands at equal concentration):

$$
T_m = \frac{\Delta H^\circ}{\Delta S^\circ + R \ln (C_T/4)}
$$

with a salt correction, because the counterion screening discussed in the
electrostatics module directly changes how much the two negatively charged
strands repel each other.

The reason to know this exists is calibration. Every primer design tool, every
probe, every siRNA guide is scored with these parameters. They are empirical
fits to melting experiments, they are quite accurate for ordinary Watson–Crick
duplexes, and they degrade for anything with mismatches, modified bases, or
unusual structures.

## Why Mg²⁺ is not optional

Folding an RNA means bringing phosphates within a few ångströms of one another
against their mutual repulsion. Monovalent salt screens some of it; divalent
Mg²⁺ does far more, both by generalised screening and by binding at specific
sites where several phosphate oxygens converge.

Practical consequences that show up constantly:

- RNA structures are determined in millimolar Mg²⁺, and the ions are part of the
  structure, not buffer.
- An RNA structure prediction that ignores ions is predicting a molecule under
  conditions where it would not fold.
- The same is true in reverse for cryo-EM and crystallography: unmodelled
  divalent density near a phosphate cluster is usually Mg²⁺, and misassigning it
  is a routine error.

## Modified bases are the norm, not the exception

The tRNA in this module's figure has 11 modified nucleotides out of 76 —
pseudouridine, dihydrouridine, methylated guanosines, wyosine. Ribosomal RNA and
messenger RNA are modified too; m⁶A alone is present at thousands of sites in a
mammalian transcriptome.

**Pitfall:** for anyone building or evaluating models this creates a quiet data
problem.
Modified residues appear in structure files as HETATM records with nonstandard
names, and a parser that reads only ATOM records silently drops them, leaving
holes in the chain and missing pairs. The figure in this module was wrong in
exactly that way on the first attempt: eleven residues vanished and the base
pairing came out sparse. Anything that consumes structure files at scale has
this failure mode, and it is invisible unless you count residues.
