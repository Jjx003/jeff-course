## The problem secondary structure solves

The previous module left the backbone with two free angles per residue and a
map of which combinations are sterically legal. That map is necessary but not
sufficient. It tells you what the chain *can* do; it says nothing about what
the chain *wants* to do.

Here is the pressure. Every residue in a protein backbone carries one N–H, a
hydrogen-bond donor, and one C=O, a hydrogen-bond acceptor. In the unfolded
chain both are satisfied by water. Folding buries them. A buried donor with no
acceptor is one of the most expensive things a protein structure can contain —
on the order of 5 to 20 kJ/mol per unsatisfied group, against a total fold
stability that is often only 30 kJ/mol.

So the chain has an accounting problem: bury the backbone to gain the
hydrophobic effect, but find a partner for every N–H and every C=O on the way
in.

**Key idea:** secondary structure is the answer. There are only a few backbone
geometries that satisfy every polar backbone atom using nothing but other
backbone atoms, and they are the ones proteins use over and over. The side
chains do not participate, which is why the same two motifs appear in every
protein regardless of sequence.

## Two solutions, one hydrogen bond

![Helix rise and sheet hydrogen bonding measured from ubiquitin coordinates](/courses/biochem-warmup/helix-and-sheet-geometry.svg)

Both panels above are the same interaction — a backbone N–H donating to a
backbone C=O — measured in the same protein. All that differs is who the
partner is.

**The α-helix** pairs each C=O with the N–H four residues later. The chain
coils so that residue $i$ and residue $i+4$ sit face to face. The measurement
in the left panel is what that coil actually looks like: the chain climbs
1.51 Å per residue along the helix axis and rotates about 100° per residue,
which is $360/100 \approx 3.6$ residues per turn (3.61 measured), at a radius of
2.29 Å. Those numbers are not
imposed; they fall out of the coordinates. Every textbook quotes 1.5 Å and 3.6
residues, and a real helix delivers them.

The consequences of that geometry are worth holding on to:

- **The rise per turn is about 5.4 Å.** $1.5 \times 3.6 = 5.4$. If you know a
  helix is 20 residues long, it is about 30 Å tall, which is enough to cross
  most of a small domain.
- **Every side chain points outward,** away from the axis, because the axis is
  already full of backbone.
- **The period of 3.6 is not an integer,** so a residue and the one 3 or 4
  later end up on roughly the same face. That is why an amphipathic helix — one
  polar face, one nonpolar face — has hydrophobic residues at spacing 3, 4, 3,
  4 along the sequence. This is a pattern you can read straight off a sequence.
- **The helix has a dipole.** Every C=O points the same way along the axis, and
  those dipoles add. The N-terminal end is partially positive, which is why
  phosphate groups so often bind there.

**The β-sheet** takes the other option: pair each N–H with a C=O on a
*different* strand, far away in sequence. The chain stays nearly extended, and
the hydrogen bonds run sideways between strands. The right panel shows the
N-terminal hairpin of ubiquitin in the plane the sheet defines. The register is
1·17, 3·15, 5·13, 7·11 — every second residue, because along an extended strand
the N–H and C=O groups of consecutive residues point to alternate sides of the
strand, in the plane of the sheet. One residue's pair faces the partner strand;
the next residue's pair faces outward, toward a third strand or the solvent.

The two strands there run in opposite directions, which is what *antiparallel*
means and is the easier case: the donor and acceptor line up almost exactly,
and the hydrogen bonds come out straight. Parallel sheets exist too, but their
hydrogen bonds are bent, and their strands must be connected by longer
crossover loops. Antiparallel hairpins are correspondingly more common in small
proteins.

### Both of these are things you can hold

![Spider web strands covered in dew droplets, catching the light](/courses/biochem-warmup/spider-silk-dew.jpg)

Spider dragline silk is mostly β-sheet. Blocks of alanine and glycine — small
side chains, so the sheets can stack face to face — form nanocrystals a few
nanometres across, embedded in a disordered rubbery matrix. The sheets carry
load, the matrix supplies extensibility, and the composite is, by weight,
tougher than steel and than Kevlar. That toughness is backbone hydrogen bonds,
arranged in the geometry from the right-hand panel above, and nothing else.

Wool and hair are the other motif. Keratin is a coiled coil of α-helices, and
you can feel the difference between the two structures directly:

> **Stretch a wet wool fibre and you convert α to β.** Pull it and it extends
> by a large fraction of its length; let go while wet and it springs back. What you are
> doing is unwinding helices — where hydrogen bonds run *along* the chain — and
> forcing the extended conformation, where hydrogen bonds would have to run
> *between* chains. The elasticity comes from the helical coil, exactly like a
> spring, which is why wool crumples and recovers while silk, whose chains are
> already extended, has far less of that springback. Two hydrogen-bonding
> patterns, two textiles.

And a story worth knowing, because it says something about method:

> **Pauling found the α-helix in bed, with a sheet of paper.** In 1948, ill in
> Oxford and bored, Linus Pauling drew a polypeptide chain on a strip of paper
> and folded it until the N–H groups lined up with the C=O groups. The crucial
> decision had been made years earlier: he insisted the peptide unit was planar,
> from his own work on amide bond lengths. Everyone else assumed an integer
> number of residues per turn, because crystallographers were used to lattices
> with integer symmetry. Pauling did not, and got 3.6 — the number the figure
> above measures out of a real protein.
>
> He published in 1951, seven years before the first protein structure
> (myoglobin, 1958) was determined.
> The α-helix was predicted from bond geometry alone, and then found. That is the
> same argument the Ramachandran map makes, and it is worth holding on to when
> reading a field that now predicts structures with a hundred million parameters:
> the constraints were strong enough to get there with paper.

## Where they sit on the map

![Backbone angles of every residue in ubiquitin, coloured by measured hydrogen bonding](/courses/biochem-warmup/real-ramachandran.svg)

This is the payoff for the previous module. Take every residue in one protein,
compute φ and ψ, and colour each point by its hydrogen bonding — *not* by its
angles. A residue is called helix if its C=O accepts from the N–H four
residues later, sheet if its N–H reaches a partner more than four residues
away. Nothing in that rule mentions φ or ψ.

The clusters appear anyway. Helix residues land near (−60°, −45°); sheet
residues land in the broad region around (−120°, +130°). The hard-sphere
calculation said those two regions were allowed. The hydrogen-bond accounting
says they are the two places where the backbone can satisfy itself. Secondary
structure is the intersection.

**Pitfall:** the map is not a classification of the whole protein. In
ubiquitin, 29 of 74 residues are neither helix nor sheet. Loops and turns are
where the chain changes direction, and they carry the residues that are hardest
to predict, hardest to resolve experimentally, and most often functionally
important.

## Turns, and why glycine and proline run them

A protein cannot be all helix and all sheet, because a compact fold has to
reverse direction every twenty residues or so. The reversals are **turns**, and
they are short — often four residues, with a hydrogen bond from residue $i$ to
residue $i+3$ closing the loop.

Turns are where the two special residues from the last module earn their keep.

**Glycine** has no side chain, so the α_L region at positive φ opens up for it.
Look at the plot: four of ubiquitin's five interior glycines sit at positive φ,
against three of the sixty-nine non-glycine residues. A left-handed
conformation is the cheapest way for a chain to double back, and glycine is
usually the residue that does it. When you see a conserved glycine in an
alignment with no obvious chemical role, this is normally why, and it is why
G→A can be a surprisingly damaging mutation despite being the smallest possible
substitution.

**Proline** does the opposite. Its side chain loops back to the backbone
nitrogen, so φ is locked near −60° and the residue has no N–H to donate. It
cannot participate in a helix's hydrogen-bond ladder except at the very first
turn, so it breaks helices and caps them. It is also the one residue where the
peptide bond before it flips to *cis* with any regularity — about 5% of the
time, against well under 0.1% for everything else — because for proline the two
forms are nearly equal in energy.

## Reading a structure by its secondary structure

Once these three shapes are in hand, a great deal of protein architecture is
just their arrangement:

- A **helical bundle** packs three or four helices with their nonpolar faces
  inward. The amphipathic 3-4 spacing is the signature.
- A **β-barrel** rolls a sheet into a closed cylinder. In membrane proteins the
  outside of the barrel is nonpolar and the inside is a pore — the inverse of
  the usual arrangement.
- A **Rossmann fold** alternates β-strand and α-helix, building a parallel sheet
  with helices packed on both faces. It binds nucleotides, and it is one of the
  most common folds in the PDB.
- An **immunoglobulin fold** is two antiparallel sheets face to face, with the
  variable loops at one end doing the binding. Everything specific about an
  antibody lives in the loops, not in the sheets.

**Key idea:** the regular elements form a scaffold, and the loops connecting
them carry the function. That division is also why loop modelling
is disproportionately hard: the scaffold is repetitive and constrained, the
loops are neither.

## Recap

- Folding buries the backbone's own donors and acceptors, and every one of them
  has to find a partner. Secondary structure is the set of geometries that let
  the backbone satisfy itself.
- The α-helix pairs residue $i$ with $i+4$: 1.5 Å rise, 3.6 residues per turn,
  5.4 Å per turn, side chains outward, and a net dipole along the axis.
- The β-sheet pairs strands that may be far apart in sequence. Antiparallel
  strands give straight hydrogen bonds; the register skips every other residue.
- Both motifs fall in the allowed regions of the Ramachandran map, and colouring
  a real protein's angles by hydrogen bonding recovers those two clusters
  without ever looking at the angles.
- Turns reverse the chain, and glycine and proline are the residues that make
  them work — glycine by reaching positive φ, proline by locking φ and removing
  a donor.

Next, the noncovalent interactions that hold these elements against each other
once they have formed.
