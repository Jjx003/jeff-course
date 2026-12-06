## Reading tips

- Carry the four numbers: **1.5 Å rise, 3.6 residues per turn, 5.4 Å per turn,
  $i \to i+4$**. Almost every question about helix dimensions is one of these
  times a residue count.
- When you see a conserved glycine with no chemical role, check whether the
  position needs positive φ. That is usually the answer, and it is why G→A can
  be worse than a substitution twice its size.
- Proline in the middle of a predicted helix is a contradiction worth taking
  seriously. Proline at the first turn is normal and is called an N-cap.
- Antiparallel strand register skips every other residue. If you are asked which
  residues pair, count in twos.
- "How much helix does this protein have" is a question about an algorithm.
  Ask which one before comparing two numbers.

## Try it yourself

Ubiquitin (PDB 1UBQ) is 76 residues and downloads in a second from
`https://files.rcsb.org/download/1UBQ.pdb`. Everything in this module's figures
came out of that file with about forty lines of numpy. Worth reproducing at
least once:

- Compute φ and ψ for every residue and plot them. If the two clusters land in
  the upper-left and lower-left, your dihedral function has the right sign
  convention. If every angle is shifted by 180°, check the first bond vector:
  the standard formula uses `b0 = p0 - p1`, and writing `p1 - p0` adds 180°.
  If the clusters are mirrored through the origin instead, a cross product is
  in the wrong order.
- Find every backbone N···O pair under 3.35 Å and histogram the sequence
  separation. The spike at 4 is the helix; the scattered large values are the
  sheet.

## Going deeper

- Pauling, Corey and Branson (1951), "The structure of proteins: two
  hydrogen-bonded helical configurations of the polypeptide chain", PNAS 37:205.
  The α-helix, predicted from geometry before anyone had seen one.
  <https://www.pnas.org/doi/10.1073/pnas.37.4.205>
- Kabsch and Sander (1983), "Dictionary of protein secondary structure",
  Biopolymers 22:2577 — the DSSP paper, and still the definition most tools use.
- Eisenberg, Weiss and Terwilliger (1982), "The helical hydrophobic moment",
  Nature 299:371.
- LibreTexts Biochemistry: Secondary Structure
  <https://bio.libretexts.org/Bookshelves/Biochemistry>
