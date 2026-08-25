## Reading tips

- The single most useful sentence about membrane proteins: **their surface
  chemistry is inverted.** Every intuition about "hydrophobic means buried" flips
  inside the bilayer.
- ~30 Å of hydrocarbon, ~20 residues to cross it at 1.5 Å per residue. Those two
  numbers answer most quantitative questions about transmembrane segments.
- A charged residue inside the membrane is doing a job. Find out what it is.
- When you read a glycoprotein structure, ask how much of the molecule is
  actually in the file. For a heavily glycosylated viral protein, the answer can
  be well under half.
- Sugars in the PDB are HETATM records with three-letter codes: NAG, MAN, BMA,
  FUC, GAL, SIA. If your parsing pipeline reads polymer chains only, they are
  gone and you will not be told.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Bilayer hydrocarbon core | ~30 Å |
| Full bilayer including heads | ~40 Å |
| Residues per transmembrane helix | ~20 |
| Lipid lateral diffusion | ~1 µm²/s |
| Membrane proteins in the proteome | ~25% |
| Membrane proteins in the PDB | a few percent |
| N-glycosylation sequon | N-X-S/T, X ≠ P |

## Going deeper

- Kyte and Doolittle (1982), "A simple method for displaying the hydropathic
  character of a protein", J Mol Biol 157:105. The hydropathy scale used in this
  module's figures.
- Hessa et al. (2007), "Molecular code for transmembrane-helix recognition by the
  Sec61 translocon", Nature 450:1026 — the biological insertion scale.
- von Heijne (1992), "Membrane protein structure prediction: hydrophobicity
  analysis and the positive-inside rule", J Mol Biol 225:487.
- Varki et al., *Essentials of Glycobiology*, 4th edition — free and complete at
  NCBI Bookshelf. The standard reference, and readable.
  <https://www.ncbi.nlm.nih.gov/books/NBK579918/>
- RCSB PDB entries used here, both public domain: `1C3W` (bacteriorhodopsin),
  `1AKI` (lysozyme).
