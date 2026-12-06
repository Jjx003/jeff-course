## Hydropathy plots, and what they actually compute

To find candidate transmembrane segments from sequence alone, the Kyte–Doolittle
method averages hydropathy over a sliding window centred on each residue $i$:

$$
H(i) = \frac{1}{w}\sum_{j=i-(w-1)/2}^{i+(w-1)/2} h_j
$$

with $h_j$ the hydropathy of residue $j$ and $w$ the (odd) window, conventionally 19
for finding transmembrane helices — chosen because that is roughly how many
residues it takes to cross a bilayer. Peaks above about +1.6 are candidate
transmembrane segments.

It is a 1982 method with no machine learning in it, and it still works
surprisingly well, for a reason worth noticing: the signal is genuinely strong.
The physical constraint — 30 Å of hydrocarbon, no water for the backbone — is so
severe that it leaves an unmistakable mark in sequence. When a simple method
works this well, it is usually because the underlying physics permits very few
solutions.

**Key idea:** the physical constraint — 30 Å of hydrocarbon, no water for the
backbone — is severe enough to write itself into the sequence, which is why a
window average from 1982 still finds transmembrane helices.

Modern topology predictors add the positive-inside rule, signal peptide
detection, and learned models, and reach 90%+ topology accuracy. The remaining
errors concentrate on short or marginally hydrophobic helices, re-entrant loops
that enter and leave from the same side, and β-barrels, whose alternating
in-out pattern gives a much weaker window signal than a helix does.

## The free energy of membrane insertion

Insertion of a helix into a bilayer has a measurable free energy, and the
biological scale — the ΔG determined by von Heijne and colleagues using the
Sec61 translocon itself as the assay — assigns each residue a position-dependent
contribution:

$$
\Delta G_{\text{app}} = \sum_i \Delta G_i(\text{residue}, \text{depth})
$$

Position dependence is the important part. Leucine costs little anywhere.
Tryptophan and tyrosine are favourable at the **interface**, near the head
groups, and unfavourable in the middle — which is why aromatic residues form
distinct bands at both ends of a transmembrane helix, acting as anchors that fix
how deep the helix sits. Arginine is strongly unfavourable in the centre but
much less so than a naive transfer-energy calculation predicts, because the
bilayer deforms and water follows the charge in. That deformation is why
membranes cannot be treated as a slab with a fixed dielectric constant.

## Lipid composition is not uniform

Two asymmetries matter structurally.

**Between leaflets.** The plasma membrane's outer leaflet is rich in
phosphatidylcholine and sphingomyelin; the inner leaflet carries
phosphatidylserine and phosphatidylethanolamine. Phosphatidylserine is anionic,
so the inner face of the membrane is negatively charged, and many peripheral
proteins bind there through basic patches. When PS appears on the outer leaflet
it is a signal: apoptotic cells display it, and macrophages read it.

**Between membranes.** Mitochondrial inner membranes carry cardiolipin, a
four-tailed lipid that binds respiratory complexes specifically and appears in
their structures. Bacterial membranes lack cholesterol. The lipids resolved in a
cryo-EM map of a membrane protein are frequently specific, functionally
important, and worth reading as part of the structure rather than as noise.

## Why glycan structures are a different kind of object

A protein sequence is a string over an alphabet of 20. A glycan is a labelled
tree, and the label on each edge carries the linkage position and the anomeric
configuration.

Counting the possibilities makes the point: in how many distinct ways can two
identical hexoses (six-carbon sugars, such as glucose in its ring form) be
joined? Two amino acids join in exactly one.

> **Derivation (eleven ways to make a disaccharide):** A glycosidic bond always
> uses the anomeric carbon C1 of the first sugar, which can point down (α) or
> up (β). In the most common ring form the second sugar offers free hydroxyls at
> C2, C3, C4 and C6, giving $4 \times 2 = 8$ linkages. The second sugar can
> also use its own anomeric C1, a 1→1 bond in which both ends choose α or β;
> because the two sugars are identical, α,β and β,α are the same molecule, so
> that adds α,α, α,β and β,β — three more. Total: $8 + 3 = 11$. Trehalose
> (α,α-1,1), maltose (α-1,4), cellobiose (β-1,4) and isomaltose (α-1,6) are four
> of them, and they behave very differently: humans digest maltose and not
> cellobiose. This is why glycan databases use their own notation
(SNFG symbols, IUPAC condensed, GlycoCT) rather than a sequence, and why
"predicting glycosylation" means predicting an ensemble of related structures
rather than one answer.

The consequences for anyone working with structural data:

- Glycans appear in PDB files as separate HETATM residues (NAG, MAN, BMA, FUC,
  GAL, SIA) linked by LINK records. A parser reading only polymer chains drops
  them entirely.
- Occupancy and B-factors on modelled sugars are usually poor. Beyond the first
  two or three residues of the core, the model is frequently a guess constrained
  by chemistry rather than by density.
- Glycan modelling errors are one of the more common categories of structure
  correction in the PDB.

## The cryo-EM connection

Membrane proteins are the clearest case of a method opening a class of problems
rather than improving on an existing solution.

Crystallography needs an ordered lattice. A membrane protein solubilised in
detergent carries a disordered micelle that resists ordering, so growing
diffracting crystals took years per target when it worked at all.

Single-particle cryo-EM has no such requirement — it images individual
particles, so a detergent micelle or a lipid nanodisc is tolerable. When direct
electron detectors made cryo-EM routine around 2013, membrane protein structures
followed immediately, and receptors, transporters and channels that had resisted
crystallography for decades were solved within a few years.

This is worth holding on to because it generalises: the binding constraint on a
scientific problem is often the sample-preparation requirement of the method,
not the physics of the target.
