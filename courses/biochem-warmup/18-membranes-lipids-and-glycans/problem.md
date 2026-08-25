## Two classes of molecule that break the rules you just learned

Everything so far has assumed a protein dissolved in water: nonpolar residues
inside, polar and charged residues outside, and a chain whose sequence is the
whole story.

About a quarter of every proteome does not live in water, and a large fraction
of the proteins that do are covered in sugar. Both cases invert assumptions you
have just spent several modules building, and both are places where structural
methods and structure prediction quietly do worse. This module is about what
changes.

## Lipids and why bilayers form

A membrane lipid is the hydrophobic effect wearing a hat. A phospholipid has:

- a **polar head group** — phosphate plus something like choline,
  ethanolamine, serine, or inositol — that is charged or strongly polar;
- a **glycerol backbone** joining head to tails;
- **two fatty acid tails**, typically 14–20 carbons, almost entirely nonpolar.

Put those in water and the tails must be hidden. A single-tailed detergent
resolves this by forming a micelle — a sphere with the tails inside. A
double-tailed phospholipid is too bulky at the tail end to pack into a sphere,
so it forms a **bilayer** instead: two leaflets tail to tail, polar faces out,
about 30 Å of pure hydrocarbon in the middle and roughly 40 Å overall including
the head groups.

Nothing holds a bilayer together but the hydrophobic effect. There are no
covalent bonds between lipids, no fixed lattice. Individual lipids diffuse
laterally at around 1 µm²/s — a lipid crosses a bacterium in a second — while
flipping from one leaflet to the other is slow enough to need dedicated enzymes.
The membrane is a two-dimensional fluid, and that is a functional property, not
an incidental one.

**Tail saturation sets fluidity.** A saturated tail is straight and packs
tightly. A *cis* double bond puts a permanent 30° kink in the chain, which
disrupts packing and lowers the melting temperature. Organisms adjust their
membranes' unsaturation with temperature; this is also why the same chemistry
distinguishes a solid fat from a liquid oil.

**Cholesterol** wedges its rigid ring system between tails and buffers the
change, making fluid membranes more ordered and ordered membranes less rigid.

![Macro photograph of a soap bubble showing swirling rainbow interference colours](/courses/biochem-warmup/soap-bubble.jpg)

A soap bubble is a bilayer turned inside out, and it makes the whole argument
visible.

A cell membrane is oil-inside, water-outside: two leaflets tail to tail, polar
heads facing the water on both sides. A soap film is the inverse — it lives in
air, so it is *water*-inside: two surfactant monolayers with their polar heads
facing a thin sheet of trapped water and their tails pointing out into the air.
Same molecules, same rule, opposite arrangement, because the surrounding phase
flipped.

The colours are a measurement you get for free. They are thin-film interference,
which means the film is a few hundred nanometres thick — comparable to the
wavelength of visible light. As the water drains, the film thins, and the
colours march through the spectrum in a fixed order before the film goes black
and pops. Watching the fringes move is watching the thickness change in real
time.

> **Membranes are about as thin, and about as fragile.** A bilayer's hydrocarbon
> core is 30 Å — roughly a hundred times thinner than that soap film, and held
> together by nothing but the hydrophobic effect. Nothing is bonded to anything.
> That a cell holds its shape at all is the same accomplishment as a bubble
> holding its shape, achieved by the same physics.

## Membrane proteins are inside-out

![Hydropathy profiles of a membrane protein and a soluble protein along their long axes](/courses/biochem-warmup/membrane-hydrophobic-belt.svg)

A protein sitting in a bilayer faces the opposite environment from a soluble
one, and its surface chemistry inverts accordingly. The figure measures this:
slice bacteriorhodopsin along its long axis and average the Kyte–Doolittle
hydropathy of the residues in each slab, and the central 30 Å comes out strongly
nonpolar. Do the same to lysozyme and the profile stays flat near zero, because
its nonpolar residues point inward.

Three structural consequences follow.

**Transmembrane helices are long and greasy.** Crossing 30 Å of hydrocarbon at
1.5 Å per residue needs about 20 residues, and they must be nonpolar. A window
of ~20 consecutive hydrophobic residues in a sequence is the classic
transmembrane signal, and hydropathy plots have been used to find them since
1982.

**The backbone must satisfy itself completely.** There is no water in the
bilayer to hydrogen bond with a stray N–H. Every backbone donor and acceptor has
to be paired internally, which is why transmembrane segments are essentially
always regular secondary structure — helices, or a closed β-barrel. Irregular
loops inside the membrane are not an option.

**Charges are expensive and therefore meaningful.** Burying a charged residue in
hydrocarbon costs tens of kJ/mol. When one is there anyway, it is doing
something: gating an ion channel, carrying a proton, forming a salt bridge with
its opposite. The "positive-inside rule" — cytoplasmic loops are enriched in Lys
and Arg — is reliable enough to predict membrane protein topology from sequence.

**And they are hard to work with.** Detergents or nanodiscs are needed to keep
them soluble, crystals are difficult, and the PDB reflects it: membrane proteins
are a quarter of the proteome and a few percent of solved structures. Cryo-EM
changed this substantially, which is a large part of why cryo-EM became central.

## Glycans: the part of the structure that is missing

![An N-linked glycan tree attached to an asparagine side chain](/courses/biochem-warmup/n-glycan.svg)

Most secreted and cell-surface proteins are **glycosylated** — carrying covalently
attached sugar chains — and glycans behave unlike anything else in this course.

The two common linkages:

- **N-linked**, attached to the amide nitrogen of an asparagine in the sequon
  **N-X-S/T**, where X is anything but proline. All N-glycans share a common core
  of two N-acetylglucosamines and three mannoses, then branch.
- **O-linked**, attached to the hydroxyl of a serine or threonine, with no
  consensus sequence and more varied structure.

What makes sugars different from the other two polymers:

**They branch.** A protein is linear and a nucleic acid is linear. A glycan is a
tree. There is no sequence to write down, only a graph.

**They are not template-encoded.** No gene specifies a glycan. The structure is
whatever a competing set of glycosyltransferases and glycosidases produced in
that cell, in that compartment, under those conditions. The same protein from
two cell lines carries different glycans — which is why biologic drugs are
characterised by their glycan profile and why the expression system is part of
the product definition.

**Each linkage has two extra degrees of freedom.** Two monosaccharides can join
at several positions, in either of two anomeric configurations (α or β). Two
identical sugars in a different linkage are a different molecule with different
properties. This is why glycan structure is combinatorially large from a very
small alphabet.

**They are flexible and hydrated,** and therefore usually invisible. A glycan
samples many conformations and is surrounded by ordered water. In a crystal it
produces weak, smeared density and is typically modelled only as the first sugar
or two — sometimes not at all. **The deposited structure of a glycoprotein is
routinely missing most of its actual mass.**

That last point is the one to carry. A glycan shield can cover half of a viral
envelope protein's surface and is largely absent from the coordinates, so a
prediction that reproduces the deposited structure perfectly still does not
reproduce the molecule. Where antibodies can bind, how proteases get access, how
long the protein survives in serum — all of that depends on the part that was
not modelled.

Glycans are not decoration. They mediate cell–cell recognition, they are the
blood group antigens, they control protein half-life in circulation, they are
the first thing a pathogen's lectins touch, and they are how influenza and
SARS-CoV-2 both enter and hide.

## Your blood type is a sugar

The clearest example of glycans mattering is one everybody carries on a card.

The ABO system is not a protein difference. Every red blood cell displays a
short glycan called the H antigen, and the ABO gene encodes a
glycosyltransferase that adds **one more sugar** to it:

| Type | What the enzyme adds | Antibodies you make |
|---|---|---|
| **O** | nothing — the enzyme is inactive | anti-A and anti-B |
| **A** | N-acetylgalactosamine | anti-B |
| **B** | galactose | anti-A |
| **AB** | both, from two different alleles | neither |

The difference between A and B is that N-acetylgalactosamine has an acetamido
group where galactose has a hydroxyl. **One functional group, on one terminal
sugar.** Transfuse across it and pre-existing antibodies bind the mismatched
glycan, agglutinate the cells, and cause a reaction that can be fatal within
minutes.

The O allele is usually a single-base deletion that frameshifts the enzyme into
uselessness — so type O is the *absence* of a chemical step. That is why O is
the universal donor: there is nothing extra on the cell for anyone's antibodies
to recognise.

> **This is not a protein-structure problem.** No amount of predicting the fold
> of the transferase tells you the blood type; what matters is the small molecule
> it attaches, and whether the gene is functional at all. It is a good reminder
> that a great deal of biologically decisive chemistry happens outside the
> polymer everyone models.

> **Glycans decide how long a drug lasts.** Erythropoietin's three N-glycans are
> not incidental — sialic acid caps on their ends prevent the liver's receptors
> from clearing the protein, so more heavily sialylated forms circulate for far
> longer. Darbepoetin, an engineered variant with two extra glycosylation sites,
> has roughly a threefold longer half-life than natural EPO for exactly this
> reason. Anti-doping tests distinguish the versions by their glycan-driven
> charge on an isoelectric focusing gel, not by their sequence.

> **And a glycan can be an allergy.** Alpha-gal syndrome is an allergy to a
> sugar, galactose-α-1,3-galactose, present in the meat of non-primate mammals
> but not in humans. People acquire it after certain tick bites and then react to
> beef and pork hours after eating. It also caused unexplained reactions to the
> antibody drug cetuximab before anyone worked out that the mouse cell line used
> to make it was decorating the protein with a sugar humans treat as foreign.
> That is a production-cell-line glycan, invisible in the sequence, causing
> anaphylaxis.

## Recap

- Bilayers form because double-tailed lipids cannot pack into micelles. Nothing
  holds them together but the hydrophobic effect, and they behave as
  two-dimensional fluids.
- Tail unsaturation and cholesterol set membrane fluidity; a *cis* double bond
  kinks a chain and disrupts packing.
- Membrane proteins invert the usual surface chemistry: nonpolar outside within
  the ~30 Å belt, regular secondary structure throughout because no water is
  available to satisfy the backbone, and charges only where they do work.
- A window of ~20 hydrophobic residues is the transmembrane signal; the
  positive-inside rule gives the orientation.
- Glycans branch, are not template-encoded, vary with the cell that made them,
  and are usually missing from deposited structures despite carrying a large
  fraction of the molecule's mass and much of its biology.

Next, back to amino acids — and then the map from this course to the structural
biology track.
