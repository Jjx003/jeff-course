## A different polymer with a different problem

Proteins are built to be diverse: twenty side chains, an uncharged backbone,
folds that differ completely from one sequence to the next. Nucleic acids are
built the other way. Four bases, a backbone that carries one negative charge per
residue, and — in DNA — one structure that barely changes no matter what the
sequence says.

That uniformity is the design. DNA's job is to be copied accurately and to
survive, and a molecule that folded into a different shape for every sequence
would be terrible at both. RNA takes the same chemistry, changes two atoms, and
becomes a molecule that folds and catalyses.

This module covers the chemistry those differences rest on. It matters here
because the structural biology track treats nucleic acids as familiar objects —
cofolding a protein with DNA, running a language model over a genome, modelling
an RNA fold — without ever stopping to say what they are made of.

## The nucleotide

![Anatomy of a nucleotide: base, sugar, and phosphate, with the 5-prime to 3-prime direction](/courses/biochem-warmup/nucleotide-anatomy.svg)

Three parts, joined in a fixed way:

**A phosphate.** At physiological pH the phosphodiester linking two nucleotides
carries a full negative charge, with a pKa near 1 — it is never protonated in
anything living. That charge is the single most consequential fact about the
polymer. A 100-base-pair duplex carries 200 negative charges, so nucleic acids
repel themselves violently, require counterions (Mg²⁺ especially) to fold at
all, migrate in an electric field in proportion to length, and bind proteins
whose surfaces are studded with lysine and arginine.

![Agarose gel with two DNA ladders on a UV transilluminator, bands glowing against a dark background](/courses/biochem-warmup/agarose-gel.jpg)

That photograph is the phosphate charge, made visible. DNA is loaded into wells
at the top of a gel and a voltage is applied; because *every* nucleotide carries
the same −1 charge, charge and mass rise together and cancel out of the
mobility. What is left is sieving — short fragments thread through the gel mesh
faster than long ones — so the bands sort purely by length. The two columns here
are size ladders, mixtures of fragments of known length used as a ruler.

This only works because the charge per residue is constant. Proteins cannot be
separated this way without first coating them in SDS to give them a uniform
charge-to-mass ratio, precisely because their side chains have different
charges. Nucleic acids come pre-standardised.

> **You can do the extraction in a kitchen.** Blend strawberries, add
> washing-up liquid and salt, filter, then pour cold ethanol gently down the
> side of the glass. White strands appear at the interface and can be lifted out
> on a stick. Every step is in this course: the detergent dissolves the lipid
> membranes, the salt screens the phosphate charges so the strands stop repelling
> each other, and ethanol is a poorer solvent for a polyanion than water is, so
> the DNA falls out at the boundary. Strawberries are octoploid, which is why
> they give so much of it.

**A five-carbon sugar,** ribose or 2′-deoxyribose. Carbon numbering uses primes
to distinguish sugar atoms from base atoms: the base attaches at C1′, the
phosphate of the next residue at C3′, and the phosphate of this residue at C5′.
That is where **5′ and 3′** come from, and why sequences are written 5′→3′ by
convention. Polymerases extend only in the 5′→3′ direction, which is the origin
of leading and lagging strands and everything downstream of that.

**A base**, one of two chemical families:

- **Purines** — adenine and guanine — are bicyclic, two fused rings.
- **Pyrimidines** — cytosine, thymine (DNA), uracil (RNA) — are monocyclic.

Purines are roughly twice the size of pyrimidines. A purine always pairs with a
pyrimidine, which is why the width of the double helix is constant: every rung
is one big ring system plus one small one.

The bases are flat, aromatic, and mostly nonpolar on their faces while being
polar on their edges. That anisotropy runs the whole show — the edges do the
pairing, and the faces do the stacking.

## Pairing is the edges

![Every Watson-Crick hydrogen bond in the Dickerson B-DNA dodecamer, measured](/courses/biochem-warmup/base-pairing-measured.svg)

The Watson–Crick rules — A with T (or U), G with C — are a consequence of where
the donors and acceptors sit on each edge.

- **A·T** makes two hydrogen bonds: A N1 accepts from T N3, and A N6 donates to
  T O4.
- **G·C** makes three: G N1 donates to C N3, G N2 donates to C O2, and G O6
  accepts from C N4.

The figure above is that claim, measured. Two conclusions come out of the
numbers, and the second is the one that gets skipped.

First, **G·C is stronger because it has more bonds, not better ones.** The
central bond is essentially the same length in both pairs — A N1···T N3 at
2.78 Å against G N1···C N3 at 2.84 Å. A·T's second bond is the longest and
therefore the weakest in the whole set. G·C simply has a third.

Second, and this is what makes it a *code* rather than a preference: the
mismatched combinations do not merely bind less well, they cannot present a
matching donor–acceptor pattern at all without one partner tautomerising or
shifting register. A·C would put two donors face to face. The rule is
geometric, and that is why it is reliable enough to run heredity on.

The practical consequences follow directly. GC-rich duplexes melt at higher
temperature, which is why primer design starts with GC content. GC-rich regions
are harder to sequence and to amplify. And the number quoted for a duplex's
stability is never just the pairing, because —

> **Melting and re-pairing is a whole industry.** PCR is nothing but this
> chemistry cycled: heat to about 95 °C so the strands separate, cool to about
> 55 °C so short primers find their complements, warm to 72 °C so a polymerase
> extends them. Repeat thirty times and one molecule becomes a billion. The
> reason it can be automated is that the DNA survives being boiled — the
> polymerase is the fragile part, which is why the enzyme used is **Taq**, taken
> from *Thermus aquaticus*, a bacterium isolated from a hot spring in
> Yellowstone in 1969. A field trip to a geyser basin is upstream of every
> COVID test ever run.

> **And it is why ancient DNA has a limit.** DNA does not last forever; it
> fragments and its cytosines deaminate. The oldest sequences recovered so far
> come from two-million-year-old Greenland permafrost sediment, published in
> 2022, and they are tiny fragments, tens of base pairs. Cold and dry buys
> time; the chemistry still runs.

## Stacking does at least as much work

The bases' flat faces stack on one another at 3.3–3.4 Å — the measured rise in
the figure above is 3.33 Å per step — held by dispersion forces and by the
hydrophobic effect acting on the nonpolar ring faces.

**Key idea:** stacking, not pairing, is the larger contributor to duplex
stability in water.

This is initially counterintuitive, and it follows from the same argument as
protein binding: the hydrogen bonds in a base pair replace hydrogen bonds the
bases had with water, so the net gain is modest. Stacking removes nonpolar
surface from water and nothing pays it back.

The evidence is in how duplex stability is actually predicted. Nearest-neighbour
thermodynamic models parameterise **dinucleotide steps**, not individual pairs,
because the stability of a base pair depends on which pairs it is stacked
between. A 5′-GC-3′ step and a 5′-CG-3′ step contain the same two pairs and have
measurably different free energies.

## Two atoms of difference: DNA versus RNA

![DNA and RNA compared: the 2-prime hydroxyl and thymine versus uracil](/courses/biochem-warmup/dna-vs-rna.svg)

**The 2′-hydroxyl.** RNA has an OH at the 2′ position of the sugar; DNA has an
H. Everything follows from it.

- The 2′-OH is a nucleophile sitting two bonds from the phosphodiester it is
  attached to. Under base, it attacks, forming a 2′,3′-cyclic phosphate and
  cutting the chain. **RNA hydrolyses; DNA does not.** The estimated spontaneous
  half-life of an RNA phosphodiester at neutral pH and 25 °C is a few years to
  a decade; for a DNA phosphodiester it is on the order of tens of millions of
  years. Six or seven orders of magnitude, from one
  hydroxyl. RNA's *cellular* lifetime — minutes to hours — is mostly enzymatic
  rather than chemical, but the chemistry is why a disposable messenger can be
  made of RNA and an archive cannot.
- It also changes the sugar's preferred pucker, which forces RNA duplexes out of
  the B-form into A-form: wider, shorter rise, deep narrow major groove.
- And it is another hydrogen-bond donor and acceptor on every residue, available
  for the tertiary contacts that let RNA fold.

> **This is why the mRNA vaccines needed freezers.** The COVID vaccines are RNA,
> and RNA hydrolyses by the mechanism above — it needs no enzyme, only water and
> a passing hydroxide ion. The original Pfizer–BioNTech product shipped at −70 °C
> for that reason, and the lipid nanoparticle wrapped around it was there partly
> to deliver it and partly to keep it away from water. Reformulation work has
> since pushed some products to ordinary refrigerator temperatures. The entire
> cold chain that dominated news coverage in 2021 traces back to one hydroxyl
> group on carbon 2′.
>
> The same vaccines also make the *other* half of this section concrete: their
> uridines are replaced with **N1-methylpseudouridine**, a modified base that
> reduces the innate immune response to foreign RNA and improves translation.
> That substitution is a large part of why mRNA vaccines worked at all, and the
> discovery behind it — that modified nucleosides let synthetic mRNA evade
> innate immune sensors — won Katalin Karikó and Drew Weissman the 2023 Nobel
> Prize in Physiology or Medicine.

**Uracil instead of thymine.** Thymine is 5-methyluracil — uracil with a methyl
group. DNA pays for that methyl, and the reason is repair. Cytosine deaminates
spontaneously to uracil at a slow but non-negligible rate. If uracil were a
normal DNA base, the repair machinery could not tell a deamination product from
a legitimate base.

**Key idea:** because DNA uses thymine, any uracil found in DNA is damage, and
uracil-DNA glycosylase excises it. RNA, which is disposable, does
not need this and uses the cheaper base.

## RNA folds, and that is why it is hard

![Yeast tRNA-Phe: Watson-Crick pairs and the non-canonical pairs that fold it](/courses/biochem-warmup/trna-fold.svg)

DNA in a cell is nearly always double-stranded, paired with a dedicated partner.
RNA is usually single-stranded and pairs with **itself**, and that changes the
problem from reading a sequence to predicting a structure.

RNA structure is conventionally described in two layers:

- **Secondary structure** — the set of Watson–Crick helices a single strand forms
  with itself: stems, hairpin loops, internal loops, bulges. This layer is
  well-predicted. Nearest-neighbour energy models plus dynamic programming get
  most of it right, and have since the 1980s.
- **Tertiary structure** — how those helices pack against one another. This layer
  is not well-predicted, and it is where all the interesting biology lives.

The tRNA figure makes the gap concrete. Searching that structure for canonical
Watson–Crick pairs finds 21, and they are exactly the four arms of the
cloverleaf — the secondary structure. Searching agnostically for any two bases
sharing at least two hydrogen bonds finds 10 more, and those are what fold the
flat cloverleaf into an L.

Those 10 use pairing geometries the Watson–Crick rules do not cover. The
standard vocabulary is that a base has **three edges** — Watson–Crick, Hoogsteen,
and sugar — and any edge can pair with any other, in either of two relative
orientations. That gives twelve families, of which Watson–Crick is one. RNA uses
all of them, along with base triples, ribose zippers, and coordinated Mg²⁺ ions
bridging phosphates.

Two things make this genuinely harder than the protein problem, and they are
worth naming because they explain the field's timeline:

1. **Fewer building blocks, more ways to combine them.** Four bases give much
   less sequence signal than twenty amino acids, and the interactions are far
   less local.
2. **Almost no data.** The PDB holds hundreds of thousands of protein
   structures and only a few thousand RNA structures, most of them ribosomes and
   riboswitches. The training set that made protein structure prediction work
   does not exist here.

**Pitfall:** "RNA structure prediction" can mean either layer. Secondary
structure is largely solved; tertiary structure lagged protein structure
prediction by years and remains an open problem where protein monomer
prediction largely does not. Ask which layer a claim is about.

## Recap

- A nucleotide is phosphate + sugar + base. The phosphate's charge dominates the
  polymer's behaviour; the 5′/3′ numbering comes from the sugar and sets the
  direction everything is read and written in.
- Purines pair with pyrimidines, so the helix has constant width. A·T has two
  hydrogen bonds, G·C has three, and the individual bonds are of similar length —
  the difference is the count.
- Stacking contributes at least as much as pairing to duplex stability, which is
  why thermodynamic models parameterise dinucleotide steps.
- The 2′-OH makes RNA hydrolysable, A-form, and capable of tertiary contacts.
  Thymine's extra methyl makes uracil in DNA identifiable as damage.
- RNA secondary structure is largely solved; tertiary structure is not. In tRNA,
  a third of the base pairs are non-canonical, and those are the ones holding the
  fold together.

Next, the other two molecular classes a structure paper will assume you know:
lipids and glycans.
