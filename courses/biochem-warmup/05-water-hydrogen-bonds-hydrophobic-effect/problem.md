## Water is the background force field of biology

Most biomolecules operate in water. That sounds ordinary until you remember
that water is not passive space. It is polar, cohesive, hydrogen-bonded, and
constantly reorganizing around every exposed surface.

Protein folding, membrane formation, ligand binding, and DNA structure all
depend on what water can and cannot comfortably solvate.

## Water structure

Water has two polar O-H bonds and two lone pairs on oxygen. Its electron groups
are arranged roughly tetrahedrally, giving a bent molecule with a strong dipole.

![Water molecules connected by hydrogen bonds](/courses/biochem-warmup/water-hbond-network.svg)

Each water molecule can, in principle:

- donate two hydrogen bonds through its O-H hydrogens.
- accept two hydrogen bonds through oxygen lone pairs.

Liquid water is not a static lattice. Hydrogen bonds break and reform rapidly,
but the network is structured enough that disrupting it has thermodynamic
consequences.

## Hydrogen-bond geometry

A hydrogen bond is strongest when the donor, hydrogen, and acceptor are close
to linear:

```text
D-H ... A
```

where `D` is a donor atom such as O or N, and `A` is an acceptor atom such as O
or N with a lone pair.

Good hydrogen bonds are directional. This matters in proteins because backbone
hydrogen bonds are not generic sticky contacts; helices and sheets work because
the atoms line up in repeatable geometries.

### You can see the geometry with the naked eye

![Macro photograph of a single natural snowflake showing six-fold symmetry](/courses/biochem-warmup/snowflake-macro.jpg)

Six arms. Always six, never five or seven. That is the tetrahedral geometry from
the bonding module, propagated outward a few million times.

Each water molecule donates two hydrogen bonds and accepts two, and those four
directions point at the corners of a tetrahedron. Tile that rule through space
and you get ice I<sub>h</sub> — a hexagonal lattice. The snowflake's arms grow
along the lattice's crystallographic axes, so the macroscopic symmetry is the
molecular symmetry, scaled up by a factor of about ten million.

> **The gaps are the point.** A tetrahedral lattice is an inefficient way to
> pack spheres — it leaves open channels. So ice (0.917 g/cm³ at 0 °C) is
> about 8% *less* dense than liquid water — water expands by about 9% when it
> freezes — and it floats. Almost every other substance sinks in its own
> melt. Because ice floats, lakes and oceans freeze from the top down and
> insulate the water underneath instead of freezing solid from the bottom up,
> which is a fairly direct precondition for aquatic life surviving winters. When
> ice melts, the lattice partly collapses and the molecules pack *closer* —
> which is why liquid water reaches maximum density not at its freezing point
> but at 4 °C.

## Solvation shells

When an ion or polar group is exposed to water, nearby water molecules orient
around it. This local arrangement is a **solvation shell**.

- Around a cation, water oxygens point inward.
- Around an anion, water hydrogens point inward.
- Around polar neutral groups, water aligns to donate or accept hydrogen bonds.

These interactions are often favorable enough that moving a charged group from
water into a nonpolar protein interior is costly unless the protein supplies
replacement interactions.

## The hydrophobic effect

Nonpolar groups do not form strong hydrogen bonds with water. Water can still
surround them, but it must give up some freedom to maintain its own hydrogen
bond network near the nonpolar surface.

When several nonpolar groups cluster together, the total nonpolar surface area
exposed to water decreases. Fewer water molecules are forced into constrained
solvation shells, and the system gains entropy. To weigh an entropy gain
against heat released or absorbed, chemists use one bookkeeping quantity:

**Definition (Gibbs free energy change):** for a process at constant
temperature and pressure, $\Delta G = \Delta H - T\Delta S$, where $\Delta H$
is the enthalpy change (heat absorbed), $\Delta S$ the entropy change, and $T$
the absolute temperature in kelvin. The process runs spontaneously when
$\Delta G < 0$.

Clustering makes $\Delta S$ positive, so the $-T\Delta S$ term pushes
$\Delta G$ down even when $\Delta H$ is near zero.

**Key idea:** the hydrophobic effect is not mainly because nonpolar groups
strongly attract each other. It is largely because water prefers not to
organize around exposed nonpolar surface.

### The evidence: watch it change with temperature

That claim — *entropy, not enthalpy* — sounds like a story until you look at how
the transfer free energy behaves as you heat the system.

![Enthalpy, entropy and free energy of transferring benzene from pure liquid benzene into water, against temperature](/courses/biochem-warmup/hydrophobic-effect-temperature.svg)

Every curve in it describes moving benzene *out of* liquid benzene and *into*
water — the unfavourable direction, so $\Delta G$ is positive throughout.
Three things in that figure are worth sitting with.

**Near 295 K, $\Delta H$ passes through zero.** At that temperature, dissolving
benzene in water releases essentially no heat. The whole unfavourability is
$-T\Delta S$. There is no enthalpic story available at all, which is about as
direct as evidence gets that this is a solvent-ordering effect.

**$\Delta G$ barely moves across the whole range** while $\Delta H$ and
$-T\Delta S$ swing by tens of kJ/mol in opposite directions. The effect stays
roughly constant in strength while completely changing its character — entropic
when cold, enthalpic when hot.

**The signature is a large positive $\Delta C_p$.** $\Delta C_p$, the change
in heat capacity, is the slope of $\Delta H$ with temperature, and it is large
and positive here (about 225 J mol⁻¹ K⁻¹) because the ordered water shell can
absorb heat by melting. A positive $\Delta C_p$ on exposing nonpolar surface
to water — equivalently a negative one on burying it — is the fingerprint of
the hydrophobic effect, and it shows up in every protein folding calorimetry
experiment as the large positive $\Delta C_p$ of unfolding. It also predicts something counterintuitive:
because $\Delta G$ of folding is curved rather than linear in $T$, proteins can
unfold on **cooling** as well as on heating. Cold denaturation is real, it is
usually below 0 °C for natural proteins, and it falls straight out of this plot.

## Amphipathic molecules

An **amphipathic** molecule has both polar and nonpolar regions. This split
creates self-assembly:

- fatty acids form micelles or membranes.
- phospholipids form bilayers.
- proteins bury many nonpolar side chains while exposing polar and charged
  groups.

![A lipid micelle with hydrophilic surface and hydrophobic interior](/courses/biochem-warmup/lipid-micelle.svg)

The key is not "water hates oil" as an emotion. The key is that water's own
hydrogen-bond network makes some arrangements more favorable than others.

> **Soap is this module, and so is why washing your hands works.** A soap
> molecule is a fatty acid with a charged head: nonpolar tail, polar end. Drop
> it in water and it does exactly what the figure above shows — assembles into
> micelles with the tails hidden. When grease is present, the tails prefer the
> grease and the micelle forms around it instead, leaving a charged surface that
> water is happy to carry away.
>
> The same molecule also destroys enveloped viruses, including influenza and
> SARS-CoV-2, and for the same reason. Those viruses wrap themselves in a lipid
> bilayer stolen from the host cell, held together by nothing but the hydrophobic
> effect. Surfactant tails insert into the bilayer, the assembly's energetic
> justification disappears, and the envelope falls apart. Twenty seconds of soap
> is a thermodynamics argument.

> **Detergent enzymes exist because of the same trade.** Look at the back of a
> laundry detergent box and you will usually find proteases, lipases, and
> amylases. They work at 30 °C because the alternative — hot water — costs
> energy, and they work in the presence of surfactant because they have been
> engineered to survive it, which is genuinely hard given that the surfactant is
> attacking the protein's own hydrophobic core by the mechanism just described.

## Why nonpolar groups bury

Inside many soluble proteins, hydrophobic residues such as Val, Leu, Ile, Met,
Phe, and Trp are enriched in the core. Polar and charged residues are enriched
on the surface.

![Kyte-Doolittle hydropathy against burial for every residue in lysozyme](/courses/biochem-warmup/burial-and-hydropathy.svg)

The figure measures this in one real protein. Count how many neighbours each
residue has within 10 Å — a crowded residue is a buried one — and plot that
against hydropathy. The correlation is +0.45: the most buried quartile averages
+1.29 on the Kyte–Doolittle scale, the most exposed averages −2.13.

Both halves of that result matter. The trend is the hydrophobic effect made
visible without any modelling. The scatter around it is everything the trend
does not explain, and it is not noise:

This pattern is statistical, not absolute. A buried polar group can be stable
if it forms hydrogen bonds or salt bridges. A hydrophobic patch can remain
surface-exposed if it binds a membrane, another protein, or a ligand.

**Pitfall:** a correlation of 0.45 means burial explains only about 20% of the
variance in hydropathy ($0.45^2 \approx 0.20$). Treat "hydrophobic means
buried" as a strong prior and never as a rule — the exceptions are usually
where the function is.

Still, the baseline rule is powerful:

**Key idea:** in water, burying nonpolar surface can be favorable because it
releases ordered water.

That rule is one of the first physical reasons a protein sequence can collapse
from an extended chain into a compact fold.

## Recap

- Water is polar and forms a dynamic hydrogen-bond network.
- Hydrogen bonds are directional and geometry-sensitive.
- Solvation shells organize water around ions and polar groups.
- The hydrophobic effect is largely an entropy effect of water release.
- Amphipathic molecules self-organize by exposing polar regions and hiding
  nonpolar ones.

Next, these ideas will combine with amino acid chemistry to explain why protein
sequences have folding preferences.
