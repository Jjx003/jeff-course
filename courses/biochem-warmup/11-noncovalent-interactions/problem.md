## Noncovalent interaction check

Protein structure is held together by many individually weak interactions.
No single hydrogen bond or van der Waals contact explains a fold by itself;
specificity and stability come from networks of contacts that fit the local
environment.

![Map of noncovalent interactions in a binding pocket](/courses/biochem-warmup/noncovalent-interactions-map.svg)

## The scale to have in mind

![Energy scale of covalent and noncovalent interactions against RT and total fold stability](/courses/biochem-warmup/interaction-energy-scale.svg)

Two readings from that scale, and both are worth arguing with before you accept
them.

**Covalent bonds are two orders of magnitude above everything else.** A C–C bond
is around 350 kJ/mol; the strongest noncovalent interaction in a protein is
maybe 20. That gap is why covalent structure is fixed while conformation is
fluid, and why a disulfide is categorically different from a salt bridge rather
than merely stronger.

**Every noncovalent term is within an order of magnitude of $RT$.** At body
temperature $RT$ is 2.6 kJ/mol, so a van der Waals contact is barely
distinguishable from thermal noise and even a good hydrogen bond is only a few
$RT$. Folds are held together by hundreds of interactions each of which the
solvent could break on its own — which is exactly why fold stability lands at
20–60 kJ/mol rather than at the sum of its parts.

## The weakest interaction on the list, holding up a lizard

![Close-up of the underside of a gecko's foot pressed flat against glass, showing ridged lamellae](/courses/biochem-warmup/gecko-foot-on-glass.jpg)

Van der Waals contacts are at the bottom of that ladder — under 4 kJ/mol each,
barely above thermal noise. A gecko climbs glass with them.

The trick is entirely in the number of contacts. Each toe carries ridges called
lamellae, each lamella carries hundreds of thousands of hairs called setae, and
each seta splits at its tip into hundreds of spatulae a couple of hundred
nanometres across. A single foot ends in something like a billion contact
points, and because the spatulae are soft and tiny they conform to the surface's
roughness, so nearly all of them actually touch.

Measurements on single setae scale up to an adhesive capacity of roughly 100 N
per foot — a few hundred times the animal's weight. There is no glue, no
suction, and no electrostatic charge required; there is only a very large number
of very weak interactions that each need the two surfaces to be within a few
ångströms.

> **This is the protein-folding argument in a different body.** No single
> hydrogen bond, salt bridge or packing contact explains a fold. Hundreds of
> them, each worth a few $RT$, sum to something that holds — and, like the
> gecko's foot, the whole thing releases the moment the geometry changes. A
> gecko detaches by peeling its toes at an angle that breaks the contacts a few
> at a time. A protein unfolds the same way.

## Why context changes everything

The single number attached to an interaction type is nearly useless without its
environment. Electrostatics makes this most visible:

![Coulomb energy against distance for three dielectric environments](/courses/biochem-warmup/electrostatics-screening.svg)

Coulomb's law puts the energy at $q_1 q_2 / (4\pi\varepsilon_0 \varepsilon r)$,
and $\varepsilon$ ranges from about 4 in a dry protein core to 80 in bulk water —
a factor of twenty, before salt screening adds more on top. A salt bridge at
4 Å is worth around 87 kJ/mol buried at $\varepsilon = 4$ and only a few kJ/mol
on the surface in physiological salt.

That is the quantitative version of a fact you will use constantly: **surface
charge mutations usually do nothing measurable, and buried ones usually do a
great deal.** The same two atoms, the same distance, two completely different
answers.

This quiz checks the core ideas:

- hydrogen-bond donors, acceptors, distance, and geometry,
- salt bridges and dielectric screening,
- van der Waals packing,
- pi stacking and cation-pi interactions,
- desolvation costs,
- and why buried polar groups need partners.

Use the best chemical answer, not just the strongest-sounding interaction.
