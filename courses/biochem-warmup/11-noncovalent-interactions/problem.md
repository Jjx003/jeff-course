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
