## Hints

- `10 ** (pH - pka)` is the only exponential term you need.
- The protonated fraction should always be between 0 and 1.
- Acidic groups become more negative as pH rises.
- Basic groups become less positive as pH rises.
- `net_charge` should sum `group_charge` over every group name in the input
  list.

## Sanity checks on your implementation

- At `pH = pka`, `protonated_fraction` must return exactly 0.5.

**Pitfall:** the 0.5 check cannot catch a flipped exponent —
`1 / (1 + 10 ** (pka - pH))` also returns 0.5 at `pH = pka`. It catches a
missing `1 +` or a wrong base. Use the two limits below to catch the sign.

- An acidic group's charge must be monotonically decreasing in pH, and a basic
  group's monotonically decreasing too — both move from positive-or-neutral
  toward negative-or-neutral as protons leave.
- At pH 0 every group should be at its protonated extreme; at pH 14 every group
  at its deprotonated extreme. Those two limits catch most sign errors.
- Net charge for glycine should cross zero at 5.97 with pKa values 2.34 and
  9.60. If your curve crosses somewhere else, you have an off-by-one in which
  groups are acidic.

## Going deeper

- Try changing histidine's pKa from 6.0 to 7.0 and rerun the script. Notice how
  much its pH 7 charge changes — this is the sensitivity that makes histidine
  the residue most often responsible for a protein's pH-dependent behaviour, and
  also the residue whose protonation state is most often assigned wrongly in a
  simulation setup.
- Add a `pi(groups)` function that finds the zero crossing by bisection between
  pH 0 and 14. It is six lines, and it reproduces the isoelectric points in the
  figure above.
- Think ahead to protein folding: burying a charged group in a nonpolar core is
  expensive unless another interaction compensates for it. That cost is exactly
  the pKa shift table in the theory tab, read as energy instead of as pH.

## Reference

- Nielsen, Gunner and García-Moreno (2011), "The pKa Cooperative: a collaborative
  effort to advance structure-based calculations of pKa values", Proteins 79:3260
  — including the buried-lysine case.
- Olsson et al. (2011), "PROPKA3", J Chem Theory Comput 7:525. The empirical
  predictor most pipelines call before a simulation.
