## Quick pH-versus-pKa calls

Almost every biochemical judgement starts with a comparison between a pH and a
pKa. Is this residue charged? Will this buffer hold? Which way will the protein
run on an ion-exchange column? None of these needs a calculator, and none of
them should take more than a couple of seconds once the reflex is built.

This drill builds the reflex. It mixes fast qualitative calls with the
arithmetic behind them.

**Answer format**

- Charge questions want an integer: `-1`, `0`, or `1`.
- Percentages want a whole number, without the `%` sign.
- Anything asking for a decimal wants one decimal place.

**Two conventions used throughout**

When the pH exactly equals the pKa, the group is half ionised, so neither charge
state dominates — answer `0`.

Net-charge questions count Asp and Glu as −1 and Lys and Arg as +1 at pH 7.4,
and leave histidine out. Histidine's pKa is close enough to physiological pH
that it does not contribute a clean integer, which is the whole reason it is
interesting.

![Fraction deprotonated against pH for three pKa values](/courses/biochem-warmup/hh-titration.svg)

The right-hand panel above is the drill in one picture.

**Key idea:** each pH unit past the pKa is another factor of ten in the ratio
of the two forms. One unit past, the minor form is already down to 9%
($1/11$); two units, 1% ($1/101$). That is why "one pH unit" is the unit
everyone reasons in.
