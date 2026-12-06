## Four things worth carrying forward

**Pitfall (folded ≠ stable):** a protein can be folded and only just. Ten degrees
of warming or one bad mutation can undo it. "Is it folded?" and "how much margin
does it have?" are different questions, and protein engineering is almost always
about the second.

**Pitfall (the hydrophobic effect is entropic, not enthalpic):** this trips up
more people than anything else in this module. The favourable term comes from
*water being released into disorder*, not from any attraction between the greasy
side chains. If you have this backwards, cold denaturation is inexplicable.

**Anfinsen's dogma is an approximation that almost always works.** Do not worry
about the exceptions until you meet one — and when you do, the prediction tool's
own confidence score usually flags it first.

**MD and ML answer different questions.** MD: what does this protein *do* over
time? ML: what shape is it? The modern workflow uses both, in that order.

## Going deeper

- Anfinsen, *Principles that govern the folding of protein chains*, Science 1973 —
  [doi:10.1126/science.181.4096.223](https://www.science.org/doi/10.1126/science.181.4096.223).
  The Nobel lecture in paper form, and surprisingly readable fifty years on.
- Dill & MacCallum, *The protein-folding problem, 50 years on*, Science 2012. The
  best single account of where the field stood immediately before the deep-learning
  era — worth reading precisely because it predates AlphaFold2 and shows you what
  the shock was.
- Dobson, *Protein folding and misfolding*, Nature 2003. The classic introduction
  to the funnel, and to what happens when folding fails.
- [Folding@home](https://foldingathome.org/) — still running, still simulating.
- The sibling **Machine Learning for Structural Biology** track, module 2, takes
  the same material further: the three distinct "folding problems", minimal
  frustration, and φ-value analysis.
