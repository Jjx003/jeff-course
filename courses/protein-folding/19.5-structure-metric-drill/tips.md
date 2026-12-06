## Doing these in your head

**Averages of four percentages** (GDT_TS, lDDT). Add the four and divide by
four, but do it by spotting pairs that sum to a round number. For
$35 + 60 + 80 + 95$: pair the 35 and 95 to get 130, the 60 and 80 to get 140,
total 270, so 67.5 → 68. Faster than adding left to right.

**$d_0$**. Learn the anchors rather than the formula: **50 → 2.3, 100 → 3.7,
200 → 5.3, 400 → 7.2**. Between them, interpolate — the cube root is slow
enough that linear interpolation is accurate to a couple of tenths of an
ångström over these gaps. Doubling $L$ multiplies $d_0 + 1.8$ by
$\sqrt[3]{2} \approx 1.26$, which is the quickest way to extend the list:
800 → $1.26 \times 9.0 - 1.8 = 9.6$.

**TM-score contribution**, $1/(1 + (d/d_0)^2)$. Anchors, not the formula:
$d = d_0/2$ gives 80 %, $d = d_0$ gives 50 %, $d = 1.5\,d_0$ gives 31 %,
$d = 2 d_0$ gives 20 %, $d = 3 d_0$ gives 10 %. Do not drop the 1.5 anchor —
the curve is convex across that gap, so interpolating straight from 50 % to
20 % overshoots by three or four points, which is enough to miss the
tolerance. Between the other anchors, straight-line interpolation is fine.

**Percentages of a length**. $x\%$ of $L$ is easier as $L/100 \times x$. For
240 residues at 85 %: $2.4 \times 85 = 204$.

**Weighted means**. Do not compute $(a p_a + b p_b)/(a+b)$ directly. Take the
lower value as a base and add the weighted gap: with 180 residues at 90 and 60
at 40, the answer is $40 + \frac{180}{240}(90 - 40) = 40 + 37.5 = 77.5$. One
multiplication instead of two.

**Distogram bin indices**. Bin width 0.5 Å from 2 Å means the index is
$2(d - 2)$, rounded down, plus one. For 14.25 Å: $2 \times 12.25 = 24.5$, floor
24, so bin 25.

**Recycling**. Always add one. `num_recycle = r` is $r + 1$ passes.

## Common mistakes

- **GDT_HA for GDT_TS.** Both average four thresholds; GDT_TS uses
  1/2/4/8 Å and GDT_HA uses 0.5/1/2/4 Å. GDT_HA is always the lower number on
  the same model. If a paper's GDT looks surprisingly low, check which one.
- **Forgetting that RMSD is not a percentage.** It has units and no upper
  bound. "RMSD 85" is not a thing.
- **Treating precision as accuracy.** A contact predictor's precision at
  top-$L/5$ says nothing about the contacts it did not list.
- **Averaging pLDDT across a chain with a long disordered tail** and then
  quoting the mean as if it described the folded part. The weighted-mean items
  in this drill exist to make that intuition concrete.
- **Off-by-one on bin indices.** Whether the first bin is 0 or 1, and whether
  a distance exactly on an edge rounds up or down, differs between codebases.
  This drill uses 1-based with edges rounding up.

## Going deeper

- **Zhang & Skolnick, 2004** — *Scoring function for automated assessment of protein structure template quality* — [https://doi.org/10.1002/prot.20264](https://doi.org/10.1002/prot.20264). The TM-score paper, including the derivation of $d_0$.
- **Xu & Zhang, 2010** — *How significant is a protein structure similarity with TM-score = 0.5?* — [https://doi.org/10.1093/bioinformatics/btq066](https://doi.org/10.1093/bioinformatics/btq066). Where the 0.5 and 0.17 thresholds come from. Short and worth reading in full.
- **Mariani et al, 2013** — *lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests* — [https://doi.org/10.1093/bioinformatics/btt473](https://doi.org/10.1093/bioinformatics/btt473). The metric AlphaFold's confidence head was trained to predict.
- **Zemla, 2003** — *LGA: a method for finding 3D similarities in protein structures* — [https://doi.org/10.1093/nar/gkg571](https://doi.org/10.1093/nar/gkg571). The GDT implementation CASP actually runs.
- **AlphaFold DB FAQ on confidence** — [https://alphafold.ebi.ac.uk/faq](https://alphafold.ebi.ac.uk/faq). The canonical statement of the pLDDT bands and of the pLDDT-versus-PAE distinction.

## Where these show up next

Module 21.5 builds the self-consistency loop that the designability item
describes, and implements TM-score with a real Kabsch superposition and the
length-dependent $d_0$, rather than the fixed-$d_0$ approximation from module
19. Module 14.5 is where the distogram
binning items come from. The recycling item is module 15's architecture, and
the reason it is in a metrics drill at all is that it is the arithmetic you
need to sanity-check any reported inference cost.
