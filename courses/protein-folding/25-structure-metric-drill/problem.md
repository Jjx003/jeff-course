These numbers turn up constantly in papers and tables, usually without the
formula next to them. The point of this drill is to make the arithmetic
automatic so that your attention goes to whether the number is *plausible*,
and to what it cannot tell you, rather than to how it was computed.

Fourteen item types, drawn at random with fresh parameters each time:

- **RMSD** from per-residue deviations, and why the largest one dominates.
- **TM-score** — the $d_0$ length correction, and a single residue's
  contribution.
- **GDT_TS** and **lDDT** from their four thresholds.
- **pLDDT** — confident-residue counts and weighted means across domains.
- **Contact precision** and the top-$L/5$ convention.
- **Designability** from self-consistency, and **sequence recovery**.
- **Distogram** bin widths and bin indices.
- **Recycling passes** — the off-by-one that catches everyone.

**Notation used in the prompts:** $L$ is the number of residues in the chain;
$d_i$ is how far residue $i$ sits from its reference position, in ångströms
(Å, a tenth of a nanometre); $d_0$ is TM-score's length-dependent distance
scale, given in the prompt when you need it. Top-$L/5$ means "score only the
$L/5$ highest-ranked predictions". scTM is the TM-score between a designed
backbone and the structure predicted for its designed sequence (module 24).
A *distogram* is a histogram of predicted distances split into equal bins;
`num_recycle` counts extra passes after the first one.

Answer with a whole number unless the prompt asks for a decimal. Most items
accept a small tolerance, so round sensibly rather than reaching for a
calculator.

**Warm-up before the timer.** Two deviations are 0 and 4 Å. Their mean is 2 Å, but their RMSD is larger: square each number (0, 16), average (8), then take the square root (about 2.83 Å). If you got 8, you stopped one step early.

For a percentage, name the denominator first. If 7 of the top 10 predictions are correct, precision is 7/10 = 70%, even if there were hundreds of predictions outside the top 10.

**Pitfall:** getting the arithmetic right is not the same as the number being
meaningful. Each of these is a summary with blind spots, like a class average
that hides one failing student. RMSD is dragged by a single outlier. pLDDT is
a model's *self-estimate*, not a measurement. Designability asks whether two
models agree, not whether anything was made or tested. A threshold such as
TM-score 0.5 is a rule of thumb fitted to benchmark statistics, not a sharp
boundary. The parameters here are synthetic, so the drill tests arithmetic and
cannot tell you how often these situations occur in real data.
