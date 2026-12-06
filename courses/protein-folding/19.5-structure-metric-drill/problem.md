You will read these numbers for the rest of your career, usually in a table,
usually without the formula next to them. The point of this drill is to make
the arithmetic automatic so that your attention goes to whether the number is
*plausible* rather than to how it was computed.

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

Answer with a whole number unless the prompt asks for a decimal. Most items
accept a small tolerance, so round sensibly rather than reaching for a
calculator.

**Key idea:** every metric here is one of two things — an average of fractions
(GDT_TS, lDDT, precision, recovery, designability) or a smooth per-residue
decay (TM-score). Once you see which one you are looking at, the arithmetic is
immediate and the interesting question becomes what the metric is blind to.
That is what the Deep dive covers.
