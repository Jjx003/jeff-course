# Deeper theory: repertoire evidence and binding models

## Binding thermodynamics and kinetics

For antibody binding site $A$, ligand $B$, and bound complex $AB$,

$$K_D=\frac{[A][B]}{[AB]}=\frac{k_{off}}{k_{on}}.$$

$k_{on}$ is the association rate constant (units $M^{-1}s^{-1}$) and $k_{off}$
is the dissociation rate constant (units $s^{-1}$). A lower $K_D$ means tighter
equilibrium binding.

**Pitfall:** $K_D$ is a ratio, so it says nothing about speed. Two
interactions with equal $K_D$ can reach equilibrium and release antigen on
different timescales — the mean lifetime of a bound complex is $1/k_{off}$,
which is 1000 s for antibody A in the main article and 100 s for antibody B
despite their identical 10 nM affinity. In a
flowing mucosal environment or a short receptor-entry window, kinetics can
matter independently of equilibrium occupancy.

## Diversity is sampled, not exhaustive

The theoretical sequence space is vastly larger than the number of B cells in
one body. How much larger? The counting starts from the inherited gene
segments.

> **Derivation (combinatorial vs junctional diversity):** IMGT's human
> germline tables give roughly 38-46 functional IGHV, 23 IGHD and 6 IGHJ genes,
> so heavy-chain segment combinations number about
> $40 \times 23 \times 6 \approx 5{,}500$. Light chains add about
> $36 \times 5 \approx 180$ kappa and $30 \times 5 \approx 150$ lambda
> combinations, so pairing one heavy with one light chain gives on the order of
> $5{,}500 \times 330 \approx 2 \times 10^{6}$ — a large number, but far short
> of what is needed, and only $10^{6}$-ish.
>
> Junctional diversity is where the exponent comes from. Exonuclease trimming
> and random nucleotide addition at the two heavy-chain junctions vary the CDR3
> sequence. Even a conservative 10 effective nucleotide additions per junction
> gives a factor of $4^{10} \approx 10^{6}$ per junction, pushing the
> theoretical heavy-chain space past $10^{15}$ and the paired space far beyond
> that. An adult body holds on the order of $10^{10}$-$10^{11}$ B cells in
> total, so the realized repertoire samples a vanishing fraction of the space:
> at most one in $10^{4}$ of even the heavy-chain possibilities is present at
> any moment.

The realized repertoire is shaped by rearrangement biases,
nonproductive joins, self-reactivity checkpoints, age, infection history, and
tissue.

**Key idea:** cross-reactivity is not sloppiness, it is a requirement. With
$10^{10}$ cells covering a space of $10^{15}$ or more, useful coverage cannot
mean one unique clone per molecular surface; each clone must bind a
neighbourhood of related shapes.

## Reading a clonal tree

A repertoire lineage tree is an inference from sampled sequences. Internal
ancestors may be reconstructed, tissue sampling is sparse, and mutation count
is not a direct affinity measurement. Strong claims combine:

- paired heavy and light chains;
- recombinant expression of inferred antibodies;
- binding kinetics and functional assays;
- structural or escape evidence;
- longitudinal samples from relevant compartments.

## Selection can trade breadth for peak affinity

Germinal-center selection rewards a combination of antigen capture, access to
helper-cell signals, survival, and proliferative fitness while penalizing traits
such as self-reactivity or poor receptor expression. These contributions are not
known fixed weights, so a linear score would imply more precision than the biology
supports. The useful prediction is qualitative: changing antigen concentration,
epitope display, or helper availability changes which clones win. "Affinity
maturation" is real, but affinity is not the only trait under selection.
