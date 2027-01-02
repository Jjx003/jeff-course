## The two families

Every metric in this drill belongs to one of two families, and knowing which
tells you most of what you need about how it behaves.

**Averages of indicator fractions.** GDT_TS, lDDT, contact precision, sequence
recovery and designability all count how many things pass a threshold and
divide. They are bounded in $[0, 1]$, they are easy to reason about, and they
have a hard edge: a residue at 4.01 Å scores nothing at the 4 Å cutoff while
one at 3.99 Å scores fully. Averaging over several thresholds — as GDT_TS and
lDDT both do — softens that edge without removing it.

**Smooth per-residue decays.** TM-score is the only one here. Each residue
contributes

$$\frac{1}{1 + (d_i / d_0)^2}$$

which falls off continuously: half a point at $d_i = d_0$, a fifth of a point
at $2 d_0$, never quite zero. No residue is ever a flat miss, and no residue
can contribute more than one point however well placed it is.

That last property is what separates TM-score from RMSD.

## Why RMSD misleads and TM-score does not

**Claim.** RMSD is unbounded above and dominated by its worst residues;
TM-score is bounded and dominated by its best.

**Proof.** RMSD is $\sqrt{\frac{1}{L}\sum_i d_i^2}$. The squaring means a
single residue at distance $D$ contributes $D^2/L$ to the mean square, so a
lone badly placed residue can grow the total without limit. TM-score sums
$1/(1 + (d_i/d_0)^2)$, each term in $(0, 1]$, so one bad residue can cost at
most one point out of $L$. $\blacksquare$

The practical consequence: a model with a perfectly predicted domain and one
flexible tail sticking out at the wrong angle gets a terrible RMSD and a
respectable TM-score. Which of those you want depends on what you asked for,
but the TM-score is almost always the better summary of *did it get the fold
right*.

**Definition ($d_0$).** $d_0 = 1.24\sqrt[3]{L - 15} - 1.8$, in ångströms. The
cube root tracks the radius of gyration of a compact chain, which grows as
$L^{1/3}$. Normalising by it makes TM-score *approximately* length-independent,
so 0.5 means roughly the same thing for a 60-residue protein as for a
600-residue one. It is an empirical fit, not an exact law, and it breaks down
for very short chains (below about 20 residues the formula gives tiny or
negative values, and implementations clamp it).

| $L$ | $d_0$ (Å) |
|---|---|
| 50 | 2.26 |
| 100 | 3.65 |
| 200 | 5.27 |
| 400 | 7.22 |
| 800 | 9.64 |

**Key idea:** in the benchmark statistics behind it, TM-score above **0.5**
meant the two structures very probably shared a fold — a probability, not a
guarantee; **0.17** is what random unrelated pairs score when you compare
them residue-for-residue without hunting for an alignment. Both numbers are
empirical, from Xu & Zhang 2010, and they are the reason TM-score has a
universally understood threshold while "a good RMSD" depends entirely on the
protein. (Let a structural aligner such as TM-align search for the best
correspondence and random pairs come out nearer 0.3 instead — the floor
depends on how hard you looked, so check which number a paper is quoting
against.)

## lDDT: the one that skips superposition

GDT_TS, TM-score and RMSD all begin by superposing the two structures. lDDT
does not, and that single difference is why it behaves so differently.

For every pair of atoms *in different residues* within 15 Å in the
*reference*, lDDT asks whether the same pair is at a similar distance in the
model, at four tolerances (0.5, 1, 2, 4 Å), and averages the four preserved
fractions. (Intra-residue pairs are excluded because the bond geometry fixes
them; implementations also let you exclude near-neighbours in sequence.)

**Intuition:** superposition forces a global compromise. A two-domain protein
whose domains are each predicted perfectly but hinged at the wrong angle
cannot be superposed well — any alignment that fits one domain throws the
other off, and GDT_TS and RMSD both collapse. lDDT never superposes, so it
sees two locally correct domains and scores them as such. It is asking "is the
local environment right?" rather than "is the whole thing in the right place?".

This is exactly why **pLDDT** is a per-residue *predicted lDDT*: a confidence
score should be local, because the model's uncertainty is local. A residue
buried in a well-packed helix can be confidently placed relative to its
neighbours even if the domain it sits in might be rotated relative to the rest
of the chain.

**Pitfall:** pLDDT is confidence in the *local* geometry only. High pLDDT
everywhere does not mean domains are correctly arranged relative to one
another — that is what PAE measures, and AlphaFold reports it separately for
precisely this reason. A multi-domain prediction with pLDDT 90 throughout and a
scrambled inter-domain arrangement is a completely ordinary failure mode.

## What the pLDDT bands actually mean

| pLDDT | Conventional reading |
|---|---|
| > 90 | Backbone and side chains both reliable |
| 70–90 | Backbone reliable, side chains less so |
| 50–70 | Low confidence; treat with caution |
| < 50 | Often **disorder**, but can also mean the model simply lacks information |

That last row is the one people miss. A long stretch below 50 often marks a
region with no single structure, at least in isolation — so "the model failed
here" is not the only reading. But a low score cannot by itself tell genuine
disorder from a region the model had too little signal to place; the number is
the same in both cases, and telling them apart needs other evidence.

## Contact metrics and the top-$L/5$ convention

Contact prediction reports precision at a fixed list length rather than over
all predictions, because precision alone is trivially gamed: return three
contacts, get all three right, report 100 %.

The conventions are top-$L$, top-$L/2$ and top-$L/5$, usually split by sequence
separation — short ($6 \le |i-j| < 12$), medium ($12 \le |i-j| < 24$) and long
($|i-j| \ge 24$) range. **Long-range top-$L/5$** is the headline number in most
papers, because long-range contacts are both the hardest to predict and the
ones that actually determine the fold.

List length scales with $L$ because the number of true contacts does. A fixed
list would make long proteins look easy.

## Designability, and why it replaced recovery

**Sequence recovery** — what fraction of an inverse-folding model's output
matches the wild-type sequence — is the obvious metric and a poor one. A
backbone typically has an enormous number of sequences that fold to it, and the
wild type is one arbitrary member of that set chosen by evolution under
constraints (expression, stability, function, immune evasion) that have nothing
to do with the backbone. A design can recover only 25 % of the wild type and
still be predicted to fold back to the target.

**Self-consistency** measures the thing you actually care about: design a
sequence for a backbone, fold that sequence with a structure predictor, and
compare the refolded structure to the backbone you started from. scTM > 0.5 or
scRMSD < 2 Å is the usual pass. The *designability* of a backbone is the
fraction of its designs that pass.

**Pitfall:** self-consistency is circular. You are evaluating a design with a
predictor trained on the same data distribution as the designer, so both can be
confidently wrong in the same direction. A backbone that ProteinMPNN and
ESMFold agree on may still not fold in a tube. It is the best cheap proxy
available, not a measurement. Module 24 builds this loop.

## The recycling off-by-one

`num_recycle = 3` means **four** trunk passes: the initial one plus three
recyclings. It is easy to misquote, so check which convention a source uses.
Multiply by the number of model variants in
an ensemble to get the total forward-pass count, which is what determines your
inference bill.

## Recap

- Averages-of-fractions (GDT_TS, lDDT, precision, recovery, designability) have
  hard thresholds; TM-score is the one smooth decay.
- RMSD is dominated by its worst residues, TM-score by its best.
- $d_0$'s cube root is what makes TM-score's 0.5 threshold universal.
- lDDT skips superposition, which is why pLDDT is *local* confidence — and why
  you still need PAE.
- pLDDT below 50 is usually a prediction of disorder, not a failure.
- Recovery is a weak target; self-consistency is better and still circular.
