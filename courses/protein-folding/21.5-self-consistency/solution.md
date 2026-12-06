## Part 1 — the backbone is genuinely a bundle

```text
Radius of gyration: 9.15 A (globular reference for L=50: 9.73 A)
Closest non-local CA pair: 4.99 A
Long-range contacts (<8 A, |i-j| >= 6): 63
Burial within 10 A: min 9, max 28, mean 16.6
```

Worth checking rather than assuming. Three ideal helices joined by arbitrary
loops would sprawl; these loop torsions were fitted to minimise the radius of
gyration under a no-clash penalty, and the result is *slightly more compact
than the empirical globular estimate* $R_g \approx 2.2 L^{0.38}$ for 50
residues. The 4.99 Å closest non-local contact confirms nothing is
interpenetrating, and 63 long-range contacts is a real tertiary core rather
than three helices lying side by side.

The burial range 9–28 is the number that matters for part 2. A designer
conditioned on burial needs burial to *vary*; an extended chain where every
residue sees a dozen neighbours offers nothing to condition on.

## Part 2 — the design signal is real

```text
Hydrophobic at the 12 most buried positions:  100%
Hydrophobic at the 12 most exposed positions: 0%
Mean pairwise identity among designs: 32%
Mean agreement with the modal sequence: 45%
```

A clean partition, from about fifteen lines of arithmetic and no training
data. This is the oldest idea in protein design — hydrophobic in, polar out —
and it is the part of an inverse-folding model's behaviour that is visible at
the level of single positions. What ProteinMPNN adds is everything *else*:
specific packing between side chains, backbone geometry preferences, and the
correlations between positions that a per-position model cannot express.

The two identity numbers are worth separating. **32 % mean pairwise identity**
between designs means the sampler is producing genuinely different sequences,
not twelve copies of one answer with noise. **45 % agreement with the modal
sequence** is what you would call "recovery" if the modal sequence were a wild
type. It is not — and the exercise prints the reminder because the instinct to
read that number as a quality score is strong and wrong here.

## Part 3 and 4 — the headline result

```text
scRMSD reaches 2.0 A at 3.52 deg of noise
scTM reaches 0.50 at 5.36 deg of noise
At scTM = 0.50 the scRMSD is 3.02 A
```

The two standard pass marks sit in different places. At $L = 50$, passing
scTM > 0.5 admits structures at 3.02 Å — 50 % looser than the scRMSD < 2 Å
line. On the twelve-point sweep, seven members pass the RMSD test and nine
pass the TM test.

**Pitfall:** this is not a fixed conversion factor. It depends on $d_0$, which
grows as $L^{1/3}$, while the 2 Å RMSD line does not move. At $L = 200$,
$d_0 = 5.27$ Å and the divergence is far larger. It also depends on the shape
of the error, which part 5 demonstrates directly. There is no general "scTM
0.5 equals X ångströms" — you have to know the length and the failure mode.

The practical upshot: when a design paper reports designability, find out which
criterion it used before comparing it to anything.

## Part 5 — where they come apart

```text
 twist   scRMSD    scTM   <2A   >0.5
    30     2.77   0.537    no   yes

  Residues within 1 A of the target: 7 of 50
  Residues beyond 4 A: 7
  Those 7 carry 48% of the mean square deviation,
  but can cost at most 14% of the TM-score.
```

One torsion, uncompensated, at the second loop. Everything before it is
*exact*; the last helix swings out. This is the characteristic structure-
prediction failure and the characteristic design failure alike — a correct
fold with a misplaced piece.

The arithmetic tells the whole story. Seven residues, 14 % of the chain, carry
48 % of the mean square deviation. RMSD averages squares, so those seven
dominate it and the model fails. TM-score caps each residue's contribution at
one point, so those seven can cost at most 14 % and the 43 residues inside
4 Å still count — the model passes.

**Key idea:** neither metric is wrong; they answer different questions. RMSD
asks "is every atom where I put it?" and TM-score asks "is this the same
fold?". For a rigid scaffold you want the first. For a binder whose terminus is
flexible anyway, the second. The mistake is reporting one while meaning the
other.

Notice also what superposition does here. Kabsch finds the rotation minimising
total squared deviation, so it *compromises*: it tilts slightly to share the
error between the correct two-thirds and the swung-out third. That is why only
7 residues land within 1 Å even though 33 of them are geometrically perfect
relative to each other. An lDDT-style score, which never superposes, would see
the correct part as correct — which is exactly the argument module 19.5 makes
for why AlphaFold's confidence head predicts lDDT rather than GDT.

## What this module cannot tell you

Every number above is real, and none of them is evidence that any sequence
folds. The ensemble in part 3 was built by perturbing the target by a chosen
amount; nothing here inferred a structure from a sequence.

That separation is deliberate, and it maps onto a real limitation rather than
just a compute budget. Even with ESMFold wired in — the tips have the code —
the loop would still be **circular**: a design from a model trained on the PDB,
scored by a model trained on the PDB, agreeing about a fold that resembles the
PDB. The Deep dive works through the four specific ways that bites, and the
short version is that self-consistency is a filter you run before spending
money, not a measurement of anything.

What the published campaigns show is a funnel: BindCraft narrows hundreds to
thousands of trajectories down to a hundred designs that pass its in-silico
filters, orders a handful of the highest-ranked of those — its own
recommendation is ten per target — and reports 10–100 % of the designs tested
binding. The filter decides what gets made; it is not the evidence. Module 22
is about the loop that supplies the evidence, and module 22.5 is about what
happens when you start optimising *against* the filter directly.
