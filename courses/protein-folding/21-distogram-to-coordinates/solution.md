## Reading the result

The run has six stages and each one is making a separate point. Here is what to
take from each.

### Stage 1 — the geometry is not approximate

```text
CA(i)-CA(i+1): 3.804 A
CA(i)-CA(i+3): 5.227 A
CA(i)-CA(i+4): 6.400 A
```

These are not fitted or tuned. They fall out of three bond lengths, three bond
angles and two torsions per residue. The 3.80 Å CA–CA spacing in particular is
one of the most reliable numbers in structural biology — it varies by under
0.05 Å across essentially every residue in every protein, because it is set by
the planar peptide bond and not by anything conformational.

If you measure the CA–CA–CA–CA pseudo-dihedral along the helix you get about
$+51°$, which is the signature of a **right-handed** α-helix. That sign is
worth checking whenever you write backbone-building code, because getting it
wrong produces a structure that is internally consistent, passes every distance
check, and is chemically impossible.

### Stage 2 — how much information a distogram carries

```text
Mean per-pair entropy: 1.583 nats (uniform would be 3.689)
```

Each pair's distribution carries about $3.689 - 1.583 = 2.1$ nats, or 3 bits,
of information relative to knowing nothing. Multiply by 215 scored pairs and
the distogram is supplying at most about 650 bits of constraint on 52 free
torsion angles — an upper bound, because neighbouring pairs are heavily
correlated rather than independent. That ratio — heavily over-determined — is
why the optimisation works at all, and it is also why the method degrades so sharply on proteins where the
MSA is shallow and the predicted distributions are broad.

Note that only 215 of the 300 eligible pairs are scored. The other 85 are more
than 22 Å apart and fall off the end of the binned range. For a compact
globular domain that fraction would be much smaller; for a long fibrous protein
it would be most of the matrix, which is a structural reason to expect
distogram methods to have less to work with on elongated targets — an argument
from the geometry, not a number anyone published.

### Stage 3 — the gradient check is not optional

```text
Max relative error vs finite difference: 3.3e-06
```

$10^{-6}$ is what correct analytic gradients look like against a central
difference with $h = 10^{-5}$: the error is dominated by the $O(h^2)$
truncation of the finite difference, not by anything wrong with your code.

The reason this stage is in the module at all is that a *wrong* gradient does
not announce itself. L-BFGS with a subtly bad gradient still runs, still
reports convergence, and still returns a structure. It just returns a worse
one, and you have no way to tell. Checking against finite differences takes
twenty-four extra function evaluations — twelve randomly chosen coordinates,
two evaluations each for the central difference — and removes an entire
category of silent failure.

### Stage 4 — what a rugged landscape looks like

```text
        3    -516.1    0.19   0.969
        5    -453.0    2.68   0.573
```

Three of eight restarts land at 0.19 Å. One gets stuck at 2.68 Å. The rest are
scattered between. This spread is the honest picture of non-convex optimisation
in torsion space, and it does not go away with a better optimiser — it is a
property of the objective, not the algorithm. The only reliable remedy is more
restarts.

Notice too how RMSD and TM-score disagree about *how* bad the bad ones are.
Restart 5 has an RMSD of 2.68 Å, which sounds nearly fine, and a TM-score of
0.573, which says the fold is only just recognisable. TM-score is the more
honest of the two here because it does not let a handful of badly placed
residues dominate.

### Stage 5 — the number that matters

```text
Native energy at the true torsions: -514.7
Lowest-energy restart: 7 (energy -516.1)
```

**Pitfall:** the best restart's energy is *lower* than the native structure's.
That is not a bug and it is not the optimiser cheating. The potential was built
from a binned, Gaussian-blurred description of the native, and the structure
that best fits that description is not quite the native. Binning at 0.5 Å and
blurring at 0.6 Å is enough to move the optimum by about 0.2 Å.

This gap is a permanent feature of predict-then-optimise pipelines: **the thing
you minimise is never the thing you want.** Here it costs 0.19 Å. With a real
network's uncertainty it costs a great deal more, and no amount of optimiser
effort recovers it — the information is simply not in the distogram.

The genuinely useful result is the last line. Choosing purely by energy — the
only thing available at prediction time — picked a structure indistinguishable
from the best one available. The energy is a usable proxy for accuracy. That
correlation is what makes the whole approach viable, and its descendants are
pLDDT and pTM.

### Stage 6 — the blind spot

```text
Energy of the native fold:   -514.6867
Energy of its mirror image:  -514.6867
Difference: 0.0000
```

Exactly zero, because reflection preserves every pairwise distance. The
distance term cannot express chirality at all, so on this objective a
left-handed all-α protein — a molecule that does not exist — scores identically
to the real one.

The RMSD between the two is only 3.53 Å, which is smaller than you might
expect. That is an artefact of the toy: a two-helix hairpin is nearly its own
mirror image after superposition. For a real domain with β-sheets and a packed
core the mirror is unmistakably different, and the energy is still identical.

What keeps the optimisation out of the mirror basin is the torsion
initialisation — the *second* network. Remove it (exercise 1 in the tips) and
some restarts converge to the wrong hand with a perfectly competitive energy.
This is precisely why AlphaFold1 needed a torsion predictor alongside its
distance predictor, and it is the cleanest available demonstration that a
distogram is not a structure.

## The seam

Step back and look at what you built: a neural network's output, a hand-written
potential, and a general-purpose optimiser, bolted together. The join between
stage 2 and stage 4 is a hard boundary — information flows across it in one
direction only. If the distogram is wrong, the optimiser reproduces the error
faithfully and confidently.

That boundary is what AlphaFold2 deleted. Its structure module emits
coordinates directly, the structural hypothesis flows *back* into the trunk on
each recycling pass, and the entire path from MSA to atoms is differentiable.
The AlphaFold2 and ESMFold modules took that architecture apart; this module
is the thing it replaced, and the reason a 0.19 Å reconstruction here is not the same
achievement as a 0.19 Å prediction there.
