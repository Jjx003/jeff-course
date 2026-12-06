## The design itself

```text
Design: SRLIRKILRAIQRVLRDIERFVRK
Hydrophobic moment: 2.653  (random 24-mers average 0.54)
On-face residues:  IIIILVV
Off-face residues: KKRRRRRRR
Hydrophobic on-face 100%, off-face 0%
```

Worth pausing on. The optimiser was given a hydropathy scale, a helix
propensity scale, a wheel angle of 100° per residue and a composition prior.
It was never told what an amphipathic helix is. It returned one: a clean
hydrophobic stripe of isoleucines, leucines and valines running up one side,
and a wall of arginines and lysines on the other.

That partition is the oldest result in protein design, and it falls out of
descent on four terms. A hydrophobic moment of 2.65 against roughly 0.54 for a
random sequence of the same length is not a marginal effect.

## The stage trace

```text
  stage         score   best    fwd/bwd passes
  1 logits     +3.121  +3.121              300
  2 annealed   +3.125  +3.125              600
  3 one-hot    +2.755  +3.125              800
  4 mutation   +3.125  +3.125             1000
```

Three things to read here.

**Stage 1 does nearly all the work.** 150 steps on plain softmax logits gets to
+3.121; everything after adds 0.004. On a smooth objective the relaxation is
almost the whole method, and the later stages are about *committing* to a
discrete answer rather than improving one.

**Stage 3 makes the current sequence worse.** It drops to +2.755. This is not
a bug. The straight-through estimator evaluates the hard one-hot and
differentiates the softmax, so the gradient is the gradient of a different
function than the one being measured — a biased estimator, and the bias is
large once the softmax is nearly saturated. The `best` column absorbs it.

**Pitfall:** if your implementation returns the final iterate rather than the
best one seen, stage 3 costs you 0.37 and you would conclude that
straight-through is harmful. It is not harmful; it is unreliable, and the
standard implementations all keep a running best for exactly this reason. Try
the one-line change — it is the first exercise in the tips — because the
failure is invisible unless you look for it.

**Stage 4 finds nothing.** The discrete polish improves on nothing, because
stage 2 already landed on a local optimum of the true discrete objective. On a
rugged objective it would matter more.

## The uncomfortable comparison

```text
At L = 24, hill-climbing wins: +3.293 against +3.270.
```

Twenty lines of random single-position mutation, at the same evaluation
budget, beats the four-stage schedule. Not by much, and not seed for seed —
the best four-stage run (+3.270) clears the worst hill-climbing run (+3.210) —
but on the three-seed means hill-climbing is ahead, +3.248 against +3.173.

This module reports that because it is true, and because a module that ran
only the interesting method would have taught the opposite of the truth. The
lesson is not that BindCraft is wrong — it is that **the schedule is not
magic, and you should establish that the dumb baseline fails before reaching
for the clever thing.**

Why does hill-climbing win here? Because it measures the *true* objective at
every step, while the gradient method spends 800 of its 1,000 passes on a
relaxed surrogate and only reaches the true objective in the 200-pass polish.
With 480 entries in the gradient — and only 456 distinct single substitutions —
a thousand probes buys discrete search a thorough sweep of the neighbourhood,
and it lands on a local optimum of the exact objective rather than of a
surrogate. Not *the* optimum: the three hill-climbing seeds above finish at
+3.210, +3.293 and +3.242, so this is a good local answer found reliably, not
a global one.

## Where it inverts

```text
  length   four-stage   hill-climb   winner
      24       +3.173       +3.248   hill-climb
      60       +3.358       +3.199   four-stage
     120       +3.443       +2.908   four-stage
     240       +3.452       +2.286   four-stage
```

This is the module's real result. At a fixed budget of a thousand passes the
gradient method is essentially **flat** across a tenfold change in problem
size, while hill-climbing degrades from +3.25 to +2.29.

**Key idea:** the mechanism is an information rate. One backward pass returns
$\partial f / \partial Z_{ia}$ for all $20L$ entries — 480 numbers at $L = 24$,
4,800 at $L = 240$ — for a cost that does not grow with $L$ in any way that
matters here. One mutation trial returns one number regardless. So the
gradient method's per-evaluation advantage is proportional to the size of the
neighbourhood, and the crossover sits wherever the budget stops covering it.

Between 24 and 60 positions, on this objective, at this budget. Real binder
design runs at 60–150 designable positions against an objective costing
seconds per call, which is well past the crossover in both dimensions. That
is why BindCraft backpropagates through AlphaFold2 instead of mutating
sequences at random, and the argument is quantitative rather than aesthetic.

## What the toy leaves out

Three things separate this from the real method, and all three matter:

- **The objective is convex-ish and cheap.** AlphaFold2's confidence as a
  function of sequence is neither. Real runs need many more steps, restarts,
  and careful loss weighting to avoid degenerate optima.
- **There is no target.** BindCraft optimises an *interface* against a
  specified epitope on a specified protein. The scaffold is a means, not the
  goal.
- **There is no filter.** Optimising against a predictor's confidence is
  formally a search for adversarial inputs, and the reason the published
  method produces real binders is the independent ProteinMPNN-redesign and
  self-consistency step afterwards — the filter the optimiser could not see.

That last point closes a loop with module 21.5. There, self-consistency looked
circular because the designer and the scorer share a training distribution.
Here you can see the other half: once you *optimise directly against* the
scorer, the circularity stops being a caveat and becomes the failure mode. The
filter is not a formality bolted on at the end. It is the part that makes the
optimisation mean anything.
