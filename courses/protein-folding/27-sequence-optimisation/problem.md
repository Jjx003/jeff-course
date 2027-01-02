**Before the math:** an objective is the number a program tries to improve. A proxy is a number we hope reflects something else. A student can raise a practice-test score by memorizing the questions without learning to answer new ones. The score improved, but the broader claim still needs evidence. Keep those two claims separate here.

Module 23 designed by **sampling** — draw from a model's conditional
distribution. Module 26 designed by **preference** — nudge a model towards
sequences an assay liked. This module designs by **optimisation**: write down
what you want as a differentiable function, and descend it.

That is what BindCraft does, and what hallucination methods before it did. The
obstacle is immediate and structural: a sequence is 20 discrete choices per
position, and gradient descent needs something continuous. The fix is a
four-stage schedule that relaxes the problem, solves the relaxed version, and
then squeezes the answer back onto the discrete points.

## What to build

1. **A differentiable objective** over relaxed sequences.
2. **Stage 1 — logits.** Unconstrained parameters through a plain softmax.
3. **Stage 2 — annealing.** Same, with the softmax temperature decayed towards
   zero.
4. **Stage 3 — straight-through.** Forward pass sees a hard one-hot; the
   backward pass differentiates the softmax anyway.
5. **A discrete hill-climbing baseline**, to find out whether any of the above
   was worth it.

## The objective

You are designing a 24-residue **amphipathic helix** from nothing — no
scaffold, no MSA, no wild type. Four terms, all real and all differentiable in
the relaxed sequence $X \in \mathbb{R}^{L \times 20}$:

$$f(X) = \mu(X) + 0.8\,P(X) + 0.15\,\Pi(X) - 0.5\,D_{\mathrm{KL}}(\bar{x} \,\|\, \pi)$$

- $\mu$, the **Eisenberg hydrophobic moment** at 100° per residue: the length
  of the vector sum of per-residue hydropathies placed around a helical wheel.
  Large when the hydrophobic residues land on one face.
- $P$, mean **helix propensity** from the Pace & Scholtz scale, negated so
  that higher is better.
- $\Pi$, **face packing**: hydrophobic residues three and four apart sit on the
  same side of the helix, so the $i,i{+}3$ and $i,i{+}4$ products reward a
  continuous stripe rather than scattered patches. This term is quadratic in
  $X$, which is what makes positions genuinely interact.
- $D_{\mathrm{KL}}$, the divergence of the design's composition from natural
  abundance, subtracted, so the optimiser cannot win by emitting poly-anything.

**Key idea:** the relaxation is the whole trick. At a vertex of the simplex,
$X$ is an ordinary sequence. In the interior it is a *superposition* — position
7 is 40 % leucine and 30 % isoleucine at once, which is not a molecule. The
objective is still defined there, it is smooth there, and the smooth path
between vertices is what gradient descent walks along.

**Pitfall:** the objective is a hand-written stand-in. BindCraft's real
objective is AlphaFold2's confidence and interface metrics, which costs a
forward *and backward* pass through AlphaFold2 per step. Nothing here predicts
a structure. What transfers is the schedule and the analysis of when it pays.

## Expected output

```text
The objective
  Designing 24 residues from scratch: an amphipathic helix.
  Random 24-mers (n=200): mean -0.199, best +1.044
  Poly-leucine +0.695   poly-alanine -0.745

Method 1 - the four-stage schedule
  stage         score   best    fwd/bwd passes
  1 logits     +3.121  +3.121              300
  2 annealed   +3.125  +3.125              600
  3 one-hot    +2.755  +3.125              800
  4 mutation   +3.125  +3.125             1000
  Design: SRLIRKILRAIQRVLRDIERFVRK

Method 2 - discrete hill-climbing, same budget (1000 passes)
  seed 1: +3.293  IENILKAIQRVLRKIDRLVRRIFR
  At L = 24, hill-climbing wins: +3.293 against +3.270.

Method 3 - the same comparison across lengths, same budget
  length   four-stage   hill-climb   winner
      24       +3.173       +3.248   hill-climb
      60       +3.358       +3.199   four-stage
     120       +3.443       +2.908   four-stage
     240       +3.452       +2.286   four-stage

Is it actually amphipathic?
  Hydrophobic moment: 2.653  (random 24-mers average 0.54)
  Hydrophobic face centred at 264 deg
  On-face residues:  IIIILVV
  Off-face residues: KKRRRRRRR
  Hydrophobic on-face 100%, off-face 0%
```

Adam and the RNG make the exact digits depend on your torch build, so the
grader leaves the verdict pending. What should reproduce is the shape: the
design scoring well above any random sequence, hill-climbing winning at 24
positions, and the crossover somewhere between 24 and 120.

## Reading the result

**Answer: what did the exercise establish?** The reported score improved under a hand-written model. The pattern is consistent with the assumptions built into that model. It does not establish an actual structure or function; neither was measured here.

**Answer: was the four-stage schedule worth it?** At 24 positions, **no**.
Plain hill-climbing beats it at the same evaluation budget, and it is twenty
lines of code. This is a real result and the module reports it rather than
hiding it.

**Answer: so why does BindCraft use the schedule?** Because the comparison
inverts with length. At 60 positions the gradient method is ahead; at 120 it is
ahead by half a point; at 240 hill-climbing has collapsed while the gradient
method has barely moved. The reason is an information-rate argument: one
backward pass returns a derivative with respect to **every one of the $20L$
possible substitutions at once**, while one mutation trial tells you about
exactly one. At $L = 24$ there are 480 substitutions and a thousand random
probes covers them comfortably. At $L = 240$ there are 4,800 and it does not.

Real binder design runs at 60–150 positions against an objective costing
seconds per evaluation. That is squarely in the regime where the schedule wins.

## What you should learn

- **Continuous relaxation** turns a discrete search into gradient descent, at
  the cost of optimising something that is not a molecule.
- **Annealing and straight-through** are the two standard ways back to
  discrete, and stage 3 can make the *current* sequence worse — which is why
  every real implementation tracks the best hard sequence seen.
- **Gradients buy information per evaluation, not better answers.** Their
  advantage scales with the size of the search space.
- **Always run the dumb baseline.** Hill-climbing wins at short lengths, and a
  module that skipped the comparison would have taught you the opposite of the
  truth.
