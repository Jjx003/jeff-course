## The discrete-design problem

Designing a sequence of length $L$ means choosing one of 20 residues at each
position: $20^L$ possibilities. At $L = 24$ that is about $10^{31}$, and at
$L = 100$ it is about $10^{130}$, which exceeds the number of atoms in the
observable universe by fifty orders of magnitude. Exhaustive search is not on
the table and never was.

Three families of answer:

1. **Sample** from a conditional model — ProteinMPNN (module 21).
2. **Search** discretely — Rosetta's simulated annealing, Monte Carlo,
   evolutionary algorithms, and the hill-climbing baseline in this module.
3. **Relax and descend** — replace the discrete choice with a point in the
   probability simplex, run gradient descent, and project back.

The third is what this module is about, and it exists because of one fact:
**the objective people actually want is a neural network**, and neural networks
are differentiable.

## The relaxation

**Definition (relaxed sequence).** A point $X \in \Delta_{20}^{L}$, that is, an
$L \times 20$ matrix whose rows are non-negative and sum to one. The vertices
of this set are exactly the ordinary sequences; the interior is everything
else.

Parameterise it by unconstrained logits $Z$ with $X = \operatorname{softmax}(Z)$,
which keeps every iterate feasible for free — no projection, no constraints,
just Adam on $Z$.

**Intuition:** in the interior, a "sequence" is a superposition. Position 7 is
40 % leucine and 30 % isoleucine simultaneously, and the objective reads that
as a weighted average of their properties. No such molecule exists. But the
function is defined and smooth there, and that smooth landscape is what lets a
gradient method travel between distant vertices without passing through all the
bad sequences in between.

This is the same move as the LP relaxation of an integer program, and it has
the same catch: the relaxed optimum is generally **not** at a vertex, and
rounding it is not guaranteed to give the discrete optimum. Hence the rest of
the schedule.

## The four stages

**Stage 1 — free logits.** $X = \operatorname{softmax}(Z)$, plain. The
optimiser explores the interior freely, and the relaxed optimum it finds is
usually a genuine superposition. Cheap, smooth, and the stage that does most
of the work.

**Stage 2 — temperature annealing.** $X = \operatorname{softmax}(Z / T)$ with
$T$ decayed geometrically towards zero. As $T \to 0$ the softmax approaches a
one-hot, so the feasible set contracts onto the vertices and the optimiser is
forced to commit while still being able to change its mind. This is the
continuous analogue of simulated annealing's cooling schedule. (ColabDesign,
which BindCraft drives, decays $T$ from 1.0 to 0.01 on a *quadratic* schedule
rather than a geometric one; the principle is the same and the shape is a
tuning choice.)

**Pitfall:** dividing by a small $T$ multiplies the gradient with respect to
$Z$ by roughly $1/T$. At $T = 0.02$ that is a 50× amplification, so the
learning rate must come down as the temperature does or the run diverges in
the last few steps. Geometric decay plus a reduced learning rate per stage is
the usual fix.

**Stage 3 — straight-through.** The forward pass uses a hard one-hot; the
backward pass pretends it was the softmax:

```python
soft = F.softmax(logits, -1)
hard = F.one_hot(soft.argmax(-1), 20).float()
st   = hard + soft - soft.detach()
```

The value of `st` equals `hard` exactly, and its gradient equals that of
`soft`. So the objective sees a real sequence while the gradient still flows.
This is the Bengio et al. straight-through estimator, and the gradient it
provides is *biased* — it is the gradient of a different function than the one
being evaluated.

**Stage 4 — discrete polish.** Ordinary single-position mutations, accepted
when they improve. Once the answer is discrete, exact local search is cheap
and strictly better than a biased gradient.

BindCraft's own names for the four are `logits`, `softmax`, `one-hot` and
`pssm_semigreedy`, in that order, and its default budget is 75 / 45 / 5 / 15
iterations. The last stage is *semigreedy*, not Metropolis: it proposes a few
mutants, biased towards low-pLDDT positions, and takes the best one.

**Key idea:** stage 3 routinely makes the current sequence *worse* — in this
module it drops roughly 0.4 — because the biased gradient is optimising
something the evaluation is not measuring. Every working implementation
therefore tracks the **best hard sequence seen so far** across all stages
rather than returning whatever the final iterate happens to be. If your
implementation returns the last iterate, stage 3 is actively harmful.

## When gradients pay, and when they do not

This is the part worth internalising, because the module's own numbers say the
schedule is a *loss* at short lengths.

**Claim.** A gradient step and a mutation trial cost comparably, but they
return different amounts of information. One backward pass yields
$\partial f / \partial Z_{ia}$ for all $20L$ entries. One mutation trial yields
the objective's value at exactly one neighbouring point.

So the gradient method's advantage grows with $20L$, which is the size of the
single-substitution neighbourhood up to the $L$ entries for the residue already
there. At $L = 24$ the gradient has 480 entries, and a thousand random probes
samples that neighbourhood twice over — hill-climbing has effectively seen the
whole neighbourhood and wins on exactness, because it measures the true
objective while the gradient measures a relaxed surrogate. At
$L = 240$ the gradient has 4,800 entries, a thousand probes covers a fifth of
the neighbourhood once, and hill-climbing is starved.

| Regime | Better tool |
|---|---|
| Short sequence, cheap objective | Discrete search |
| Long sequence, cheap objective | Either; gradients pull ahead |
| Long sequence, expensive objective | Gradients, decisively |
| Non-differentiable objective | Discrete search, no choice |

Real binder design sits in the third row: 60–150 designable positions against
an AlphaFold2 forward-and-backward pass. Note also that a backward pass
through a network costs roughly twice its forward pass, so gradients are not
merely *more* informative per evaluation, they are more informative per second.

**Aside.** The same argument explains why nobody trains neural networks by
random search even though random search is simpler and unbiased. It is the
parameter count that decides it, and sequence design is the same question with
$20L$ in place of the parameter count.

## Hallucination, and what this is a toy of

The full technique, as used for binder design:

1. Pick a target and a scaffold length.
2. Define a loss from a **structure predictor's own outputs** — for BindCraft,
   a weighted combination of intra-chain and interface contact counts (the two
   heaviest terms), intra-chain and interface PAE, pLDDT, interface pTM,
   radius of gyration and a helicity term, all read off an AlphaFold2 forward
   pass. The helicity weight is negative by default, biasing *away* from
   all-helical binders.
3. Run the four-stage schedule, backpropagating through AlphaFold2 into the
   sequence logits.
4. Redesign the surface with soluble ProteinMPNN while holding the interface
   fixed, refold, and filter — on AlphaFold2 confidence, on Rosetta interface
   metrics, and on self-consistency RMSD (module 21.5).
5. Order the survivors.

**Pitfall:** step 3 is, formally, a search for inputs that a neural network is
confident about. That is the definition of an adversarial example. The reason
it produces real binders at all is step 4 — an independent filter the optimiser
did not have access to — and on a hard target it throws away almost
everything: BindCraft reports that between 0.6 % and 65.9 % of its
ProteinMPNN-redesigned candidates clear the filters, depending on the target,
and typically samples hundreds to thousands of trajectories to accumulate a
hundred that pass. An objective you
are allowed to optimise freely against stops being a measurement, which is the
same lesson module 21.5 reaches from the other direction.

The filter-and-redesign step is not a detail. It is what separates a method
that works from a method that produces confident nonsense.

## Recap

- Relaxation turns $20^L$ discrete choices into smooth optimisation over the
  simplex, at the cost of optimising superpositions that are not molecules.
- Annealing contracts the feasible set back onto the vertices; straight-through
  evaluates hard and differentiates soft.
- Stage 3's gradient is biased, so track the best hard sequence, not the last.
- Gradients buy information per evaluation. The benefit scales with $20L$ and
  is invisible at short lengths — which the module measures rather than asserts.
- Optimising against a predictor is adversarial search; the independent filter
  afterwards is what makes it a design method.
