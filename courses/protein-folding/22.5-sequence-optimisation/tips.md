## Hints

### TODO 1 — the objective

```python
h = X @ kd
moment = torch.sqrt((h * COS).sum() ** 2 + (h * SIN).sum() ** 2) / L
helix = -(X @ hp).mean()
pack = ((h[:-3] * h[3:]).sum() + (h[:-4] * h[4:]).sum()) / (2 * L)
comp = X.mean(0)
kl = (comp * (torch.log(comp + 1e-9) - torch.log(bg))).sum()
return W_MOMENT * moment + W_HELIX * helix + W_PACK * pack - W_COMP * kl
```

`X @ kd` is the expected hydropathy at each position under the relaxed
distribution. Everything else is built from that vector.

Use `torch.sqrt(a**2 + b**2)` rather than `torch.hypot` — `hypot`'s gradient is
fine, but the explicit form makes it obvious that the moment is the length of
a vector sum around the helical wheel. The `+ 1e-9` inside the log is not
cosmetic: at low annealing temperature the softmax produces genuine zeros and
`log(0)` gives you a NaN gradient that silently poisons the whole run.

### TODO 2, 3, 4 — the three continuous stages

They differ only in what they feed to `score`:

```python
# stage 1
(-score(F.softmax(logits, -1))).backward()

# stage 2
T = 1.0 * (0.02 / 1.0) ** (step / (STAGE_STEPS[1] - 1))
(-score(F.softmax(logits / T, -1))).backward()

# stage 3
soft = F.softmax(logits, -1)
hard = F.one_hot(soft.argmax(-1), 20).to(soft.dtype)
(-score(hard + soft - soft.detach())).backward()
```

Build a **fresh** `torch.optim.Adam` per stage. Carrying one optimiser across
all three keeps the moment estimates from the previous regime, and after the
temperature anneal those are wildly mis-scaled — the first few straight-through
steps then take enormous strides. Fresh optimiser, lower learning rate each
time.

On `hard + soft - soft.detach()`: the value is `hard + soft - soft`, which is
`hard`; the gradient is `0 + dsoft - 0`, which is `soft`'s. Both facts are load
bearing and neither is obvious at a glance, which is why this idiom is worth
recognising on sight.

### TODO 5 — hill-climbing

```python
rng = np.random.default_rng(1000 + seed)
seq = [AA[int(rng.integers(20))] for _ in range(L)]
best = hard_score("".join(seq))
history = [best]
for _ in range(budget):
    i, a = int(rng.integers(L)), AA[int(rng.integers(20))]
    old, seq[i] = seq[i], a
    v = hard_score("".join(seq))
    if v > best:
        best = v
    else:
        seq[i] = old
    history.append(best)
return best, "".join(seq), history
```

Strictly greedy: revert anything that does not improve. A Metropolis
acceptance rule would be stronger, and adding one is the first thing to try
afterwards — the comparison against the schedule is not fair to discrete
search until you have.

## Sanity checks

- **`score` on a one-hot equals `hard_score` on the sequence.** If they differ,
  your relaxed objective and your discrete objective are different functions
  and every comparison in the module is meaningless.
- **Poly-leucine and poly-alanine both score poorly** (+0.70 and −0.75). Both
  are perfect helix formers, so if either scores near the designed sequence,
  your composition or moment term is not connected — a uniform sequence has
  zero hydrophobic moment by construction.
- **Random 24-mers average about −0.2.** A designed sequence should reach +3.
  Anything in between means a term is missing or mis-weighted.
- **Stage 1 should already be close to the final answer.** If stage 1 lands
  near zero, check the sign: you are minimising `-score`.
- **No NaNs after annealing.** A NaN at low temperature is the missing `1e-9`
  in the KL term.
- **The face check.** On-face residues should come out essentially all
  hydrophobic and off-face essentially all charged. That is the result; if the
  two faces look alike, the moment term is not doing anything.

## Runtime

About 13 seconds on a laptop CPU, most of it in the length sweep at $L = 240$.
There is no GPU path and none is needed: the objective is a handful of matrix
products on a $240 \times 20$ tensor.

If you swap in a real structure predictor the arithmetic changes completely —
budget seconds per evaluation and hours per design — which is exactly the
regime the module's last table is about.

## Going deeper

- **Pacesa et al, 2025** — *One-shot design of functional protein binders with BindCraft* — [https://www.nature.com/articles/s41586-025-09429-6](https://www.nature.com/articles/s41586-025-09429-6). The staged schedule this module reproduces, plus the loss terms and the ProteinMPNN redesign step. Read the methods for how much of the pipeline is filtering rather than optimising.
- **Anishchenko et al, 2021** — *De novo protein design by deep network hallucination* — [https://www.nature.com/articles/s41586-021-04184-w](https://www.nature.com/articles/s41586-021-04184-w). The original: optimise a sequence so that a structure predictor becomes confident about *something*, with no target structure at all.
- **ColabDesign** — [https://github.com/sokrypton/ColabDesign](https://github.com/sokrypton/ColabDesign). Sergey Ovchinnikov's implementation, and the practical source of the logits / softmax / one-hot staging. The `af` module's design loop is worth reading directly; it is short.
- **Bengio, Léonard & Courville, 2013** — *Estimating or propagating gradients through stochastic neurons for conditional computation* — [https://arxiv.org/abs/1308.3432](https://arxiv.org/abs/1308.3432). The straight-through estimator.
- **Jang, Gu & Poole, 2017** — *Categorical reparameterization with Gumbel-softmax* — [https://arxiv.org/abs/1611.01144](https://arxiv.org/abs/1611.01144). The principled alternative to temperature annealing: sample rather than average, with a temperature that anneals the same way.
- **Eisenberg, Weiss & Terwilliger, 1982** — *The helical hydrophobic moment: a measure of the amphiphilicity of a helix* — [https://www.nature.com/articles/299371a0](https://www.nature.com/articles/299371a0). Where $\mu_H$ and the 100°-per-residue wheel come from.
- **Pace & Scholtz, 1998** — *A helix propensity scale based on experimental studies of peptides and proteins* — [https://doi.org/10.1016/S0006-3495(98)77529-0](https://doi.org/10.1016/S0006-3495(98)77529-0). The source of the nineteen non-proline helix-propensity values in the code, which match the paper's list verbatim. **The published scale excludes proline** — the paper's own summary is that "excluding proline, glycine has the lowest" propensity — so the `"P": 3.16` in the code is a conventional large penalty added to make the scale total, not a Pace & Scholtz measurement. Do not cite it to them. If you need a sourced proline number, take it from a scale that measured one. One further thing worth knowing: this scale is for solvent-exposed residues in the *middle* of a helix, not for caps or termini.

## Things to try after

1. **Return the last iterate instead of the best.** One-line change, and stage
   3 goes from harmless to costing you about 0.4. This is the single most
   important implementation detail in the whole schedule.
2. **Give hill-climbing a Metropolis rule.** Accept worsening moves with
   probability $e^{\Delta/T}$ and anneal $T$. It should close much of the gap
   at $L = 120$. The honest question this module raises is how much of the
   gradient method's advantage survives a competent discrete baseline.
3. **Push the length sweep further.** Try $L = 500$ and 1000. The gradient
   method's score should stay flat while hill-climbing keeps falling, because
   the argument is about $20L$ and nothing else.
4. **Change the period.** Set `PERIOD` to 180° and you are designing a
   β-strand's alternating pattern instead of a helix. The optimiser should find
   `IKIKIKIK`-style sequences with no other change.
5. **Drop the composition term.** The optimiser will discover that leucine and
   arginine are the extremes of the hydropathy scale and use little else. This
   is the cheapest available demonstration of why real design methods carry
   composition priors.
6. **Swap in a protein language model.** ESM-2 8M runs on CPU in about 15 ms
   per forward-and-backward pass, and the soft one-hot feeds it through
   `inputs_embeds = X_full @ model.esm.embeddings.word_embeddings.weight`. One
   trap: ESM-2 sets `token_dropout=True`, which rescales embeddings by
   $1 - 0.15 \times 0.8 = 0.88$ when no mask tokens are present. Set
   `model.esm.embeddings.token_dropout = False` and apply that factor yourself,
   or your soft-embedding path will silently disagree with the ordinary
   `input_ids` path.
