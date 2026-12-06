# Hints

## Part 1: the two counts

Given a disagreement rate and a gap, the two off-diagonal counts solve a
two-line system:

$$\text{onlyA} + \text{onlyB} = \rho_{\text{dis}}, \qquad \text{onlyA} - \text{onlyB} = \delta$$

so $\text{onlyA} = (\rho_{\text{dis}} + \delta)/2$ and
$\text{onlyB} = (\rho_{\text{dis}} - \delta)/2$. Multiply by $n$ and round for
the printed counts.

This also shows why the first row of the table has $\rho_{\text{dis}} = \delta$
and $\text{onlyB} = 0$: that is the most favourable case, where every question
B gets right, A gets right too.

## Part 1: the break-even rate

You want the largest $\rho_{\text{dis}}$ for which
$z_{0.975}\,\text{SE}_{\text{paired}} = \delta$. Substitute the formula and
solve:

$$z\sqrt{\frac{\rho_{\text{dis}} - \delta^2}{n}} = \delta
\;\;\Longrightarrow\;\;
\rho_{\text{dis}} = \frac{\delta^2 n}{z^2} + \delta^2$$

Do not try to find it by scanning the table — the table rows are round numbers
and the answer is not one of them.

## Part 2: the joint distribution

Four cells, in this order, or your draws will not match the reference:

```python
cells = [both, only_a, only_b, neither]
```

`both` is not a free parameter. Model B is right on `P_B` of the questions,
and those split into "both right" and "only B right", so
`both = P_B - only_b`. Then `neither` is whatever is left over. Check they
sum to 1 before you draw anything.

Recover the two score arrays with `np.isin`:

```python
drawn = rng.choice(4, size=(SEEDS, N), p=cells)
A = np.isin(drawn, [0, 1])   # cells where A is right
B = np.isin(drawn, [0, 2])   # cells where B is right
```

## Part 2: the simulated SE will not match exactly

The simulated standard error comes out around `0.007812` against a closed
form of `0.007892`. That is a 1% gap and it is Monte Carlo error, not a bug —
with 20,000 replicates the estimator itself has about a 0.5% standard
deviation, so a 1% discrepancy is an ordinary draw. If yours is off by 10%,
that is a bug.

## Part 2: two different standard errors

For the power calculation, use each simulated eval's *own* estimated standard
error, not the population value. That is what you would do in real life, and
using the population value quietly inflates the measured power.

## Part 3: deriving the attenuation

You see the truth when the judge does not flip, and its opposite when it
does:

$$p_{\text{obs}} = p(1-\varepsilon) + (1-p)\varepsilon$$

Expand and collect the $p$ terms to get $p(1-2\varepsilon) + \varepsilon$. If
you get $p(1-\varepsilon) + \varepsilon$ you dropped the second $p\varepsilon$.

Sanity check: at $\varepsilon = 0.5$ the formula must give exactly $0.5$ for
every $p$, because a coin-flipping judge tells you nothing.

## Part 4: use the binomial directly

Do not simulate 800 individual questions per variant — a sum of $N$ Bernoulli
draws *is* a binomial draw, so

```python
acc = rng.binomial(N, p_sel, size=(SEEDS, k)) / N
```

is exactly equivalent and about a thousand times faster.

This models the $k$ variants as conditionally independent given the question,
which is right when every question is equally hard. With unequal difficulty
the shared question set adds a common offset to all $k$ variants, but it does
not change the *spread between* them, which is what the selection effect
feeds on.

## Part 5: scoring an ordering

The transition sum is one indexing expression, no loop:

```python
lp = first[order[0]] + trans[order[:-1], order[1:]].sum()
```

For the bonus, build the set of consecutive pairs and intersect it with the
canonical adjacencies:

```python
pairs = set(zip(order[:-1].tolist(), order[1:].tolist()))
lp += bonus * len(pairs & canon_adj)
```

`.tolist()` is for speed, not correctness — numpy integers hash and compare
equal to Python ints, so the intersection gives the same answer either way.
But building the set from numpy scalars is several times slower, and Part 5
runs this hundreds of thousands of times.

## Part 5: the p-value formula

```python
pvalue = (1 + n_at_least_as_high) / (1 + n_permutations)
```

Both `+1`s are load-bearing; theory.md derives why. A common slip is to
compare with `>` instead of `>=`, which undercounts ties and can produce
p-values below the nominal rate.

## Part 5: it will take a few seconds

The whole lab runs in about six seconds, most of it in Part 5. If yours takes
minutes, you are probably rebuilding `trans` inside the permutation loop
rather than once per model.

## Reading the output

The single most surprising line is in Part 2: at a 5% disagreement rate the
unpaired analysis calls a real 1.3-point gap 0.7% of the time and the paired
analysis calls it 37.5% of the time. Same data, same models, same questions,
same confidence level. A fifty-fold difference in the chance of learning
anything.
