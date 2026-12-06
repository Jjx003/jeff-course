# Hints

## The data generator

```python
y = rng.standard_normal(n)
X = y[:, None] + rng.standard_normal((n, d))
```

`y[:, None]` reshapes to `(n, 1)` so it broadcasts across all `d` columns:
every feature is the same `y` plus its own independent noise.

Draw `y` before `X`. Reversing the order changes the rng stream and your
numbers will not match the grader's, even though the model is identical.

## Getting the seeding right

Inside the seed loop, one generator produces the training set and then the
test set:

```python
rng = np.random.default_rng(BASE_SEED + s)
X, y = make_data(N, d, rng)
X_test, y_test = make_data(N_TEST, d, rng)
```

Not two generators, and not the test set first.

## Expected numbers

- best classical: 0.0386 at d=50
- peak: 11.6376 at d=100
- best interpolating: 0.0026 at d=500
- ratio: 14.5x
- `N_eff`: exactly 100.00 for every d above 100
- all five verdicts `True`

If your peak is a few tenths rather than 11.6, you are running one seed
instead of twenty. The spike is enormous *on average* and modest on most
individual draws — the mean is dominated by the occasional seed where the
smallest eigenvalue lands very close to zero. That heavy tail is the
phenomenon, not an artifact.

## Check yourself

> The test MSE at d=500 is 0.0026. But each feature is $y$ plus noise of
> variance 1. How can the error be four hundred times below the noise level
> of any individual feature?
>
> **Answer:** averaging. Each feature is an independent measurement of $y$
> with noise variance 1, so the average of $d$ of them has noise variance
> $1/d$. At $d = 500$ that is 0.002 — the order of the error you observe.
>
> The minimum-norm interpolant is close to that average: minimizing $\|w\|_2$
> subject to fitting spreads weight evenly rather than concentrating it, and
> for these features spreading evenly *is* averaging. This is worth noticing
> because it makes the inductive bias concrete. "Prefer small norm" sounds
> arbitrary; "average your measurements instead of trusting one" is obviously
> the right thing to do, and they are the same instruction here.

## Things to try

**Change the tie-break.** Replace `pinv` with a ridge solution,
`np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)`, for a small `lam`. The
peak flattens and, for well-chosen `lam`, disappears. Double descent is a
property of the *minimum-norm interpolation rule*, and explicit
regularization removes it — which tells you the spike is about being forced
onto bad directions, not about parameter count as such.

**Make the extra features useless.** Let only the first 10 features relate to
`y` and make the rest pure noise. The second descent weakens sharply, because
the added parameters no longer provide independent looks at the target. The
size of the second descent depends on whether the added capacity carries
information — it is not automatic.

**Plot it.**

```python
import matplotlib.pyplot as plt
ds = list(results)
plt.loglog(ds, [results[d][1] for d in ds], "o-", label="test MSE")
plt.loglog(ds, [results[d][3] for d in ds], "s-", label="N_eff")
plt.axvline(N, ls="--")
plt.legend()
```

Watching the test curve spike while `N_eff` runs smoothly into a ceiling is
worth more than the table.
