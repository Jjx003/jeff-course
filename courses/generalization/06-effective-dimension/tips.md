# Notes

## The formula in one line

```python
def n_eff(A, alpha=1e-3):
    lam = np.linalg.eigvalsh(A)          # symmetric -> real eigenvalues, sorted
    return float(np.sum(lam / (lam + alpha)))
```

Use `eigvalsh`, not `eigvals`. The `h` is for Hermitian: it exploits symmetry,
returns real values in sorted order, and is both faster and more accurate. For
a matrix you know is symmetric, `eigvals` can return complex values with tiny
imaginary parts and cause confusing downstream errors.

## Sanity checks

- $N_{\text{eff}} \le d$ always, since each term is below 1.
- $N_{\text{eff}} \le \operatorname{rank}(A)$, since zero eigenvalues
  contribute zero.
- For $A = X^\top X$ with $X$ of shape $(n, d)$ and $d > n$: rank is at most
  $n$, so $N_{\text{eff}} \le n$ **no matter how large $d$ is**. You will
  watch this happen in the next module.

That last one is the whole story of double descent in one inequality. Past the
interpolation threshold, adding parameters cannot add effective dimensions,
because the data only has $n$ directions of information to give.

## Check yourself

> A model has 1,000 parameters. The Hessian eigenvalues are: 12 of them around
> 100, and 988 around $10^{-6}$. With $\alpha = 10^{-3}$, what is
> $N_{\text{eff}}$, and what does it mean?
>
> **Answer:** the large ones each contribute $100/(100+0.001) \approx 1$, so
> about 12. The small ones each contribute $10^{-6}/(10^{-6}+10^{-3}) \approx
> 0.001$, so about $988 \times 0.001 = 0.99$. Total roughly **13**.
>
> Meaning: the data determined about 13 directions. The other 987 are free —
> you could move a long way along them without changing the loss, which means
> you need very few bits to specify where you are along them, which means the
> model compresses, which by module 4 means it generalizes. A 1,000-parameter
> model behaving like a 13-parameter one.
>
> Note how sensitive this is to $\alpha$. Taking $\alpha = 10^{-8}$ instead
> would make the small eigenvalues count nearly fully and give
> $N_{\text{eff}} \approx 1000$. The number is only meaningful relative to a
> scale, and the scale should be your prior precision (or your ridge
> coefficient), not an arbitrary choice.

## Common misreadings

**"Low effective dimension means the model is small."** It means the *data*
constrained few directions. The same model on a bigger or more varied dataset
would have a higher effective dimension. It is a property of the model and
data together.

**"So I should just use a small model."** No — the empirical finding is the
opposite. Bigger models often have *lower* effective dimension, because flat
solutions occupy more of the enlarged space. Shrinking the model does not
reproduce that.

**"Flat always generalizes better."** See the theory page and the Dinh et al.
counterexample. The regularity is real within a fixed parametrization and
procedure; the theorem does not exist.

## Worth doing once

Pick a small network you have trained — a few thousand parameters, MNIST or
similar. Compute the Hessian eigenvalue spectrum and plot it on a log scale.

Nearly everyone who does this for the first time is surprised. The spectrum is
dominated by a small bulk near zero, with a handful of large outliers,
frequently about as many as there are classes. The model is operating in a
tiny subspace of its parameter space, and once you have seen that picture,
"it has ten million parameters" stops sounding like a statement about
complexity.

## Further reading

- Maddox, Benton, Wilson (2020), *Rethinking Parameter Counting in Deep
  Models: Effective Dimensionality Revisited*. The source of the result that
  larger models have lower effective dimensionality, and of the double-descent
  tracking in the next module.
- MacKay (1992), *Bayesian Interpolation*. Where the effective-parameters
  quantity is derived from the Occam factor. Predates all of this by three
  decades.
- Dinh, Pascanu, Bengio, Bengio (2017), *Sharp Minima Can Generalize For Deep
  Nets*. The counterexample, worth reading in full since it is short and
  frequently mischaracterized.
- Ghorbani, Krishnan, Xiao (2019), *An Investigation into Neural Net
  Optimization via Hessian Eigenvalue Density*. The best pictures of real
  spectra, and the practical guide to computing them at scale.
