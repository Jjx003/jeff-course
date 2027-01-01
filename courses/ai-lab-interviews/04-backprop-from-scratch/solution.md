# Walkthrough

## forward

The main decision is what to cache. Ask what each backward line uses:

| Cached value | Needed for |
|---|---|
| `probs`, `y` | `dz2`, predicted minus target |
| `h1` | `dW2`, the input to layer 2 |
| `z1` | the ReLU mask |
| `x` | `dW1`, the input to layer 1 |

The loss reads log-probabilities straight from `log_softmax`. That avoids rounding a tiny probability to zero and then taking its log. `probs = np.exp(logp)` is stored so backward does not need to compute softmax again.

## backward

```python
dz2 = probs.copy()
dz2[np.arange(n), y] -= 1.0
dz2 /= n
```

The second line subtracts the one-hot target without building it: only the correct class in each row needs a 1 subtracted. The `.copy()` keeps the cached probabilities unchanged.

The third line handles the mean. Each later gradient is calculated from `dz2`, so each one inherits the `1/N` exactly once.

Then the linear rule gives `dW2`, `db2` and `dh1`; the mask gives `dz1`; and the linear rule gives `dW1` and `db1`. We do not compute a gradient for `x` because we are not updating the data.

The mask uses `z1`, the input to ReLU. Checking `h1 > 0` would give the same mask here, but a derivative is evaluated at the activation's *input*, and that habit carries over to other activations.

## numerical_gradient

**Restore each value.** Otherwise entry 2 is measured on a model where entry 1 is still nudged. Those errors can be small enough to be confusing.

**Write through the flat view.** `reshape(-1)` on these arrays shares memory with the original, so changing `flat[i]` changes the parameter that `forward` reads. `flat_grad` fills `grad` in the same way.

## relative_error

$$\frac{|a-b|}{\max(|a|+|b|, \varepsilon)}$$

The floor $\varepsilon$ prevents `0/0` when both gradients are zero, which happens for the incoming weights of a hidden unit that is inactive on every example. Taking the maximum reports the worst entry.

## Why the tolerances are what they are

**`1e-7` for finite differences.** Two errors compete. The curve bends between the two points, contributing roughly $h^2 = 10^{-10}$. Float64 keeps about 16 digits, and dividing its rounding error by $h$ contributes roughly $10^{-16}/10^{-5} = 10^{-11}$. Relative error is larger for small gradient entries, so around `1e-9` is normal. `1e-7` leaves room while still catching real bugs.

**`1e-10` for autograd.** Both sides compute the same formula in float64, so only rounding differs.

## The follow-up you should expect

> "Finite differences take `O(P)` forward passes. What would you do on a real model?"

$P$ is the number of parameters, and each needs two passes. A million parameters would mean two million passes. Instead, check a random sample of entries, shrink the model while keeping the same code path, or test one layer at a time.

In practice, autograd handles most models. Hand-written backward passes appear mainly in custom operations. Test those on small inputs with finite differences (`torch.autograd.gradcheck`) and against a slow, simple implementation.
