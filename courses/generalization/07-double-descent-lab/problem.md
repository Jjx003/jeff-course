# Double descent, and the quantity that explains it

Module 1 called this the strangest of the three puzzles: test error falls,
rises, and falls again, all while you do the same thing — add parameters.

You are going to produce the curve in a loop over `d`, and then measure the
quantity that explains its second half.

## The model

The simplest setting where this happens, following the paper.

- $n = 100$ training points. The target $y \sim \mathcal{N}(0,1)$.
- Each of the $d$ features is **the target plus independent noise**:
  $x_j = y + \varepsilon_j$ with $\varepsilon_j \sim \mathcal{N}(0,1)$.

So every feature is a noisy measurement of the thing you want to predict.
Each carries a little information; none carries much. Averaging more of them
cancels noise — which is why more features genuinely helps — but each also
adds a parameter to estimate.

Fit by least squares. When $d < n$ this is the usual overdetermined solution.
When $d > n$ infinitely many weight vectors interpolate, and
`np.linalg.pinv(X) @ y` returns the **minimum-norm** one: of all the perfect
fits, the one with the smallest $\|w\|_2$.

**Key idea:** that tie-breaking rule is the entire inductive bias of this
model, and it is not something anyone added. It is what the pseudoinverse
does, and it is also what gradient descent from zero converges to on an
underdetermined least-squares problem. This is what "implicit
regularization" means: a preference nobody wrote down, supplied by the
algorithm rather than the objective. Here you can watch it work.

## Part 1 — Sweep

Implement `make_data`, `fit`, `n_eff` and `mse`, then sweep `d` over the
given list. For each, average over 20 seeds and report training MSE, test MSE
on 2,000 fresh points, $\|w\|$, and the effective dimension of $X^\top X$.

**Averaging over seeds is not cosmetic here.** Right at $d = n$ the matrix is
square and nearly singular, so the minimum-norm solution is enormous and
wildly variable — one seed might give 0.4 and the next 12. The peak is a
property of the *distribution*, and a single run will not show it reliably.

`n_eff` is module 6's formula applied to $X^\top X$:

$$N_{\text{eff}} = \sum_i \frac{\lambda_i}{\lambda_i + \alpha}, \qquad \alpha = 10^{-3}$$

using `np.linalg.eigvalsh`. For squared-error loss, $X^\top X$ *is* the
Hessian — the loss is exactly quadratic, so the curvature is the same
everywhere and there is no approximation anywhere in this lab.

## Part 2 — Locate the regimes

Report the best test MSE among $d < n$, the worst over all $d$, and the best
among $d > n$. Then report the ratio of the first to the third.

## Part 3 — What saturates

For $d \in \{100, 125, 200, 500\}$, print the parameter count, $N_{\text{eff}}$
and $\|w\|$ side by side.

This is the table the module is for. Watch which column grows and which stops.

## Part 4 — The verdict

Five booleans:

1. test error peaks exactly at $d = n$;
2. the second descent goes below the best classical model;
3. training error is zero throughout the second descent;
4. $N_{\text{eff}}$ saturates near $n$ while $d$ keeps growing;
5. $\|w\|$ peaks at the threshold and falls afterwards.

## What you should see

A clean U in the first half, a violent spike at $d = 100$, and then a long
descent that ends up **far below** anything the classical regime achieved.

Point 3 is the one to dwell on. Every model in the second descent has exactly
zero training error. They all fit the data perfectly. So whatever is improving
between $d = 110$ and $d = 500$, **it cannot be a better fit**, and it cannot
be extra flexibility, because flexibility has already been exhausted.

Something else is changing. Parts 3 and 4 identify it.

**Pitfall:** the spike at $d = n$ is real but it is also partly a numerical
artifact of the problem being exactly determined — the smallest eigenvalue of
$X^\top X$ approaches zero and the pseudoinverse amplifies it. Both readings
are correct and they are the same phenomenon: at the interpolation threshold
the model is forced to use every direction, including the ones carrying
almost no information, and it has no freedom left to avoid them.
