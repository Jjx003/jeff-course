# The bias-variance decomposition, and why "trade-off" is the wrong word

## The decomposition

For squared error, the expected test error at a point splits exactly into
three pieces:

$$\mathbb{E}\left[(y - \hat{f}(x))^2\right] = \underbrace{\left(\mathbb{E}[\hat f(x)] - f(x)\right)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\!\left[\hat f(x)\right]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}}$$

where the expectation is over draws of the training set.

**Bias** is how far the average fit is from the truth — error from the model
being unable to represent what it should. **Variance** is how much the fit
moves when you redraw the data. **Irreducible** is the noise floor.

The decomposition is a theorem and is not in dispute.

## What is in dispute

The standard story adds a claim on top: that bias and variance necessarily
*trade off*, so lowering one raises the other, so there is an interior
optimum, so the U-curve is a law.

Look at the numbers you just produced. At $d = 500$ the training error is
zero, so bias is essentially zero. The test error is 0.0026, so variance is
essentially zero too. **Both are low at once.** No model in the classical
regime comes close — the best was 0.0386, fifteen times worse.

So the trade-off is not a law. It is what happens in one regime of one family
of models.

**Key idea:** "trade-off" names a constraint that is not there. Nothing
forbids low bias and low variance together, and several familiar things
achieve it: a high-order polynomial under an order-dependent prior,
ensembles, and any overparametrized model in the second descent. What the decomposition
guarantees is that the three terms *sum* to the error. It says nothing about
whether two of them can be small at the same time.

## Where the variance goes

Worth seeing mechanically, since variance is the term doing the work.

Write the minimum-norm solution through the eigendecomposition of
$X^\top X$. Each eigendirection $i$ contributes to the variance in proportion
to $1/\lambda_i$: a near-zero eigenvalue is inverted into a huge coefficient,
which responds violently to noise in the data.

At $d = n$ the smallest eigenvalue is nearly zero and that contribution
explodes. As $d$ grows past $n$, the **Marchenko–Pastur** distribution — the
limiting eigenvalue density of a random covariance matrix — says the spectrum
concentrates and its smallest nonzero eigenvalue moves away from zero. The
dangerous directions stop being dangerous, the variance falls, and the test
error falls with it.

Hastie et al. (2022) work this out exactly in the high-dimensional limit.
Curth et al. (2023) give a unifying treatment showing the same structure in
trees, boosting and nearest neighbours — double descent is not even specific
to linear models, let alone to neural networks.

## The history, briefly

Double descent is usually dated to Belkin et al. (2019). It is older:

- Opper, Kleinz, Köhler, Kinzel (1989) — the first description.
- Opper, Kinzel, Kleinz, Nehl (1990), LeCun, Kanter, Solla (1991), Bös et al. (1993) —
  independent treatments in the statistical-physics-of-learning literature.
- Belkin et al. (2019) — the modern reintroduction, which demonstrated the
  phenomenon with random forests and random feature models as well as
  two-layer networks, and speculated about its "historical absence".

The lesson is not that the modern papers are worthless; they measured it at a
scale and clarity that changed what the field believed. It is that "this
phenomenon is new and unexplained" is a claim worth checking.

## What this looks like in a real network

Maddox et al. (2020) ran the neural version: a ResNet-18 on CIFAR-100 with
increasing layer width, trained to convergence. Three regimes, matching what
you produced:

| Regime | Training loss | Effective dimension | Test loss |
|---|---|---|---|
| Underparametrized | falling | rising | falling |
| Transition | still falling | still rising | **rising** |
| Interpolating | zero | **falling** | falling |

The third row is the one to note. In a linear model the effective dimension
*saturates* at $n$; in a neural network it actually **decreases** as width
grows, because the solutions found get flatter. Same direction, stronger
effect.

That decrease is what module 6's volume argument predicts, and it is why the
second descent in deep networks can be more pronounced than in this lab.

## Double descent in epochs, not just parameters

One extension worth knowing about, since you will meet it.

The same shape appears when you hold the model fixed and vary **training
time** — test error falls, rises, and falls again over the course of a single
long training run. Nakkiran et al. (2020) call this *epoch-wise* double
descent.

The explanation is the same one in different clothing. Early in training the
model has effectively few active directions; as training proceeds it engages
more of them, passes through an effective interpolation threshold, and then
settles into a flatter region. The controlling quantity is again effective
dimension rather than parameter count, which is why parameter-based accounts
cannot explain a phenomenon that occurs at fixed parameter count.

It also means early stopping and model size interact: the "right" amount of
training depends on where you are relative to the threshold. Stopping early
is sometimes the right call and sometimes stops you exactly on the peak.
