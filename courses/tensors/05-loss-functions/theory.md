# Theory: Loss Functions and Their Gradients

## The Training Objective

Training a neural network means finding parameters $\theta$ that minimise a **loss
function** $\mathcal{L}(\theta)$ measuring how wrong the model's predictions are.
Gradient descent updates parameters by stepping in the direction that reduces the
loss:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}$$

To propagate this gradient through a network (backpropagation), we first need
$\frac{\partial \mathcal{L}}{\partial \hat{y}}$ — the gradient of the loss with
respect to the output predictions. That is exactly what this problem asks you to
implement.

---

## Mean Squared Error (MSE)

### Definition

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

$N$ is the number of samples, $\hat{y}$ are predictions, $y$ are targets.

### When to use it

MSE is the standard loss for **regression** tasks (predicting a continuous value).
It follows from assuming the prediction errors are drawn from a Gaussian distribution
and maximising the log-likelihood of the data under that assumption.

### Gradient

Differentiating with respect to $\hat{y}_i$:

$$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial \hat{y}_i} = \frac{2}{N}(\hat{y}_i - y_i)$$

In vector form: $\nabla_{\hat{y}} \mathcal{L}_{\text{MSE}} = \frac{2}{N}(\hat{y} - y)$.

The gradient is **proportional to the residual** — large errors produce large
gradients, naturally emphasising outliers. This is both MSE's strength (fast
correction of big errors) and weakness (sensitivity to outliers).

---

## Binary Cross-Entropy (BCE)

### Definition

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \hat{y}_i + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

where $y_i \in \{0, 1\}$ and $\hat{y}_i \in (0, 1)$.

### Information-theoretic view

BCE is the **cross-entropy** between the true distribution $p = y_i$ and the
predicted distribution $q = \hat{y}_i$ for a Bernoulli random variable:

$$H(p, q) = -p \log q - (1-p) \log(1-q)$$

Minimising BCE is equivalent to maximising the log-likelihood of the data under
a Bernoulli model — the standard objective for binary classification.

### Why not MSE for classification?

In a classifier the prediction is usually $\hat{y} = \sigma(z)$, where $z$ is the
raw score (the **logit**) the network produces. What matters for training is
the gradient with respect to $z$, and there the two losses behave very
differently:

![Left: for one example with label 1, BCE falls as a straight-looking line from 6 at z = -6 to near 0 at z = 6, while MSE is a flat-topped S from 1 down to 0. Right: the size of the gradient with respect to z. BCE's is close to 1 for all negative z (0.998 at z = -6) and fades to 0 for large positive z. MSE's is a low bump peaking near 0.3 around z = -0.7 and is almost 0 (0.005) at z = -6.](/courses/tensors/05-loss-vs-logit.svg)

With MSE, a confidently wrong prediction (large negative $z$ for a positive
example) gets almost no gradient, because the sigmoid is saturated there. MSE
composed with a sigmoid is also non-convex in $z$, so training can stall on
those flat stretches. BCE composed with a sigmoid is convex in $z$, and its
gradient is proportional to how wrong the prediction is. Why so clean?

> **Derivation (BCE through a sigmoid):** For one example, write
> $p = \sigma(z)$ and $L = -[y \log p + (1 - y)\log(1 - p)]$. From the BCE
> gradient below (with $N = 1$),
>
> $$\frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{p - y}{p(1 - p)}.$$
>
> From module 4, $\frac{\partial p}{\partial z} = p(1 - p)$. The chain rule
> multiplies the two, and the $p(1 - p)$ cancels:
>
> $$\frac{\partial L}{\partial z} = \frac{p - y}{p(1 - p)} \cdot p(1 - p) = p - y.$$
>
> For MSE instead, $\frac{\partial L}{\partial p} = 2(p - y)$ has no
> denominator to cancel the sigmoid's factor, so
> $\frac{\partial L}{\partial z} = 2(p - y)\,p(1 - p)$, which goes to 0 whenever
> $p$ approaches 0 or 1, right or wrong.

> **Key idea:** Pair a sigmoid output with BCE (and a softmax with
> cross-entropy). The loss's $1/(p(1-p))$ exactly undoes the squashing
> function's slope, leaving the gradient $p - y$. This is also why frameworks
> offer fused versions such as PyTorch's `BCEWithLogitsLoss`, which take $z$
> directly and are more numerically stable than a separate sigmoid and log.

### Numerical stability

$\log(0)$ is $-\infty$. In practice, predictions are clipped:

$$\hat{y}_i^{\text{safe}} = \text{clip}(\hat{y}_i, \varepsilon, 1 - \varepsilon), \quad \varepsilon = 10^{-7}$$

### Gradient

$$\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial \hat{y}_i} = -\frac{1}{N}\left(\frac{y_i}{\hat{y}_i} - \frac{1 - y_i}{1 - \hat{y}_i}\right)$$

When $y_i = 1$ this simplifies to $-\frac{1}{N\hat{y}_i}$; when $y_i = 0$ it
becomes $\frac{1}{N(1 - \hat{y}_i)}$.

---

## Numerical Gradient Checking

Before trusting an analytic gradient, verify it numerically using the
**central-difference** formula:

$$\frac{\partial \mathcal{L}}{\partial \hat{y}_i} \approx \frac{\mathcal{L}(\hat{y} + h \mathbf{e}_i) - \mathcal{L}(\hat{y} - h \mathbf{e}_i)}{2h}$$

where $\mathbf{e}_i$ is the $i$-th standard basis vector (all zeros except a 1
in position $i$) and $h \approx 10^{-5}$ is the step. (It is a different number
from the clipping $\varepsilon = 10^{-7}$ above.)

If the maximum absolute difference between the numerical and analytic gradients
is below $10^{-5}$, your implementation is almost certainly correct. This check
is indispensable during the development of a new layer or loss function.
