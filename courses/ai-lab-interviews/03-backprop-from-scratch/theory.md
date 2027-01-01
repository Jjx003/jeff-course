# One Tiny Network, All the Way Through

Here is the lab's model with two examples, two features, two hidden units and two classes. Biases start at zero. Numbers are rounded to three decimals.

$$X=\begin{bmatrix}1&2\\2&-1\end{bmatrix} \quad W_1=\begin{bmatrix}1&-1\\1&1\end{bmatrix} \quad W_2=\begin{bmatrix}1&0\\0&2\end{bmatrix} \quad y=[0, 1]$$

Rows of $X$ are examples. The list $y$ says example 0 belongs to class 0 and example 1 to class 1, counting from zero as numpy does.

## Forward

| Step | Example 0 | Example 1 |
|---|---|---|
| $Z_1 = XW_1 + b_1$ | $[3, 1]$ | $[1, -3]$ |
| $H_1 = \mathrm{ReLU}(Z_1)$ | $[3, 1]$ | $[1, 0]$ |
| $Z_2 = H_1W_2 + b_2$ (logits) | $[3, 2]$ | $[1, 0]$ |
| $P = \mathrm{softmax}(Z_2)$ | $[0.731, 0.269]$ | $[0.731, 0.269]$ |
| $-\log p(\text{correct})$ | $0.313$ | $1.313$ |

Both rows have the same probabilities because softmax depends only on *differences* between logits, and both differ by 1. Example 1 has the larger loss because its correct class received only 0.269.

The batch loss is the mean: $L = (0.313 + 1.313)/2 = 0.813$. In symbols, with $N$ examples:

$$L = \frac{1}{N}\sum_{i=0}^{N-1} -\log P_{i,y_i}$$

Read $P_{i,y_i}$ as "row $i$, column of that row's correct class." In numpy, that is `probs[np.arange(n), y]`.

## Backward, one step at a time

**Seed.** Start with $\partial L/\partial L = 1$. We do not write it in code because multiplying by 1 changes nothing.

**1. Logits: predicted minus target, divided by $N$.**

$$dZ_2 = \frac{P - \mathrm{onehot}(y)}{N} = \frac{1}{2}\begin{bmatrix}0.731-1&0.269\\0.731&0.269-1\end{bmatrix} = \begin{bmatrix}-0.134&0.134\\0.366&-0.366\end{bmatrix}$$

We write $dZ_2$ for $\partial L/\partial Z_2$, matching `dz2` in the code. Each row sums to zero: softmax only moves probability between classes.

**2. Second layer's weights and bias.** Every example shares them, so add over examples:

$$dW_2 = H_1^{\top}\, dZ_2 = \begin{bmatrix}-0.038&0.038\\-0.134&0.134\end{bmatrix} \qquad db_2 = \text{column sums of } dZ_2 = [0.231, -0.231]$$

Check the top-left entry. Hidden unit 0 was 3 and 1 across the two examples, so $3(-0.134) + 1(0.366) \approx -0.038$.

**3. Back through $W_2$ to the hidden activations.** These belong to individual examples, so the rows stay:

$$dH_1 = dZ_2\, W_2^{\top} = \begin{bmatrix}-0.134&0.269\\0.366&-0.731\end{bmatrix}$$

**4. Back through ReLU.** Example 1's second hidden score was $-3$. ReLU output 0, and a small nudge would leave it at 0, so its gradient is blocked:

$$dZ_1 = dH_1 \odot \mathbb{1}[Z_1 > 0] = \begin{bmatrix}-0.134&0.269\\0.366&0\end{bmatrix}$$

The symbol $\odot$ means multiply matching entries. $\mathbb{1}[Z_1>0]$ is the 1/0 mask, `(z1 > 0)` in code.

**5. First layer's weights and bias.** Same rule as step 2, with $X$ as the input:

$$dW_1 = X^{\top} dZ_1 = \begin{bmatrix}0.597&0.269\\-0.634&0.538\end{bmatrix} \qquad db_1 = [0.231, 0.269]$$

Nudging $W_1$'s top-left entry by $\pm10^{-5}$ and measuring the loss also gives a slope of $0.597$.

**Key idea:** Backward is the same linear-layer rule twice, with a ReLU mask between. Only the incoming gradient changes.

## The same steps in the lab's shapes

| Code | Shape check | Batch axis |
|---|---|---|
| `dz2 = (probs - onehot) / N` | `(N, C)` | kept |
| `dW2 = h1.T @ dz2` | `(H, N) @ (N, C) = (H, C)` | summed by the matmul |
| `db2 = dz2.sum(axis=0)` | `(C,)` | summed |
| `dh1 = dz2 @ W2.T` | `(N, C) @ (C, H) = (N, H)` | kept |
| `dz1 = dh1 * (z1 > 0)` | `(N, H)` | kept |
| `dW1 = x.T @ dz1` | `(D, N) @ (N, H) = (D, H)` | summed by the matmul |
| `db1 = dz1.sum(axis=0)` | `(H,)` | summed |

In our tiny network every size was 2, so a missing transpose would still have run and given wrong numbers. The lab uses 16, 5, 7 and 3 so that shape errors show up.

## Where the `1/N` goes

The mean gives each example $1/N$ of the loss. Putting it in `dz2` is enough, because every later gradient is computed *from* `dz2` and inherits the factor.

**Pitfall:** Dividing again, for example with `dz1.mean(axis=0)`, makes that gradient $N$ times too small. With plain SGD, this acts like a learning rate $N$ times smaller for that parameter. The model may still learn, so the bug is easy to miss without a gradient check.

## Numerically stable softmax

Try the logits $[1000, 999]$. Computing $e^{1000}$ overflows to infinity, and infinity divided by infinity is `nan`. Since only differences matter, subtract the row maximum first: $[0, -1]$ gives $[0.731, 0.269]$ with no trouble.

$$\mathrm{softmax}(z)_i = \frac{e^{z_i - z_{\max}}}{\sum_j e^{z_j - z_{\max}}}$$

This leaves the answer unchanged because numerator and denominator are both divided by $e^{z_{\max}}$. The largest term is now $e^0 = 1$, so nothing overflows and the denominator is at least 1. (In float32, $e^x$ overflows near $x = 88$; in float64, near 709.)

Shifting alone does not make `log(softmax(z))` safe. With logits $[0, -800]$ the second probability rounds to 0, and its log is $-\infty$. So compute the log directly. Write $s_i = z_i - z_{\max}$ for the shifted logits:

$$\log \mathrm{softmax}(z)_i = s_i - \log\sum_j e^{s_j}$$

This gives $-800$, the right answer. It is what the starter's `log_softmax` does.

## Why check gradients twice

**Finite differences** ask: "does `backward` match *my* `forward`?" They catch a missing mask, a wrong transpose or a misplaced `1/N`. They cannot tell you that `forward` computes the wrong loss. They need two forward passes per parameter, so they suit small float64 models.

**Autograd comparison** asks: "does my model match a separate reference?" It also catches differences in convention, such as sum versus mean or a transposed weight layout. It cannot catch a mistake you made in both versions.

**Key idea:** One check tests your calculus against your own function. The other tests your function against someone else's implementation.

### Measuring one slope

For each parameter entry, compute the loss at $+h$ and at $-h$, then restore the original value:

$$\text{slope} \approx \frac{L(+h) - L(-h)}{2h}$$

`params[name].reshape(-1)` gives a flat **view** of these arrays, meaning the same memory seen as one long list. Writing to `flat[i]` therefore changes the real parameter, and one loop handles both matrices and vectors.

### Comparing two gradients

$$\text{relative error} = \frac{|a-b|}{\max(|a|+|b|,\ \varepsilon)}$$

$a$ and $b$ are matching entries of the two gradients, and $\varepsilon = 10^{-12}$ prevents division by zero. If $a=2.0$ and $b=2.1$, the error is $0.1/4.1 \approx 0.024$. Compute it for every entry and return the largest, so one bad entry cannot hide.
