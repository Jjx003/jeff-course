## The example

We want to predict a number for each of two examples. Each example has three features.

```python
X = [[1, 2, 0],
     [3, 0, 1]]      # one row per example, one column per feature
w = [2, 1, -1]       # one weight per feature
y = [3, 7]           # one target per example
```

Here is the full calculation in math notation:

$$
\hat y_i = \sum_{j=1}^{D} X_{ij} w_j
\qquad
L(w) = \frac{1}{N}\sum_{i=1}^{N} (\hat y_i - y_i)^2
$$

The first equation makes predictions. The second measures their average squared error. $N=2$ is the number of examples and $D=3$ is the number of features. The hat on $\hat y$ marks a prediction; plain $y$ is the target.

## Axes and indices

An **axis** is one direction you can index along. A **shape** lists the length of each axis.

| Name | Shape | Meaning of each axis |
|---|---|---|
| `X` | `(2, 3)` | example, feature |
| `w` | `(3,)` | feature |
| `y` | `(2,)` | example |

Papers often write $X \in \mathbb{R}^{N \times D}$. Read it as "`X` holds real numbers and has shape `(N, D)`".

In $X_{ij}$, the first index picks the row and the second picks the column. Math usually counts from 1, while Python counts from 0:

$$
X_{2,1} = 3
$$

```python
X[1][0]   # 3: second row, first column
```

**Pitfall:** Subtract 1 when you translate a specific math index such as $X_{2,1}$. When you translate a whole sum, `range(N)` already covers every position, so do not subtract again.

## A sum is a loop

$\sum_{j=1}^{D}$ means "let $j$ take each value from 1 to $D$, and add up the results". For the first prediction, fix $i=1$:

$$
\hat y_1 = (1)(2) + (2)(1) + (0)(-1) = 4
$$

In Python, the sum over $j$ is the inner loop. The index left over, $i$, becomes the outer loop:

```python
N, D = 2, 3

y_hat = []
for i in range(N):
    total = 0
    for j in range(D):
        total += X[i][j] * w[j]
    y_hat.append(total)

print(y_hat)   # [4, 5]
```

**Key idea:** An index under a sum disappears from the result. An index that is not summed remains as an axis. In $\sum_j X_{ij}w_j$, $j$ disappears and $i$ remains, so the result has shape `(N,)`.

The same rule explains sums along an axis:

- $\sum_i X_{ij}$ adds down the examples and leaves one number per feature: `[4, 2, 1]`.
- $\sum_j X_{ij}$ adds across the features and leaves one number per example: `[3, 4]`.

## The `@` symbol

The double loop above is a matrix-vector product. Math writes it as $\hat y = Xw$; array code writes it as `X @ w`.

When both sides are matrices, every column of the second matrix gets its own set of sums:

$$
C_{ik} = \sum_j A_{ij}B_{jk}
$$

The shared index $j$ is summed away. This gives the shape rule:

```text
(N, D) @ (D, K) -> (N, K)
    ^     ^
    these must match, then disappear
```

Suppose we keep `w` as the first column of a matrix and add a second column of weights:

```python
W = [[ 2, 0],
     [ 1, 1],
     [-1, 3]]        # shape (3, 2): feature, output

C = [[sum(X[i][j] * W[j][k] for j in range(3))
      for k in range(2)]
     for i in range(2)]

print(C)   # [[4, 2], [5, 3]]
```

The first column of `C` is our old `y_hat`. We will use the single vector `w` from here on.

**Pitfall:** `*` is not `@`. In array code, `*` multiplies matching entries and does not add anything up.

## Expectations are weighted averages

The loss needs the squared error for each example:

```python
error = [y_hat[i] - y[i] for i in range(N)]   # [1, -2]
sq = [e ** 2 for e in error]                  # [1, 4]

L = sum(sq) / N
print(L)   # 2.5
```

Now suppose an example is chosen at random. An **expectation** multiplies each possible value by its probability, then adds:

$$
\mathbb{E}_{i \sim p}[s_i] = \sum_i p_i s_i
$$

Read the left side as "the average of $s_i$ when $i$ is drawn from $p$". With $s$ set to our squared errors:

```python
def expectation(p, values):
    return sum(p[i] * values[i] for i in range(len(values)))

print(expectation([0.5, 0.5], sq))     # 2.5, the loss
print(expectation([0.75, 0.25], sq))   # 1.75
```

Equal probabilities give the ordinary mean. Unequal probabilities favor some examples.

In training, the real distribution is usually unknown. Code then averages over a sampled batch. That `mean()` is an estimate of the expectation, and it changes from batch to batch.

## Gradient symbols

The loss depends on three weights. The **partial derivative** $\frac{\partial L}{\partial w_j}$ asks: if only $w_j$ changes slightly, how fast does $L$ change?

You can estimate the answer by nudging one weight:

```python
def loss(w):
    total = 0
    for i in range(N):
        pred = sum(X[i][j] * w[j] for j in range(D))
        total += (pred - y[i]) ** 2
    return total / N

h = 0.01
print((loss([2 + h, 1, -1]) - loss([2, 1, -1])) / h)   # about -4.95
```

The **gradient** $\nabla_w L$ collects one partial derivative per weight. It has the same shape as `w`. The subscript tells you which variable is being changed; `X` and `y` stay fixed.

For this loss, calculus gives an exact formula:

$$
\frac{\partial L}{\partial w_j}
= \frac{2}{N}\sum_{i=1}^{N} (\hat y_i - y_i)X_{ij}
$$

The 2 comes from differentiating the square. $X_{ij}$ appears because it is how much prediction $i$ moves when $w_j$ increases by 1. Now $i$ is summed and $j$ remains:

```python
grad = [2 / N * sum(error[i] * X[i][j] for i in range(N))
        for j in range(D)]

print(grad)   # [-5.0, 2.0, -2.0]
```

The first entry is close to our estimate of $-4.95$. A smaller nudge would bring the estimate closer to $-5$.

The signs tell you what a small change does. Increasing the first weight lowers the loss, while increasing the second raises it. Gradient descent moves against the gradient, so it would increase the first weight and decrease the second.

The matrix form is $\nabla_w L = \frac{2}{N}X^\top(\hat y-y)$. The symbol $\top$ means transpose: swap rows and columns, so $X^\top$ has shape `(3, 2)`. Check the shapes: `(3, 2) @ (2,) -> (3,)`, which matches `w`.

## The same example with arrays

NumPy runs these loops for you. The numbers and axes are the same as before.

```python
import numpy as np

X = np.array([[1, 2, 0], [3, 0, 1]])
w = np.array([2, 1, -1])
y = np.array([3, 7])

X[1, 0]                       # 3
X.sum(axis=0)                 # [4, 2, 1]: examples summed away
X.sum(axis=1)                 # [3, 4]: features summed away

y_hat = X @ w                 # [4, 5]
error = y_hat - y             # [1, -2]
L = (error ** 2).mean()       # 2.5

p = np.array([0.75, 0.25])
(p * error ** 2).sum()        # 1.75

grad = 2 / len(y) * X.T @ error   # [-5., 2., -2.]
```

`axis=0` names the axis that is removed, not the one that is kept. `X.T` is the transpose.

## Diagnostic

This is unscored. Use paper and these new values:

$$
A = \begin{bmatrix} 2 & 1 \\ 0 & 4 \\ 1 & 1 \end{bmatrix}
\qquad
v = \begin{bmatrix} 3 \\ -1 \end{bmatrix}
\qquad
q = \begin{bmatrix} 0.5 \\ 0.25 \\ 0.25 \end{bmatrix}
$$

1. **Axes.** What is the shape of $A$? Write $A_{3,2}$ as a Python list lookup and give its value.
2. **Sums.** Write $\sum_{i=1}^{3} A_{i1}A_{i2}$ as one line of Python, then evaluate it. Is the result a number or a list?
3. **Products.** Let $z = Av$. Find the shape and entries of $z$. In NumPy, with `v` stored as shape `(2,)`, would `v @ A` work?
4. **Expectation.** Evaluate $\mathbb{E}_{i \sim q}[z_i]$.
5. **Gradient.** Let $G(v) = \frac{1}{2}\sum_i z_i^2$. You are given $\frac{\partial G}{\partial v_j} = \sum_i z_i A_{ij}$. Find $\nabla_v G$. If $v_2$ increases slightly, does $G$ rise or fall?

Finish all five before you continue.

## Worked solutions

> **Answer (1, axes):** The shape is `(3, 2)`: three rows, two columns. $A_{3,2}$ is `A[2][1]`, which is 1.

> **Answer (2, sums):** `sum(A[i][0] * A[i][1] for i in range(3))`
>
> This is $(2)(1) + (0)(4) + (1)(1) = 3$. The only index is summed away, so the result is a single number.

> **Answer (3, products):** The shapes are `(3, 2) @ (2,) -> (3,)`. The entries are:
>
> - $(2)(3) + (1)(-1) = 5$
> - $(0)(3) + (4)(-1) = -4$
> - $(1)(3) + (1)(-1) = 2$
>
> So $z = [5, -4, 2]$. `v @ A` fails because the touching lengths in `(2,) @ (3, 2)` are 2 and 3.

> **Answer (4, expectation):** $(0.5)(5) + (0.25)(-4) + (0.25)(2) = 2.5 - 1 + 0.5 = 2$.
>
> The plain mean of $z$ is 1. The answer differs because $q$ gives the first entry more weight.

> **Answer (5, gradient):** The sum is over $i$, so there is one entry for each $j$:
>
> - $j=1$: $(5)(2) + (-4)(0) + (2)(1) = 12$
> - $j=2$: $(5)(1) + (-4)(4) + (2)(1) = -9$
>
> So $\nabla_v G = [12, -9]$, with the same shape as $v$. The second entry is negative, so a small increase in $v_2$ makes $G$ fall. In array code, the gradient is `A.T @ z`.

If you missed one, return to the section with the matching topic and redo that calculation with the diagnostic's numbers.
