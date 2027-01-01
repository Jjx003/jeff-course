# Trace a prediction and its gradients

"Cannot fumble" does not mean "memorize a page of symbols." It means being able to rebuild a handful of results from small pieces. We will start with one weight and two examples, do the arithmetic, and only then write the same calculation with matrices.

You need multiplication, addition, and one idea from calculus: a **derivative** tells you how fast an output changes when you nudge an input.

By the end you should be able to explain:

- what shape each gradient in a linear layer has, and why
- why some gradients add over the batch while others keep one row per example
- what `loss.backward()` computes, and where a `1/m` comes from
- why softmax with cross-entropy has such a simple gradient
- why activation choice and stored activations matter

## Forward computes, backward assigns responsibility

The **forward pass** turns inputs into a loss, one number measuring how wrong the model was. The **backward pass** starts at that number and asks of every earlier value: "if this moved a little, how would the loss move?" The answer is that value's **gradient**.

```mermaid
flowchart LR
  X["input x"] --> Z["z = wx"]
  W["weight w"] --> Z
  Z --> L["loss L"]
  L -.->|"start: dL/dL = 1"| L
  L -.->|"dL/dz"| Z
  Z -.->|"dL/dw"| W
  Z -.->|"dL/dx"| X
```

Solid arrows are forward, dotted arrows are backward. Why start at 1? Because we are asking how $L$ changes when $L$ itself changes, and that is one-for-one. This starting value is called the **seed**.

## One weight, two examples

An **example** is one item to predict. A **batch** is several examples run through the same weights before those weights are updated.

Take the model $z = wx$: input $x$, weight $w$, prediction $z$. The correct answer is $y$, and the loss for one example is $\ell = (z-y)^2$. Let $w = 2$.

| | input $x$ | target $y$ | prediction $z = wx$ | loss $\ell = (z-y)^2$ |
|---|---|---|---|---|
| example 1 | 3 | 5 | $2 \cdot 3 = 6$ | $(6-5)^2 = 1$ |
| example 2 | 1 | 4 | $2 \cdot 1 = 2$ | $(2-4)^2 = 4$ |

For now, add the losses: $L = 1 + 4 = 5$.

**How does $w$ affect one loss?** In two steps: $w$ changes $z$, then $z$ changes $\ell$. The **chain rule** says to multiply the two rates:

$$\frac{d\ell}{dw} = \underbrace{2(z-y)}_{\text{how } \ell \text{ changes with } z} \cdot \underbrace{x}_{\text{how } z \text{ changes with } w}$$

- Example 1: $2(6-5) \cdot 3 = 6$. Increasing $w$ makes this loss worse.
- Example 2: $2(2-4) \cdot 1 = -4$. Increasing $w$ makes this loss better.

**How does $w$ affect the total?** The same $w$ was used twice, so a nudge travels along both paths. Add the effects:

$$\frac{dL}{dw} = 6 + (-4) = 2$$

Overall, increasing $w$ raises the loss, so gradient descent moves $w$ *down*: it steps opposite to the gradient.

**Check it without calculus.** At $w = 2.01$ the loss is $5.021$; at $w = 1.99$ it is $4.981$. The slope is $(5.021 - 4.981)/0.02 = 2$. The next module automates this check.

## Why an input's gradient does not add

Now nudge $x_1$, example 1's input. Example 2 never used it, so there is only one path:

$$\frac{dL}{dx_1} = 2(6-5) \cdot w = 4 \qquad \frac{dL}{dx_2} = 2(2-4) \cdot w = -8$$

These stay as two separate answers, `[4, -8]`.

**Key idea:** Count the uses. A value shared by every example collects one contribution from each, and they add. A value belonging to one example keeps its own gradient.

## Sum or mean?

Most training code uses the **mean** loss. Here that is $L_{\text{mean}} = 5/2 = 2.5$. Halving the loss halves every gradient, so $dL_{\text{mean}}/dw = 2/2 = 1$.

The backward pass still *adds* the contributions; they were just scaled first: $6/2 + (-4)/2 = 1$. So the `1/m` (with $m$ examples) comes from how you defined the loss. It is not an extra averaging step in backward.

This explains a common bug. **Gradient accumulation** adds gradients from several small batches before updating. Four equal-sized micro-batches, each with a mean loss, add up to four times the full-batch mean gradient. Divide each micro-batch loss by 4.

## The same idea with arrays

A linear layer does this with several inputs and outputs at once:

$$Z = XW + b$$

| Name | Meaning | Shape |
|---|---|---|
| $X$ | one row per example, one column per input feature | `(m, n_in)` |
| $W$ | weights: one row per input, one column per output | `(n_in, n_out)` |
| $b$ | bias: one number per output, added to every row | `(n_out,)` |
| $Z$ | one row per example, one column per output | `(m, n_out)` |

(Code often calls `n_in` and `n_out` `d_in` and `d_out`.) $W$ and $b$ have no batch axis because every example shares them.

Two rules carry over from the small example:

1. **A gradient has the same shape as its tensor.** Each entry needs exactly one answer to "what if I nudged this?"
2. **Shared values add over the batch; per-example values keep their rows.** So the gradients of $W$ and $b$ have no $m$ axis, and the gradient of $X$ does.

### Why the bias becomes `.sum(0)`

Suppose the batch has 3 examples. One bias entry $b_j$ (output column $j$) is added in three places: $Z_{0,j}$, $Z_{1,j}$ and $Z_{2,j}$. Raising $b_j$ by 1 raises each of them by 1, so each local rate is 1. Multiply along each path, then add the paths:

$$\frac{\partial L}{\partial b_j} = \frac{\partial L}{\partial Z_{0,j}} \cdot 1 + \frac{\partial L}{\partial Z_{1,j}} \cdot 1 + \frac{\partial L}{\partial Z_{2,j}} \cdot 1$$

The curly $\partial$ means "nudge this one value and hold the others still." In code, doing this for every column is `dZ.sum(0)`, where `dZ` is our name for the array $\partial L/\partial Z$. Axis 0 is the examples axis, so `(3, n_out)` becomes `(n_out,)`, the shape of `b`.

The deep dive does the same for $W$ and $X$ with numbers you can check, then covers activations, softmax, and what autograd does for you.
