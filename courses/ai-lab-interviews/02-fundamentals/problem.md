# Fundamentals You Cannot Fumble

There is a specific failure mode in AI lab interviews that has nothing to do with not knowing enough. It is knowing a great deal about transformers and then being unable to state the derivative of softmax composed with cross-entropy, or being unsure whether the gradient of a bias accumulates over the batch dimension.

Interviewers probe this deliberately. The reasoning is that someone who has only ever called `loss.backward()` will be helpless the first time a gradient is `NaN` at step 4,000, and gradients being `NaN` at step 4,000 is a substantial fraction of the actual job.

## What gets asked here

- Write the forward and backward pass of a linear layer. What shape is each gradient, and why?
- Why is the gradient of cross-entropy with respect to the logits so clean?
- Why do we use ReLU instead of sigmoid in hidden layers? What is a dying ReLU?
- What is SwiGLU and why did it replace ReLU in modern LMs?
- What does `.backward()` actually do? Why does it need a scalar?
- What is gradient checkpointing, what does it cost, and what is the optimal number of checkpoints?
- What is stored during a forward pass, and what does that mean for memory?

## The mental model to carry in

Every question in this module reduces to one picture: a neural network is a **computation graph**, the forward pass caches whatever the backward pass will need, and backprop is repeated application of the chain rule in reverse topological order.

```mermaid
flowchart LR
  X["x"] --> L1["z = xW + b"]
  L1 --> A["h = f(z)"]
  A --> L2["s = hu"]
  L2 --> LO["L"]
  LO -.->|"dL/ds = 1"| L2
  L2 -.->|"dL/dh"| A
  A -.->|"dL/dz"| L1
  L1 -.->|"dL/dx"| X
  L1 -.->|"dL/dW stored"| W["W grad"]
  L2 -.->|"dL/du stored"| U["u grad"]
```

Two rules make every shape question answerable without deriving anything. Both fall out of one worked example, so start there.

### First, what a batch is

An **example** is one item you want a prediction for: one sentence, one image, one row of a spreadsheet. Training doesn't push them through the network one at a time — it pushes a **batch**, say 32 of them, through together, because a GPU does 32 at once for close to the price of one. That's the only reason batches exist.

Batches change nothing about the calculus. They mean one thing: the same weights get used on all 32 examples before anything is updated. Everything below follows from that.

### One weight, two examples

The smallest setup that still has a batch in it. One weight, `w = 2`. Two examples: inputs $x_1 = 3$ and $x_2 = 1$, correct answers $y_1 = 5$ and $y_2 = 4$. The model is $z = wx$ and the per-example loss is squared error $(z-y)^2$.

| | $z = wx$ | $\ell = (z-y)^2$ |
|---|---|---|
| example 1 | $2 \cdot 3 = 6$ | $(6-5)^2 = 1$ |
| example 2 | $2 \cdot 1 = 2$ | $(2-4)^2 = 4$ |

The batch loss is $L = \ell_1 + \ell_2 = 5$.

The backward pass answers exactly one question: **if I nudge `w` up a little, what happens to $L$?**

Here's the point. That one `w` was used to compute $z_1$ *and* $z_2$. Nudge it and both move. So the change in $L$ is the change coming through example 1 plus the change coming through example 2:

$$\frac{d\ell_1}{dw} = 2(z_1-y_1)\cdot x_1 = 2(1)(3) = 6$$

$$\frac{d\ell_2}{dw} = 2(z_2-y_2)\cdot x_2 = 2(-2)(1) = -4$$

$$\frac{dL}{dw} = 6 + (-4) = 2$$

Check it if you want: at `w = 2.01` the batch loss is $5.021$, so a step of $0.01$ raised the loss by about $0.021$ — a slope of about 2, which is what the sum said.

**That addition is all "summed over the batch" means.** One weight gets one number telling you which way to move it, built by adding up what each example wanted. Example 1 pulled `w` up by 6, example 2 pulled it down by 4, net 2. There's only one `w`, so it only gets one number.

### Why the inputs behave differently

Now ask the same question about $x_1$ instead of `w`.

$x_1$ is example 1's input. It was used to compute $z_1$ and nothing else — example 2 never saw it, so changing $x_1$ cannot change $\ell_2$. There is nothing to add up:

$$\frac{dL}{dx_1} = 2(z_1-y_1)\cdot w = 4 \qquad \frac{dL}{dx_2} = 2(z_2-y_2)\cdot w = -8$$

Two separate answers, one per example, and they stay separate. That's what "keeps the batch dimension" means — you end up with a list of two numbers instead of one.

So the two cases differ by exactly one thing: **how many examples touched the tensor.** `w` was touched by both, so its gradient collapses to one number. Each $x_i$ was touched by one, so theirs stay a list.

### Now the two rules

Scaling up changes nothing but the size of the arrays. `X` has shape `(m, d_in)` — `m` rows, one per example, each row holding that example's `d_in` input numbers. `W` has shape `(d_in, d_out)` and has no batch axis at all, because there's one `W` shared by every example, exactly like the single `w` above.

**Rule 1 — the gradient of a tensor has the same shape as the tensor.** If `W` is `(d_in, d_out)`, then `dL/dW` is `(d_in, d_out)`. Always. This alone resolves most "which way does the transpose go" confusion: there is exactly one arrangement of the matmul that produces the right shape.

**Rule 2 — shared tensors sum over the batch, unshared tensors stack.** `W` and `b` are shared, so their gradients have no batch axis — the `m` got added away, exactly like the two contributions to `dL/dw` above became one number. `X` is per-example, so `dL/dX` is `(m, d_in)`, still one row per example.

### What that looks like in actual arrays

Worth spelling out, because this is where the notation usually arrives without warning.

The layer computes

$$Z = XW + b$$

`Z` is the layer's output, shape `(m, d_out)` — one row of outputs per example. `b` is the **bias**: a single row of `d_out` numbers, added to *every* row of `XW`. The backward pass hands you `dL/dZ`, which by Rule 1 has the same shape as `Z`, so `(m, d_out)`: one gradient row per example.

**The bias, derived properly.** Take a batch of 3 examples, so `Z` is `(3, d_out)`, and pick one entry of the bias — call it $b_j$. Writing $A = XW$, the forward pass says

$$Z_{0,j} = A_{0,j} + b_j \qquad Z_{1,j} = A_{1,j} + b_j \qquad Z_{2,j} = A_{2,j} + b_j$$

That one number $b_j$ appears in three places. So there are three separate routes from $b_j$ to the loss:

$$b_j \rightarrow Z_{0,j} \rightarrow L \qquad b_j \rightarrow Z_{1,j} \rightarrow L \qquad b_j \rightarrow Z_{2,j} \rightarrow L$$

The **multivariable chain rule** says: work out the effect along each route, then add the effects. That is the piece usually left out, and it is the whole reason a sum appears.

$$\frac{\partial L}{\partial b_j} = \frac{\partial L}{\partial Z_{0,j}}\frac{\partial Z_{0,j}}{\partial b_j} + \frac{\partial L}{\partial Z_{1,j}}\frac{\partial Z_{1,j}}{\partial b_j} + \frac{\partial L}{\partial Z_{2,j}}\frac{\partial Z_{2,j}}{\partial b_j}$$

Now read the three local derivatives off the forward equations. Each $Z_{i,j}$ is *something else plus $b_j$*, so raising $b_j$ by one raises $Z_{i,j}$ by exactly one:

$$\frac{\partial Z_{0,j}}{\partial b_j} = \frac{\partial Z_{1,j}}{\partial b_j} = \frac{\partial Z_{2,j}}{\partial b_j} = 1$$

Substitute, and the three factors of 1 disappear:

$$\boxed{\ \frac{\partial L}{\partial b_j} = \frac{\partial L}{\partial Z_{0,j}} + \frac{\partial L}{\partial Z_{1,j}} + \frac{\partial L}{\partial Z_{2,j}}\ }$$

One number for $b_j$, built by adding up one contribution per example. Exactly the toy result from earlier, now with subscripts.

**And that is what `.sum(0)` means.** Doing the above for every $j$ at once — every column of `dL/dZ` collapsed to a single number by adding down its rows — is written `dL_dZ.sum(0)` in NumPy or PyTorch. The `0` names the axis being summed away; axis 0 is the row axis, and rows are examples. You start with `(3, d_out)`, you sum away the 3, you are left with `(d_out,)` — which is the shape of `b`, as Rule 1 requires.

**The weight.** The formula is

$$\frac{\partial L}{\partial W} = X^{\top} \frac{\partial L}{\partial Z}$$

written `X.T @ dL_dZ` in code, where `.T` transposes and `@` is matrix multiplication. Check the shapes: `X.T` is `(d_in, m)`, `dL/dZ` is `(m, d_out)`, so the product is `(d_in, d_out)` — matching `W`, as Rule 1 demands.

Now notice where the batch went. A matrix product multiplies along the dimension the two operands share and **adds up** the results — that shared dimension here is `m`, the batch. So the sum over the batch is not something you do after the matmul. The matmul *is* the sum. That is what people mean when they say the batch dimension gets "contracted away".

**And no, the backward pass never averages.** If you see a `1/m` in your gradients it came from writing the loss as `.mean()` instead of `.sum()`, and it was already there before any derivative was taken — above, $L$ was $\ell_1 + \ell_2$, so nothing divided by two. Backward always adds. (This is why gradient accumulation needs care: four micro-batches each contributing the mean of its own quarter sum to *four times* the full-batch mean, so each micro-batch loss must be divided by the number of accumulation steps.)

Everything in the deep dive follows from those two rules plus the chain rule.
