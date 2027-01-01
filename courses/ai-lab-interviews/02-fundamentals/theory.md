# The Linear Layer, Forwards and Backwards

## Forward, with numbers

Use $m=2$ examples, $n_{in}=3$ inputs and $n_{out}=2$ outputs. Rows of $X$ are examples; columns of $W$ are output neurons.

$$X=\begin{bmatrix}1&2&0\\0&1&3\end{bmatrix} \quad W=\begin{bmatrix}1&0\\0&1\\1&-1\end{bmatrix} \quad b=\begin{bmatrix}0&1\end{bmatrix}$$

Each entry of $XW$ is a row of $X$ times a column of $W$, added up. Example 1, output 1: $1\cdot1 + 2\cdot0 + 0\cdot1 = 1$. Then $b$ is added to both rows:

$$Z = XW + b = \begin{bmatrix}1&3\\3&-1\end{bmatrix}$$

Shapes: $(2,3)\times(3,2) = (2,2)$. The inner 3s match and are summed over; the outer sizes remain.

## Backward, with numbers

The rest of the network hands back $G = \partial L/\partial Z$, the **upstream gradient**: how the loss responds to each output. It has $Z$'s shape, $(m, n_{out})$. Suppose

$$G=\begin{bmatrix}1&-1\\2&0\end{bmatrix}$$

**One weight first.** $W_{2,1}$ connects input 2 to output 1. In example 1 it multiplies $X_{1,2}=2$; in example 2 it multiplies $X_{2,2}=1$. For each example, multiply "how much this weight moves the output" by "how much the output moves the loss," then add:

$$\frac{\partial L}{\partial W_{2,1}} = 2\cdot1 + 1\cdot2 = 4$$

**All weights at once.** That was column 2 of $X$ dotted with column 1 of $G$. Matrix multiplication uses *rows* of its left operand, so transpose $X$ to turn its columns into rows:

$$\frac{\partial L}{\partial W} = X^{\top}G = \begin{bmatrix}1&-1\\4&-2\\6&0\end{bmatrix} \qquad (n_{in}, m)\times(m, n_{out}) = (n_{in}, n_{out})$$

The dimension being summed is $m$. The batch sum happens *inside* the matmul, which is what "the batch dimension is contracted" means.

**Bias.** Each bias entry reaches every row with local rate 1, so add down the rows:

$$\frac{\partial L}{\partial b} = \sum_{i=1}^{m} G_{i,:} = \begin{bmatrix}3&-1\end{bmatrix}$$

Here $i$ counts examples, and $G_{i,:}$ means "row $i$, all columns."

**Input.** One input value feeds every *output* of its own example, so we add across outputs, never across examples. $X_{1,3}$ reaches output 1 through weight 1 and output 2 through weight $-1$: $1\cdot1 + (-1)\cdot(-1) = 2$. For all entries:

$$\frac{\partial L}{\partial X} = GW^{\top} = \begin{bmatrix}1&-1&2\\2&0&2\end{bmatrix} \qquad (m, n_{out})\times(n_{out}, n_{in}) = (m, n_{in})$$

![Flow diagram of one linear layer's backward pass: X feeds Z = XW + b, the upstream gradient dL/dZ comes back from the rest of the network, and it produces dL/dX of shape (m, n_in) by multiplying with W transpose, dL/dW = X transpose times dL/dZ, and dL/db as a sum over rows, the last two summed over the batch; a dashed edge shows X cached from the forward pass.](/courses/ai-lab-interviews/backprop-linear.svg)

**Key idea:** To rebuild these formulas, pick one entry, list every path from it to the loss, multiply along each path, and add the paths. Then use shapes to arrange the matrix product.

**Pitfall:** A matching shape is necessary, not proof. If $W$ is square, a wrong transpose can still fit. Test with different sizes for every axis.

**Aside (PyTorch's layout):** `nn.Linear` stores its weight as $(n_{out}, n_{in})$ and computes `x @ weight.T + bias`. This is a storage convention. Its gradient has that same flipped shape, as Rule 1 says. The transpose is a view: it changes how memory is indexed without copying it.

# Activation Functions

An **activation** is a function applied to each number separately, between linear layers. Without one, two layers collapse: $(XW_1)W_2 = X(W_1W_2)$, which is just one linear layer. A nonlinearity lets depth add something new.

In backward, each number's upstream gradient is multiplied by the activation's slope *at that number*. If upstream is 6 and the slope is 0.2, then 1.2 continues back. The slope controls how much signal survives.

## Four derivatives to practise

Try each before opening the answer. The values at $x=1$ let you check yourself.

**Sigmoid** squashes any number into $(0,1)$:

$$\sigma(x) = \frac{1}{1+e^{-x}}, \qquad \sigma(1) \approx 0.731$$

> **Answer (sigmoid):** $\sigma'(x) = \sigma(x)\big(1 - \sigma(x)\big)$, so $\sigma'(1) \approx 0.731 \cdot 0.269 \approx 0.197$.
>
> The chain rule on $(1+e^{-x})^{-1}$ gives $e^{-x}/(1+e^{-x})^2$. Split it into $\frac{1}{1+e^{-x}} \cdot \frac{e^{-x}}{1+e^{-x}}$. The first factor is $\sigma(x)$ and the second is $1-\sigma(x)$. Backward can therefore reuse the forward output.

**Tanh** is a stretched, shifted sigmoid with range $(-1,1)$:

$$\tanh(x) = 2\sigma(2x) - 1, \qquad \tanh(1) \approx 0.762$$

> **Answer (tanh):** $\tanh'(x) = 1 - \tanh^2(x)$, so $\tanh'(1) \approx 1 - 0.580 = 0.420$.
>
> Let $s = \sigma(2x)$. The chain rule gives $2 \cdot 2 \cdot s(1-s) = 4s(1-s)$. Since $\tanh(x) = 2s-1$, we have $1-(2s-1)^2 = 4s - 4s^2$, the same thing.

**ReLU** keeps positives and replaces negatives with zero:

$$\mathrm{ReLU}(x) = \max(x, 0), \qquad \mathrm{ReLU}(1) = 1$$

> **Answer (ReLU):** $\mathrm{ReLU}'(x) = \mathbb{1}[x > 0]$, so the slope at 1 is 1.
>
> The notation $\mathbb{1}[\cdot]$ means "1 if the statement is true, otherwise 0." At exactly zero there is a corner with no single slope. Any value from 0 to 1 is a valid *subgradient*, and frameworks use 0.

**Swish** (also called SiLU) multiplies $x$ by its own sigmoid:

$$\mathrm{Swish}(x) = x \cdot \sigma(x), \qquad \mathrm{Swish}(1) \approx 0.731$$

> **Answer (Swish):** $\mathrm{Swish}'(x) = \sigma(x) + \mathrm{Swish}(x)\big(1 - \sigma(x)\big)$, so the slope at 1 is about $0.731 + 0.197 = 0.928$.
>
> The product rule gives $\sigma(x) + x\sigma'(x)$. Substitute $\sigma' = \sigma(1-\sigma)$, then replace $x\sigma(x)$ with Swish.

![Two panels. Left: sigmoid, tanh, ReLU and Swish plotted over x from -5 to 5; sigmoid and tanh flatten at both ends while ReLU and Swish keep rising. Right: their derivatives, with a dashed line marking that sigmoid's derivative never exceeds 0.25, ReLU's derivative exactly zero for every negative x, and tanh's peaking at 1.](/courses/ai-lab-interviews/activations.svg)

Read the right panel as "how much gradient gets through."

## Why sigmoid left hidden layers

**Its slopes are small.** They never exceed 0.25. Across ten layers, the activation slopes alone contribute at most $0.25^{10} \approx 10^{-6}$. Weight matrices also scale the gradient, but they have a lot to overcome. This is the **vanishing gradient** problem.

**Its outputs are all positive.** A weight's gradient for one example is (input to that weight) × (that neuron's upstream gradient). If all inputs are positive, every weight feeding the neuron gets the same sign: all up or all down together. That restricts the update direction and can cause zigzagging. Summing examples with different upstream signs softens the effect.

Tanh is centred on zero and its slope reaches 1, but it still flattens at both ends. ReLU's slope is exactly 1 for positive inputs.

## Dying ReLU

**Pitfall (dying ReLU):** Suppose a neuron's input to ReLU is $-2, -5, -1$ across the data. Every slope is 0, so its incoming weights get no gradient and cannot fix themselves. An oversized update can cause this. The neuron usually stays dead, unless changes in earlier layers make its input positive again. Leaky ReLU uses a small slope $\alpha$ (such as 0.01) for negatives so some gradient still flows.

## GLU and SwiGLU

A **gate** is a multiplier that controls how much content passes. If the content is $[4, -2]$ and the gate is $[0.5, 1]$, the output is $[2, -2]$. Multiplying entry by entry is written $\odot$.

A gated linear unit computes both from the same input using two weight matrices:

$$\mathrm{GLU}(x) = \underbrace{(xW_1)}_{\text{content}} \odot \underbrace{\sigma(xW_2)}_{\text{gate}} \qquad \mathrm{SwiGLU}(x) = (xW_1) \odot \mathrm{Swish}(xW_2)$$

SwiGLU replaces the sigmoid gate with Swish, so this "gate" is not limited to $[0,1]$. Many modern language models use it in the feed-forward network (FFN), the per-token MLP inside each transformer layer.

**Why the hidden size changes:** let $d$ be the model width and $h$ the hidden width.

- Standard FFN, $d \to 4d \to d$: two matrices, $4d^2 + 4d^2 = 8d^2$ weights.
- SwiGLU FFN: $W_1$, $W_2$ and an output matrix, $3dh$ weights.

Set $3dh = 8d^2$ and solve: $h = \tfrac{8}{3}d$. That is the source of the number. Real models often round it to a convenient multiple. The shapes drill uses both counts.

# Softmax and Cross-Entropy

## Start with three classes

A classifier outputs one raw score per class, called **logits** $z$. **Softmax** makes them positive and sums them to 1:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Here $i$ is the class we want and $j$ runs over all classes. Suppose $p = [0.7, 0.2, 0.1]$ and the correct class is the second. Call the correct index $t$. **Cross-entropy** is $L = -\log p_t = -\log 0.2 \approx 1.61$. It is near zero when the model gives the right answer high probability.

The gradient with respect to the logits is

$$p - \mathrm{onehot}(t) = [0.7, 0.2, 0.1] - [0, 1, 0] = [0.7, -0.8, 0.1]$$

where $\mathrm{onehot}(t)$ is 1 at the correct class and 0 elsewhere. A descent step goes the opposite way: lower the wrong logits, raise the correct one.

## Why it comes out that way

Use log rules before differentiating:

$$L = -\log \frac{e^{z_t}}{\sum_j e^{z_j}} = -z_t + \log\sum_j e^{z_j}$$

Differentiate each piece with respect to one logit $z_i$:

- $-z_t$ contributes $-1$ if $i = t$, otherwise 0. That is $-\mathrm{onehot}(t)_i$.
- $\log\sum_j e^{z_j}$ contributes $\dfrac{e^{z_i}}{\sum_j e^{z_j}} = p_i$: one over the inside, times the inside's derivative.

> **Key idea:** Add the two pieces:
>
> $$\frac{\partial L}{\partial z} = p - \mathrm{onehot}(t)$$
>
> "Predicted minus target." This is for one example. With a mean loss over $N$ examples, each row is also divided by $N$.

## The Jacobian route

An interviewer may ask for the longer route. A **Jacobian** is a table of derivatives, one for every output–input pair. Softmax needs one because raising one logit changes *every* probability:

$$\frac{\partial p_j}{\partial z_i} = \begin{cases} p_j(1 - p_j) & i = j \\ -p_j p_i & i \ne j\end{cases}$$

Raising your own logit helps you; raising someone else's hurts you. The loss looks only at $p_t$, with $\partial L/\partial p_t = -1/p_t$. Multiply:

- correct class: $-\frac{1}{p_t}\cdot p_t(1-p_t) = p_t - 1$
- any other class: $-\frac{1}{p_t}\cdot(-p_t p_i) = p_i$

Same answer. In contrast, an elementwise activation has a *diagonal* Jacobian, because each output depends on one input. That is why code uses `*` there instead of a matmul.

**Pitfall:** `F.cross_entropy` expects logits and applies log-softmax itself. Passing probabilities applies softmax twice. Nothing crashes, but the distribution is flattened and training suffers.

# Backpropagation

## The algorithm

1. Run forward and save (**cache**) the values backward will need, such as $X$ and ReLU's input signs.
2. Seed the loss with $\partial L/\partial L = 1$.
3. Visit operations in reverse, so an operation runs only after everything that used its output. This is **reverse topological order**.
4. At each operation, multiply the incoming gradient by the local derivative.
5. If a value was used in several places, add the gradients that come back.

Small operations have easy local rules. With upstream gradient 5:

| Operation | Inputs | Gradients sent back | Why |
|---|---|---|---|
| $a + b$ | 2, 3 | 5, 5 | each input moves the output one-for-one |
| $a \cdot b$ | 2, 3 | 15, 10 | the slope for $a$ is $b$, and vice versa |
| $\max(a,b)$ | 2, 3 | 0, 5 | only the winner affects the output |

**Branches add.** If $y$ is used in two places and they return 4 and $-1$, its gradient is 3. This is the two-example story again. It also applies to **weight tying**, where one matrix is both the embedding and the output head: it needs the sum of both gradients.

**Cost.** Forward does one matmul per linear layer. Backward does two, one for $W$ and one for $X$. So backward is about twice the FLOPs of forward, with the same big-O.

## Why backward needs a scalar

"How does the loss change?" has one answer per parameter only if the loss is one number. `loss.backward()` can then fill in the seed of 1 for you.

If the output is $[s_1, s_2]$, there are two things to ask about. You must say how to weight them. `s.backward(gradient=torch.tensor([1., 1.]))` gives the gradient of $s_1+s_2$; `[0.5, 0.5]` gives the gradient of their mean. That argument is the seed.

## Mean loss and gradient accumulation

Let $N$ be the number of examples, $\ell_i$ the loss on example $i$, and $\theta$ any parameter. Constants and sums pass straight through derivatives:

$$L = \frac{1}{N}\sum_{i=1}^{N}\ell_i \quad\Longrightarrow\quad \frac{\partial L}{\partial \theta} = \frac{1}{N}\sum_{i=1}^{N} \frac{\partial \ell_i}{\partial \theta}$$

The gradient of the mean is the mean of the gradients. So micro-batches can reproduce a large batch if you scale correctly: for $A$ equal-sized micro-batches with mean losses, divide each loss by $A$. If sizes differ, such as different numbers of unpadded tokens, sum the losses and divide by the total count. Batch norm breaks exact equivalence, because its statistics depend on the micro-batch.

## Activation memory and checkpointing

Backward for $W$ needs $X$, so each layer's activations must survive until backward reaches it. Inference can discard them straight away. That is a major reason training uses more memory.

**Gradient checkpointing** saves only some activations and recomputes the rest. Take $N=16$ equal layers in $K=4$ segments. Instead of storing 16 activations, keep about 4 checkpoints plus the 4 layers of the segment being processed: about 8.

In general, memory is about $K + N/K$. More segments mean more checkpoints but shorter segments. The sum is smallest when the two terms are equal: $K = N/K$, so $K = \sqrt{N}$. Memory falls from $O(N)$ to $O(\sqrt{N})$.

**Cost:** call one full forward pass 1 unit, so backward is about 2. Recomputing adds at most about 1 more: $(1+2+1)/(1+2) = 4/3$, or roughly 33% extra compute. The last segment can stay in memory, so the exact extra is $(K-1)/K$ of a forward pass.

## Gradient checking

To test a hand-written gradient, nudge one parameter $x$ by a small $h$ in both directions and measure the slope:

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$$

Here $f$ is the loss. The points are $2h$ apart, hence the denominator. This **central** difference has error proportional to $h^2$. The one-sided version has error proportional to $h$, because the curve's bend does not cancel.

Use `float64` and $h \approx 10^{-5}$. If $h$ is too large the curve bends between the points; if it is too small you subtract two nearly equal numbers and lose digits. Compare with *relative* error, since 0.001 is tiny next to 1000 and huge next to 0.0001. You will build this next.

# Autograd

Autograd records the graph while your forward code runs, then performs the steps above. Common questions:

- **Gradients accumulate.** If `.grad` is 2 and the next backward produces 3, it becomes 5. That enables accumulation, and it is why you call `optimizer.zero_grad()` between updates.
- **Leaf tensors** are not the output of a recorded operation; parameters are the usual case. They keep `.grad`. Intermediate tensors do not unless you call `retain_grad()`.
- **`detach()` vs `no_grad()`.** `detach()` returns a tensor cut off from its history, for a stop-gradient inside a loss, such as a distillation target. `torch.no_grad()` turns off recording for a block, for evaluation or a frozen reference model.
- **In-place operations** overwrite memory. If autograd saved that value for backward, PyTorch raises "a variable needed for gradient computation has been modified by an inplace operation."

**Check the shapes yourself.** Without looking back, take $X$ of shape $(4, 3)$ and $W$ of shape $(3, 2)$. Name the shapes of $Z$, $\partial L/\partial Z$, $\partial L/\partial W$, $\partial L/\partial b$ and $\partial L/\partial X$, and say which ones add over the batch.

> **Answer:** $(4,2)$, $(4,2)$, $(3,2)$, $(2,)$ and $(4,3)$. The gradients of $W$ and $b$ add over the 4 examples because every example shares them.
