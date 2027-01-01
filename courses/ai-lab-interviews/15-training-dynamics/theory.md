# AdamW

## Start with one parameter

Let a parameter be $\theta=1.0$, its gradient $g=2$, and the learning rate $\eta=0.01$. Plain gradient descent moves against the gradient:

$$\theta \leftarrow \theta-\eta g = 1.0-0.01\times2=0.98$$

This has two weaknesses.

**The gradient is noisy.** It comes from one batch, not all the data. Gradients of $3,-2,4,-1$ point back and forth, although their average is $+1$. A running average keeps the consistent part.

**Gradient sizes differ.** If one parameter has gradients near 10 and another near 0.01, one learning rate gives steps that differ by 1000 times. Dividing each gradient by its own recent size makes the steps comparable.

Adam does both. For each parameter it stores $m$, a running average of gradients, and $v$, a running average of *squared* gradients. The square removes the sign, so $\sqrt v$ measures recent size.

![Two panels. Left: one parameter's raw gradient over 60 steps, flipping sign constantly, with a running average that tracks the steady underlying direction. Right: raw gradient magnitudes across six tensors spanning three thousand times, beside Adam's steps, all of them one.](/courses/ai-lab-interviews/adam-two-problems.svg)

## Two steps by hand

Start with $m=0$, $v=0$, $\theta=1$. Use $\beta_1=0.9$, $\beta_2=0.95$, $\eta=0.01$, no weight decay, and gradients $g_1=2$, $g_2=1$.

**Step 1.** Keep 90% of the old $m$ and add 10% of the new gradient. Do the same for $v$ with 95% and 5%:

- $m_1=0.9(0)+0.1(2)=0.2$
- $v_1=0.95(0)+0.05(2^2)=0.2$

These are too small because both averages started at zero. Divide by the weight given to real data so far, 0.1 and 0.05:

- $\hat m_1=0.2/0.1=2$
- $\hat v_1=0.2/0.05=4$

The step is $0.01\times2/\sqrt4=0.01$, so $\theta=0.99$.

**Step 2.**

- $m_2=0.9(0.2)+0.1(1)=0.28$, and $\hat m_2=0.28/(1-0.9^2)=1.474$
- $v_2=0.95(0.2)+0.05(1)=0.24$, and $\hat v_2=0.24/(1-0.95^2)=2.462$

The step is $0.01\times1.474/\sqrt{2.462}=0.0094$, so $\theta\approx0.9806$.

## The update in symbols

At step $t$, which starts at 1, apply these equations to every parameter separately:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$$

$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

$$\theta_t = \theta_{t-1} - \underbrace{\eta\lambda\theta_{t-1}}_{\text{weight decay}} - \underbrace{\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}}_{\text{gradient step}}$$

| Symbol | Meaning | Common value |
|---|---|---|
| $\eta$ | learning rate | chosen by tuning |
| $\beta_1$ | fraction of the old gradient average kept | 0.9 |
| $\beta_2$ | fraction of the old squared average kept | 0.95 for many LLMs; 0.999 is the library default |
| $\epsilon$ | prevents division by zero | $10^{-8}$ |
| $\lambda$ | weight-decay strength | 0.1 for many LLMs |

In code, $m$, $v$, $g$ and $\theta$ are tensors of the same shape, and every operation is elementwise. A running average with factor $\beta$ remembers roughly $1/(1-\beta)$ steps: 10 for 0.9 and 20 for 0.95.

## Bias correction

Why divide by $1-\beta^t$? Suppose every gradient is $g$. Starting from zero:

- after one step, $m_1=(1-\beta_1)g$;
- after two, $m_2=\beta_1(1-\beta_1)g+(1-\beta_1)g=(1-\beta_1^2)g$;
- after $t$, $m_t=(1-\beta_1^t)g$.

Dividing by $1-\beta_1^t$ recovers $g$. The same reasoning applies to $v$ and $g^2$. With changing gradients, the division corrects the average for its zero start. As $t$ grows, $\beta^t$ goes to zero and the correction disappears.

Without correction, the first-step error can go either way, because $m$ and $\sqrt v$ are wrong by different amounts:

$$\text{first step}=\eta\frac{1-\beta_1}{\sqrt{1-\beta_2}}$$

| $\beta_1$ | $\beta_2$ | First step without correction | Correct first step |
|---|---|---|---|
| 0.9 | 0.999 | $3.16\eta$, too large | $\eta$ |
| 0.9 | 0.95 | $0.447\eta$, too small | $\eta$ |

**Pitfall:** "Without bias correction, steps are too large" is true for $\beta_2=0.999$, not for every setting. State the values.

## Why warmup is still useful

Bias correction fixes the zero start. It does not add more data. At step 1, a parameter with gradient 1 and a parameter with gradient $0.000001$ both move by about $\eta$, because each gradient is divided by its own size. Adam cannot yet tell a steady direction from one batch's noise.

**Key idea:** Early full-size steps move almost every parameter by about $\eta$ on very little evidence, while the network's activations are changing quickly. Warmup keeps those steps small until the averages contain more batches.

A single parameter's first step is not enormous; it is at most about $\eta$. The risk comes from many parameters moving together in poorly estimated directions.

## Adam versus AdamW

**Weight decay** pulls weights toward zero. The question is where to put the pull.

The older approach adds it to the gradient:

$$g_t \leftarrow g_t + \lambda\theta$$

Adam then divides everything by $\sqrt v$, including the decay. Take two weights, both 1.0, with $\eta=0.01$ and $\lambda=0.1$. Ignore the small effect of the decay on $v$:

| Recent gradient size $\sqrt v$ | Decay when added to the gradient, $\eta\lambda\theta/\sqrt v$ | Decay in AdamW, $\eta\lambda\theta$ |
|---|---|---|
| 1 | 0.001 | 0.001 |
| 0.1 | 0.01 | 0.001 |

With the older method, decay depends on gradient size: weights with large gradients decay less. AdamW subtracts $\eta\lambda\theta$ directly, so both weights lose the same fraction. That separation is what "decoupled weight decay" means.

**Gotcha (which parameters get weight decay?):** A common convention is to decay weight matrices but not biases or normalization gains. A gain sets the scale of a normalized vector, and pulling it toward zero works against that job. Use parameter groups:

```python
torch.optim.AdamW([
    {"params": decay_params,    "weight_decay": 0.1},
    {"params": no_decay_params, "weight_decay": 0.0},
])
```

## Memory

In fp32, each parameter needs 4 bytes for itself, 4 for its gradient, 4 for $m$ and 4 for $v$. The moments are 8 of the 16 bytes. That is why 8-bit Adam compresses them, and why ZeRO stage 1 splits optimizer state across GPUs first.

**Gradient accumulation** saves activation memory instead. Process $k$ small batches, add their gradients, then take one optimizer step. If the batches are the same size and each loss is a mean, divide each loss by $k$; otherwise the gradient is $k$ times too large. Clip once, after the last batch.

## Beyond AdamW: Muon

Adam scales each number in a matrix separately. **Muon** considers the whole matrix.

Suppose a momentum update is

$$\begin{bmatrix}10&0\\0&0.1\end{bmatrix}$$

It moves strongly in one direction and hardly at all in the other. Muon changes it to approximately

$$\begin{bmatrix}1&0\\0&1\end{bmatrix}$$

so both directions receive similar movement. The sizes 10 and 0.1 are the matrix's **singular values**: how strongly it acts along each of its main directions. Making them all about 1 is called orthogonalizing the update. Muon approximates this with a few matrix multiplications, known as Newton–Schulz iterations.

- It is used for two-dimensional hidden weight matrices. Embeddings, output layers, norms and biases normally stay on AdamW.
- It stores one momentum buffer for those matrices rather than Adam's two.
- Moonshot AI reported training Kimi K2, a mixture-of-experts model with about 1T parameters, with a Muon variant. They added QK-clip to limit growth in attention scores.

That shows it can work at large scale. It does not show that it is the best choice for every model.

![Two panels. Left: singular values of a raw momentum update on a log scale, dropping sharply after the first few, against the same matrix after five Newton-Schulz steps, which stays nearly flat. Right: cumulative share of update energy against number of directions kept, where the raw update reaches half its energy in two of 128 directions and the orthogonalized one climbs evenly.](/courses/ai-lab-interviews/muon-orthogonalization.svg)

## Optimizer or schedule?

> **Key idea:** If a rule needs each parameter's gradient history, it belongs in the optimizer. If it only needs the step number, it belongs in the learning-rate schedule.

# Learning-Rate Schedules

## Warmup

Warmup raises the learning rate in a straight line. With a peak of $3\times10^{-4}$ and 2000 warmup steps, step 500 uses one quarter of the peak: $7.5\times10^{-5}$.

Lengths of about 0.1–1% of training, or a few thousand steps, are common starting points. They are tuned choices, not a law.

## Cosine decay

After warmup, the learning rate falls along half a cosine wave. Let $p$ run from 0 at the end of warmup to 1 at the end of training:

$$\eta(p) = \eta_{min} + \frac{1}{2}(\eta_{max}-\eta_{min})\left(1+\cos(\pi p)\right)$$

With $\eta_{max}=0.001$ and $\eta_{min}=0.0001$:

| $p$ | $\cos(\pi p)$ | Learning rate |
|---|---|---|
| 0 | 1 | 0.001 |
| 0.5 | 0 | 0.00055 |
| 1 | −1 | 0.0001 |

High rates make fast progress early. Low rates at the end reduce the back-and-forth caused by batch noise.

**Pitfall:** You need the planned length to calculate $p$. If you stop halfway, you have not had the low-rate phase, which usually leaves a higher loss than a run planned for that length. If you want to continue past the end, you must choose a new schedule.

## Warmup-stable-decay

Warmup-stable-decay (WSD) warms up, holds the peak rate, then decays over a short final phase, often the last 10–20% of steps.

Suppose you hold the peak until step 100,000. You can copy that checkpoint, decay the copy for 15,000 steps to get a finished model, and continue the original at the peak rate. You do not need to choose the final length at the beginning.

The main benefit is this flexibility for continued training and data experiments. WSD does not automatically give a lower loss.

## Batch size and learning rate

A batch gradient is an average over $B$ examples. Averaging independent noise reduces its typical size by $\sqrt B$: going from 32 to 128 examples, four times as many, halves the noise.

- **SGD: start with linear scaling**, $\eta\propto B$. Four times the batch gives one quarter as many steps per pass through the data. Four times the learning rate covers about the same distance.
- **Adam: start with square-root scaling**, $\eta\propto\sqrt B$. When noise dominates, a batch four times larger halves $\sqrt v$, so Adam's normalized steps already grow by 2. Raising the learning rate by another 2 gives the total of 4.

Both are starting points for moderate batch sizes. Check them with a sweep.

Beyond the **critical batch size**, the gradient is already accurate and more examples add little per step. It often grows during training, as the useful signal becomes smaller relative to the noise.

# Initialization

If each layer multiplies the typical activation size by 1.1, then 100 layers multiply it by about 14,000. At 0.9, little remains. Initialization aims to keep that factor near 1.

For one output $y=\sum_{i=1}^{n_{in}}w_ix_i$ with independent, zero-mean terms, variances add:

$$\mathrm{Var}(y)=n_{in}\,\mathrm{Var}(w)\,\mathrm{Var}(x)$$

Variance measures the squared spread. To keep it unchanged, use $\mathrm{Var}(w)=1/n_{in}$. Two standard rules adjust this:

- **Xavier/Glorot:** $\mathrm{Var}(W)=2/(n_{in}+n_{out})$, a compromise between preserving the forward and backward passes.
- **He/Kaiming:** $\mathrm{Var}(W)=2/n_{in}$. ReLU sets about half its inputs to zero and so halves the mean square; the 2 compensates.

Many LLMs use a normal distribution with standard deviation $0.02$. Matrices that write into the residual stream are scaled by another $1/\sqrt{2L}$. A model with $L=32$ layers has 64 such writes, one attention and one FFN per layer. If they are roughly independent, their variances add to 64 times one write. Scaling each by $1/\sqrt{64}=1/8$ reduces each variance by 64 and keeps the total steady.

## A larger model

**μP** (maximal update parameterization) sets initialization and learning rates according to width, so that a base learning rate tuned on a narrow model stays near-optimal on a wide one.

Suppose a model has ten times the parameters at the same depth. Parameters grow as $d^2$, so width grows by $\sqrt{10}\approx3.2$. Under μP with Adam, the learning rate for hidden matrices falls as $1/d$, about 3.2 times. Input embeddings follow a different rule.

Transfer across width does not settle changes in depth, batch size or training length. Check the result with a short sweep.

# Failure Modes

## Gradient clipping

Put all gradients into one long list. Suppose there are only two, 3 and 4. The **global norm** is the length of the whole list:

$$\sqrt{3^2+4^2}=5$$

If the limit is 1, multiply every gradient by $1/5$. The result is $0.6, 0.8$, with length 1 and the original 3:4 ratio.

If 3 and 4 came from different tensors and you clipped each separately, you would get 1 and 1. The ratio, and therefore the direction, has changed. That is why global clipping is standard. A limit of 1.0 is common.

**Gotcha:** Clipping preserves the direction of the *gradient*. AdamW then mixes it with its history and scales each parameter, so the final update need not point in exactly the same direction as it would have without clipping.

## Loss spikes

A loss spike is a sudden rise that may or may not recover. Likely causes include:

- a bad batch: corrupted text, extreme repetition or an unusual document;
- attention scores that grow until softmax puts nearly all weight on one token (QK-norm limits this);
- an unusually large gradient that arrives while $v$ still reflects smaller ones;
- a learning rate that is too high for the current state.

**Order matters.** A step computes the loss and gradient, then updates the weights. If the gradient norm jumps at step 39,999 and the loss jumps at 40,000, a harmful update is a strong suspect. Save and rerun the batch to check. If the same batch spikes on the previous checkpoint, suspect the data. If other batches are bad only on the new weights, suspect the update.

Possible responses are clipping, skipping a batch whose norm is far outside the normal range, lowering the learning rate, adding QK-norm, or returning to a checkpoint saved *before* the bad update and skipping that data.

## Divergence

In divergence, the loss becomes infinite or `NaN` and does not recover. Common causes are a high learning rate, overflow (especially in fp16) and an unsafe operation such as $\log(0)$.

Record the gradient norm at every step and find the first tensor that is not finite:

- A rising gradient norm before the first `NaN` suggests unstable updates.
- A `NaN` in the forward pass with normal earlier gradients points to an input or numerical operation.

These are clues, not proof. A single overflowing operation can produce both signs at once.

A gradient norm has no universal healthy value. Compare it with the run's own history. A sudden drop to zero can mean that gradients are disconnected, masked out or not being computed.
