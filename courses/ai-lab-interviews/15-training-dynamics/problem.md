# Training Dynamics

One training step is short:

1. Run a batch forward and compute the loss.
2. Run backward to get a gradient for each parameter.
3. Limit the gradient if it is unusually large.
4. Let the optimizer change the parameters.

The gradient says how the loss changes when a parameter changes a little. It does not say how far to move. This module covers the choices that decide the distance: the optimizer, learning-rate schedule, initialization and clipping. It then shows how to investigate a run that goes wrong.

## What gets asked

- Write AdamW from scratch.
- Why does Adam need bias correction?
- Why use warmup? Why cosine? What does warmup-stable-decay change?
- What exactly is the difference between Adam and AdamW?
- Your loss spikes at step 40,000. How do you investigate?
- How would you pick a learning rate for a model ten times larger than the one you tuned?
- How do batch size and learning rate interact?

For each method, be ready to say what problem it addresses, how it works and what it does not guarantee.

## The optimizer, in one picture

```mermaid
flowchart LR
  G["gradient g"] --> M["m: running average of g"]
  G --> V["v: running average of g squared"]
  M --> BC1["correct for starting at 0"]
  V --> BC2["correct for starting at 0"]
  BC1 --> U["step = m / (sqrt(v) + eps)"]
  BC2 --> U
  U --> S["new theta"]
  W["old theta"] --> WD["shrink slightly: weight decay"]
  WD --> S
```

`theta` means the parameters. Every parameter has its own gradient `g` and its own `m` and `v`. AdamW smooths the gradient, scales it by its recent size, and shrinks the weight in a separate step.

![Two panels showing warmup-plus-cosine, warmup-stable-decay, and constant learning-rate schedules, with a zoom on the warmup phase.](/courses/ai-lab-interviews/lr-schedules.svg)

## What to practise

Be able to write AdamW from an empty file in fifteen minutes, including bias correction and separate settings for parameters that should not decay. Module 27 has you build and test it.
