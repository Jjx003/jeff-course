# Debugging Guide

Start with the one-number example in the problem. Print `t`, `m`, `v`, `m_hat` and `v_hat` and compare them with the table.

**The first step is 0.00447 instead of 0.01.** Bias correction is missing.

**The first step is infinite or `nan`.** `t` is still 0. Increase it before the correction.

**The first step works, but later ones do not.** Check that `m`, `v` and `t` are saved between calls. Assigning `m = b1 * m + ...` creates a new tensor; store it back in the state or use in-place operations.

**Parameters differ slightly from PyTorch.** Check that `eps` is added after the square root and that decay happens before the gradient step.

**You match `torch.optim.Adam` but not `AdamW`.** You added decay to the gradient. Apply it to `p`.

**The norm after clipping is greater than 1.** You may be clipping each tensor separately. Calculate one norm across all of them.

**The learning rate rises late in training.** Limit `progress` to 1.

**An in-place operation raises an autograd error.** Keep `@torch.no_grad()` on `step`.

**`params` seems empty in the clipping function.** `model.parameters()` is a generator and can be read only once. Collect the gradients into a list first.

# Rapid-Fire Answers

**"What is the first Adam step's size?"**
> For each parameter with a nonzero gradient, the learning rate, ignoring epsilon and weight decay. Bias correction makes `m_hat / sqrt(v_hat)` equal `g / |g|`.

**"Why global rather than per-tensor gradient clipping?"**
> One shared factor keeps the relative sizes of all gradients, so the full gradient keeps its direction. Separate factors can change it. Adam's later scaling can still change the final update.

**"How much does decoupled decay change?"**
> It depends on gradient sizes, decay strength and training length. This exercise shows that the trained weights differ and prints the largest gap to stderr. The reason is that L2 inside Adam is divided by `sqrt(v)`, while AdamW's decay is not.

**"Which parameters should not get weight decay?"**
> By common convention, biases and normalization gains. I would put them in a parameter group with zero decay.

# Variations to Expect

- **AMSGrad:** keep the largest `v` seen for each parameter and use it in the denominator. The denominator then cannot shrink.
- **Lion:** update by `sign(beta1 * m + (1 - beta1) * g)`, then update `m` with `beta2`. It stores one tensor per parameter instead of two.
- **Muon:** for a two-dimensional hidden matrix, make the momentum update approximately orthogonal before applying it. This gives its main directions similar strength. Use AdamW for embeddings, output layers, norms and biases.
- **Less memory:** store moments in 8 bits with one scale per block, or use Adafactor, which replaces a matrix-shaped `v` with row and column statistics.
- **Gradient accumulation:** for `k` equal batches with mean losses, divide each loss by `k`. Clip and step once after all `k`.

# Further Reading

- [Adam](https://arxiv.org/abs/1412.6980) and [AdamW](https://arxiv.org/abs/1711.05101)
- [PyTorch's AdamW source](https://github.com/pytorch/pytorch/blob/main/torch/optim/adamw.py): see how it handles parameter groups and state.
- [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675): the Lion paper.
