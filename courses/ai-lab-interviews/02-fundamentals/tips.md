# Explaining It Out Loud

Aim for a reason you can rebuild, in your own words. If you get stuck, use the two-example model from the overview: $w=2$, contributions $6$ and $-4$, total $2$.

**"Write the backward pass for a linear layer."**
> Write the shapes first: `X (m, n_in)`, `W (n_in, n_out)`, `dZ (m, n_out)`. Then `dW = X.T @ dZ`, `db = dZ.sum(0)`, `dX = dZ @ W.T`. All examples share `W` and `b`, so their contributions add. Each row of `X` belongs to one example, so its rows stay separate.

**"Where does the 1/N go?"**
> It comes from a mean loss. It enters once, at the first gradient, and the chain rule carries it back. Backward itself adds.

**"What is the gradient of cross-entropy with respect to the logits?"**
> Predicted minus target: `p - onehot(t)`, divided by `N` for a batch mean. Writing the loss as `-z_t + logsumexp(z)` makes it quick to derive: the first term gives minus the one-hot, the second gives the probabilities.

**"Why SwiGLU?"**
> One projection carries content and another scales it, so the layer can multiply features together. It tends to do better at equal parameter count. It uses three matrices, so solving `3dh = 8d²` gives a hidden size of `8d/3`.

**"How would you verify a hand-written backward pass?"**
> Nudge each parameter both ways in float64 with `h` around `1e-5`, compare by relative error, then compare with autograd on the same inputs.

**"What is gradient checkpointing?"**
> Save some activations and recompute the others during backward. With `sqrt(N)` segments, activation memory goes from `O(N)` to `O(sqrt(N))` for about one extra forward pass, or 33% more compute.

# When You Get Stuck

1. Write the shape of every tensor and say what each axis means.
2. Pick one entry and ask where it was used.
3. Multiply along each path, then add the paths.
4. Check the result's shape against the original tensor.

# Common Mix-Ups

- **Passing probabilities to `F.cross_entropy`.** It wants logits.
- **Forgetting `optimizer.zero_grad()`.** Old gradients are added to new ones.
- **Trusting shape alone.** A square matrix hides a wrong transpose.
- **Reading a positive gradient as "increase the weight."** It means increasing the weight raises the loss, so descent lowers it.
- **Stopping at "ReLU has no derivative at zero."** Add that frameworks use 0 there, which is a valid subgradient.
- **Saying backward costs the same as forward.** The big-O matches; the FLOPs are about double.

# Further Reading

- [CS231n: Backpropagation](https://cs231n.github.io/optimization-2/): small computation graphs with numbers on every edge. Start here if you want more practice.
- [CS224n: Self-Attention and Transformers](https://web.stanford.edu/class/cs224n/): course notes that lead into the next unit.
- [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-562f4b1e1eda): Karpathy on real bugs that come from treating backward as a black box.
