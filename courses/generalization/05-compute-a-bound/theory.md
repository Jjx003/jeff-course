# Details that matter if you do this for real

## Why the scale has to be in the payload

The quantizer stores integer codes *and* a float32 scale. Leaving the scale
out would shrink the file and tighten the bound, and it would be cheating:
without the scale the codes cannot be turned back into weights, so the file is
not a program that outputs $h$.

This is the same discipline as counting the per-group scales in any
quantization scheme. **Whatever a reader would need in order to reconstruct
your hypothesis has to be in the bit count**, or you are bounding a different
hypothesis than the one you evaluated.

The one thing you may legitimately exclude is anything fixed before the data
— the architecture, the training script, the decompressor. Module 4 wrote
$K(h \mid A)$ for exactly this: complexity *conditioned on* the architecture
$A$. Those constants are absorbed into the prior. The rule of thumb: if it
would be identical for a model trained on different data, it does not count.

## gzip is a weak compressor, and that is fine

gzip is a general-purpose compressor that knows nothing about weights. A
better one would give a smaller $C(h)$ and a tighter bound. Since the bound
only needs an **upper** bound on $K(h)$, using a weak compressor costs
tightness and never correctness.

Better options, roughly in order of what the literature uses:

- **Arithmetic coding against a learned symbol distribution.** Quantized
  weights are not uniformly distributed — they cluster near zero — and
  entropy-coding them against that distribution beats gzip substantially.
- **Low-rank or subspace reparametrization.** Train in a random $k$-dimensional
  subspace of parameter space; then $h$ is described by $k$ numbers plus the
  seed that generated the subspace. Li et al. (2018) showed networks trained
  this way often match full training at surprisingly small $k$, and this is
  how several non-vacuous bounds were obtained.
- **Pruning.** A sparse weight vector compresses well, and the sparsity
  pattern can itself be coded cheaply.

**Pitfall:** it is tempting to report the smallest number any compressor gives
you. Make sure the compressor itself does not depend on the data — if you
*fit* the symbol distribution to this model's weights, that distribution is
part of the description and its own size must be counted.

## Data-dependent priors

The largest single source of tightness in practice, and it is worth
understanding why it is legitimate.

The derivation requires $P$ to be independent of the sample used to
*evaluate* the bound. It does not require $P$ to be independent of all data.

So: split the training set in two. Train on the first half to get $w_{\text{pre}}$.
Set the prior to be centred at $w_{\text{pre}}$ — say Gaussian with mean
$w_{\text{pre}}$. Then train on everything, and evaluate the bound on the
second half only.

Now $\log\frac{1}{P(h^*)}$ measures roughly $\|w^* - w_{\text{pre}}\|^2$ —
**how far the model moved from where the prior already expected it** — rather
than the full description length of $w^*$ from scratch. Since most of a
trained model's description is shared with any other model trained on similar
data, this is a dramatic saving.

The cost is that you evaluate on half the data, which worsens the $1/\sqrt{n}$
term. The trade is usually strongly worth it.

## Why the bound uses training error at all

A reasonable objection: if you have a held-out set, just measure the error
there and apply module 3's bound. It will be tighter than anything here.

True, and that is the right thing to do when you can. The bound in this
module earns its place in three situations:

**No data to spare.** Every held-out example is one you did not train on. At
small $n$ the trade is real.

**You want a statement about the method, not the run.** A held-out estimate
tells you about one trained model. The bound tells you that *any* model with
this training loss and this compressibility generalizes — which is a
statement about the procedure.

**You want to know what controls generalization.** This is the main one. A
validation number is opaque. The bound names two quantities — fit and
description length — and tells you how they trade off. That is why the
quantization sweep in this lab is informative in a way a validation curve is
not.

## Reproducing the paper's numbers

If you want to go further than this lab, the natural next step is MNIST with
a small convolutional network, following Lotfi et al. (2022). The ingredients:

- train in a random low-dimensional subspace (a few hundred dimensions);
- quantize the subspace coordinates and entropy-code them;
- use a data-dependent prior from a warm-up split;
- use a tighter inequality than Hoeffding — the Bernoulli-KL bound, inverted
  numerically.

That last item alone is often worth a factor of two when the empirical risk is
near zero, for the same reason Bernstein beats Hoeffding in module 3's theory
page.

None of it needs a GPU, and it is the cleanest way to convince yourself these
bounds are real.
