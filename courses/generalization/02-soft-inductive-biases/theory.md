# No free lunch, and why it does not say what you think

The advice "specialize your model to your problem" is usually justified by the
**no free lunch theorems**. Since the whole trend of the last decade runs the
other way — one architecture for every modality — it is worth understanding
precisely what those theorems do and do not say.

## The theorem

Roughly: averaged over **all possible datasets drawn uniformly**, every
learning algorithm has the same expected performance. If your model does well
on some problems, it must do correspondingly badly on others.

That is true, and it is not a trick.

## Why it does not apply to you

The phrase carrying all the weight is *drawn uniformly*.

The set of all possible datasets is dominated, overwhelmingly, by datasets
with no structure at all — random label assignments, incompressible noise.
Almost every element of that set is pure randomness, because there are
vastly more random strings than structured ones.

The datasets you actually encounter are not a uniform sample from that set.
Images of cats, English sentences, protein sequences, sensor readings: all
have enormous amounts of structure, and all are highly compressible.

So no free lunch says: a model biased toward simple, compressible functions
does badly on the random datasets, which is nearly all of them by count. Fine.
Those datasets never come up.

**Key idea:** no free lunch is a statement about a uniform measure over
problems. It tells you nothing about performance on the *non-uniform* measure
that reality draws from. Reading it as "therefore specialize" smuggles in the
assumption that the right prior is problem-specific, when the available
evidence is that a bias toward low complexity is broadly right across
domains.

## The universality result

Goldblum et al. (2024) made this concrete in a way worth knowing.

They argue that (a) neural networks, and especially large transformers, are
biased toward low Kolmogorov complexity — they generate low-complexity
sequences — and (b) real-world data distributions are also biased toward low
complexity. Because the two biases are aligned, one model class does well
across many domains.

The striking demonstration: a convolutional network — designed for images,
with locality and translation equivariance baked in — provably has useful
inductive biases for **tabular data**, a domain with no spatial structure at
all. They derive non-vacuous generalization bounds for it, by bounding
Kolmogorov complexity.

And the practical version, from Gruver et al. (NeurIPS 2023): an LLM pre-trained only
on text makes competitive **zero-shot time series forecasts**, against
purpose-built forecasting models trained on time series. Nothing about text
pre-training is about time series. What transfers is a general preference for
simple continuations.

## Compression is the common thread

That phrase — bias toward low Kolmogorov complexity — is the bridge to module 4, so it is worth having a rough sense of it now.

**Definition (Kolmogorov complexity):** $K(h)$ is the length of the shortest
program that outputs $h$, in bits, for some fixed programming language.

It formalizes "simple" in the strongest available sense: a string is simple
exactly when it has a short description. `0101010101...` repeated a thousand
times is simple; a thousand coin flips is not.

Two things about it that matter:

**It is not computable.** No algorithm finds the shortest program. But it can
be **upper bounded** — by any program you actually have. A compressed file is
a program (plus a decompressor) that outputs its contents, so a file's gzipped
size is an upper bound on its Kolmogorov complexity. That is enough for a
generalization bound, because the bound only needs an upper bound on
complexity. You will use exactly this in module 5.

**It barely depends on the language.** The invariance theorem: for any two
programming languages, $|K_A(h) - K_B(h)|$ is bounded by the length of a
compiler from one to the other — a constant, independent of $h$. A compiler is
kilobytes; the objects we care about are megabytes or gigabytes. So
"complexity" is close to an absolute property of the object rather than an
artifact of how you describe it.

**Pitfall:** low Kolmogorov complexity is *not* the same as few parameters. A
100-billion-parameter model whose weights compress well has low complexity; a
1,000-parameter model with incompressible random-looking weights has high
complexity. This decoupling is the entire reason parameter counting fails, and
it is why the bounds of module 4 can get *tighter* as models get larger.

## Soft biases in the Bayesian frame

The problem page showed that a penalty is a prior. Here is the rest of the
translation.

A soft inductive bias is a prior. Making it softer means widening the prior;
making it harder means narrowing it, with a hard constraint as the limit where
the prior is exactly zero outside some set.

That limit is worth dwelling on. A prior of zero can never be updated — no
amount of data will move a posterior off a region the prior excluded, because
the posterior is proportional to prior times likelihood and anything times
zero is zero. **A hard constraint is an unfalsifiable belief.** That is a
strong thing to assert about the world, and it is the precise sense in which
the middle panel dominates the right panel.

## Further reading

- Finzi, Benton, Wilson (2021), *Residual Pathway Priors for Soft Equivariance
  Constraints*. The cleanest experimental version of this module's argument.
- Goldblum, Finzi, Rowan, Wilson (ICML 2024), *The No Free Lunch Theorem,
  Kolmogorov Complexity, and the Role of Inductive Biases in Machine
  Learning*. The universality result above.
- Wilson & Izmailov (2020), *Bayesian Deep Learning and a Probabilistic
  Perspective of Generalization*. Where the function-space view of priors is
  developed; also the source of the Gaussian-process reproduction of the
  CIFAR label-shuffling experiment.
