# How to get through this course

## If your Bayesian background is thin

It is assumed to be. This course needs exactly one Bayesian idea — that a
penalty term *is* a prior — and module 2 derives it from nothing in about a
page. There is no measure theory anywhere and no step that requires you to
have seen conjugate priors before.

Two habits will carry you further than any prerequisite:

**Read every symbol out loud as a sentence.** $p(y \mid w)$ is not "p of y
given w", it is "how likely this data is, if the parameters were $w$". If you
cannot say what a symbol *means* in words, the algebra around it will not
stick, and you will be re-deriving it every time you see it.

**When a formula appears, find the extreme cases.** What happens as $n \to
\infty$? What if the prior is uniform? What if the model fits perfectly? Two
or three extremes pin down a formula faster than reading the derivation twice,
and it is how you will read papers later.

## The two words that cause the most confusion

**Prior** does not mean "a guess about the answer". It means a weighting over
hypotheses fixed before you look at the data. It can be wrong, badly chosen,
or not even the one your model uses — module 4 shows the bound still holds,
just more loosely. Nothing mystical is happening.

**Vacuous** means a bound is technically true and carries no information:
"your error rate is at most 100%". Most classical bounds applied to modern
networks are vacuous. A large part of why the newer bounds matter is simply
that they are *not*, and you will compute a non-vacuous one yourself in
module 5.

## Notation you will meet

| Symbol | Read it as |
|---|---|
| $h$ | one hypothesis — a specific trained model, weights and all |
| $\mathcal{H}$ | the hypothesis space — every model the architecture could represent |
| $R(h)$ | expected risk: average loss on data you have not seen |
| $\hat{R}(h)$ | empirical risk: average loss on your training set |
| $P(h)$ | prior weight on hypothesis $h$ |
| $n$ | number of training examples |
| $\delta$ | failure probability — the bound holds "with probability $1 - \delta$" |
| $\mathbb{E}[\cdot]$ | expected value, i.e. average over the randomness |

The hat in $\hat{R}$ is the standard convention for "estimated from a sample".
It shows up everywhere in statistics and it always means that.

## Where people get stuck

**Confusing "the model can represent $f$" with "training will return $f$."**
If you internalize one thing before module 4, make it this. VC dimension and
Rademacher complexity are about the first; every bound that works here is
about the second.

**Assuming a bigger hypothesis space is always worse.** It is worse *only if*
the enlargement comes with no change in preferences. Module 2 is the
counter-example: enlarging a space and adding a preference over the new
elements can be strictly better than not enlarging it.

**Expecting the bounds to be tight.** They are not, mostly. A bound that says
"test error at most 16.6%" for a model whose measured test error is far lower
is considered a strong result in this literature. The bounds are useful because they are
non-vacuous and because they tell you *which quantities matter*, not because
they predict your test error.

## Working the coding modules

There are three, and they all run on CPU in seconds with numpy alone — no
GPU, no torch, no downloads. Modules 5, 7 and 8.

They are deliberately small because the paper's argument is that these
phenomena do not need scale to appear. If you find yourself waiting on a
computation, something is wrong with your implementation rather than with your
hardware.

Fix every seed. All three modules print numbers the grader compares exactly,
and all three specify the seed in the starter. If your numbers differ in the fourth
decimal place, check that you have not reordered a sum.

## Reading the paper itself

Worth doing, after module 4 rather than before. Sections 1 through 6 will read
as straightforward by then. Section 7 (Alternative Views) and Appendix A
(Common Misconceptions) are the parts most worth your time, because they are
the ones that answer objections you will have formed by then.

Appendix C is the proof you will derive in module 4. When you get there you
will find it is about fifteen lines, and that you can follow all of them.
