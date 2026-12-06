# Making the derivation stick

## Reproduce it from four words

The whole proof is: **Hoeffding, uneven budget, union bound, done.**

If you can expand those four into the argument, you own the result. Try it on
paper now:

1. Hoeffding for one fixed $h$. Write the exponential form.
2. Instead of one $t$, set $t(h)$ so the failure probability equals
   $P(h)\delta$. Solve.
3. Union bound over all $h$. The budgets sum to $\delta$ because $P$ sums to 1.
4. So no hypothesis fails, so yours does not.

The only piece of ingenuity is step 2, and it is the kind you can recognize
again elsewhere: **when a constraint is a sum, you are free to choose the
summands.**

## The sentence that answers most objections

> The prior is a device for splitting a failure budget. It does not have to be
> true, contain the truth, or be the one your model used.

Almost every "but what if the prior is wrong" objection dissolves once this is
clear. A bad prior puts its budget where you did not go, $P(h^*)$ is small,
$\log\frac{1}{P(h^*)}$ is large, and the bound is loose. Loose is not wrong.

## Check yourself

> Your model has 100M parameters stored as float32 — 400MB. It gzips to 12MB.
> You trained on $n = 10^6$ examples with 0/1 loss and reached 3% training
> error. Roughly what does the bound give, at 95% confidence?
>
> **Answer:** convert the filesize to nats. 12MB is $12 \times 10^6 \times 8 =
> 9.6\times10^7$ bits, and $\log\frac{1}{P(h)} \le C(h)\log 2 = 9.6\times10^7
> \times 0.693 = 6.65\times 10^7$ nats.
>
> $$t = \sqrt{\frac{6.65\times10^7 + 3.0}{2\times10^6}} = \sqrt{33.3} = 5.8$$
>
> The bound is $0.03 + 5.8$, which is far above 1. **Vacuous.**
>
> This is the honest answer and it is worth getting, because it shows how hard
> non-vacuity is. To make it work you need the compressed size to be small
> relative to $n$ — very roughly $C(h)\log 2 \lesssim 2n$, so with $n = 10^6$
> you need under about 350KB. That is why real non-vacuous bounds lean so
> heavily on aggressive compression, quantization, and data-dependent priors
> that pre-position $P$ near the final model. Getting from 12MB to 350KB is
> the entire engineering problem, and it is what those papers are about.

## Where the bound comes from in the paper

Theorem 3.1 and Appendix C of *Deep Learning is Not So Mysterious or
Different*. The appendix proof is the same one derived here. Appendix A is the
misconceptions list, and it is worth reading directly — it is short and it
anticipates most of the objections you will hear.

The bound's lineage: Valiant (1984) for the PAC framework, McAllester (1999)
for PAC-Bayes, Catoni (2007) for the tight versions, Dziugaite & Roy (2017)
for the first non-vacuous neural network bound. The countable-hypothesis form
is textbook material — Shalev-Shwartz & Ben-David, Chapter 7.3.

## A caution about what the bound means

These are **worst-case guarantees over the draw of the data**, not
predictions. A bound of 16.6% on a model whose measured test error is far lower is not
"wrong" —
it is doing its job, which is to certify that nothing catastrophic is hiding.

Two consequences for how you use them:

**Do not tune against a bound.** It is an upper bound, and minimizing an upper
bound only helps when it is tight. Validation error remains the better
optimization target.

**Do use them comparatively.** Between two models with the same training loss,
the one with the smaller complexity term has the better guarantee, and in
practice tends to have the better test error too. That comparison is cheap and
is the form in which this theory pays off day to day.

## Further reading, in order

1. Appendix A of Wilson's paper — misconceptions, four pages.
2. Dziugaite & Roy (2017), *Computing Nonvacuous Generalization Bounds for
   Deep (Stochastic) Neural Networks with Many More Parameters than Training
   Data*. The paper that restarted this area; the title is the thesis.
3. Guedj (2019), *A Primer on PAC-Bayesian Learning*. The survey to read if
   you want the whole family.
4. Lotfi et al. (ICML 2024), *Non-Vacuous Generalization Bounds for Large
   Language Models*. Where the technical obstacles in the theory page are
   dealt with, for models up to about 850 million parameters. The follow-up,
   Lotfi et al. (NeurIPS 2024), *Unlocking Tokens as Data Points for
   Generalization Bounds on Larger Language Models*, uses martingale bounds
   over tokens rather than documents to reach LLaMA2-70B.
