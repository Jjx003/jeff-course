# Error bars for model evaluations

Module 3 gave you a margin on a held-out measurement. This module is what
happens when you take that seriously and apply it to the way models are
actually compared today, which is: run two of them on the same benchmark and
read off which number is bigger.

The short version is that the Hoeffding margin is the *wrong tool* for that
job — not wrong as in invalid, wrong as in throwing away most of your data.
Fixing it is a four-line change that is worth roughly a 10x saving in
annotation budget. The rest of the module is about the three other ways an
eval number lies to you: a noisy judge, a selection effect, and a benchmark
the model already saw.

Everything here is a direct application of module 3's machinery. Nothing new
is assumed.

## Why the margin you learned is too wide

Module 3 ended by noting that Hoeffding uses the *range* of the loss and
ignores its *variance*, so it is conservative whenever the loss is
concentrated. That footnote turns out to be the whole story for model
comparison.

Here is the situation. Two models, 800 shared questions, 0/1 scoring:

| | accuracy |
|---|---|
| Model A | 88.4% |
| Model B | 87.1% |

The obvious analysis treats these as two independent measurements. The
standard error of each is $\sqrt{p(1-p)/n}$, and the standard error of the
difference is the root of the sum:

$$\text{SE}_{\text{unpaired}} = \sqrt{\frac{p_A(1-p_A)}{n} + \frac{p_B(1-p_B)}{n}} = 0.0164$$

which at 95% confidence is a margin of $\pm 3.2$ percentage points against an
observed gap of 1.3. Not significant. Most people stop here and either believe
the ordering anyway or conclude the models are equivalent. Both are wrong.

**The analysis is wrong because the measurements are not independent.** Both
models answered *the same 800 questions*. If question 412 is trivial, they
both got it right; if it is broken or mislabelled, they both got it wrong.
None of that shared difficulty tells you anything about which model is better,
and the unpaired formula is paying for all of it.

**Key idea:** the quantity you care about is the *per-question difference*,
and you should compute its error bar directly rather than subtracting two
error bars. This is the fourth of the five recommendations in Evan Miller's
*Adding Error Bars to Evals* (Anthropic, 2024), which is the reference to
reach for when you need to defend a methodology choice to a colleague.

## The paired difference, exactly

Define $d_i = a_i - b_i$ for each question, where $a_i, b_i \in \{0,1\}$ are
the two models' scores. Then $d_i \in \{-1, 0, +1\}$, and it is $0$ on every
question the two models agree about — which, for two models worth comparing,
is nearly all of them.

> **Derivation (the variance of the paired difference):** we need
> $\text{Var}(d) = \mathbb{E}[d^2] - (\mathbb{E}[d])^2$, and both pieces are
> things you can read straight off the data.
>
> The mean is the gap you are trying to measure:
>
> $$\mathbb{E}[d] = \mathbb{E}[a] - \mathbb{E}[b] = p_A - p_B$$
>
> For the second moment, note that $d_i^2 = 1$ exactly when $d_i \ne 0$, which
> is exactly when the models disagree, and $d_i^2 = 0$ otherwise. So
>
> $$\mathbb{E}[d^2] = \Pr[\text{the models disagree}] \;=\; \rho_{\text{dis}}$$
>
> Therefore
>
> $$\text{Var}(d) = \rho_{\text{dis}} - (p_A - p_B)^2$$
>
> and the standard error of the mean difference is
>
> $$\text{SE}_{\text{paired}} = \sqrt{\frac{\rho_{\text{dis}} - (p_A-p_B)^2}{n}}$$

That is an exact identity, not an approximation, and it says something
strikingly practical: **the precision of a model comparison is governed by how
often the two models disagree, not by how accurate they are.**

![The 95% margin on the gap plotted against the disagreement rate: the unpaired margin is a flat line at 3.21 points, the paired margin rises from 0.78 points and crosses the size of the gap itself at a 3.5% disagreement rate](/courses/generalization/paired-vs-unpaired.svg)

Two models at 88% that disagree on 5% of questions can be separated far more
cheaply than two models at 60% that disagree on 40%.

Equivalently, in the form Miller writes it,

$$\text{SE}_{\text{paired}} = \sqrt{\text{SE}_A^2 + \text{SE}_B^2 - 2\,\text{SE}_A\,\text{SE}_B\,\text{Corr}(a, b)}$$

The unpaired formula is the special case $\text{Corr} = 0$ — that is, the
special case where you pretend the two models were run on different data.

**Pitfall:** pairing requires the *same questions*, not the same benchmark
name. If you sampled 800 questions for model A and a different 800 for model
B, you cannot pair, and you are stuck with the wide interval. This is worth
knowing before you launch the eval, not after.

## Three more ways the number lies

**A noisy judge shrinks your effect.** When an LLM grades the output, it has
an error rate. Suppose it flips its verdict on a fraction $\varepsilon$ of
items, independently of everything else. Then what you measure is

$$p_{\text{obs}} = p_{\text{true}}(1-2\varepsilon) + \varepsilon$$

so the distance from 50% is multiplied by $(1-2\varepsilon)$. The variance is
essentially unchanged, so you need $1/(1-2\varepsilon)^2$ times as many items
to reach the same power. At $\varepsilon = 0.2$ that is a factor of 2.8.

Is 20% a realistic error rate? Zheng et al. (2023) found GPT-4 as a judge
reaches "over 80% agreement" with human preference. Be careful reading that
as $\varepsilon = 0.2$, though, because the same paper reports it as "the same
level of agreement between humans" — so a good part of that 20% is genuine
disagreement about what the right answer *is*, not the judge being wrong
against a well-defined truth. Two honest readings: against a human-consensus
label the judge's own error is somewhere below 0.2, and against "the correct
answer" the whole enterprise has an irreducible noise floor that no judge can
get under. Either way, $\varepsilon$ in the 0.1–0.2 range is the right order
of magnitude to plan around, and that is a 1.6x to 2.8x multiplier on your
annotation budget.

**Selection inflates the winner.** Try 20 prompt variants, report the best.
Even if all 20 are genuinely identical in quality, the best of 20 noisy
measurements sits above the truth. You will compute exactly how far.

**Contamination invalidates everything above.** If the benchmark was in the
pre-training data, the number is not an estimate of generalization at all.
There is a beautiful test for this and you will implement it.

![Left: measured win rate falling linearly as the judge error rate rises, from 60% at a perfect judge to 56% at 20% error. Right: the inflation of the best of k variants rising with k on a log axis, crossing the size of the real effect at around k equals five](/courses/generalization/eval-noise-budget.svg)

The right-hand panel contains the most uncomfortable number in the module.
Trying five prompt variants inflates your winner by about as much as the real
difference the eval was built to detect. Past that, the selection effect is
the larger of the two.

## Your task

Fill in `starter/python.py`. Six parts.

**Part 1 — the same comparison, scored two ways.** Implement `se_unpaired`
and `se_paired`, then tabulate the paired interval across disagreement rates
from 1.3% (the minimum possible, when B's correct answers are a subset of A's)
up to 20%. Report how much tighter pairing is at each rate, and whether the
1.3-point gap clears its own error bar. Then solve for the **break-even
disagreement rate** — the rate below which this experiment can call the
result.

**Part 2 — power, measured rather than assumed.** Simulate 20,000 evals at a
5% disagreement rate, confirm your closed-form standard error against the
simulation, and measure how often each method correctly calls a gap that
really is there. Then use the standard power formula

$$n = \frac{(z_{0.975} + z_{0.80})^2\,\sigma^2}{\delta^2}$$

to report how many questions each method would need.

**Part 3 — judge noise.** Confirm the attenuation formula against a
simulation and tabulate the resulting data multiplier.

**Part 4 — the selection trap.** For $k \in \{1, 5, 20, 100\}$ identical
variants evaluated on 800 questions, measure how far above the truth the best
one lands. Compare against the asymptotic $\sqrt{2\log k}$ rule.

**Part 5 — contamination.** Implement the exchangeability test of Oren et al.
(2023). The idea: a benchmark is an unordered set, so under the null
hypothesis that the model never saw it, the canonical ordering is no more
likely than any other. A model that memorized the benchmark scores the
canonical order unusually high. Comparing against random permutations gives an
exact p-value. Report the detection rate across memorization strengths, and
verify the test is calibrated when there is nothing to find.

**Part 6 — verdicts.** Six boolean checks.

Deterministic: use the seeds in the starter exactly as given.

## What you should not conclude

Two honest limits, because this module is about not fooling yourself.

The contamination test in Part 5 runs on a **synthetic stand-in** for a
language model — a random transition matrix plus a memorization bonus. It
reproduces the *statistical structure* of the real test faithfully, which is
what lets you check calibration and power. It does not tell you anything about
any real model.

And the judge-noise model assumes errors are **independent of which model
produced the answer**. That is the benign case. A judge that systematically
prefers longer responses is not adding noise, it is adding bias, and bias does
not shrink with more data. Dubois et al. (2024) had to regress length out of
AlpacaEval to fix exactly this; doing so raised its Spearman correlation with
Chatbot Arena from 0.94 to 0.98. No amount of extra annotation would have
done that.
