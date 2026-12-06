# What the numbers say

## The comparison, scored two ways

```text
 disagree  only B  only A  paired +/-  tighter  real?
    1.3%       0      10       0.78p    4.09x    yes
    2.0%       3      13       0.98p    3.29x    yes
    3.5%       9      19       1.29p    2.48x    yes
    5.0%      15      25       1.55p    2.08x     no
    8.0%      27      37       1.96p    1.64x     no
   12.0%      43      53       2.40p    1.34x     no
   20.0%      75      85       3.10p    1.04x     no
break-even disagreement rate: 3.54% (28 of 800 questions)
```

The unpaired margin is $\pm 3.21$ points for every row of that table, because
it depends only on the two accuracies. The paired margin ranges from $\pm
0.78$ to $\pm 3.10$ depending on a quantity the unpaired analysis never looks
at.

**The same reported accuracies can be a decisive result or a coin flip, and
which one it is depends entirely on a number almost nobody publishes.** If the
two models disagree on fewer than 28 of the 800 questions, the 1.3-point gap
is real at 95% confidence. If they disagree on more than that, it is not.

Notice also the last row. At a 20% disagreement rate pairing buys 4%, which is
nothing. Pairing is not a trick that always works — it works exactly to the
extent that the two systems share their mistakes, and two genuinely different
models share fewer.

## Power

```text
SE of the gap: simulated 0.007812  closed form 0.007892
power to call the gap: unpaired 0.007   paired 0.375
```

The closed form checks out against 20,000 simulated evals to within 1%, which
is Monte Carlo error.

The power line is the one to remember. Both analyses are correct. Both are
applied to identical data. Both use 95% confidence. One of them detects a real
effect 0.7% of the time and the other 37.5% of the time — a **fifty-fold**
difference in the probability of learning anything from the experiment.

Neither is good enough, which is the honest reading. 800 questions is simply
too few for a 1.3-point difference:

```text
questions needed for 80% power, unpaired: 9,981
  paired at   2% disagreement:     921 (10.8x fewer)
  paired at   5% disagreement:   2,314 (4.3x fewer)
  paired at  10% disagreement:   4,636 (2.2x fewer)
  paired at  20% disagreement:   9,281 (1.1x fewer)
```

Ten thousand questions unpaired, against nine hundred paired for two similar
models. If annotation costs anything at all, that is the difference between a
feasible experiment and an infeasible one.

## Judge noise

```text
  judge error   0%: predicted 0.6000  measured 0.6002   questions needed x1.00
  judge error   5%: predicted 0.5900  measured 0.5903   questions needed x1.23
  judge error  10%: predicted 0.5800  measured 0.5802   questions needed x1.56
  judge error  20%: predicted 0.5600  measured 0.5601   questions needed x2.78
```

The formula is exact and the simulation confirms it to four decimals. A judge
flipping 20% of its verdicts turns a true 60/40 preference into a measured
56/44 and costs a factor of 2.8 in sample size.

As problem.md notes, do not read Zheng et al.'s "over 80% agreement" as
$\varepsilon = 0.2$ directly — humans agree with each other at the same rate,
so part of that gap is the label being genuinely ambiguous rather than the
judge being wrong. The 2.8x is the right order of magnitude to plan around,
not a measured constant.

The important structural point: this is the *benign* case. The errors here are
independent of which model produced the answer, so they shrink your effect
predictably and you can invert the formula if you know $\varepsilon$. A judge
with a systematic preference is a different problem entirely, and more data
does not touch it.

## The selection trap

```text
  k=1    reported 0.8800   inflation +0.00 points   sqrt(2 log k) rule +0.00
  k=5    reported 0.8933   inflation +1.33 points   sqrt(2 log k) rule +2.06
  k=20   reported 0.9010   inflation +2.10 points   sqrt(2 log k) rule +2.81
  k=100  reported 0.9079   inflation +2.79 points   sqrt(2 log k) rule +3.49
```

Twenty prompt variants, all of them *exactly equally good*, and the winner
reports 90.1% against a truth of 88.0%. The 2.1-point improvement is entirely
an artefact of having looked twenty times.

That number is worth holding next to the earlier one: the selection effect
from trying twenty prompts (+2.1 points) is larger than the real difference
the whole eval was built to detect (+1.3 points).

The asymptotic $\sqrt{2\log k}$ rule overshoots at these sizes — it is a
large-$k$ result and the maximum of a handful of binomials is not yet
Gaussian. Use it as an order-of-magnitude check, not a correction factor. The
correction that actually works is a fresh eval set.

## Contamination

```text
  bonus   median p   detected
   0.00      0.470      2.5%
   0.05      0.234     13.3%
   0.10      0.075     44.2%
   0.15      0.030     61.7%
   0.25      0.005     93.3%
null calibration over 300 clean models: mean p 0.504, P(p<0.05) = 0.050
```

The bottom line is the one that matters: over 300 clean models the p-values
average 0.504 and fall below 0.05 in 5.0% of cases. The test is calibrated,
and it is calibrated *by construction* rather than by luck — the derivation in
theory.md makes no distributional assumption at all. You could replace the
scoring function with anything and the false-positive rate would still hold.

The `bonus = 0.00` row of the table reports 2.5% rather than 5.0% for the same
quantity. That is not an inconsistency: it is a different sample of 120
models, and at 120 trials the standard error on a 5% rate is about 2 points,
so 2.5% and 5.0% are the same number measured twice. Worth noticing, because
it is the module's own subject matter showing up in the module's own output.

The power curve is the honest caveat. Heavy memorization is caught 93% of the
time; a light touch is caught 13%. **A clean p-value is not a clearance.** It
says you failed to find evidence with this particular test, which is
compatible with real contamination that happens not to have preserved the
ordering.

## Putting it together

Four corrections, four multipliers on the amount of data you need:

| problem | cost if ignored |
|---|---|
| unpaired analysis of paired data | up to 10x the questions |
| a judge at 80% agreement | 2.8x the questions |
| selecting among 20 variants | +2.1 points of pure illusion |
| an undetected contaminated benchmark | the measurement means nothing |

Three of the four are free to fix and have to be decided *before* the eval
runs. That is the practical content of this module: the statistics of an
evaluation are mostly determined by choices you make while designing it, and
almost nothing can be recovered afterwards.
