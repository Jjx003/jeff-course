# Math for ML Interviews

Some companies ask math questions with no code to run: a short probability puzzle, or a derivation on paper. Probability is the largest part of this module. Linear algebra and calculus follow, because they explain tools you have already met, such as LoRA and backpropagation.

You do not need to remember a statistics course. We start with coins and dice, count outcomes, and add notation only when it shortens something you have already done by hand.

## Start with one question

Flip a fair coin twice. How many heads should you expect on average?

List every possible result. Each of the four is equally likely.

| Flips | Number of heads |
|---|---|
| HH | 2 |
| HT | 1 |
| TH | 1 |
| TT | 0 |

The average is $(2+1+1+0)/4 = 1$.

Now do it without the list. The first flip contributes 1 head half the time, so it contributes $1/2$ on average. So does the second. The total is $1/2 + 1/2 = 1$.

Both methods are correct, but they scale differently. For 100 flips the list has $2^{100}$ rows, while the second method is just $100 \times 1/2 = 50$. **Breaking a hard quantity into small, easy pieces** is the most useful habit in this module.

If you are more comfortable in Python, check it by simulation:

```python
import random

trials = 100_000
total = 0
for _ in range(trials):
    flips = [random.randint(0, 1) for _ in range(2)]  # 1 means heads
    total += sum(flips)

print(total / trials)  # close to 1
```

A simulation does not prove an answer, but it is a good way to catch a wrong one while you study.

## Learning path

1. **Describe chance:** outcomes, averages, spread, and how new information changes a probability.
2. **Recognize common situations:** each named distribution is a story about a process. Its formula follows from the story.
3. **Solve new problems:** split a count into pieces, or look one step ahead.
4. **Use linear algebra:** see what a matrix does to a direction, then what "low rank" means.
5. **Use calculus:** derive the gradients behind sigmoid, softmax, and optimizers.

Work through the Theory tab in that order. When you reach an example, cover the next line and try to produce it yourself.

## Four common stories

Many introductory questions ask either "how many?" or "how long?".

| | Separate trials, such as coin flips | Events over continuous time, such as arriving requests |
|---|---|---|
| **How many?** | Binomial: successes in $n$ trials | Poisson: events in a fixed window |
| **How long?** | Geometric: trials up to and including the first success | Exponential: time until the first event |

The columns describe the process, not the answer. A Poisson count is still a whole number, even though the events happen in continuous time.

These names come with assumptions, such as independent trials and a constant success probability. Check that the assumptions fit before using the formula.

## From wording to method

Use this table as a reference while you practice. Theory explains every row, so unfamiliar terms are expected for now.

| What the question gives you | A good first method | Why it fits |
|---|---|---|
| An expected number of things | Linearity of expectation | Averages of simple pieces add up |
| A process that changes state step by step | First-step analysis | One step leads to a smaller or repeated version of the problem |
| Evidence that should change a belief | Bayes' rule | It compares all the ways the evidence could arise |
| A wait where past failures do not matter | Geometric or exponential | These are the memoryless distributions |
| An average of many independent samples | Central limit theorem | Such averages are approximately bell-shaped |
| Only a mean, or only a mean and variance | Markov or Chebyshev bound | They need no other facts about the distribution |
| Data, and an unknown parameter | Maximum likelihood, or a Bayesian update | They compare how well each parameter value explains the data |
| The average of a curved function | Jensen's inequality | Curvature tells you which side is larger |

## What you should be able to do

- Derive the mean and variance of the basic distributions, not just quote them.
- Solve the coupon collector, random permutation, gambler's ruin, and repeated-coin-pattern problems.
- Explain why a positive result from an accurate test can still be uncertain.
- Explain eigenvalues, rank, positive definiteness, and the singular value decomposition with a small matrix.
- Derive the gradients of sigmoid and softmax cross-entropy.

The drill, deck, and checkpoint that follow use the same examples and the same definitions.
