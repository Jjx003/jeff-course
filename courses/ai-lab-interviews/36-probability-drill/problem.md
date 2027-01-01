# Drill: Probability

This drill uses the examples from module 35 with new numbers. Each round has 20 prompts and lasts 150 seconds, with a target of 85% correct.

That is about 7 seconds per prompt, which is fast. Do not start there. First work through the prompts slowly with paper, and read the explanation after each miss. Speed comes from knowing where a formula comes from, so that you can rebuild it when memory fails.

## Warm-up

**A trial succeeds with probability $1/4$. What are the mean and variance of the number of trials until the first success?**

The story is "wait for a success", so this is geometric. The mean is $1/p=4$. The variance is

$$\frac{1-p}{p^2}=\frac{3/4}{1/16}=\frac34\times16=12.$$

**Requests arrive at a steady rate of 3 per hour. What is the variance of the count over 4 hours?**

The story is "count events in a window", so this is Poisson. The mean count is $3\times4=12$, and a Poisson has variance equal to its mean, so the answer is 12.

**Ten independent values each have variance 5. What are the variances of their sum and of their average?**

The sum has variance $10\times5=50$. The average has variance $5/10=0.5$.

## Conventions

- Enter whole numbers. Round percentages to the nearest integer.
- Some prompts ask for a value "times 10" or "times 100" so that the answer is a whole number. A variance of 0.16, times 100, is entered as 16.
- A geometric count includes the successful trial.
- **Sensitivity** is the chance that a person with the disease tests positive. **Specificity** is the chance that a person without it tests negative.
- For the coupon collector, use the approximation given in the prompt, $n\ln n+0.577n$. The exact value is $nH_n$, where $H_n=1+\tfrac12+\cdots+\tfrac1n$. A calculator is fine for this one.

## If you miss a prompt

| Topic | Rebuild it from |
|---|---|
| Binomial mean or variance | a sum of $n$ yes-or-no trials |
| Coupon collector | one geometric wait per new coupon |
| Random walk, HH, or HT | one equation for each state |
| Disease test | 10,000 imagined people |
| Markov or Chebyshev | how much an extreme value must add to the average |

The matching worked example is in the Theory tab of module 35.
