# How to Work Through a Probability Question

1. **Say what is random.** Name it: "Let $X$ be the number of flips, including the last one."
2. **Try a tiny case.** Use 2 or 3 items and list the outcomes. This often shows the structure and gives you a number to check against later.
3. **Choose a method and say why.** A count suggests indicators. A process with states suggests looking one step ahead. Evidence suggests Bayes' rule.
4. **Check the assumptions.** Are the trials independent? Is the probability constant? Linearity of expectation needs neither, but multiplying probabilities and adding variances usually do.
5. **Check the answer.** A probability must lie between 0 and 1. A variance cannot be negative. The formula should agree with your tiny case.

If you get stuck, say what you know and return to the small case. Listing outcomes is a reasonable start, not a failure.

## Try the checks on coupon collecting

Suppose you derive $nH_n$ for the expected number of draws. Test $n=1$: one draw, and $1\times1=1$. Test $n=2$: one draw, then an average wait of 2, for a total of 3, and $2(1+\tfrac12)=3$. Two small checks catch most slips in the indices.

# Distribution Reference

Use this after you can explain each story in Theory. If you forget a row, rebuild it from the last column.

| Distribution | Story | Mean | Variance | How to recover it |
|---|---|---|---|---|
| Bernoulli($p$) | one yes-or-no trial | $p$ | $p(1-p)$ | $X^2=X$ |
| Binomial($n,p$) | successes in $n$ independent trials | $np$ | $np(1-p)$ | add $n$ Bernoullis |
| Geometric($p$) | trials through the first success | $1/p$ | $(1-p)/p^2$ | look at the first trial |
| Poisson($\lambda$) | events in a window, mean $\lambda$ | $\lambda$ | $\lambda$ | binomial with many tiny slices |
| Exponential($\lambda$) | wait at rate $\lambda$ | $1/\lambda$ | $1/\lambda^2$ | no Poisson events yet |
| Uniform($a,b$) | any point equally likely | $(a+b)/2$ | $(b-a)^2/12$ | midpoint, then integrate $x^2$ |
| Normal($\mu,\sigma^2$) | bell shape, common for averages | $\mu$ | $\sigma^2$ | these are its parameters |

Two details cause many errors. Our geometric count includes the successful trial. And $\lambda$ is a mean count for the Poisson but a rate per unit time for the exponential, so check the units.

# Results to Re-derive

Cover the last column and reproduce each answer.

| Problem | First line to write | Answer |
|---|---|---|
| People who get their own coat | each has chance $1/n$ | 1 |
| Coupon collector | next new coupon has chance $(n-i+1)/n$ | $nH_n\approx n\ln n+0.577n$ |
| Fair gambler's ruin | $P_i=\tfrac12P_{i+1}+\tfrac12P_{i-1}$ | $i/N$ |
| Flips until HH | $E_H=1+\tfrac12E$ | 6 |
| Flips until HT | $E_H=1+\tfrac12E_H$ | 4 |
| Geometric series $S=1+r+r^2+\cdots$, $\lvert r\rvert<1$ | $S=1+rS$ | $1/(1-r)$ |

# Practice Explaining Aloud

Answer in your own words before reading the response.

**"Why does HH take longer than HT?"**
> In both cases you first need a head. If you then miss HT, you flipped another head, so you are still one tail away. If you miss HH, you flipped a tail and must start again. The expected counts are 4 and 6.

**"Why does a positive test mean only a 50% chance of disease?"**
> Out of 10,000 people, 100 have the disease and 99 of them test positive. Of the 9,900 without it, 1% also test positive, which is another 99. Half of the positives are real. With a different base rate, the answer changes.

**"Does uncorrelated mean independent?"**
> No. If $X$ is $-1$, $0$, or $1$ with equal chance, then $X$ and $X^2$ have zero covariance, but one determines the other. The symmetry around zero makes the trend cancel. Zero covariance does imply independence for jointly Gaussian variables, and also for a pair of variables that each take only two values.

**"What does positive definite mean?"**
> A symmetric matrix $A$ is positive definite if $x^\top Ax>0$ for every nonzero $x$, or equivalently if all its eigenvalues are positive. If the Hessian is positive definite where the gradient is zero, the function curves up in every direction, so the point is a local minimum.

**"How does the SVD relate to LoRA?"**
> The SVD gives the best approximation of a matrix at any chosen rank. So if a fine-tuning update is close to low rank, two small matrices can represent it well, using $r(d_{in}+d_{out})$ parameters instead of $d_{in}d_{out}$. That updates are close to low rank is an assumption supported by experiments, not by the theorem.

# Common Mistakes

- **Multiplying probabilities of dependent events.** Use $P(A\text{ and }B)=P(A)P(B\mid A)$ instead.
- **Confusing a sum with an average.** For $n$ independent samples, the sum has variance $n\sigma^2$ and the average has $\sigma^2/n$.
- **Confusing variance with standard deviation.** Chebyshev's $k$ counts standard deviations.
- **Treating a bound as an estimate.** Markov's 25% means "at most 25%".
- **Swapping the condition.** $P(\text{positive}\mid\text{disease})$ is not $P(\text{disease}\mid\text{positive})$.

# Further Reading

- [Introduction to Probability](https://projects.iq.harvard.edu/stat110/home) — Blitzstein's course. Start here for more practice with indicators and first-step analysis.
- [Mathematics for Machine Learning](https://mml-book.github.io/) — a free book that fills gaps in linear algebra and calculus.
- [Alisa's math notes](https://alisawuffles.notion.site/math-notes) — interview-focused notes, and the source of the idea of choosing a technique from the wording.
- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) — a lookup reference for matrix identities.
- [Fifty Challenging Problems in Probability](https://store.doverpublications.com/0486653552.html) — Mosteller's puzzles, for when the basics feel comfortable.
