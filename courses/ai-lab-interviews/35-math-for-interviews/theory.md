# Probability from Concrete Examples

## Outcomes, events, and random variables

Roll a fair six-sided die. Each **outcome** from 1 to 6 has probability $1/6$.

An **event** is a set of outcomes. "The roll is even" is the set $\{2,4,6\}$, so its probability is $3/6 = 1/2$. We write $P(\text{even}) = 1/2$, where $P$ means "probability of".

A **random variable** turns an outcome into a number. For two coin flips, let $X$ be the number of heads. Then HT gives $X=1$ and HH gives $X=2$.

| Value $x$ | Outcomes | $P(X=x)$ |
|---|---|---|
| 0 | TT | $1/4$ |
| 1 | HT, TH | $1/2$ |
| 2 | HH | $1/4$ |

Capital $X$ is the quantity before we look. Lowercase $x$ is one value it might take. A table or formula giving $P(X=x)$ for each value is called a **probability mass function**, or PMF. Its entries must add to 1.

## Expectation: the long-run average

Imagine repeating the two-flip experiment 400 times. We expect about 100 zeros, 200 ones, and 100 twos. The average is about

$$\frac{100(0)+200(1)+100(2)}{400} = 1.$$

Dividing each count by 400 gives the probabilities, so we can write the same calculation directly:

$$\mathbb{E}[X] = \sum_x x\,P(X=x) = 0\cdot\tfrac14 + 1\cdot\tfrac12 + 2\cdot\tfrac14 = 1.$$

$\mathbb{E}[X]$ is the **expectation**, or mean, of $X$. The symbol $\sum_x$ means "add over every possible value $x$", like a `for` loop that accumulates a total.

The expectation need not be a possible value. A die has mean $(1+2+3+4+5+6)/6 = 3.5$.

## Variance: how spread out the values are

Two games can have the same average but feel very different. One always pays 1. The other pays 0 or 2 with equal chance. Both have mean 1.

To measure spread, take the distance from the mean, square it, and average. Squaring stops positive and negative distances from cancelling.

- Always 1: the distance is 0, so the variance is 0.
- 0 or 2: the distances are $-1$ and $+1$, both squares are 1, so the variance is 1.

With $\mu = \mathbb{E}[X]$ for the mean,

$$\mathrm{Var}[X] = \mathbb{E}[(X-\mu)^2].$$

There is an easier form for calculation. Expand the square:

$$
\begin{aligned}
\mathrm{Var}[X]
&= \mathbb{E}[X^2 - 2\mu X + \mu^2] \\
&= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2 \\
&= \mathbb{E}[X^2] - \mu^2.
\end{aligned}
$$

The last step uses $\mathbb{E}[X]=\mu$. In words: the average of the squares, minus the square of the average.

For two coin flips, $\mathbb{E}[X^2] = 0\cdot\tfrac14 + 1\cdot\tfrac12 + 4\cdot\tfrac14 = 1.5$, so the variance is $1.5 - 1^2 = 0.5$.

The **standard deviation** $\sigma$ is the square root of the variance. It has the same units as $X$, while the variance has squared units.

## Conditional probability and independence

Someone rolls a die and tells you the result is even. What is the chance it is a 6?

Only 2, 4, and 6 remain, and one of those is a 6, so the answer is $1/3$. The information removed half the outcomes, and we recomputed within what was left:

$$P(A\mid B) = \frac{P(A\text{ and }B)}{P(B)} = \frac{1/6}{1/2} = \frac13.$$

Read the bar $\mid$ as "given". Here $A$ is "the roll is 6" and $B$ is "the roll is even".

Two events are **independent** when learning one does not change the probability of the other: $P(A\mid B)=P(A)$. Substituting this into the formula gives $P(A\text{ and }B)=P(A)P(B)$. This is why two heads in a row has probability $\tfrac12\cdot\tfrac12=\tfrac14$.

Multiplying probabilities is only valid in this simple form when the events are independent.

## Adding random variables

**Key idea:** Expectations always add, whether or not the variables are independent:

$$\mathbb{E}[X+Y]=\mathbb{E}[X]+\mathbb{E}[Y].$$

This is **linearity of expectation**. It holds because, in every single outcome, the total is $X+Y$. Averaging the totals is the same as averaging each column and then adding.

Variances need more care. Expanding the square of a sum leaves a cross term:

$$\mathrm{Var}[X+Y]=\mathrm{Var}[X]+\mathrm{Var}[Y]+2\,\mathrm{Cov}(X,Y).$$

The **covariance** $\mathrm{Cov}(X,Y)=\mathbb{E}[XY]-\mathbb{E}[X]\mathbb{E}[Y]$ is positive when the two tend to be high together. For independent variables it is 0, so the variances simply add.

Scaling also squares: if every value is multiplied by $c$, squared distances are multiplied by $c^2$, so $\mathrm{Var}[cX]=c^2\mathrm{Var}[X]$.

> **Worked example (variance of an average):** Take $n$ independent samples, each with variance $\sigma^2$. Their sum has variance $n\sigma^2$. The average is the sum multiplied by $1/n$, so its variance is
>
> $$\frac{1}{n^2}\cdot n\sigma^2=\frac{\sigma^2}{n}.$$
>
> The standard deviation of the average, called the **standard error**, is $\sigma/\sqrt n$. To halve it you need four times as many samples, because $\sqrt{4n}=2\sqrt n$.

# Distributions as Stories

A **distribution** describes which values a random variable takes and how likely they are. The named ones are situations that occur often enough to deserve a name.

## Bernoulli: one yes-or-no trial

A user clicks a link with probability $p=0.2$. Let $X=1$ for a click and $X=0$ otherwise. A variable that is 1 when something happens and 0 when it does not is called an **indicator**.

$$\mathbb{E}[X]=1\cdot p+0\cdot(1-p)=p=0.2$$

So the mean of an indicator is just the probability of its event. For the variance, notice that $0^2=0$ and $1^2=1$, so $X^2=X$ and $\mathbb{E}[X^2]=p$ too:

$$\mathrm{Var}[X]=p-p^2=p(1-p)=0.2\times0.8=0.16.$$

The variance is largest at $p=0.5$, where the result is hardest to predict, and 0 when $p$ is 0 or 1.

## Binomial: how many successes in n trials?

Show the link to three independent users. What is the chance of exactly one click?

One way is click, no, no: $0.2\times0.8\times0.8=0.128$. The click could instead come from the second or third user, and each case has the same probability. The total is $3\times0.128=0.384$.

For $k$ successes in $n$ trials, the same reasoning gives

$$P(X=k)=\binom nk p^k(1-p)^{n-k}.$$

Here $p^k(1-p)^{n-k}$ is the probability of one particular arrangement. The symbol $\binom nk$, read "$n$ choose $k$", counts the arrangements. For our example $\binom31=3$.

For the mean and variance, do not sum this formula. Write the count as $X=X_1+\cdots+X_n$, with one indicator per user. Then

$$\mathbb{E}[X]=\underbrace{p+\cdots+p}_{n}=np,\qquad \mathrm{Var}[X]=np(1-p).$$

The mean uses only linearity. The variance also uses independence. With three users, the mean is 0.6 clicks and the variance is 0.48.

## Geometric: how many trials until the first success?

Keep showing the link to new users until someone clicks. To stop on trial 3 you need fail, fail, success: $0.8\times0.8\times0.2=0.128$. In general,

$$P(X=k)=(1-p)^{k-1}p,\qquad k=1,2,3,\ldots$$

We count the successful trial itself. Some books count only the failures, which lowers the mean by 1, so state your convention.

To find the mean, look at the first trial. You always spend 1 trial. With probability $1-p$ it fails, and you face exactly the same problem again:

$$\mathbb{E}[X]=1+(1-p)\,\mathbb{E}[X].$$

Move the last term to the left: $p\,\mathbb{E}[X]=1$, so $\mathbb{E}[X]=1/p$. For $p=0.2$, expect 5 trials.

The variance uses the same idea. Let $M=\mathbb{E}[X^2]$. After a failure, the total is $1+X'$, where $X'$ is a fresh copy with the same distribution. Since $(1+X')^2=1+2X'+X'^2$,

$$M=p\cdot1+(1-p)\left(1+\frac2p+M\right).$$

Collecting $M$ gives $pM=1+\frac{2(1-p)}p$, so $M=\frac{2-p}{p^2}$. Subtract the squared mean:

$$\mathrm{Var}[X]=\frac{2-p}{p^2}-\frac1{p^2}=\frac{1-p}{p^2}.$$

For $p=0.2$ the variance is $0.8/0.04=20$, a standard deviation of about 4.5 trials. Waiting times vary a lot.

**Definition (memorylessness):** $P(X>m+n\mid X>m)=P(X>n)$. After $m$ failures, the chance of needing more than $n$ further trials is the same as it was at the start.

This follows because $P(X>n)=(1-p)^n$: the first $n$ trials all fail. Dividing, $(1-p)^{m+n}/(1-p)^m=(1-p)^n$. A coin does not become "due" for heads. The geometric is the only memoryless distribution on the positive integers.

## Poisson: how many events in a window?

Requests reach a server at an average of 2 per minute. They arrive independently, at a steady rate, and not at the same instant. How likely is a minute with no requests?

Cut the minute into 100 tiny slices. Treat each slice as a trial with probability $2/100=0.02$ of a request. The chance that every slice is empty is $0.98^{100}\approx0.133$.

With finer slices, $(1-2/n)^n$ approaches $e^{-2}\approx0.135$, where $e\approx2.718$. So the Poisson distribution is the limit of a binomial with many trials, each with a small probability. For a mean count of $\lambda$ ("lambda"),

$$P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!}.$$

The factorial $k!$ means $k(k-1)\cdots1$. To see where the formula comes from, use the binomial with $p=\lambda/n$ and let $n$ grow while $k$ stays fixed:

- $\binom nk p^k=\frac{n(n-1)\cdots(n-k+1)}{k!}\cdot\frac{\lambda^k}{n^k}$, which approaches $\frac{\lambda^k}{k!}$.
- $(1-\lambda/n)^{n-k}$ approaches $e^{-\lambda}$.

The mean is $np=\lambda$. The variance is $np(1-p)=\lambda(1-\lambda/n)$, which also approaches $\lambda$. So

$$\mathbb{E}[X]=\mathrm{Var}[X]=\lambda.$$

If the rate is 3 per hour, the count over 4 hours is Poisson with mean and variance $3\times4=12$.

**Pitfall:** Real counts often have a variance larger than their mean. This is called **overdispersion**, and it can happen when the rate changes over time. A Poisson with one fixed rate does not fit such data.

## Exponential: how long until the first event?

Use the same arrival process. The wait is longer than $t$ exactly when no events occur in a window of length $t$. That window has mean count $\lambda t$, where $\lambda$ is now the rate per unit time. The Poisson formula with $k=0$ gives

$$P(T>t)=e^{-\lambda t}.$$

At 3 events per hour, the chance of waiting more than half an hour is $e^{-1.5}\approx0.22$.

Time is continuous, so the chance of any one exact instant is 0. Instead we use a **density** $f(t)$, whose area over an interval is the probability of landing there. An integral sign $\int$ means area, the continuous version of a sum. The density is the rate at which $P(T\le t)=1-e^{-\lambda t}$ grows:

$$f(t)=\frac{d}{dt}\left(1-e^{-\lambda t}\right)=\lambda e^{-\lambda t}.$$

For a non-negative variable, the mean equals the area under $P(T>t)$, and the mean square equals $\int_0^\infty 2t\,P(T>t)\,dt$. These give

$$\mathbb{E}[T]=\int_0^\infty e^{-\lambda t}dt=\frac1\lambda,\qquad \mathbb{E}[T^2]=\frac2{\lambda^2},\qquad \mathrm{Var}[T]=\frac2{\lambda^2}-\frac1{\lambda^2}=\frac1{\lambda^2}.$$

At 3 events per hour the mean wait is $1/3$ hour, or 20 minutes. The exponential is the only memoryless distribution on the positive reals.

## Uniform: every position is equally likely

Pick a point at random between 0 and 6. By symmetry, the mean is 3. The density is constant at $1/6$, so that the total area is 1. Then

$$\mathbb{E}[X^2]=\int_0^6 x^2\cdot\tfrac16\,dx=\frac{6^3}{18}=12,\qquad \mathrm{Var}[X]=12-3^2=3.$$

For a general interval from $a$ to $b$, the same steps give mean $\frac{a+b}2$ and variance $\frac{(b-a)^2}{12}$. Check: $6^2/12=3$.

## Gaussian: the shape of many averages

One die is equally likely to show any face. The average of two dice is more often near the middle, because many pairs give a middling total and only one pair gives 1. With more dice, the distribution of the average approaches a bell shape.

That is the **central limit theorem** (CLT). For many independent samples from the same distribution with finite variance, the average is approximately Gaussian, whatever the original shape.

A **Gaussian**, or normal, distribution is written $N(\mu,\sigma^2)$: mean $\mu$, variance $\sigma^2$. About 68% of its probability lies within one standard deviation of the mean, and about 95% within two.

For example, if samples have standard deviation 2, the average of 100 samples has standard error $2/\sqrt{100}=0.2$. About 95% of such averages fall within 0.4 of the true mean.

Three properties are useful:

- A sum of independent Gaussians is Gaussian. The means add and the variances add.
- Scaling and shifting a Gaussian, as in $aX+b$ with $a\ne0$, gives another Gaussian.
- If variables are **jointly Gaussian**, meaning every weighted sum of them is Gaussian, then zero covariance implies independence.

The third property does not hold in general. Let $X$ be $-1$, $0$, or $1$ with equal probability, and let $Y=X^2$. Here $\mathbb{E}[X]=0$ and $\mathbb{E}[XY]=\mathbb{E}[X^3]=0$, so the covariance is 0. Yet $X$ completely determines $Y$. Covariance only detects straight-line trends, and here the left and right halves cancel.

# Methods for New Problems

## Split a count into indicators

**Worked example (random permutation):** Three people put their coats in a pile, and each takes one at random. On average, how many get their own coat?

There are six equally likely arrangements. They give 3, 1, 1, 1, 0, and 0 matches, so the average is $6/6=1$.

Now solve it for $n$ people. Let $X_i=1$ if person $i$ gets their own coat. That coat is equally likely to go to anyone, so $\mathbb{E}[X_i]=1/n$. Add the $n$ expectations:

$$\mathbb{E}[X_1+\cdots+X_n]=n\cdot\frac1n=1.$$

The answer is 1 for every $n$. The $X_i$ are dependent: if two of three people have their own coats, the third must too. Linearity does not need independence, so this does not matter. A person who gets their own coat is called a **fixed point** of the permutation.

## Split a wait into stages

> **Worked example (coupon collector):** Each cereal box holds one of 3 toys, chosen at random. How many boxes do you expect to buy to get all 3?
>
> - The first box always gives a new toy: 1 box.
> - With 1 toy, a box is new with probability $2/3$. This wait is geometric, so expect $3/2$ boxes.
> - With 2 toys, a box is new with probability $1/3$. Expect 3 boxes.
>
> Linearity adds the stages: $1+1.5+3=5.5$ boxes.

With $n$ toys, going from $i-1$ to $i$ different toys succeeds with probability $(n-i+1)/n$, because $n-i+1$ toys are still missing. Therefore

$$\mathbb{E}[T]=\sum_{i=1}^n\frac n{n-i+1}=n\left(1+\frac12+\cdots+\frac1n\right)=nH_n.$$

$H_n$ is just the name for the sum in brackets, the **harmonic number**. For large $n$ it is close to $\ln n+0.577$, where $\ln$ is the natural logarithm. So the answer is about $n\ln n+0.577n$. The first term grows fastest, which is why people often quote only $n\ln n$. The drill uses both terms.

## Look one step ahead

Some processes move between states, and the future depends only on the current state, not on how you got there. This is the **Markov property**. Give each state an unknown, write one equation per state by considering the next step, and solve. This is **first-step analysis**. We already used it for the geometric mean.

> **Worked example (gambler's ruin):** You have 1 token. Each fair flip wins or loses one token. You stop at 0 or 3. What is the chance of reaching 3?
>
> Let $P_i$ be the chance when you have $i$ tokens. We know $P_0=0$ and $P_3=1$. One flip gives
>
> $$P_1=\tfrac12P_0+\tfrac12P_2=\tfrac12P_2,\qquad P_2=\tfrac12P_1+\tfrac12P_3=\tfrac12P_1+\tfrac12.$$
>
> Substitute the first into the second: $P_2=\tfrac14P_2+\tfrac12$, so $P_2=2/3$ and $P_1=1/3$.

For a target $N$, let $p$ be the chance of winning a flip and $q=1-p$ the chance of losing. Then

$$P_i=pP_{i+1}+qP_{i-1},\qquad P_0=0,\quad P_N=1.$$

In the fair case, $P_i$ is the average of its two neighbours, so each step up is the same size: $P_{i+1}-P_i=P_i-P_{i-1}$. The values lie on a straight line from 0 to 1, which means $P_i=i/N$. This result is only for a fair game.

> **Worked example (flips until HH):** Let $E$ be the expected number of flips from the start, and $E_H$ the expected number still needed when the last flip was H.
>
> From the start, one flip takes you to state H or leaves you at the start. From state H, one flip either finishes or sends you back to the start:
>
> $$E=1+\tfrac12E_H+\tfrac12E,\qquad E_H=1+\tfrac12\cdot0+\tfrac12E.$$
>
> Substitute the second into the first: $E=1+\tfrac12+\tfrac14E+\tfrac12E$. So $\tfrac14E=\tfrac32$ and $E=6$.

For HT, a head followed by another head still leaves you with a head. The equation changes to $E_H=1+\tfrac12\cdot0+\tfrac12E_H$, so $E_H=2$. Then $E=1+\tfrac12\cdot2+\tfrac12E$ gives $E=4$.

The difference is what happens after a failure. Missing HH means you flipped T and lost your progress. Missing HT means you flipped H and kept it.

## Bayes' rule: count all the ways to see the evidence

> **Worked example (medical test):** A disease affects 1% of people. The test detects 99% of people with the disease, which is its **sensitivity**. It correctly clears 99% of people without it, which is its **specificity**. You test positive. How likely is it that you have the disease?
>
> Imagine 10,000 people.
>
> - 100 have the disease, and 99 of them test positive.
> - 9,900 do not, and 1% of them, also 99 people, test positive by mistake.
>
> There are 198 positive results, and 99 are real. The answer is $99/198=50\%$.

The test makes few mistakes per healthy person, but there are many healthy people. The 1% starting frequency is the **base rate**. If only 1 in 1,000 people had the disease, the answer would drop to about 9%.

Now the same counting as a formula. Let $D$ be "has the disease" and $+$ be "tests positive":

$$P(D\mid+)=\frac{P(+\mid D)P(D)}{P(+)}=\frac{0.99\times0.01}{0.99\times0.01+0.01\times0.99}=0.5.$$

The numerator is real positives. The denominator is all positives. This is **Bayes' rule**. It comes from writing $P(A\text{ and }B)$ in two ways, $P(A\mid B)P(B)=P(B\mid A)P(A)$, and dividing by $P(B)$.

**Pitfall:** $P(+\mid D)$ and $P(D\mid+)$ are different questions. Here one is 99% and the other is 50%.

## Estimate an unknown probability

A coin of unknown bias gives 7 heads in 10 flips. Which head probability $p$ makes that result most likely?

One sequence with 7 heads has probability $L(p)=p^7(1-p)^3$. Viewed as a function of $p$, this is the **likelihood**. Take the logarithm, which turns products into sums and has its maximum at the same $p$. Then set the derivative to 0:

$$\log L=7\log p+3\log(1-p),\qquad \frac7p-\frac3{1-p}=0\;\Rightarrow\;p=0.7.$$

This is **maximum likelihood estimation** (MLE).

If you already believed the coin was probably near fair, you can include that belief as a **prior**, a distribution over $p$ before seeing data. Suppose the prior is proportional to $p(1-p)$, which peaks at 0.5. Bayes' rule multiplies prior and likelihood, giving $p^8(1-p)^4$. Its peak is at $8/12\approx0.67$.

That peak is the **maximum a posteriori** (MAP) estimate. This prior acts like one extra head and one extra tail. A full Bayesian update keeps the whole new distribution, the **posterior**, rather than only its peak.

## Jensen's inequality: averaging a curved function

Let $X$ be 0 or 2 with equal chance. Square the average: $1^2=1$. Average the squares: $(0+4)/2=2$. The order matters, because squaring stretches large values more than small ones.

A function is **convex** if the straight line between any two points on its graph never falls below the graph, like $x^2$. For convex $f$,

$$\mathbb{E}[f(X)]\ge f(\mathbb{E}[X]).$$

The inequality flips for a **concave** function such as $\log$. For values 1 and 4, the average of the logs is about 0.69, while the log of the average is $\ln2.5\approx0.92$.

With $f(x)=x^2$, Jensen says $\mathbb{E}[X^2]\ge\mathbb{E}[X]^2$, which is the fact that variance cannot be negative. The log version, $\mathbb{E}[\log X]\le\log\mathbb{E}[X]$, is used in variational inference. There, a log-probability that is hard to compute is replaced by a lower bound that is easier, called the evidence lower bound or **ELBO**.

## Bounds when you know very little

Suppose waiting times are never negative and average 5 minutes. How common can waits of 20 minutes or more be?

If more than a quarter of waits were at least 20, they alone would push the average above $\tfrac14\times20=5$. So the probability is at most $5/20=25\%$. This is **Markov's inequality**:

$$P(X\ge a)\le\frac{\mathbb{E}[X]}a\qquad\text{for }X\ge0,\ a>0.$$

It is an upper limit, not an estimate. The true probability may be far smaller.

If you also know the variance, apply Markov to the squared distance $(X-\mu)^2$, whose mean is $\sigma^2$. Being at least $k\sigma$ from the mean is the same as having squared distance at least $k^2\sigma^2$, so

$$P(|X-\mu|\ge k\sigma)\le\frac{\sigma^2}{k^2\sigma^2}=\frac1{k^2}.$$

This is **Chebyshev's inequality**. At most 25% of the probability lies 2 or more standard deviations away, for any distribution with finite variance.

For averages of many independent, bounded values, **Hoeffding's inequality** uses that extra structure. It is one of a family often called Chernoff-style bounds. For values between 0 and 1,

$$P(|\bar X-\mu|\ge t)\le2e^{-2nt^2},$$

where $\bar X$ is the average of $n$ samples. With $n=1000$ and $t=0.1$, this gives about $4\times10^{-9}$, while Chebyshev guarantees only 0.025. The advantage appears as $n$ grows. For small $n$, Chebyshev can be the tighter bound.

# Linear Algebra

## Eigenvectors: directions a matrix does not turn

A matrix takes a vector and returns another. Try

$$A=\begin{bmatrix}2&1\\1&2\end{bmatrix},\qquad A\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}3\\3\end{bmatrix},\qquad A\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\-1\end{bmatrix}.$$

Most vectors change direction, but these two only stretch: the first by 3, the second by 1. They are **eigenvectors**, and the stretch factors are **eigenvalues**. In symbols, $Av=\lambda v$ with $v\ne0$. Here $\lambda$ is a stretch factor, unrelated to the Poisson rate.

Two quick checks work for any square matrix, counting repeated and complex eigenvalues:

- The **trace**, the sum of the diagonal, equals the sum of the eigenvalues: $2+2=3+1$.
- The **determinant**, the factor by which the matrix scales area or volume (with a sign for flips), equals their product: $2\cdot2-1\cdot1=3\cdot1$.

This $A$ is **symmetric**: it equals its transpose $A^\top$, the matrix with rows and columns swapped. A real symmetric matrix has real eigenvalues and a full set of perpendicular eigenvectors. So you can treat it as independent stretches along perpendicular axes. Covariance matrices are symmetric, and so are matrices of continuous second derivatives.

## Positive definite: a bowl in every direction

Use the same $A$ to build a function of $x=(x_1,x_2)$:

$$x^\top Ax=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2.$$

This is a sum of squares, so it is positive for every $x\ne0$. A symmetric matrix with this property is **positive definite**. Equivalently, all its eigenvalues are positive. Along a unit eigenvector $v$ the value is $v^\top Av=\lambda v^\top v=\lambda$, and every other direction mixes these.

The **Hessian** $H$ is the matrix of second derivatives of a function, describing its curvature. At a **critical point**, where the gradient is zero:

| Eigenvalues of the Hessian | Shape | Point |
|---|---|---|
| all positive | bowl | local minimum |
| all negative | upside-down bowl | local maximum |
| some of each | bends up one way and down another | saddle point |
| some zero, the rest of one sign | flat in some direction | this test cannot decide |

For example, $x^2-y^2$ has eigenvalues 2 and $-2$, so the origin is a saddle.

A local minimum needs every direction to curve upward. With millions of directions that is a demanding condition, which is the intuition for why saddles are thought to be far more common than poor local minima in large models. Noise in the gradients helps optimizers move away from saddles. This is a helpful explanation supported by theory for simplified models, not a proof about every network.

## Rank and the SVD

Look at

$$B=\begin{bmatrix}1&2\\2&4\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\begin{bmatrix}1&2\end{bmatrix}.$$

The second row is twice the first, so there is really one independent row. The **rank** of $B$ is 1, and two short vectors store everything in it.

The **singular value decomposition** (SVD) finds such structure in any real matrix:

$$A=U\Sigma V^\top.$$

Read it from right to left as three actions. $V^\top$ rotates or reflects the input, $\Sigma$ stretches along the axes, and $U$ rotates or reflects the result. The stretch factors on the diagonal of $\Sigma$ are the **singular values**, never negative and usually listed largest first. They are the square roots of the eigenvalues of $A^\top A$, and the number of non-zero ones is the rank.

Small singular values contribute little. For

$$\begin{bmatrix}3&0\\0&1\end{bmatrix},\qquad\text{the best rank-1 approximation is}\qquad\begin{bmatrix}3&0\\0&0\end{bmatrix}.$$

In general, keeping the $k$ largest singular values gives the closest matrix of rank at most $k$. This is the **Eckart-Young theorem**. "Closest" here uses the Frobenius norm, defined below.

**Key idea (the link to LoRA):** LoRA writes a fine-tuning update as $BA$, where $A$ maps $d_{in}$ inputs to $r$ numbers and $B$ maps those to $d_{out}$ outputs. This uses $r(d_{in}+d_{out})$ parameters instead of $d_{in}d_{out}$. With both dimensions 1,000 and $r=8$, that is 16,000 instead of 1,000,000.

Eckart-Young says how well a rank-$r$ matrix *could* match a given update. It does not prove that fine-tuning updates are close to low rank. That is an empirical assumption, and LoRA works well when it holds.

## Norms and regularization

A **norm** measures size. For $x=(3,-4)$:

| Norm | Calculation | Value |
|---|---|---|
| $\lVert x\rVert_1$ | add absolute values | 7 |
| $\lVert x\rVert_2$ | square root of the sum of squares | 5 |
| $\lVert x\rVert_\infty$ | largest absolute value | 4 |

The **Frobenius norm** of a matrix is the $\ell_2$ norm of all its entries put in one list.

Regularization adds a penalty on weight size to the loss. Suppose the data alone prefers a weight $w=0.3$, and compare two penalties of strength 0.5:

- **$\ell_2$:** minimize $\tfrac12(w-0.3)^2+\tfrac12(0.5)w^2$. Setting the derivative to zero gives $w-0.3+0.5w=0$, so $w=0.2$. It is smaller, but not zero.
- **$\ell_1$:** minimize $\tfrac12(w-0.3)^2+0.5|w|$. Moving away from 0 costs 0.5 per unit, while the data term gains at most 0.3 per unit. Staying at $w=0$ is best.

The $\ell_2$ pull fades as $w$ approaches 0. The $\ell_1$ pull stays constant, so it can hold a weight at exactly zero. Having many exact zeros is called **sparsity**.

There is also a picture for this. The region $\lVert w\rVert_1\le c$ is a diamond with corners on the axes, and the best point often lands on a corner, where some coordinates are zero. The $\ell_2$ region is a smooth circle with no corners.

# Calculus

A derivative says how much the output changes per small change in the input. Two are used throughout: $\frac d{dx}e^x=e^x$, and $\frac d{dx}\log x=\frac1x$ for $x>0$. In ML, $\log$ normally means the natural logarithm.

## Sigmoid and tanh

Try each derivation before opening the answer.

The sigmoid is $\sigma(x)=(1+e^{-x})^{-1}$. This $\sigma$ is a function, not a standard deviation. Differentiate it with the chain rule:

> **Answer:** The outer function gives $-(1+e^{-x})^{-2}$ and the inner one gives $-e^{-x}$. The signs cancel:
>
> $$\sigma'(x)=\frac{e^{-x}}{(1+e^{-x})^2}=\frac1{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}=\sigma(x)\,(1-\sigma(x)).$$
>
> The last step uses $1-\sigma(x)=\frac{e^{-x}}{1+e^{-x}}$. Check: $\sigma(0)=0.5$, so the slope there is 0.25, the largest it can be.

Now differentiate $\tanh(x)=\frac{\sinh x}{\cosh x}$, where $\sinh'=\cosh$ and $\cosh'=\sinh$:

> **Answer:** The quotient rule gives
>
> $$\frac{\cosh^2x-\sinh^2x}{\cosh^2x}=1-\tanh^2(x).$$

Both answers use only the function's own output. The backward pass can reuse the value already computed in the forward pass.

## Softmax with cross-entropy

Softmax turns raw scores $z$, called **logits**, into probabilities: $p_i=e^{z_i}/\sum_je^{z_j}$. If the correct class is $t$, the cross-entropy loss is $L=-\log p_t$. Find $\partial L/\partial z_i$, the change in loss when only score $z_i$ changes:

> **Answer:** First simplify the loss. The log of a quotient is a difference, so
>
> $$L=-z_t+\log\sum_je^{z_j}.$$
>
> The derivative of the first term is $-1$ if $i=t$ and 0 otherwise. The derivative of the second is $\frac{e^{z_i}}{\sum_je^{z_j}}=p_i$. Together,
>
> $$\frac{\partial L}{\partial z}=p-\mathrm{onehot}(t),$$
>
> where $\mathrm{onehot}(t)$ is a vector with 1 at position $t$ and 0 elsewhere.

Say $p=(0.7,0.2,0.1)$ and the second class is correct. The gradient is $(0.7,-0.8,0.1)$. Gradient descent moves opposite to the gradient, so it raises the correct score and lowers the others. The entries add to 0, because raising every score equally would not change the softmax.

You can also reach this through the derivatives of softmax itself. The quotient rule gives

$$\frac{\partial p_j}{\partial z_i}=\begin{cases}p_j(1-p_j)&i=j\\-p_jp_i&i\ne j.\end{cases}$$

The table of all these derivatives is the softmax **Jacobian**. Multiplying the row for $j=t$ by $\partial L/\partial p_t=-1/p_t$ gives the same answer. Module 2 connects this to backpropagation.

## Matrix derivatives: write out a small case

Find $\frac\partial{\partial x}(Ax)$, $\frac\partial{\partial x}(x^\top Ax)$, and $\frac\partial{\partial X}\mathrm{tr}(AX)$. For the second, use a $2\times2$ matrix with entries $a,b$ in the first row and $c,d$ in the second:

> **Answer:** They are $A$, $(A+A^\top)x$, and $A^\top$.
>
> **First:** output $i$ is $\sum_jA_{ij}x_j$, so its derivative with respect to $x_j$ is $A_{ij}$.
>
> **Second:** the product is $ax_1^2+(b+c)x_1x_2+dx_2^2$. Its derivatives are $2ax_1+(b+c)x_2$ and $(b+c)x_1+2dx_2$, which are the entries of $(A+A^\top)x$. If $A$ is symmetric this becomes $2Ax$.
>
> **Third:** $\mathrm{tr}(AX)=\sum_{i,j}A_{ij}X_{ji}$. The number multiplying $X_{ji}$ is $A_{ij}$, so the gradient is $A^\top$, which has the same shape as $X$.

When you forget a rule, do this: write a tiny case with individual entries, differentiate, then find the matrix expression that matches. The gradient of a single-number loss must have the same shape as the variable, which catches many mistakes.

## Taylor expansion and optimization

Near a point, a smooth curve can be approximated by its slope and curvature. Take $f(x)=x^3$ at $x=2$, where the slope is $3x^2=12$ and the second derivative is $6x=12$. For a step of 0.1:

- value only: $8$
- add the slope: $8+12(0.1)=9.2$
- add the curvature: $9.2+\tfrac12(12)(0.1)^2=9.26$

The true value is $2.1^3=9.261$. For many variables, the gradient $\nabla f$ replaces the slope and the Hessian $H$ replaces the second derivative:

$$f(x+\Delta)\approx f(x)+\nabla f^\top\Delta+\tfrac12\Delta^\top H\Delta.$$

Here $\Delta$ is the step. **Gradient descent** uses only the slope and takes a small step against it.

**Newton's method** uses the curvature too. Setting the derivative of the approximation with respect to $\Delta$ to zero gives $\nabla f+H\Delta=0$, so $\Delta=-H^{-1}\nabla f$. For $f(x)=3(x-5)^2$ at $x=2$, the gradient is $-18$ and the curvature is 6. The step is $+3$, which lands exactly on the minimum at 5. Near a well-behaved minimum, Newton converges very quickly (quadratically: the error is roughly squared at each step).

With $n$ parameters, $H$ has $n^2$ entries. For a million parameters, that is a trillion numbers, so large models cannot store it directly.

**Preconditioning** means rescaling the gradient before taking a step, so that directions with very different scales progress more evenly. Newton rescales with $H^{-1}$. K-FAC and Shampoo use structured matrices that are much cheaper to store. Adam uses just one number per parameter.

**Pitfall:** Adam does not compute an approximation to $H^{-1}$. It keeps $\hat v$, a bias-corrected running average of *squared gradients*, and divides by $\sqrt{\hat v}$ (plus a small constant).

Squared gradients are related to the **empirical Fisher** matrix, the average of $gg^\top$ over per-example gradients $g$. Its diagonal holds the averages of $g_i^2$. Adam squares minibatch gradients, so $\hat v$ is a rough diagonal estimate of that matrix. "An inexpensive diagonal preconditioner" is an accurate description.
