## The $p$-adic Valuation and Norm

Hensel's Lemma (module 11) built roots modulo $7, 49, 343, \ldots$ one base-$7$ digit at a time, and each new root agreed with the previous one in all earlier digits. That looks like a sequence converging to something, but under the ordinary absolute value $3, 10, 108, 2166, \ldots$ runs off to infinity. The $p$-adic numbers, introduced by Kurt Hensel in 1897, come from changing what "close" means so that sequences like this one do converge.

Fix a prime $p$. By unique factorization, every nonzero rational number can be written in exactly one way as
$$
x = p^v \frac{a}{b}
$$
with $v \in \mathbb{Z}$, integers $a, b$ not divisible by $p$, and $b > 0$, $\gcd(a, b) = 1$.

**Definition ($p$-adic valuation and norm):** The **$p$-adic valuation** of $x \neq 0$ is $v_p(x) = v$, the exponent of $p$ in $x$; by convention $v_p(0) = \infty$. The **$p$-adic norm** (or absolute value) is
$$
|x|_p =
\begin{cases}
p^{-v_p(x)} & \text{if } x \neq 0, \\
0 & \text{if } x = 0.
\end{cases}
$$
The **$p$-adic distance** between $x$ and $y$ is $|x - y|_p$.

For example, with $p = 5$: $v_5(50) = 2$ because $50 = 5^2 \cdot 2$, so $|50|_5 = \frac{1}{25}$; $v_5(\frac{3}{10}) = -1$, so $|\frac{3}{10}|_5 = 5$; and $|7|_5 = 1$.

**Key idea:** $p$-adically, a number is *small* when it is divisible by a *high* power of $p$. So $|125|_5 = \frac{1}{125}$ is smaller than $|25|_5 = \frac{1}{25}$, and two integers are close when their difference is divisible by a high power of $p$, i.e. when they agree in many final base-$p$ digits. Hensel's roots $3, 10, 108, 2166$ differ by $7, 98, 2058$, with norms $\frac17, \frac1{49}, \frac1{343}$: they really are getting closer.

The norm is multiplicative, $|xy|_p = |x|_p\,|y|_p$, because valuations add: $v_p(xy) = v_p(x) + v_p(y)$.

## The Ultrametric Inequality

The ordinary absolute value satisfies the triangle inequality $|x + y| \le |x| + |y|$. The $p$-adic norm satisfies something much stronger.

**Theorem (ultrametric inequality):** For all rationals $x, y$,
$$
|x + y|_p \le \max(|x|_p, |y|_p).
$$

In valuation language it says $v_p(x + y) \ge \min(v_p(x), v_p(y))$: if $p^k$ divides both, it divides the sum. Try writing that out with fractions before opening the box.

> **Proof (ultrametric inequality):** If $x$ or $y$ is $0$ there is nothing to prove. Otherwise write $x = p^{v} \frac{a}{b}$ and $y = p^{w} \frac{c}{d}$ with $p \nmid abcd$, and suppose $v \le w$. Then
>
> $$
> x + y = p^{v} \cdot \frac{ad + p^{w - v} bc}{bd}.
> $$
>
> The numerator is an integer (since $w - v \ge 0$) and the denominator $bd$ is not divisible by $p$, so $v_p(x + y) \ge v = \min(v_p(x), v_p(y))$. Exponentiating with base $p^{-1}$ reverses the inequality and gives $|x+y|_p \le p^{-v} = \max(|x|_p, |y|_p)$. $\blacksquare$

Moreover, if $|x|_p \ne |y|_p$ then equality holds: $|x + y|_p = \max(|x|_p, |y|_p)$. (When $v < w$, the numerator $ad + p^{w-v}bc$ is $\equiv ad \not\equiv 0 \pmod p$.) This has strange geometric consequences:

- **Every triangle is isosceles.** For three points, the sides are $|x - y|_p$, $|y - z|_p$ and their sum $|x - z|_p$; if the first two differ, the third equals the larger. So the two largest sides are always equal.
- **Every point of a ball is its centre.** If $|y - x|_p < r$, then any point within $r$ of $y$ is within $r$ of $x$ and vice versa, so the ball around $x$ and the ball around $y$ coincide.
- **Two balls are either nested or disjoint;** they never partly overlap.

## Completion: From $\mathbb{Q}$ to $\mathbb{Q}_p$

The real numbers $\mathbb{R}$ fill in the gaps of $\mathbb{Q}$ under the ordinary distance: they are the limits of Cauchy sequences of rationals. Doing the same with $p$-adic distance gives a different number system.

**Definition ($\mathbb{Q}_p$):** A sequence $(x_n)$ of rationals is **$p$-adically Cauchy** if for every $\epsilon > 0$ there is an $N$ with $|x_n - x_m|_p < \epsilon$ for all $n, m > N$. The **$p$-adic numbers** $\mathbb{Q}_p$ are the limits of such sequences (formally, equivalence classes of them), with the norm extended by continuity.

Hensel's sequence $3, 10, 108, 2166, \ldots$ is $7$-adically Cauchy, and its limit is a number $\alpha \in \mathbb{Q}_7$ with $\alpha^2 = 2$. There is no such rational number, so $\mathbb{Q}_7$ genuinely contains new numbers.

An immediate payoff of the ultrametric inequality is a convergence test far simpler than in real analysis.

**Theorem:** A series $\sum a_n$ converges in $\mathbb{Q}_p$ if and only if $a_n \to 0$ $p$-adically.

> **Proof (convergence test):** Necessity is the same as over $\mathbb{R}$. For sufficiency, the partial sums $s_n$ satisfy $|s_m - s_n|_p = |a_{n+1} + \cdots + a_m|_p \le \max_{n < k \le m} |a_k|_p$ by the ultrametric inequality, which goes to $0$; so the partial sums are Cauchy and converge. $\blacksquare$

For example, $1 + p + p^2 + p^3 + \cdots$ converges $p$-adically (the terms have norm $p^{-k} \to 0$), and the geometric-series formula gives its value $\frac{1}{1 - p}$. Over $\mathbb{R}$ the harmonic series shows $a_n \to 0$ is not enough.

## $p$-adic Integers $\mathbb{Z}_p$

**Definition ($p$-adic integers):** $\mathbb{Z}_p = \{ x \in \mathbb{Q}_p : |x|_p \le 1 \}$, the closed unit ball.

Every $x \in \mathbb{Z}_p$ has a unique expansion
$$
x = a_0 + a_1 p + a_2 p^2 + a_3 p^3 + \cdots, \qquad a_i \in \{0, 1, \ldots, p-1\},
$$
a base-$p$ expansion that continues infinitely to the *left*. The first $k$ digits determine $x \bmod p^k$. So you can picture $\mathbb{Z}_p$ as an infinite tree: the root splits into the $p$ residues mod $p$, each of those into $p$ residues mod $p^2$, and so on, and a $p$-adic integer is an infinite path down the tree:

![The 3-adic integers as a tree: the root splits into 0, 1 and 2 mod 3, each splits into three residues mod 9, and the branch through 8 mod 9 splits into 8, 17 and 26 mod 27, with the path 2, 8, 26 highlighted](/courses/number-theory/p-adic-tree.svg)

Distance in the tree is the depth at which two paths split: if $x$ and $y$ share their first $k$ digits and differ in the next, then $|x - y|_3 = 3^{-k}$. Negative numbers live here too. Since $26 \equiv -1 \pmod{27}$, $80 \equiv -1 \pmod{81}$, and so on, $-1$ is the path of all $2$s: $-1 = 2 + 2 \cdot 3 + 2 \cdot 3^2 + \cdots$. That matches the geometric series: $2 \cdot \frac{1}{1 - 3} = -1$.

## Hensel's Lemma Revisited

In $\mathbb{Z}_p$, Hensel's lifting is no longer a sequence of congruences but a single statement about a root, proved by Newton's method with $p$-adic distance.

**Theorem (Hensel's Lemma, $p$-adic form):** Let $f$ be a polynomial with coefficients in $\mathbb{Z}_p$. If $\alpha_0 \in \mathbb{Z}_p$ satisfies
$$
|f(\alpha_0)|_p < |f'(\alpha_0)|_p^2,
$$
then there is a unique $\alpha \in \mathbb{Z}_p$ with $f(\alpha) = 0$ and $|\alpha - \alpha_0|_p < |f'(\alpha_0)|_p$.

The simple-root version of module 11 is the case $|f'(\alpha_0)|_p = 1$ (i.e. $p \nmid f'(\alpha_0)$) and $|f(\alpha_0)|_p < 1$ (i.e. $p \mid f(\alpha_0)$). For $f(x) = x^2 - 2$, $p = 7$ and $\alpha_0 = 3$: $|f(3)|_7 = |7|_7 = \frac17 < 1 = |6|_7^2$, so $\sqrt 2$ exists in $\mathbb{Z}_7$, and its digits are the ones the lifting procedure computed.
