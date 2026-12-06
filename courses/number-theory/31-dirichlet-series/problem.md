# Dirichlet Series and Arithmetic Functions

As we conclude this course, we reach one of the most powerful bridges in all of mathematics: the connection between **arithmetic functions** (discrete) and **Dirichlet series** (analytic). This bridge allows us to use the tools of complex analysis to probe the distribution of prime numbers.

## Arithmetic Functions and Convolution

An **arithmetic function** is any function $f: \mathbb{N} \to \mathbb{C}$ from the positive integers to the complex numbers. The ones that matter in number theory record something about the divisibility of $n$:

- $\phi(n)$ (also written $\varphi(n)$): **Euler's totient**, the number of $1 \le a \le n$ with $\gcd(a, n) = 1$ (module 13). $\phi(12) = 4$.
- $d(n)$: the **number of positive divisors** of $n$. $d(12) = 6$, from $1, 2, 3, 4, 6, 12$.
- $\sigma(n)$: the **sum of the positive divisors** of $n$. $\sigma(12) = 28$.
- $\mu(n)$: the **Möbius function**, $\mu(1) = 1$, $\mu(n) = (-1)^k$ if $n$ is a product of $k$ distinct primes, and $\mu(n) = 0$ if $n$ is divisible by the square of a prime. So $\mu(6) = 1$, $\mu(30) = -1$, $\mu(12) = 0$. It looks arbitrary; below you will see it is the inverse of the constant function $1$.
- $\mathbf{1}(n) = 1$ for all $n$, and $\operatorname{Id}(n) = n$: simple, but they are the building blocks.

A function is **multiplicative** if $f(mn) = f(m) f(n)$ whenever $\gcd(m, n) = 1$ (and $f(1) = 1$). All the functions above are multiplicative, so each is determined by its values on prime powers: for instance $d(p^k) = k + 1$, which is why $d(12) = d(4)\,d(3) = 3 \cdot 2$.

The natural "product" for these functions is not pointwise multiplication, but **Dirichlet convolution**, denoted by $(f * g)$:

$$
(f * g)(n) = \sum_{d|n} f(d)g(n/d)
$$

This operation is commutative and associative. The identity element is the function $\epsilon(n)$:

$$
\epsilon(n) =
\begin{cases}
1 & \text{if } n = 1, \\
0 & \text{if } n > 1.
\end{cases}
$$

## Dirichlet Series

A **Dirichlet series** is a series of the form:

$$
F(s) = \sum_{n=1}^{\infty} \frac{f(n)}{n^s}
$$

where $s$ is a complex variable; its real part is traditionally written $\sigma$ (no relation to the divisor sum $\sigma(n)$). If $f$ is bounded, the series converges absolutely whenever the real part of $s$ exceeds $1$, by comparison with $\sum 1/n^{\sigma}$. The most famous example is the **Riemann zeta function**, where $f(n) = 1$ for all $n$:

$$
\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s}
$$

The key algebraic fact is that Dirichlet series turn convolution into multiplication. If $F(s)$ is the series for $f$ and $G(s)$ is the series for $g$, then, where the products converge absolutely,

$$
\begin{aligned}
F(s)G(s)
&= \left( \sum_{n=1}^{\infty} \frac{f(n)}{n^s} \right)
   \left( \sum_{m=1}^{\infty} \frac{g(m)}{m^s} \right) \\
&= \sum_{k=1}^{\infty} \frac{(f * g)(k)}{k^s}.
\end{aligned}
$$

Why? Multiply out the two sums term by term. The term $\frac{f(n)}{n^s} \cdot \frac{g(m)}{m^s} = \frac{f(n)g(m)}{(nm)^s}$ lands in the $k^{-s}$ slot exactly when $nm = k$, and collecting those pairs is the divisor sum $\sum_{n \mid k} f(n) g(k/n)$.

## Euler Products

For **multiplicative** arithmetic functions ($f(mn) = f(m)f(n)$ whenever $\gcd(m,n)=1$), the Dirichlet series can be written as an infinite product over primes:

$$
\sum_{n=1}^{\infty} \frac{f(n)}{n^s}
= \prod_{p \text{ prime}}
\left( 1 + \frac{f(p)}{p^s} + \frac{f(p^2)}{p^{2s}} + \dots \right)
$$

For the zeta function, this yields the celebrated **Euler product formula**:

$$
\zeta(s) = \prod_{p} \left( 1 - p^{-s} \right)^{-1}
$$

This formula is the analytic statement of the **Fundamental Theorem of Arithmetic**: expanding each factor as a geometric series $1 + p^{-s} + p^{-2s} + \cdots$ and multiplying, every $n^{-s}$ appears exactly once because every $n$ has exactly one prime factorization.

You can watch it work numerically at $s = 2$, where Euler showed in the 1730s (announcing it to the St. Petersburg Academy in 1735) that $\zeta(2) = \sum 1/n^2 = \pi^2/6$ (the Basel problem). The partial sums over $n \le N$ and the partial products over primes $p \le N$ approach the same limit, and the series of $\mu(n)$ approaches its reciprocal:

![Left: partial sums of 1 over n squared and partial Euler products over primes up to N, both approaching pi squared over 6 as N grows to 1000. Right: partial sums of mu(n) over n squared approaching 6 over pi squared](/courses/number-theory/dirichlet-partial-sums.svg)

**Key idea:** the Euler product has a factor for every prime, so analytic facts about $\zeta(s)$ are facts about primes. Euler's own proof that there are infinitely many primes goes this way: if the product were finite, it would stay bounded as $s \to 1$, but the harmonic series $\zeta(1) = \sum 1/n$ diverges.
