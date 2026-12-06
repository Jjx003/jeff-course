## The Algebraic Structure of Arithmetic Functions

Let $\mathbb{A}$ be the set of all arithmetic functions $f: \mathbb{N} \to \mathbb{C}$ such that $f(1) \neq 0$. We will show that $(\mathbb{A}, *, \epsilon)$ forms an abelian group.

### 1. Commutativity

$$
\begin{aligned}
(f * g)(n)
&= \sum_{d|n} f(d)g(n/d) \\
&= \sum_{ab=n} f(a)g(b) \\
&= \sum_{ba=n} g(b)f(a)
= (g * f)(n).
\end{aligned}
$$

### 2. Associativity

$$
((f * g) * h)(n)
= \sum_{abc=n} f(a)g(b)h(c)
= (f * (g * h))(n)
$$

### 3. Identity

By definition, $(\epsilon * f)(n) = \sum_{d|n} \epsilon(d)f(n/d)$. Since $\epsilon(d) = 0$ for $d > 1$, the only non-zero term is for $d=1$, which gives $1 \cdot f(n/1) = f(n)$.

### 4. Inverses

For any $f$ with $f(1) \neq 0$, we define $f^{-1}$ recursively:

$$
f^{-1}(1) = \frac{1}{f(1)}
$$

$$
f^{-1}(n) =
\frac{-1}{f(1)} \sum_{\substack{d|n \\ d > 1}} f(d)f^{-1}(n/d)
$$

This ensures $(f * f^{-1})(n) = \epsilon(n)$.

---

## Euler Product Proof

**Theorem (Euler product):** If $f$ is multiplicative and $\sum |f(n)|n^{-\sigma}$ converges, where $\sigma$ is the real part of $s$, then

$$
\sum_{n=1}^{\infty} \frac{f(n)}{n^s}
= \prod_{p} \sum_{k=0}^{\infty} \frac{f(p^k)}{p^{ks}}
$$

The idea is to multiply out the product over primes up to some bound $X$ and see which terms appear. Try it on $\zeta(s)$ with $X = 3$ first: $(1 + 2^{-s} + 4^{-s} + \cdots)(1 + 3^{-s} + 9^{-s} + \cdots)$ contains $n^{-s}$ once for each $n = 2^a 3^b$.

> **Proof sketch (Euler product):** Let $P(X) = \prod_{p \le X} \left( 1 + \frac{f(p)}{p^s} + \frac{f(p^2)}{p^{2s}} + \cdots \right)$. Multiplying out picks one prime power $p^{a_p}$ from each factor, producing the term $\prod_p f(p^{a_p}) / \left(\prod_p p^{a_p}\right)^s$. Since $f$ is multiplicative, this is $f(n)/n^s$ with $n = \prod_p p^{a_p}$, and by the Fundamental Theorem of Arithmetic each $n$ whose prime factors are all $\le X$ arises from exactly one choice. So
>
> $$
> P(X) = \sum_{n \in S_X} \frac{f(n)}{n^s},
> $$
>
> where $S_X$ is the set of positive integers with all prime factors $\le X$. Every $n \le X$ lies in $S_X$, so $\left| \sum_n f(n) n^{-s} - P(X) \right| \le \sum_{n > X} |f(n)| n^{-\sigma}$, the tail of an absolutely convergent series, which tends to $0$ as $X \to \infty$. $\blacksquare$

---

## Generating Functions for Classics

Using the property $(f * g) \leftrightarrow F(s)G(s)$, every convolution identity becomes an identity between Dirichlet series. Each line below is a convolution you can check by hand at $n = 12$ before reading the series.

1. **Möbius function:** $\mu * \mathbf{1} = \epsilon$, i.e. $\sum_{d \mid n} \mu(d) = 0$ for $n > 1$. (If $n$ has $k \ge 1$ distinct prime factors, only squarefree divisors count, and they contribute $\sum_j \binom{k}{j}(-1)^j = (1 - 1)^k = 0$.) Therefore

$$
\frac{1}{\zeta(s)} = \sum_{n=1}^{\infty} \frac{\mu(n)}{n^s}.
$$

2. **Divisor function:** $d = \mathbf{1} * \mathbf{1}$, since $\sum_{e \mid n} 1 \cdot 1$ counts the divisors. Therefore

$$
\zeta(s)^2 = \sum_{n=1}^{\infty} \frac{d(n)}{n^s}.
$$

3. **Euler totient:** module 13 proved $\sum_{e \mid n} \phi(e) = n$, i.e. $\phi * \mathbf{1} = \operatorname{Id}$. Convolving both sides with $\mu$ and using $\mathbf{1} * \mu = \epsilon$ gives $\phi = \mu * \operatorname{Id}$ (this step is **Möbius inversion**). The series of $\operatorname{Id}$ is $\sum n \cdot n^{-s} = \zeta(s - 1)$, so

$$
\frac{\zeta(s-1)}{\zeta(s)} = \sum_{n=1}^{\infty} \frac{\phi(n)}{n^s}.
$$
