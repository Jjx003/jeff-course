## The Generating Function for $p(n)$

A **generating function** encodes an infinite sequence of numbers as the coefficients of a formal power series. For the partition function $p(n)$, the generating function is:

$$
P(x) = \sum_{n=0}^{\infty} p(n)x^n = 1 + x + 2x^2 + 3x^3 + 5x^4 + 7x^5 + \dots
$$

A common way to picture a partition is its **Young diagram** (or Ferrers diagram): one left-justified row of boxes per part, longest row on top. Here are all seven partitions of $5$, which is why the coefficient of $x^5$ above is $7$:

![The seven partitions of 5 drawn as Young diagrams: 5, 4+1, 3+2, 3+1+1, 2+2+1, 2+1+1+1 and 1+1+1+1+1](/courses/number-theory/young-diagram.svg)

Diagrams make some facts visible that are awkward to prove with sums. Reading a diagram by columns instead of rows gives another partition of the same number, its **conjugate**: $4 + 1$ becomes $2 + 1 + 1 + 1$. Conjugation shows at once that the number of partitions of $n$ into at most $k$ parts equals the number of partitions of $n$ with every part at most $k$.

Euler discovered that we can write this infinite series as an infinite product. To form a partition of $n$, we can pick any number of $1$'s, any number of $2$'s, any number of $3$'s, and so on. We can represent the choice of $k$'s with the geometric series $1 + x^k + x^{2k} + x^{3k} + \dots = \frac{1}{1 - x^k}$.

Multiplying these series together for all $k \ge 1$ gives the generating function:

$$
\sum_{n=0}^{\infty} p(n)x^n = \prod_{k=1}^{\infty} \frac{1}{1 - x^k}
$$

When we expand this infinite product, the coefficient of $x^n$ is exactly the number of ways to pick terms whose exponents sum to $n$, which perfectly models integer partitions!

## Euler's Pentagonal Number Theorem

While the generating function is conceptually beautiful, calculating its coefficients directly from the infinite fraction is tedious. Euler noticed something miraculous when he expanded the *denominator* of the product:

$$
\prod_{k=1}^{\infty} (1 - x^k) = 1 - x - x^2 + x^5 + x^7 - x^{12} - x^{15} + \dots
$$

The non-zero coefficients are only $+1$ or $-1$, and the powers of $x$ follow a specific sequence: $1, 2, 5, 7, 12, 15 \dots$

These exponents are the **generalized pentagonal numbers**. The $m$-th generalized pentagonal number is given by the formula:

$$
g_m = \frac{m(3m - 1)}{2}
$$

for integers $m = 1, -1, 2, -2, 3, -3 \dots$ 

The pattern holds forever:

**Theorem (Euler's Pentagonal Number Theorem):**

$$
\prod_{k=1}^{\infty} (1 - x^k) = \sum_{m=-\infty}^{\infty} (-1)^m x^{m(3m-1)/2}
$$

## A Fast Recurrence Relation

Because $P(x)$ and the infinite product are inverses, we have:

$$
\left( \sum_{n=0}^{\infty} p(n)x^n \right)
\left( \sum_{m=-\infty}^{\infty} (-1)^m x^{g_m} \right) = 1
$$

By equating the coefficient of $x^n$ (for $n > 0$) to zero on both sides, we get a recurrence relation for $p(n)$:

$$
p(n) - p(n-1) - p(n-2) + p(n-5) + p(n-7) - p(n-12) - p(n-15) + \dots = 0
$$

Rearranging this gives a formula to compute $p(n)$:

$$
p(n) = \sum_{j=1}^{\infty} (-1)^{j-1}
\left(p(n - g_j) + p(n - g_{-j})\right)
$$

where $g_j = j(3j-1)/2$ and $g_{-j} = j(3j+1)/2$. This is what creates the sign pattern $+,+,-,-,+,+,\dots$. The sum stops once both pentagonal numbers exceed $n$ because $p(\text{negative}) = 0$.

This recurrence reduces the cost of computing $p(n)$ dramatically. Instead of generating all partitions, each new value looks back at only $O(\sqrt{n})$ earlier values, because the generalized pentagonal numbers below $n$ number about $2\sqrt{2n/3}$. Try $n = 6$ before opening the box.

> **Answer (n = 6):** The pentagonal numbers up to 6 are $1, 2, 5$, so
>
> $$
> p(6) = p(5) + p(4) - p(1) = 7 + 5 - 1 = 11.
> $$
>
> Check against a list: $6,\ 5{+}1,\ 4{+}2,\ 4{+}1{+}1,\ 3{+}3,\ 3{+}2{+}1,\ 3{+}1{+}1{+}1,\ 2{+}2{+}2,\ 2{+}2{+}1{+}1,\ 2{+}1{+}1{+}1{+}1,\ 1{+}1{+}1{+}1{+}1{+}1$, eleven in all.

## How Fast Does $p(n)$ Grow?

No closed formula for $p(n)$ is known, but its size is. In 1918 G. H. Hardy and Srinivasa Ramanujan proved the asymptotic formula
$$
p(n) \sim \frac{1}{4n\sqrt3}\, e^{\pi\sqrt{2n/3}},
$$
where $\sim$ means the ratio of the two sides tends to $1$ as $n \to \infty$. The exponent grows like $\sqrt n$, so $p(n)$ outgrows every polynomial but grows much more slowly than $2^n$. Computing both sides from the recurrence above:

![Left: p(n) on a log scale up to n = 400 with the Hardy-Ramanujan approximation lying almost on top of it. Right: the ratio of p(n) to the approximation, rising from about 0.5 toward 1 and reaching 0.978 at n = 400](/courses/number-theory/partition-growth.svg)

The formula gets the growth right but converges slowly: at $n = 100$, where $p(100) = 190{,}569{,}292$, the approximation is about $4.6\%$ too high. Hardy and Ramanujan in fact gave a much sharper series, and Hans Rademacher later turned it into an exact convergent formula for $p(n)$.

**Key idea:** the generating function turns a counting problem into algebra. The product form explains *what* is being counted, the pentagonal theorem gives a fast *exact* recurrence, and analysis of the same function gives the *size*.
