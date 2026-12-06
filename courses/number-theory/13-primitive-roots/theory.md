# Powers Modulo $n$

Compute the powers of $3$ modulo $7$: $3, 2, 6, 4, 5, 1, 3, 2, \ldots$ They cycle, and the cycle has length $6$. The powers of $2$ modulo $7$ cycle too, $2, 4, 1, 2, 4, 1, \ldots$, with length $3$. This module explains why powers always cycle back to $1$, what lengths the cycles can have, and when a single number's powers reach *every* invertible residue. The answers rest on two classical theorems, which come first.

## Euler's Totient Function and Euler's Theorem

The numbers that can possibly cycle back to $1$ are the ones with inverses mod $n$; by module 08 those are the $a$ with $\gcd(a, n) = 1$. Counting them gives the length of the longest cycle you could hope for.

**Definition (Euler's totient function):** For $n \ge 1$, $\varphi(n)$ (Greek phi; also written $\phi(n)$) is the number of integers $a$ with $1 \le a \le n$ and $\gcd(a, n) = 1$. The set of these residues, with multiplication mod $n$, is written $(\mathbb{Z}/n\mathbb{Z})^\times$ and called the group of **units** mod $n$.

For example, $\varphi(7) = 6$ (all of $1, \ldots, 6$), $\varphi(8) = 4$ (namely $1, 3, 5, 7$), and $\varphi(12) = 4$ (namely $1, 5, 7, 11$). For a prime $p$, $\varphi(p) = p - 1$; for a prime power, $\varphi(p^k) = p^k - p^{k-1}$, since exactly the $p^{k-1}$ multiples of $p$ in $1, \ldots, p^k$ are excluded.

**Theorem (Euler's theorem):** If $\gcd(a, n) = 1$, then $a^{\varphi(n)} \equiv 1 \pmod n$.

**Corollary (Fermat's little theorem):** If $p$ is prime and $p \nmid a$, then $a^{p-1} \equiv 1 \pmod p$. Equivalently, $a^p \equiv a \pmod p$ for every integer $a$.

Fermat stated the little theorem in a letter of 1640 without proof; Euler gave the first proof in 1736 and extended it to composite moduli, with $\varphi$, in 1763. The proof is a counting trick worth attempting: multiply every unit by $a$ and ask what set you get back.

> **Proof (Euler's theorem):** Let $u_1, \ldots, u_{\varphi(n)}$ be the units mod $n$. The numbers $a u_1, \ldots, a u_{\varphi(n)}$ are again units (a product of invertible residues is invertible), and they are distinct mod $n$: if $a u_i \equiv a u_j$, cancelling $a$ (allowed, since $\gcd(a, n) = 1$) gives $u_i \equiv u_j$. So multiplying by $a$ just reshuffles the units, and the two products agree:
>
> $$
> \prod_i (a u_i) \equiv \prod_i u_i \pmod n \quad\Longrightarrow\quad a^{\varphi(n)} \prod_i u_i \equiv \prod_i u_i \pmod n.
> $$
>
> The product $\prod u_i$ is a unit, so it can be cancelled, leaving $a^{\varphi(n)} \equiv 1$. Fermat's theorem is the case $n = p$, $\varphi(p) = p - 1$; multiplying by $a$ gives $a^p \equiv a$, which also holds trivially when $p \mid a$. $\blacksquare$

## The Order of an Element

Euler's theorem says the powers of a unit return to $1$ after $\varphi(n)$ steps, but the example of $2$ mod $7$ shows they can return sooner.

**Definition (order):** Let $\gcd(a, n) = 1$. The **order** of $a$ modulo $n$, written $\operatorname{ord}_n(a)$, is the smallest positive integer $k$ with $a^k \equiv 1 \pmod n$.

So $\operatorname{ord}_7(3) = 6$ and $\operatorname{ord}_7(2) = 3$. Three properties make the order useful. Writing $k = \operatorname{ord}_n(a)$:

1. **$a^m \equiv 1$ exactly when $k \mid m$.** Divide: $m = qk + r$ with $0 \le r < k$. Then $a^m = (a^k)^q a^r \equiv a^r$, and $a^r \equiv 1$ with $r < k$ forces $r = 0$ by the minimality of $k$.
2. **$k \mid \varphi(n)$.** Apply property 1 to $m = \varphi(n)$, using Euler's theorem.
3. **$a^i \equiv a^j$ exactly when $i \equiv j \pmod k$.** Cancel $a^{\min(i,j)}$ and apply property 1. So $a^1, \ldots, a^k$ are distinct and then the list repeats: the powers form a cycle of length exactly $k$.

## Primitive Roots

**Definition (primitive root):** A unit $g$ is a **primitive root** modulo $n$ if $\operatorname{ord}_n(g) = \varphi(n)$, the largest order allowed by property 2.

By property 3, the powers $g^1, g^2, \ldots, g^{\varphi(n)}$ are then $\varphi(n)$ distinct units, which is all of them. A primitive root *generates* $(\mathbb{Z}/n\mathbb{Z})^\times$, and when one exists that group is called **cyclic**. Modulo $7$, $3$ is a primitive root and $2$ is not:

![Left: the residues 1 to 6 mod 7 arranged in a circle in the order of the powers of 3, with arrows forming one 6-cycle. Middle: the powers of 2 form a triangle through 1, 2 and 4, leaving 3, 5, 6 untouched. Right: a bar chart of how many residues mod 13 have each order d dividing 12: 1, 1, 2, 2, 2, 4](/courses/number-theory/order-cycle.svg)

The bar chart on the right counts orders modulo $13$. Notice the counts $1, 1, 2, 2, 2, 4$ for $d = 1, 2, 3, 4, 6, 12$ are exactly $\varphi(1), \varphi(2), \varphi(3), \varphi(4), \varphi(6), \varphi(12)$. That is not a coincidence; it is the heart of the existence proof below.

### Do Primitive Roots Always Exist?

No. Modulo $8$ the units are $1, 3, 5, 7$, and
$$
3^2 = 9 \equiv 1, \qquad 5^2 = 25 \equiv 1, \qquad 7^2 = 49 \equiv 1 \pmod 8.
$$
Every unit has order at most $2$, but $\varphi(8) = 4$, so there is no primitive root mod 8.

**Theorem (existence of primitive roots):** A primitive root modulo $n$ exists if and only if $n$ is $1$, $2$, $4$, $p^k$, or $2p^k$ for an odd prime $p$ and $k \ge 1$.

Euler introduced primitive roots; Gauss gave the first complete proof that one exists for every prime, in his *Disquisitiones Arithmeticae* of 1801. The full classification takes more work than fits here; the prime case below contains the key idea.

### Proof of Existence Modulo a Prime

The proof needs two counting facts.

**Lemma (Lagrange's polynomial theorem):** A nonzero polynomial of degree $d$ with integer coefficients, not all divisible by $p$, has at most $d$ roots modulo a prime $p$. (The proof is the same as over the real numbers: each root $r$ splits off a factor $x - r$, and because $p$ is prime, a product vanishes mod $p$ only if a factor does.)

**Lemma (divisor sum of $\varphi$):** For every $n \ge 1$, $\displaystyle\sum_{d \mid n} \varphi(d) = n$, the sum running over the positive divisors of $n$.

> **Proof (divisor sum):** Sort the fractions $\frac{1}{n}, \frac{2}{n}, \ldots, \frac{n}{n}$ by their denominator in lowest terms. A fraction reduces to denominator $d$ exactly when it equals $\frac{c}{d}$ with $1 \le c \le d$ and $\gcd(c, d) = 1$, and there are $\varphi(d)$ such $c$. Every $d$ that occurs divides $n$, and the $n$ fractions are split among the divisors, so $n = \sum_{d \mid n} \varphi(d)$. For $n = 12$: $1 + 1 + 2 + 2 + 2 + 4 = 12$. $\blacksquare$

**Theorem:** For every prime $p$ and every divisor $d$ of $p - 1$, exactly $\varphi(d)$ residues mod $p$ have order $d$. In particular there are $\varphi(p-1) \ge 1$ primitive roots.

Here is the strategy, so you can try to fill in the steps: let $\psi(d)$ count the elements of order exactly $d$; show $\psi(d)$ is either $0$ or $\varphi(d)$, then compare two sums that both equal $p - 1$.

> **Proof (primitive roots mod $p$):** Let $\psi(d)$ be the number of residues in $1, \ldots, p-1$ of order exactly $d$. Every residue has some order dividing $p - 1$, so $\sum_{d \mid p-1} \psi(d) = p - 1$.
>
> Suppose some $a$ has order $d$. Its powers $a, a^2, \ldots, a^d$ are $d$ distinct roots of $x^d - 1$, and by Lagrange's theorem that polynomial has no others. So every element of order $d$ is some $a^j$ with $1 \le j \le d$. The order of $a^j$ is $d / \gcd(j, d)$ (it is the least $m$ with $d \mid jm$), which equals $d$ exactly when $\gcd(j, d) = 1$. Hence $\psi(d) = \varphi(d)$ whenever $\psi(d) \neq 0$; in all cases $\psi(d) \le \varphi(d)$.
>
> Now
>
> $$
> p - 1 = \sum_{d \mid p-1} \psi(d) \le \sum_{d \mid p-1} \varphi(d) = p - 1,
> $$
>
> so equality holds term by term: $\psi(d) = \varphi(d)$ for every $d$. Taking $d = p - 1$ gives $\varphi(p-1)$ primitive roots, and $\varphi(p - 1) \ge 1$. $\blacksquare$

**Key idea:** once you have a primitive root $g$ mod $p$, every nonzero residue is $g^k$ for exactly one $k$ in $0, \ldots, p-2$. Multiplication mod $p$ becomes addition of exponents mod $p - 1$, the way logarithms turn multiplication into addition. The coding module uses property 1 to test candidates quickly: $g$ is a primitive root mod $p$ exactly when $g^{(p-1)/q} \not\equiv 1$ for every prime $q$ dividing $p - 1$.
