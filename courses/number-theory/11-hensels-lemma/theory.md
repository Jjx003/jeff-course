# Lifting Roots with Hensel's Lemma

The Chinese Remainder Theorem reduces solving a polynomial congruence modulo $m$ to solving it modulo each prime power $p^k$ dividing $m$. Modulo a prime $p$ you can, at worst, try all $p$ residues. Modulo $p^k$ that brute force costs $p^k$ tries, which is hopeless for $p^k = 7^{20}$. Hensel's Lemma removes that cost: one root modulo $p$ determines, one digit at a time, a root modulo every power of $p$.

### The Core Idea

Let $f(x)$ be a polynomial with integer coefficients, and suppose $r$ is a root modulo $p^k$, meaning $f(r) \equiv 0 \pmod{p^k}$. Any root $s$ modulo $p^{k+1}$ that reduces to $r$ modulo $p^k$ must have the form
$$
s = r + t p^k, \qquad t \in \{0, 1, \ldots, p-1\},
$$
since adding a multiple of $p^k$ is the only way to stay congruent to $r$ mod $p^k$. So lifting is a search over just $p$ values of $t$, and the lemma says that, under one condition, exactly one $t$ works and there is a formula for it.

The formula involves the **formal derivative** $f'(x)$: the polynomial you get from the power rule, $(c x^n)' = n c x^{n-1}$, applied term by term. No limits are involved; it is pure algebra, and it has integer coefficients whenever $f$ does.

### The Formal Statement

**Theorem (Hensel's Lemma, simple root form):** Let $p$ be a prime, $k \ge 1$, and $f$ a polynomial with integer coefficients. Suppose $f(r) \equiv 0 \pmod{p^k}$ and
$$
f'(r) \not\equiv 0 \pmod{p}.
$$
Then there is exactly one $t \in \{0, \ldots, p-1\}$ with $f(r + t p^k) \equiv 0 \pmod{p^{k+1}}$, namely
$$
t \equiv -\frac{f(r)}{p^k} \cdot [f'(r)]^{-1} \pmod{p},
$$
where $\frac{f(r)}{p^k}$ is an ordinary integer (because $p^k \mid f(r)$) and $[f'(r)]^{-1}$ is the inverse of $f'(r)$ modulo $p$, which exists because $p \nmid f'(r)$.

A root $r$ with $f'(r) \not\equiv 0 \pmod p$ is called **simple** (or nonsingular); one with $f'(r) \equiv 0 \pmod p$ is **singular**.

### Why It Works: a Two-Term Taylor Expansion

Where does the formula come from? Expand $f(r + h)$ in powers of $h$ and notice that with $h = t p^k$, every term from $h^2$ onward is divisible by $p^{2k}$, hence by $p^{k+1}$. Try to finish the argument from there.

> **Proof (Hensel's Lemma):** For a polynomial with integer coefficients,
>
> $$
> f(r + h) = f(r) + f'(r)\,h + c_2 h^2 + c_3 h^3 + \cdots
> $$
>
> where each $c_j = f^{(j)}(r)/j!$ is an *integer*: for a single term $x^n$ it is the binomial coefficient $\binom{n}{j} r^{n-j}$. Put $h = t p^k$. Since $k \ge 1$, $2k \ge k + 1$, so every term with $h^2$ or higher vanishes modulo $p^{k+1}$:
>
> $$
> f(r + t p^k) \equiv f(r) + f'(r)\, t p^k \pmod{p^{k+1}}.
> $$
>
> Write $f(r) = C p^k$ with $C = f(r)/p^k$. The right side is $p^k (C + f'(r) t)$, and $p^{k+1}$ divides it exactly when $p$ divides $C + f'(r)t$:
>
> $$
> f'(r)\, t \equiv -C \pmod p.
> $$
>
> Because $p \nmid f'(r)$, multiplying by the inverse of $f'(r)$ gives exactly one solution $t$ modulo $p$, the one in the formula. $\blacksquare$

### Worked Example: Square Roots of 2 Modulo Powers of 7

Take $f(x) = x^2 - 2$, so $f'(x) = 2x$. Modulo $7$, $3^2 = 9 \equiv 2$, so $r = 3$ is a root, and $f'(3) = 6 \not\equiv 0 \pmod 7$: the root is simple.

- **Lift to 49.** $f(3) = 7$, so $C = 1$. The inverse of $6$ mod $7$ is $6$ ($36 = 5 \cdot 7 + 1$). Then $t \equiv -1 \cdot 6 \equiv 1 \pmod 7$, giving $s = 3 + 1 \cdot 7 = 10$. Check: $10^2 = 100 = 2 + 2 \cdot 49$.
- **Lift to 343.** Now $r = 10$, $k = 2$: $f(10) = 98 = 2 \cdot 49$, so $C = 2$; $f'(10) = 20 \equiv 6$, inverse $6$. Then $t \equiv -2 \cdot 6 = -12 \equiv 2 \pmod 7$, giving $s = 10 + 2 \cdot 49 = 108$. Check: $108^2 = 11664 = 2 + 34 \cdot 343$.

The figure carries both roots, $3$ and $4 \equiv -3$, one level further:

![Two columns of boxes lifting the roots of x squared equals 2 from mod 7 to mod 2401: 3, 10, 108, 2166 on the left and 4, 39, 235, 235 on the right, each arrow labelled with the digit t and each box showing the base-7 digits so far](/courses/number-theory/hensels-lift.svg)

Each lift appends one base-7 digit $t$ and never changes the digits already found. Continuing forever produces an infinite base-7 expansion $\ldots 6213_7$ whose square is $2$ in a precise sense; module 29 makes that sense precise with the $p$-adic numbers.

### Newton's Method Analogy

Since $p^k \mid f(r)$, the inverse of $f'(r)$ modulo $p$ is enough to write the lift in one line:
$$
s \equiv r - f(r) \cdot [f'(r)]^{-1} \pmod{p^{k+1}}.
$$
Compare Newton's method from calculus, $x_{\text{new}} = x - f(x)/f'(x)$. Both correct a guess using the tangent line; in Newton's method "close" means a small difference in absolute value, here it means a difference divisible by a high power of $p$.

**Pitfall:** at a singular root the lemma says nothing, and anything can happen. For $f(x) = x^2 - 1$ and $p = 2$, $r = 1$ is a root mod 2 with $f'(1) = 2 \equiv 0$. Modulo 4 *both* candidate lifts $1$ and $3$ are roots, and modulo 8 all four odd residues $1, 3, 5, 7$ are, so roots multiply instead of lifting uniquely. For $f(x) = x^2 - 2$ and $p = 2$, $r = 0$ is a root mod 2 but neither $0$ nor $2$ is a root mod 4. Check $f'(r) \bmod p$ before using the formula.
