# Greatest Common Divisor (GCD)

Many questions in number theory come down to "what do these two numbers have in common?" How far can $\frac{252}{105}$ be reduced? Which amounts can you pay exactly with only 6-cent and 10-cent coins (allowing change back)? The quantity that answers all of these is the greatest common divisor.

**Definition (greatest common divisor):** Let $a$ and $b$ be integers, not both zero. The **greatest common divisor** $\gcd(a, b)$ is the largest positive integer $d$ with $d \mid a$ and $d \mid b$. If $\gcd(a, b) = 1$, we say $a$ and $b$ are **coprime** (or relatively prime).

For example, the positive divisors of $12$ are $1, 2, 3, 4, 6, 12$ and those of $18$ are $1, 2, 3, 6, 9, 18$. The common ones are $1, 2, 3, 6$, so $\gcd(12, 18) = 6$.

Listing divisors works for small numbers and is hopeless for the 600-digit numbers used in cryptography: you would have to factor them first, and nobody knows how to factor numbers that size quickly. Euclid's insight is that you never need the divisors at all.

## The Key Lemma

The algorithm rests on one observation: subtracting a multiple of $b$ from $a$ does not change which numbers divide both. Combined with the Division Algorithm from module 01, that lets you replace $a$ by its remainder.

**Lemma:** If $a = bq + r$ for integers $a, b, q, r$, then $\gcd(a, b) = \gcd(b, r)$.

Before opening the proof, try to show something slightly stronger: the pairs $(a, b)$ and $(b, r)$ have *exactly the same* common divisors. The lemma follows immediately.

> **Proof (the key lemma):** Let $d$ be any common divisor of $a$ and $b$. Since $r = a - bq = 1 \cdot a + (-q) \cdot b$ is an integer linear combination of $a$ and $b$, the linear combination theorem from module 01 gives $d \mid r$. So $d$ is a common divisor of $b$ and $r$.
>
> Conversely, let $c$ be any common divisor of $b$ and $r$. Then $c$ divides $a = q \cdot b + 1 \cdot r$, so $c$ is a common divisor of $a$ and $b$.
>
> The two pairs therefore have identical sets of common divisors, so the largest element of each set is the same: $\gcd(a, b) = \gcd(b, r)$. $\blacksquare$

## The Algorithm

The Euclidean algorithm applies the lemma over and over, each time replacing the pair $(a, b)$ by the smaller pair $(b, r)$, until the remainder is zero.

```mermaid
graph TD
    Start([Start]) --> Input[Input a, b]
    Input --> Condition{b == 0?}
    Condition -- Yes --> Result([GCD is a])
    Condition -- No --> Step[a = b, b = a % b]
    Step --> Condition
```

Given integers $a \ge b > 0$, write out the chain of divisions. Here $q_i$ is the $i$-th quotient and $r_i$ the $i$-th remainder:

$$
\begin{aligned}
a &= b \cdot q_1 + r_1, & 0 \le r_1 < b \\
b &= r_1 \cdot q_2 + r_2, & 0 \le r_2 < r_1 \\
r_1 &= r_2 \cdot q_3 + r_3, & 0 \le r_3 < r_2 \\
&\ \ \vdots \\
r_{n-2} &= r_{n-1} \cdot q_n + r_n \\
r_{n-1} &= r_n \cdot q_{n+1} + 0
\end{aligned}
$$

By the lemma, $\gcd(a, b) = \gcd(b, r_1) = \gcd(r_1, r_2) = \cdots = \gcd(r_n, 0) = r_n$. The last nonzero remainder is the GCD.

**Theorem (termination):** The chain above always reaches a remainder of $0$.

> **Proof (termination):** The remainders satisfy $b > r_1 > r_2 > r_3 > \cdots \ge 0$, a strictly decreasing sequence of non-negative integers. Such a sequence has at most $b$ terms before it must hit $0$. $\blacksquare$

The bound "at most $b$ steps" is very loose. Every two steps the remainder at least halves, so the number of steps grows only with the number of digits of $b$; that is why the algorithm handles 600-digit inputs instantly.

### Example Trace, and a Picture of It

Compute $\gcd(252, 105)$:

$$
\begin{aligned}
252 &= 105 \cdot 2 + 42 \\
105 &= 42 \cdot 2 + 21 \\
42 &= 21 \cdot 2 + 0
\end{aligned}
$$

The last nonzero remainder is $21$, so $\gcd(252, 105) = 21$.

There is a geometric way to see the same computation, which is close to how Euclid himself phrased it (as repeatedly subtracting the smaller length from the larger). Take a $252 \times 105$ rectangle and cut off the largest squares you can. Each equation above is one round of cuts:

![A 252 by 105 rectangle tiled by two 105-squares, two 42-squares and two 21-squares, with the three division equations of Euclid's algorithm beside it](/courses/number-theory/euclid-rectangles.svg)

The smallest square, of side 21, tiles every larger square exactly, so it measures both sides of the rectangle. That is the common divisor; the lemma is what guarantees nothing larger does.

## Bezout's Identity

The Euclidean algorithm does more than find $\gcd(a,b)$: it shows the GCD is built *out of* $a$ and $b$. This is what will let you divide in modular arithmetic (module 08) and solve the Chinese Remainder Theorem (module 09).

**Theorem (Bezout's Identity):** For any integers $a$ and $b$, not both zero, there exist integers $x$ and $y$ with

$$
ax + by = \gcd(a, b).
$$

Moreover, $\gcd(a,b)$ is the *smallest positive* integer that can be written as $ax + by$.

**Constructive route: run Euclid backwards.** Solve each equation of the trace for its remainder and substitute upward. For $252$ and $105$:

$$
\begin{aligned}
21 &= 105 - 2 \cdot 42 \\
   &= 105 - 2 \cdot (252 - 2 \cdot 105) \\
   &= 5 \cdot 105 - 2 \cdot 252.
\end{aligned}
$$

So $x = -2$, $y = 5$: indeed $252 \cdot (-2) + 105 \cdot 5 = -504 + 525 = 21$. This bookkeeping, done forward in a loop, is the **Extended Euclidean Algorithm** you will implement in module 04.

One solution is not the whole story. If $(x, y)$ works, so does $(x + 5t,\ y - 12t)$ for every integer $t$, because $252 \cdot 5 - 105 \cdot 12 = 0$. Here $5 = 105/21$ and $12 = 252/21$. Plotted in the plane, the solutions are evenly spaced lattice points on a line:

![Integer points on the line 252x + 105y = 21, spaced by the step (5, -12), with the solution (-2, 5) from back-substitution circled](/courses/number-theory/bezouts-identity.svg)

There is also a slick non-constructive proof, which explains *why* the gcd is the smallest positive combination. The idea: take the smallest positive value of $ax + by$ and show it divides both $a$ and $b$. Attempt it with the Division Algorithm before reading.

> **Proof (Bezout via well-ordering):** Let $S$ be the set of positive integers of the form $ax + by$ with $x, y \in \mathbb{Z}$. It is non-empty, since $a \cdot a + b \cdot b = a^2 + b^2 > 0$. By well-ordering it has a least element $d = ax_0 + by_0$.
>
> *$d$ divides $a$.* Write $a = dq + r$ with $0 \le r < d$. Then
>
> $$
> r = a - q(ax_0 + by_0) = a(1 - qx_0) + b(-qy_0)
> $$
>
> is also a combination of $a$ and $b$. If $r > 0$ it would lie in $S$ and be smaller than $d$, which is impossible; so $r = 0$ and $d \mid a$. The same argument shows $d \mid b$.
>
> *$d$ is the greatest common divisor.* Any common divisor $c$ of $a$ and $b$ divides the combination $ax_0 + by_0 = d$, so $c \le d$. $\blacksquare$

**Key idea:** $\gcd(a, b) = 1$ exactly when some combination $ax + by$ equals $1$. That single equation is how you will prove Euclid's Lemma (module 05), build modular inverses (module 08) and solve simultaneous congruences (module 09).
