# Congruences and Modular Arithmetic

Many questions only care about remainders. What day of the week is it 1000 days from now? Is $2^{100} + 1$ divisible by $3$? Is the last digit of $7^{2026}$ a $9$? In each case you could compute a huge number and then divide, but it is far easier to throw away multiples of the divisor as you go. Congruence notation makes that "throwing away" precise and lets you do algebra with it.

## The Definition of Congruence

**Definition (congruence):** Let $m$ be a positive integer, called the **modulus**. Integers $a$ and $b$ are **congruent modulo $m$**, written
$$
a \equiv b \pmod{m},
$$
if $m \mid (a - b)$; equivalently, if $a = b + km$ for some integer $k$.

By the Division Algorithm, this is the same as saying $a$ and $b$ leave the same remainder when divided by $m$. The familiar picture is a clock: wind the integers around a circle with $m$ positions, and congruent numbers land in the same spot.

![The integers 0 to 35 wound onto a 12-position clock in a spiral, one lap per 12; 3, 15 and 27 all lie on the ray labelled 3](/courses/number-theory/modular-clock.svg)

Each spoke of that clock is a **residue class**: the set $\{\ldots, a - 2m, a - m, a, a + m, a + 2m, \ldots\}$ of everything congruent to $a$. There are exactly $m$ of them, one for each remainder $0, 1, \ldots, m-1$, and the set of classes is written $\mathbb{Z}/m\mathbb{Z}$. The remainder in $\{0, \ldots, m-1\}$ is the **least non-negative residue**; it is the default way to name a class, and it is what `a % m` returns in most programming languages for $a \ge 0$.

## Properties of Congruences

Congruence behaves like equality. It is an **equivalence relation**:

1. **Reflexive:** $a \equiv a \pmod{m}$, since $m \mid 0$.
2. **Symmetric:** if $a \equiv b$, then $b \equiv a \pmod{m}$, since $m \mid (a-b)$ implies $m \mid (b - a)$.
3. **Transitive:** if $a \equiv b$ and $b \equiv c$, then $a \equiv c \pmod{m}$, because $a - c = (a - b) + (b - c)$ is a sum of two multiples of $m$.

### Arithmetic with Congruences

The useful part is that you can add, subtract and multiply congruences just like equations.

**Theorem (congruence arithmetic):** If $a \equiv b \pmod{m}$ and $c \equiv d \pmod{m}$, then
$$
a + c \equiv b + d, \qquad a - c \equiv b - d, \qquad ac \equiv bd \pmod{m}.
$$

Addition and subtraction follow in one line from the definition. Multiplication needs one extra step; try it by writing $a = b + km$ and $c = d + jm$ and expanding.

> **Proof (multiplication):** With $a = b + km$ and $c = d + jm$,
>
> $$
> ac = (b + km)(d + jm) = bd + m(bj + dk + kjm),
> $$
>
> so $ac - bd$ is a multiple of $m$. $\blacksquare$

Applying the multiplication rule $k$ times gives **powers**: if $a \equiv b \pmod m$, then $a^k \equiv b^k \pmod m$ for every positive integer $k$. That answers the questions at the top without big numbers. Since $2 \equiv -1 \pmod 3$, $2^{100} + 1 \equiv (-1)^{100} + 1 = 2 \pmod 3$, so $3 \nmid 2^{100} + 1$. Since $7^2 = 49 \equiv -1 \pmod{10}$, $7^4 \equiv 1$, and $7^{2026} = (7^4)^{506} \cdot 7^2 \equiv 49 \equiv 9 \pmod{10}$: the last digit is $9$.

**Key idea:** in any expression built from $+$, $-$ and $\times$, you may reduce mod $m$ at any step, as often as you like, and the final remainder is unchanged. That is why computers can evaluate $x^N \bmod m$ for 600-digit $N$ without ever writing down $x^N$.

## Division in Modular Arithmetic

Division is where congruences stop behaving like equations. You cannot simply cancel a common factor:

$$
2 \cdot 4 \equiv 2 \cdot 1 \pmod{6} \qquad (8 - 2 = 6),
$$

yet cancelling the $2$ would give $4 \equiv 1 \pmod{6}$, which is false. The multiplication table shows what went wrong. Modulo a prime such as 7, each row of the table is a reshuffle of $1, \ldots, 6$, so multiplication by any nonzero number can be undone. Modulo 12, the rows of numbers sharing a factor with 12 repeat themselves and hit 0:

![Multiplication tables mod 7 and mod 12 side by side. Every row mod 7 is a permutation of 1 to 6; mod 12 the rows of 2, 3, 4, 6, 8, 9, 10 repeat values and contain zeros, with row 2 outlined](/courses/number-theory/mult-table-mod.svg)

Row 2 mod 12 sends both $1$ and $7$ to $2$, so knowing $2x \equiv 2 \pmod{12}$ cannot tell you whether $x \equiv 1$ or $x \equiv 7$. The precise rule is:

**Theorem (cancellation law):** If $ac \equiv bc \pmod{m}$ and $d = \gcd(c, m)$, then
$$
a \equiv b \pmod{\tfrac{m}{d}}.
$$
In particular, if $\gcd(c, m) = 1$ you may cancel $c$ and keep the modulus $m$.

Try it: write $m = d m'$ and $c = d c'$ and use the fact that $\gcd(c', m') = 1$.

> **Proof (cancellation law):** We have $m \mid c(a - b)$. Write $m = dm'$ and $c = dc'$; dividing out the common factor $d$ leaves $m' \mid c'(a - b)$. Since $d$ was the *greatest* common divisor, $\gcd(c', m') = 1$, and then $m' \mid (a - b)$: by Bezout, $c'x + m'y = 1$ for some $x, y$, so $a - b = c'(a-b)x + m'(a-b)y$, and $m'$ divides both terms. $\blacksquare$

**Pitfall:** "divide both sides by $c$" is safe only when $\gcd(c, m) = 1$. Otherwise you must also divide the modulus by $\gcd(c, m)$, as in $2 \cdot 4 \equiv 2 \cdot 1 \pmod 6 \Rightarrow 4 \equiv 1 \pmod 3$, which is true.

## Modular Inverses

Instead of dividing, you multiply by an inverse, exactly as dividing by $3$ is multiplying by $\frac{1}{3}$.

**Definition (modular inverse):** An integer $x$ is an **inverse of $a$ modulo $m$** if $ax \equiv 1 \pmod{m}$. It is often written $a^{-1} \bmod m$.

**Theorem:** $a$ has an inverse modulo $m$ if and only if $\gcd(a, m) = 1$, and the inverse is unique modulo $m$.

> **Proof (existence of inverses):** $ax \equiv 1 \pmod m$ means $ax + my = 1$ for some integer $y$. By Bezout such $x, y$ exist exactly when $\gcd(a, m) = 1$. If $x$ and $x'$ are both inverses, then $ax \equiv ax'$, and cancelling $a$ (allowed, since $\gcd(a, m) = 1$) gives $x \equiv x'$. $\blacksquare$

For example, $3 \cdot 5 = 15 \equiv 1 \pmod 7$, so $3^{-1} \equiv 5 \pmod 7$, while $2$ has no inverse mod $12$ because every entry of row 2 in the table is even. The Extended Euclidean Algorithm from module 04 computes inverses: it returns the $x$ in $ax + my = 1$ directly.
