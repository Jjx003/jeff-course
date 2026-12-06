### Fermat's Theorem on Sums of Two Squares

Let's look at small primes and see which can be written as $x^2 + y^2$:

- $2 = 1^2 + 1^2$ (Yes)
- $3$ (No)
- $5 = 2^2 + 1^2$ (Yes)
- $7$ (No)
- $11$ (No)
- $13 = 3^2 + 2^2$ (Yes)
- $17 = 4^2 + 1^2$ (Yes)
- $19$ (No)

A pattern emerges: odd primes $p$ can be written as $x^2 + y^2$ if and only if $p \equiv 1 \pmod 4$.

**Theorem (Fermat's two-square theorem):** An odd prime $p$ is a sum of two squares if and only if $p \equiv 1 \pmod 4$.

Fermat announced this in a letter to Mersenne dated 25 December 1640, without proof. The first proof is Euler's: he outlined it in letters to Goldbach in 1747 and 1749 and published it in the 1750s, by an infinite-descent argument. The proof below is shorter and newer; it combines the first supplement from module 17 with a pigeonhole argument.

#### The Proof

The "only if" half is a parity check: look at squares modulo 4. Try it first.

> **Proof (only if):** Every square is $\equiv 0$ or $1 \pmod 4$, since $(2k)^2 = 4k^2$ and $(2k+1)^2 = 4(k^2 + k) + 1$. So a sum of two squares is $\equiv 0, 1$ or $2 \pmod 4$, never $3$. An odd prime is $\equiv 1$ or $3 \pmod 4$, so if it is a sum of two squares it is $\equiv 1 \pmod 4$. $\blacksquare$

The "if" half needs two ingredients. The first is the first supplement from module 17: when $p \equiv 1 \pmod 4$, $\left(\frac{-1}{p}\right) = 1$, so there is an integer $z$ with $z^2 \equiv -1 \pmod p$. For $p = 13$, $z = 5$ works: $25 = 2 \cdot 13 - 1$.

The second finds a *small* solution of a linear congruence.

**Lemma (Thue's lemma):** Let $p$ be a prime and $p \nmid z$. Then there are integers $x, y$ with $0 < |x| < \sqrt{p}$, $0 < |y| < \sqrt{p}$ and $x \equiv zy \pmod p$.

The proof is pure pigeonhole: there are more pairs $(u, v)$ with small entries than there are residues mod $p$. Try it with $m = \lfloor \sqrt{p} \rfloor$ (the largest integer $\le \sqrt p$) before opening the box.

> **Proof (Thue's lemma):** Let $m = \lfloor \sqrt{p} \rfloor$. Since $p$ is prime it is not a perfect square, so $m < \sqrt{p} < m + 1$. Consider the $(m+1)^2 > p$ values $u - zv \bmod p$ for $u, v \in \{0, 1, \ldots, m\}$. Two different pairs must give the same residue: $u_1 - z v_1 \equiv u_2 - z v_2$. Put $x = u_1 - u_2$ and $y = v_1 - v_2$; then $x \equiv zy \pmod p$ and $|x|, |y| \le m < \sqrt p$. If $y = 0$ then $x \equiv 0$, and $|x| < p$ forces $x = 0$, contradicting that the pairs differ; so $y \neq 0$. Then $x \neq 0$ too, because $p \nmid z$ and $p \nmid y$. $\blacksquare$

Now put the two together: apply Thue's lemma to the square root $z$ of $-1$, square the congruence, and see what multiple of $p$ the sum $x^2 + y^2$ can be.

> **Proof (if):** With $x \equiv zy \pmod p$ from Thue's lemma,
>
> $$
> x^2 \equiv z^2 y^2 \equiv -y^2 \pmod p, \qquad\text{so}\qquad p \mid x^2 + y^2.
> $$
>
> The bounds $0 < |x|, |y| < \sqrt p$ give $0 < x^2 + y^2 < 2p$. The only multiple of $p$ strictly between $0$ and $2p$ is $p$, so $x^2 + y^2 = p$. $\blacksquare$

For $p = 13$ and $z = 5$: $m = 3$, and the pair $x = 2$, $y = 3$ has $5 \cdot 3 = 15 \equiv 2 = x \pmod{13}$, giving $2^2 + 3^2 = 13$.

### Sums of Two Squares for Any Integer

Once you know which primes are sums of two squares, products take care of themselves, because of an identity recorded by Diophantus and generalized by Brahmagupta (expand both sides to check):

$$
(a^2 + b^2)(c^2 + d^2) = (ac - bd)^2 + (ad + bc)^2.
$$

For example $5 = 1^2 + 2^2$ and $13 = 2^2 + 3^2$ give $65 = (2 - 6)^2 + (3 + 4)^2 = 4^2 + 7^2$. A prime $q \equiv 3 \pmod 4$ can still appear, but only to an even power, as in $9 \cdot 2 = 3^2 + 3^2$.

**Theorem (two-square theorem):** An integer $n \ge 1$ is a sum of two squares if and only if every prime $q \equiv 3 \pmod 4$ occurs in the prime factorization of $n$ with an **even** exponent.

Counting the representations, with signs and order, shows the theorem at work. Each way of writing $n = x^2 + y^2$ is a lattice point on the circle of radius $\sqrt n$:

![Left: circles x squared plus y squared equal 5, 25 and 65 with their 8, 12 and 16 lattice points. Right: a bar chart of the number of lattice points for each n up to 50, with crosses at the n that have none](/courses/number-theory/two-squares-circles.svg)

The values with no lattice points, $3, 6, 7, 11, 12, 14, 15, 19, 21, \ldots$, are exactly the $n$ with a prime $\equiv 3 \pmod 4$ to an odd power; $21 = 3 \cdot 7$ has two such primes, and $12 = 2^2 \cdot 3$ has one.

### Lagrange's Four-Square Theorem

While not every number is the sum of two or even three squares (e.g., 7 requires four), Joseph-Louis Lagrange proved in 1770 that four squares are always enough!

**Theorem (Lagrange, 1770):** Every positive integer $n$ can be expressed as the sum of four integer squares: $n = a^2 + b^2 + c^2 + d^2$.

The proof relies on Euler's four-square identity (analogous to Brahmagupta's identity), which shows that the product of two sums of four squares is again a sum of four squares. Because of this identity, it suffices to prove the theorem for prime numbers.

The proof for primes proceeds by showing that for any prime $p$, there exist $a, b$ such that $a^2 + b^2 + 1^2 + 0^2 \equiv 0 \pmod p$. From there, an elegant infinite descent argument (similar to Fermat's technique) allows us to shrink the multiple of $p$ until we achieve exactly $p = x^2 + y^2 + z^2 + w^2$.
