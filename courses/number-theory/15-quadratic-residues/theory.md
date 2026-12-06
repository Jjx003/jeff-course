# The Theory of Quadratic Residues

Linear congruences $ax \equiv b \pmod p$ are completely solved by inverses. The next question up is the quadratic one: given $a$, is there an $x$ with $x^2 \equiv a \pmod p$? It matters in practice (square roots mod $p$ appear in elliptic-curve cryptography and in primality tests) and in theory (it leads straight to quadratic reciprocity in module 17). This module develops the vocabulary and a fast test.

Throughout, $p$ is an **odd** prime. (Modulo 2 every residue is a square, so nothing interesting happens.)

**Definition (quadratic residue):** Let $p \nmid a$. Then $a$ is a **quadratic residue** modulo $p$ if $x^2 \equiv a \pmod p$ has a solution, and a **quadratic nonresidue** if it has none. Multiples of $p$ are counted as neither.

For $p = 7$, square $1$ through $6$:

$$
1^2 \equiv 1,\quad 2^2 \equiv 4,\quad 3^2 = 9 \equiv 2,\quad 4^2 = 16 \equiv 2,\quad 5^2 = 25 \equiv 4,\quad 6^2 = 36 \equiv 1 \pmod 7.
$$

The residues are $\{1, 2, 4\}$ and the nonresidues $\{3, 5, 6\}$: exactly half each. That is true for every odd prime. Since $x^2 \equiv (p - x)^2$, the squares of $1, \ldots, \frac{p-1}{2}$ already give every residue, and these are distinct: if $x^2 \equiv y^2$ then $p \mid (x - y)(x + y)$, so $x \equiv \pm y$, impossible for two different numbers in $1, \ldots, \frac{p-1}{2}$. So there are exactly $\frac{p-1}{2}$ residues and $\frac{p-1}{2}$ nonresidues.

Which residues they are looks irregular, but there is structure in it. Here is every odd prime up to 47:

![A grid with one row per odd prime p from 3 to 47 and one cell per a from 1 to p minus 1, blue where a is a quadratic residue mod p and orange where it is not; rows for primes congruent to 1 mod 4 are mirror-symmetric](/courses/number-theory/quadratic-residues.svg)

Every row is half blue. The rows for $p \equiv 1 \pmod 4$ read the same from both ends, so $a$ and $p - a \equiv -a$ always have the same status; for $p \equiv 3 \pmod 4$ the colours swap under the mirror. You will be able to explain that symmetry by the end of this page.

## The Legendre Symbol

Legendre introduced a compact notation for "is $a$ a square mod $p$", in his 1798 *Essai sur la théorie des nombres*.

**Definition (Legendre symbol):** For an odd prime $p$ and an integer $a$,
$$
\left(\frac{a}{p}\right) = \begin{cases}
\phantom{-}1 & \text{if } a \text{ is a quadratic residue mod } p, \\
-1 & \text{if } a \text{ is a quadratic nonresidue mod } p, \\
\phantom{-}0 & \text{if } p \mid a.
\end{cases}
$$
It is read "$a$ on $p$"; despite the look, it is not a fraction.

Since $x^2 \equiv a$ has $1 + \left(\frac{a}{p}\right)$ solutions modulo $p$ (two for a residue, none for a nonresidue, one for $a \equiv 0$), the symbol counts square roots. Its key property is that it is **completely multiplicative**:
$$
\left(\frac{ab}{p}\right) = \left(\frac{a}{p}\right)\left(\frac{b}{p}\right).
$$
So residue $\times$ residue is a residue, residue $\times$ nonresidue is a nonresidue, and, less obviously, nonresidue $\times$ nonresidue is a residue. (Check with $p = 7$: $3 \cdot 5 = 15 \equiv 1$.) Multiplicativity follows from Euler's criterion below.

## Euler's Criterion

Testing $a$ by squaring all of $1, \ldots, \frac{p-1}{2}$ takes about $p/2$ multiplications, which is useless for a 300-digit $p$. Euler found a test that takes one modular exponentiation.

**Theorem (Euler's criterion):** Let $p$ be an odd prime and $p \nmid a$. Then
$$
\left(\frac{a}{p}\right) \equiv a^{\frac{p-1}{2}} \pmod p.
$$

The proof uses one more classical fact.

**Theorem (Wilson's theorem):** For a prime $p$, $(p-1)! \equiv -1 \pmod p$.

Hint for trying it: pair each number in $1, \ldots, p-1$ with its inverse. Which numbers are their own inverse?

> **Proof (Wilson's theorem):** For $p = 2$ it reads $1 \equiv -1 \pmod 2$, true. For odd $p$, each $i$ in $1, \ldots, p-1$ has a unique inverse $i^{-1}$ in the same range. An element is its own inverse when $i^2 \equiv 1$, i.e. $p \mid (i-1)(i+1)$, i.e. $i = 1$ or $i = p - 1$. The other $p - 3$ numbers split into pairs $\{i, i^{-1}\}$ whose products are $1$. So $(p-1)! \equiv 1 \cdot (p - 1) \cdot 1 \equiv -1 \pmod p$. $\blacksquare$

Now Euler's criterion. First, $a^{\frac{p-1}{2}}$ is always $\pm 1$: its square is $a^{p-1} \equiv 1$ by Fermat (module 13), and the only square roots of $1$ mod $p$ are $\pm 1$. The work is showing *which* sign goes with which case. For residues Fermat does it; for nonresidues, use Wilson with a different pairing.

> **Proof (Euler's criterion):** *Residues.* If $a \equiv x^2$, then $a^{\frac{p-1}{2}} \equiv x^{p-1} \equiv 1 \pmod p$ by Fermat's little theorem.
>
> *Nonresidues.* For each $i$ in $1, \ldots, p-1$, the congruence $ij \equiv a$ has exactly one solution $j = a\,i^{-1}$ in the same range. Since $a$ is not a square, $j \neq i$. So $1, \ldots, p - 1$ split into $\frac{p-1}{2}$ pairs $\{i, j\}$ with $ij \equiv a$. Multiplying all the pairs together,
>
> $$
> (p-1)! \equiv a^{\frac{p-1}{2}} \pmod p,
> $$
>
> and Wilson's theorem turns the left side into $-1$. $\blacksquare$

Multiplicativity now follows at once: $(ab)^{\frac{p-1}{2}} = a^{\frac{p-1}{2}} b^{\frac{p-1}{2}}$, and two numbers that are each $\pm 1$ and congruent mod an odd prime are equal.

**Key idea:** Euler's criterion turns "is $a$ a square mod $p$?" into a single fast exponentiation, about $2\log_2 p$ multiplications by repeated squaring. It also explains the mirror symmetry in the figure: $\left(\frac{-1}{p}\right) = (-1)^{\frac{p-1}{2}}$, which is $+1$ when $p \equiv 1 \pmod 4$ and $-1$ when $p \equiv 3 \pmod 4$, and $\left(\frac{-a}{p}\right) = \left(\frac{-1}{p}\right)\left(\frac{a}{p}\right)$.

## Example

Is $5$ a quadratic residue modulo $11$? Compute $5^{(11-1)/2} = 5^5 \bmod 11$ by repeated squaring:

$$
5^2 = 25 \equiv 3, \qquad 5^4 \equiv 3^2 = 9, \qquad 5^5 \equiv 9 \cdot 5 = 45 \equiv 1 \pmod{11}.
$$

So $\left(\frac{5}{11}\right) = 1$. Indeed $4^2 = 16 \equiv 5 \pmod{11}$.

**Pitfall:** Euler's criterion is a congruence, not an equation between integers. $5^5 = 3125$, not $1$; what equals $\pm 1$ is the remainder mod $p$. When the remainder comes out as $p - 1$ (here it would be $10$), read it as $-1$.
