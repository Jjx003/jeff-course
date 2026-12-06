# Formalizing the Chinese Remainder Theorem

The coin puzzle in the introduction asks for a number that satisfies three remainder conditions at once. Before proving anything, it helps to see why such a number should exist and be essentially unique. Take just the first two conditions, with moduli 3 and 5. Place each $x$ from $0$ to $14$ in a grid by its pair of remainders $(x \bmod 5,\ x \bmod 3)$:

![The numbers 0 to 14 placed in a 3 by 5 grid by their remainders mod 3 and mod 5; each step from x to x + 1 moves one cell diagonally with wrap-around, every cell is filled exactly once, and the cell for remainder 2 mod 3 and 3 mod 5 holds 8](/courses/number-theory/crt-grid.svg)

Every one of the $3 \times 5 = 15$ cells is hit exactly once. So for *any* choice of remainders mod 3 and mod 5 there is exactly one $x$ in $0, \ldots, 14$ with those remainders, and every other solution differs from it by a multiple of $15$. The Chinese Remainder Theorem says this always happens when the moduli share no common factor, and the proof below turns the picture into a formula.

## The Theorem Statement

Integers $m_1, \ldots, m_k$ are **pairwise coprime** if $\gcd(m_i, m_j) = 1$ for every pair $i \neq j$. (Pairwise matters: $6, 10, 15$ have no factor common to all three, but every pair shares one.)

**Theorem (Chinese Remainder Theorem):** Let $m_1, m_2, \ldots, m_k$ be pairwise coprime positive integers, let $a_1, \ldots, a_k$ be any integers, and let $M = m_1 m_2 \cdots m_k$. Then the system

$$
\begin{cases}
x \equiv a_1 \pmod{m_1} \\
x \equiv a_2 \pmod{m_2} \\
\quad \vdots \\
x \equiv a_k \pmod{m_k}
\end{cases}
$$

has a solution, and any two solutions are congruent modulo $M$.

## Constructive Proof

The proof builds the solution out of pieces that each "switch on" one congruence and stay silent in all the others.

**Step 1: partial products.** For each $i$, let $M_i = M / m_i$, the product of all moduli *except* $m_i$. Then $M_i$ is a multiple of every $m_j$ with $j \neq i$, so $M_i \equiv 0 \pmod{m_j}$. And $\gcd(M_i, m_i) = 1$, because $m_i$ shares no prime factor with any of the other moduli.

**Step 2: inverses.** Since $\gcd(M_i, m_i) = 1$, module 08 gives an inverse $y_i$ of $M_i$ modulo $m_i$:
$$
M_i y_i \equiv 1 \pmod{m_i}.
$$
The product $e_i = M_i y_i$ is therefore $\equiv 1 \pmod{m_i}$ and $\equiv 0 \pmod{m_j}$ for every $j \neq i$. It is the "switch" for congruence $i$.

**Step 3: combine.** Set
$$
x = a_1 e_1 + a_2 e_2 + \cdots + a_k e_k = \sum_{i=1}^k a_i M_i y_i.
$$
Reduce modulo any one $m_j$: every term with $i \neq j$ vanishes, and the $j$-th term is $a_j \cdot 1$. So $x \equiv a_j \pmod{m_j}$ for every $j$.

Now uniqueness. Suppose $x$ and $x'$ both solve the system. Show $M \mid (x - x')$ before opening the box; you will need the fact that pairwise coprime divisors of a number multiply to a divisor.

> **Proof (uniqueness mod $M$):** For each $i$, $x \equiv a_i \equiv x' \pmod{m_i}$, so $m_i \mid (x - x')$. Since $m_1 \mid (x - x')$, write $x - x' = m_1 t$. Then $m_2 \mid m_1 t$ with $\gcd(m_1, m_2) = 1$, so $m_2 \mid t$ (Euclid's Lemma in its gcd form, as in the cancellation proof of module 08) and $m_1 m_2 \mid (x - x')$. The product $m_1 m_2$ is coprime to $m_3$, so the same step gives $m_1 m_2 m_3 \mid (x - x')$, and so on up to $M$. $\blacksquare$

**Key idea:** CRT says that knowing $x \bmod M$ is *the same information* as knowing $x \bmod m_1, \ldots, x \bmod m_k$. You can split a problem modulo $M$ into independent problems modulo each $m_i$, solve each separately, and glue the answers back together. Hensel's Lemma (module 11) and fast RSA decryption both rely on this.

## Example: Sun Tzu's Problem

Solve
$$
x \equiv 2 \pmod{3}, \qquad x \equiv 3 \pmod{5}, \qquad x \equiv 2 \pmod{7}.
$$

Here $M = 3 \cdot 5 \cdot 7 = 105$.

- $M_1 = 105/3 = 35 \equiv 2 \pmod 3$. The inverse of $2$ mod $3$ is $2$ (since $2 \cdot 2 = 4 \equiv 1$), so $y_1 = 2$.
- $M_2 = 105/5 = 21 \equiv 1 \pmod 5$, so $y_2 = 1$.
- $M_3 = 105/7 = 15 \equiv 1 \pmod 7$, so $y_3 = 1$.

Then
$$
x = 2 \cdot 35 \cdot 2 + 3 \cdot 21 \cdot 1 + 2 \cdot 15 \cdot 1 = 140 + 63 + 30 = 233 \equiv 23 \pmod{105}.
$$

Check: $23 = 7 \cdot 3 + 2$, $23 = 4 \cdot 5 + 3$, $23 = 3 \cdot 7 + 2$. The bag holds $23$ coins, or $128$, or $233$, and so on.

You can also solve it by **successive substitution**, which is how people usually do it by hand and matches the grid picture: the first two conditions give $x \equiv 8 \pmod{15}$ (the highlighted cell), so $x$ is one of $8, 23, 38, 53, 68, 83, 98$ modulo $105$; of these only $23$ is $\equiv 2 \pmod 7$.

**Pitfall:** without coprimality, both halves of the theorem can fail. The system $x \equiv 1 \pmod 6$, $x \equiv 2 \pmod 9$ has *no* solution: the first congruence forces $x \equiv 1 \pmod 3$, the second $x \equiv 2 \pmod 3$. The system $x \equiv 2 \pmod 6$, $x \equiv 5 \pmod 9$ does have solutions ($x = 14$ works), but they repeat every $18$, not every $54$. In general, two congruences with moduli $m$ and $n$ are solvable exactly when the residues agree modulo $\gcd(m, n)$, and then the solution is unique modulo $\operatorname{lcm}(m, n)$ (the least common multiple), not modulo $mn$.
