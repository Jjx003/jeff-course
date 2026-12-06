# Quadratic Reciprocity and Gauss's Lemma

Euler's criterion decides whether $q$ is a square modulo $p$, but it gives no reason why the answer should be one thing or the other. Quadratic reciprocity is the surprising reason: for two odd primes, the question "is $q$ a square mod $p$?" has the same answer as "is $p$ a square mod $q$?", except for a sign you can read off from $p$ and $q$ modulo 4. Euler found the pattern numerically, Legendre stated it in the form below and gave a proof with gaps, and Gauss published the first complete proof in his *Disquisitiones Arithmeticae* (1801). He called it the *theorema aureum*, the golden theorem, and proved it in eight different ways over his life.

**Theorem (The Law of Quadratic Reciprocity):** Let $p$ and $q$ be distinct odd primes. Then

$$
\left(\frac{p}{q}\right) \left(\frac{q}{p}\right) = (-1)^{\frac{p-1}{2} \cdot \frac{q-1}{2}}.
$$

The exponent $\frac{p-1}{2} \cdot \frac{q-1}{2}$ is odd exactly when both factors are odd, that is, when $p \equiv q \equiv 3 \pmod 4$. So, in words:

$$
\left(\frac{p}{q}\right) = \begin{cases}
\phantom{-}\left(\frac{q}{p}\right) & \text{if } p \equiv 1 \pmod 4 \text{ or } q \equiv 1 \pmod 4, \\
-\left(\frac{q}{p}\right) & \text{if } p \equiv q \equiv 3 \pmod 4.
\end{cases}
$$

For example, $5 \equiv 1 \pmod 4$, so $\left(\frac{5}{11}\right) = \left(\frac{11}{5}\right) = \left(\frac{1}{5}\right) = 1$; and since $7 \equiv 11 \equiv 3 \pmod 4$, $\left(\frac{7}{11}\right) = -\left(\frac{11}{7}\right) = -\left(\frac{4}{7}\right) = -1$.

## The Supplements

The law relates two odd primes. To evaluate any Legendre symbol you also need the values at $-1$ and $2$, given by the two **supplementary laws**.

**Theorem (First Supplement):** For an odd prime $p$,
$$
\left(\frac{-1}{p}\right) = (-1)^{\frac{p-1}{2}} = \begin{cases} 1 & p \equiv 1 \pmod 4, \\ -1 & p \equiv 3 \pmod 4. \end{cases}
$$
This is just Euler's criterion with $a = -1$; you saw it in module 15 as the mirror symmetry of the residue chart.

**Theorem (Second Supplement):** For an odd prime $p$,
$$
\left(\frac{2}{p}\right) = (-1)^{\frac{p^2-1}{8}} = \begin{cases} 1 & p \equiv 1, 7 \pmod 8, \\ -1 & p \equiv 3, 5 \pmod 8. \end{cases}
$$
It follows from Gauss's lemma below (count how many of $2, 4, \ldots, p-1$ exceed $p/2$).

## Gauss's Lemma

Euler's criterion says $\left(\frac{a}{p}\right) \equiv a^{(p-1)/2}$. Gauss's lemma computes that power by bookkeeping signs, which turns the question into counting.

**Lemma (Gauss's lemma):** Let $p$ be an odd prime and $p \nmid a$. Reduce each of
$$
a, \ 2a, \ 3a, \ \ldots, \ \tfrac{p-1}{2}\,a
$$
modulo $p$ into the symmetric range $-\frac{p-1}{2}, \ldots, \frac{p-1}{2}$, and let $n$ be the number of results that are negative. Then $\left(\frac{a}{p}\right) = (-1)^n$.

**Example:** $p = 11$, $a = 7$. The multiples $7, 14, 21, 28, 35$ reduce into $-5, \ldots, 5$ as
$$
7 \equiv -4,\quad 14 \equiv 3,\quad 21 \equiv -1,\quad 28 \equiv -5,\quad 35 \equiv 2 \pmod{11}.
$$
Three are negative, so $\left(\frac{7}{11}\right) = (-1)^3 = -1$, matching the reciprocity calculation above.

Notice that the absolute values $4, 3, 1, 5, 2$ are $1, \ldots, 5$ in some order. That is the whole proof; try to complete it.

> **Proof (Gauss's lemma):** Write $h = \frac{p-1}{2}$ and let $ka \equiv \varepsilon_k m_k$ with $\varepsilon_k = \pm 1$ and $1 \le m_k \le h$. The $m_k$ are distinct: $m_j = m_k$ would mean $ja \equiv \pm ka$, so $p \mid (j \mp k)$, impossible for $1 \le j \ne k \le h$ (both $j - k$ and $j + k$ lie strictly between $-p$ and $p$ and are nonzero). So $m_1, \ldots, m_h$ is a rearrangement of $1, \ldots, h$. Multiplying all $h$ congruences,
>
> $$
> a^h \cdot h! \equiv (\varepsilon_1 \cdots \varepsilon_h) \cdot h! \pmod p.
> $$
>
> Cancel $h!$ (it is coprime to $p$): $a^h \equiv (-1)^n$. By Euler's criterion $a^h \equiv \left(\frac{a}{p}\right)$, and two signs that are congruent mod $p$ are equal. $\blacksquare$

## A Picture Proof of Reciprocity

Gauss's lemma turns a Legendre symbol into a parity count. Gotthold Eisenstein, simplifying Gauss's third proof, found that for two odd primes the two counts are counts of lattice points on either side of one diagonal.

**Step 1 (Eisenstein's form of the lemma).** For an odd $a$ with $p \nmid a$,
$$
\left(\frac{a}{p}\right) = (-1)^{S(a,p)}, \qquad S(a, p) = \sum_{k=1}^{(p-1)/2} \left\lfloor \frac{ka}{p} \right\rfloor,
$$
where $\lfloor y \rfloor$ is the floor (largest integer $\le y$). The sum $S(a,p)$ has the same parity as Gauss's count $n$.

> **Proof (parity of the floor sum):** Write $ka = p\lfloor ka/p \rfloor + r_k$ with $0 < r_k < p$. Sum over $k = 1, \ldots, h$ and reduce mod 2, where $p$ and $a$ are both odd ($\equiv 1$) and $-x \equiv x$:
>
> $$
> \sum_k k \;\equiv\; S(a, p) + \sum_k r_k \pmod 2.
> $$
>
> The remainders $r_k < p/2$ are the positive $m_k$; the $n$ remainders $r_k > p/2$ are $p - m_k \equiv 1 + m_k \pmod 2$. So $\sum_k r_k \equiv n + \sum_k m_k = n + \sum_k k \pmod 2$, because the $m_k$ are a rearrangement of $1, \ldots, h$. Cancelling $\sum k$ leaves $S(a, p) \equiv n \pmod 2$. $\blacksquare$

**Step 2 (count lattice points).** Take the rectangle $0 < x < \frac{p}{2}$, $0 < y < \frac{q}{2}$. It contains $\frac{p-1}{2} \cdot \frac{q-1}{2}$ points with integer coordinates, and none lies on the diagonal $y = \frac{q}{p}x$ (that would need $p \mid x$). In column $x = k$, the points below the diagonal are $y = 1, \ldots, \lfloor kq/p \rfloor$, so there are $S(q, p)$ points below. Counting rows instead, there are $S(p, q)$ points above. Here is $p = 11$, $q = 7$:

![Lattice points in the rectangle from 0 to 11/2 by 0 to 7/2, split by the diagonal y = 7x/11 into 7 blue points below and 8 orange points above, with each column count floor(7k/11) and each row count floor(11k/7) labelled](/courses/number-theory/gauss-lattice.svg)

So $S(q, p) + S(p, q) = \frac{p-1}{2} \cdot \frac{q-1}{2}$, and multiplying the two symbols from Step 1 gives
$$
\left(\frac{q}{p}\right)\left(\frac{p}{q}\right) = (-1)^{S(q,p) + S(p,q)} = (-1)^{\frac{p-1}{2} \cdot \frac{q-1}{2}}.
$$
That is the law. In the figure, $7$ points below and $8$ above give $\left(\frac{7}{11}\right) = -1$ and $\left(\frac{11}{7}\right) = +1$.

**Key idea:** reciprocity is a symmetry of a counting problem. The lattice points in a box are the same points whether you count them by columns or by rows; the diagonal splits the count into the two Legendre symbols.

## Putting It into Practice

With reciprocity and the supplements, evaluating a Legendre symbol is a game of factor, flip and reduce. Compute $\left(\frac{14}{43}\right)$:

1. Factor: $\left(\frac{14}{43}\right) = \left(\frac{2}{43}\right) \left(\frac{7}{43}\right)$.
2. $43 = 5 \cdot 8 + 3$, so $43 \equiv 3 \pmod 8$ and the second supplement gives $\left(\frac{2}{43}\right) = -1$.
3. $7 \equiv 43 \equiv 3 \pmod 4$, so flipping costs a sign: $\left(\frac{7}{43}\right) = -\left(\frac{43}{7}\right)$.
4. Reduce: $43 = 6 \cdot 7 + 1$, so $\left(\frac{43}{7}\right) = \left(\frac{1}{7}\right) = 1$, and $\left(\frac{7}{43}\right) = -1$.
5. Multiply: $\left(\frac{14}{43}\right) = (-1)(-1) = 1$.

So $14$ is a quadratic residue mod $43$. (Check: $10^2 = 100 = 2 \cdot 43 + 14$.)

**Pitfall:** the law needs both entries to be *distinct odd primes*. Before flipping $\left(\frac{a}{p}\right)$, reduce $a$ mod $p$ and factor it; flipping $\left(\frac{15}{43}\right)$ directly as if $15$ were prime does give the right value, but nothing on this page justifies it; that is exactly what the Jacobi symbol of module 18 adds.
