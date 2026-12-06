### 1. Generating Continued Fractions

Decimal digits approximate a number by fractions with denominators $10, 100, 1000, \ldots$, which have nothing to do with the number itself. A continued fraction instead peels off the integer part, inverts what is left, and repeats, so each step records something intrinsic to $x$.

**Definition (continued fraction expansion):** Given a real number $x$, set $x_0 = x$ and for $n = 0, 1, 2, \ldots$:

1. $a_n = \lfloor x_n \rfloor$, the integer part (the largest integer $\le x_n$);
2. if $x_n = a_n$, stop; otherwise set $x_{n+1} = \dfrac{1}{x_n - a_n}$, which is $> 1$.

The integers $a_0; a_1, a_2, \ldots$ are the **partial quotients**, and $x = [a_0; a_1, a_2, \ldots]$.

For example $\sqrt 2 = 1.41421\ldots$ gives $a_0 = 1$ and $x_1 = 1/(\sqrt2 - 1) = \sqrt 2 + 1 = 2.414\ldots$, so $a_1 = 2$ and $x_2 = 1/(\sqrt 2 + 1 - 2) = \sqrt 2 + 1$ again. The process repeats forever: $\sqrt 2 = [1; 2, 2, 2, \ldots]$.

For a rational $x = a/b$ every $x_n$ is a ratio of two consecutive remainders in the Euclidean algorithm on $a$ and $b$, and the $a_n$ are exactly its quotients; for instance $\frac{45}{16} = [2; 1, 4, 3]$ because $45 = 2 \cdot 16 + 13$, $16 = 1 \cdot 13 + 3$, $13 = 4 \cdot 3 + 1$, $3 = 3 \cdot 1$. So rationals have finite expansions and irrationals infinite ones.

### 2. Convergents

Cutting the expansion off after $a_k$ gives a fraction that approximates $x$.

**Definition (convergent):** The $k$-th **convergent** of $x$ is $C_k = [a_0; a_1, \ldots, a_k] = \dfrac{p_k}{q_k}$, written in lowest terms.

Evaluating the nested fraction from the inside out at every $k$ would be slow. Instead, the numerators and denominators satisfy a two-term recurrence. Start with
$$
p_{-2} = 0, \quad p_{-1} = 1, \qquad q_{-2} = 1, \quad q_{-1} = 0,
$$
and for $k \ge 0$,
$$
p_k = a_k p_{k-1} + p_{k-2}, \qquad q_k = a_k q_{k-1} + q_{k-2}.
$$
(The negative-index values are bookkeeping that make the first two steps come out as $p_0/q_0 = a_0/1$ and $p_1/q_1 = (a_0 a_1 + 1)/a_1$.) For $\sqrt 2$ every $a_k$ is $2$ after the first, so $p_k = 2p_{k-1} + p_{k-2}$ and the convergents are $\frac11, \frac32, \frac75, \frac{17}{12}, \frac{41}{29}, \frac{99}{70}, \ldots$

### 3. Fundamental Identity of Convergents

Consecutive convergents are always very close to each other, and the recurrence tells you exactly how close.

**Theorem (determinant identity):** For every $n \ge 0$,
$$
p_n q_{n-1} - p_{n-1} q_n = (-1)^{n-1}.
$$

Check it on $\frac75$ and $\frac32$: $7 \cdot 2 - 3 \cdot 5 = -1 = (-1)^{1}$. The proof is a one-line induction; substitute the recurrence into the left side for $n = k + 1$ and watch the $a_{k+1}$ terms cancel.

> **Proof (determinant identity):** For $n = 0$: $p_0 q_{-1} - p_{-1} q_0 = a_0 \cdot 0 - 1 \cdot 1 = -1 = (-1)^{-1}$. If the identity holds for $n = k$, then
>
> $$
> \begin{aligned}
> p_{k+1} q_k - p_k q_{k+1} &= (a_{k+1} p_k + p_{k-1}) q_k - p_k (a_{k+1} q_k + q_{k-1}) \\
> &= p_{k-1} q_k - p_k q_{k-1} = -(-1)^{k-1} = (-1)^k. \qquad \blacksquare
> \end{aligned}
> $$

Two consequences follow immediately. First, any common divisor of $p_n$ and $q_n$ divides $\pm 1$, so the recurrence always produces fractions in lowest terms. Second, dividing by $q_n q_{n-1}$,
$$
\frac{p_n}{q_n} - \frac{p_{n-1}}{q_{n-1}} = \frac{(-1)^{n-1}}{q_n q_{n-1}},
$$
so successive convergents step in alternating directions by amounts that shrink like $1/q^2$. For an irrational $x$ they close in from both sides,
$$
C_0 < C_2 < C_4 < \cdots < x < \cdots < C_5 < C_3 < C_1,
$$
as the left half of the figure shows for $\sqrt 2$:

![Left: the convergents 1/1, 3/2, 7/5, 17/12, 41/29, 99/70 of the square root of 2 plotted against k, alternating below and above the dashed line at root 2. Right: on log-log axes, the error of the best fraction with each denominator up to 80, with the convergents as the record holders lying below the line 1 over q squared](/courses/number-theory/continued-fractions.svg)

### 4. Best Rational Approximations

How good is a convergent? Since $x$ lies between $C_n$ and $C_{n+1}$,
$$
\left| x - \frac{p_n}{q_n} \right| \le \left| \frac{p_{n+1}}{q_{n+1}} - \frac{p_n}{q_n} \right| = \frac{1}{q_n q_{n+1}} < \frac{1}{q_n^2}.
$$
A fraction with denominator $q$ chosen naively is only guaranteed to be within $\frac{1}{2q}$ of $x$; a convergent is within $\frac{1}{q^2}$. For $\sqrt 2$, $\frac{99}{70} = 1.4142857\ldots$ is off by $7.2 \times 10^{-5}$, under $1/70^2 \approx 2.0 \times 10^{-4}$.

**Theorem (best approximation):** For $n \ge 1$, if $\frac{a}{b} \neq \frac{p_n}{q_n}$ is any fraction with $0 < b \le q_n$, then
$$
|q_n x - p_n| < |b x - a|.
$$
In words: no fraction with a denominator up to $q_n$ approximates $x$ as well as the convergent does, even after weighting the error by the denominator. The right half of the figure is this theorem as a picture. Every time the best possible error with denominator $\le q$ drops to a new record, the fraction that sets it is a convergent. This is why $\frac{22}{7}$ and $\frac{355}{113}$, convergents of $\pi = [3; 7, 15, 1, 292, \ldots]$, are such famous approximations: the large partial quotient $292$ means the next convergent's denominator is huge, so $\frac{355}{113}$ is unbeatable for a long stretch.

### 5. A Tree of All Fractions

The convergents are not the only good approximations; the fractions in between are the **intermediate fractions** (or semiconvergents). All of them sit on one path in the **Stern-Brocot tree**, introduced independently by the mathematician Moritz Stern (1858) and the clockmaker Achille Brocot (1861), who used it to design gear trains with prescribed ratios. Each node is the **mediant** $\frac{a + c}{b + d}$ of the two fractions $\frac ab < \frac cd$ that bracket it, starting from $\frac01$ and $\frac10$:

![The Stern-Brocot tree to depth four, from 1/1 down to 1/4, 2/5, 3/5, 3/4, 4/3, 5/3, 5/2, 4/1, with the path 1/1, 2/1, 3/2, 4/3 toward root 2 coloured and the convergents 1/1 and 3/2 highlighted](/courses/number-theory/stern-brocot.svg)

Every positive rational appears exactly once, in lowest terms. Searching for $x$ by going right when $x$ is larger and left when smaller traces a path, and the partial quotients count the runs: $\sqrt2 = [1; 2, 2, \ldots]$ goes right once, left twice, right twice, and so on, visiting $\frac11, \frac21, \frac32, \frac43, \frac75, \frac{10}{7}, \frac{17}{12}, \ldots$ The convergents $\frac11, \frac32, \frac75, \frac{17}{12}$ are the nodes one step before each turn; the others are intermediate fractions.

**Key idea:** a continued fraction is a compressed description of a binary search for $x$ among all fractions. That is why its truncations are the best approximations for their size, and why Pell's equation (module 24) can be solved by reading off convergents of $\sqrt D$.
