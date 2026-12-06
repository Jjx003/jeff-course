## The Continued Fraction Connection

Solutions of $x^2 - Dy^2 = 1$ are hard to find by search: for $D = 61$ the smallest has a ten-digit $x$. The way in is to notice that a solution makes $\frac{x}{y}$ an extraordinarily good approximation to $\sqrt D$, and module 22 showed that the best approximations are convergents.

Suppose $x, y$ are positive integers with $x^2 - Dy^2 = 1$. Factor the left side:
$$
(x - y\sqrt{D})(x + y\sqrt{D}) = 1.
$$
Dividing by $y(x + y\sqrt{D})$,
$$
\frac{x}{y} - \sqrt{D} = \frac{1}{y(x + y\sqrt{D})}.
$$
The right side is positive, so $x > y\sqrt D$, and therefore $x + y\sqrt D > 2y\sqrt D$. Hence
$$
0 < \frac{x}{y} - \sqrt{D} < \frac{1}{2y^2\sqrt{D}} < \frac{1}{2y^2}.
$$

**Theorem (Legendre's criterion):** If $\alpha$ is irrational and $\left| \alpha - \frac{p}{q} \right| < \frac{1}{2q^2}$ for integers $p$ and $q > 0$, then $\frac{p}{q}$ is a convergent of $\alpha$.

Applied with $\alpha = \sqrt D$, every positive solution $(x, y)$ of Pell's equation appears among the convergents $\frac{p_k}{q_k}$ of $\sqrt D$. (Here $p_k, q_k$ are the convergent numerators and denominators of module 22; do not confuse $p_k$ with a prime.) So the search is over convergents only, and the next question is which ones.

## The Period of $\sqrt{D}$

**Theorem (Lagrange):** For a positive non-square integer $D$, the continued fraction of $\sqrt D$ is periodic of the form
$$
\sqrt{D} = [a_0; \overline{a_1, a_2, \ldots, a_{m-1}, 2a_0}],
$$
where $a_0 = \lfloor \sqrt D \rfloor$, the bar marks the block that repeats forever, $m$ is the **period length**, the period ends with $2a_0$, and $a_1, \ldots, a_{m-1}$ read the same backwards.

Examples: $\sqrt 2 = [1; \overline{2}]$ ($m = 1$), $\sqrt 3 = [1; \overline{1, 2}]$ ($m = 2$), $\sqrt 7 = [2; \overline{1, 1, 1, 4}]$ ($m = 4$).

The expansion comes from running the algorithm of module 22 exactly, in integers. Each **complete quotient** $x_k$ (the number whose integer part is $a_k$) can be written
$$
x_k = \frac{P_k + \sqrt D}{Q_k}
$$
with integers $P_k$ and $Q_k > 0$, starting from $P_0 = 0$, $Q_0 = 1$, and updated by
$$
P_{k+1} = a_k Q_k - P_k, \qquad Q_{k+1} = \frac{D - P_{k+1}^2}{Q_k}, \qquad a_{k+1} = \left\lfloor \frac{a_0 + P_{k+1}}{Q_{k+1}} \right\rfloor.
$$
These $Q_k$ are exactly the values of the Pell form at the convergents:
$$
p_k^2 - D q_k^2 = (-1)^{k+1} Q_{k+1}.
$$
The period ends precisely when $Q_{k+1} = 1$, which happens at $k = m-1, 2m-1, 3m-1, \ldots$, and there the right side is $\pm 1$.

For $D = 7$: the convergents are $\frac21, \frac31, \frac52, \frac83, \ldots$ and $p_k^2 - 7q_k^2$ runs $-3, 2, -3, 1$; the $1$ arrives at $k = 3 = m - 1$, giving $8^2 - 7 \cdot 3^2 = 64 - 63 = 1$.

### Finding the Fundamental Solution

**Definition (fundamental solution):** The **fundamental solution** $(x_1, y_1)$ is the solution of $x^2 - Dy^2 = 1$ in positive integers with the smallest $x$.

Reading off the sign $(-1)^{k+1}$ at the end of each period gives it directly:

1. **If $m$ is even**, at $k = m - 1$ the sign is $(-1)^m = +1$, so $(x_1, y_1) = (p_{m-1}, q_{m-1})$.
2. **If $m$ is odd**, at $k = m - 1$ the sign is $-1$: the first period solves the **negative Pell equation** $x^2 - Dy^2 = -1$. The sign flips back at the end of the second period, so $(x_1, y_1) = (p_{2m-1}, q_{2m-1})$.

For $D = 2$ ($m = 1$): $p_0^2 - 2q_0^2 = 1 - 2 = -1$ and $p_1^2 - 2 q_1^2 = 9 - 8 = 1$, so $(x_1, y_1) = (3, 2)$. The convergents of $\sqrt 2$ alternate between the two hyperbolas $x^2 - 2y^2 = \pm 1$, hugging their common asymptote $y = x/\sqrt 2$:

![Left: the hyperbolas x squared minus 2 y squared equal plus 1 and minus 1 with the convergents (1, 1), (3, 2), (7, 5) of root 2 sitting alternately on them. Right: the number of digits of the n-th solution grows in a straight line, slowly for D = 2 and steeply for D = 61](/courses/number-theory/pell-hyperbola.svg)

## Generating All Solutions

Once you have the fundamental solution, every other positive solution comes from powers of it.

**Theorem:** The positive solutions of $x^2 - Dy^2 = 1$ are exactly the pairs $(x_n, y_n)$, $n \ge 1$, defined by
$$
x_n + y_n\sqrt{D} = (x_1 + y_1\sqrt{D})^n.
$$

Why is each $(x_n, y_n)$ a solution? Use the conjugate $x - y\sqrt D$: if $x + y\sqrt D = \alpha^n$, then $x - y\sqrt D = \bar\alpha^n$ (replace $\sqrt D$ by $-\sqrt D$ throughout), so $x^2 - Dy^2 = (\alpha\bar\alpha)^n = 1^n = 1$. (That every solution arises this way takes a further argument with the size of $x + y\sqrt D$, omitted here.)

Matching rational and irrational parts gives explicit formulas. Squaring,
$$
(x_1 + y_1\sqrt{D})^2 = (x_1^2 + D y_1^2) + (2x_1 y_1)\sqrt{D},
$$
so $x_2 = x_1^2 + D y_1^2$ and $y_2 = 2x_1 y_1$. For $D = 2$: $(3 + 2\sqrt 2)^2 = 17 + 12\sqrt 2$, and $17^2 - 2 \cdot 12^2 = 289 - 288 = 1$.

**Key idea:** the solutions are the powers of one unit $x_1 + y_1\sqrt D$, so they grow geometrically: each one has about $\log_{10}(x_1 + y_1 \sqrt D)$ more digits than the last. That is the straight line in the right panel. It also explains why the smallest solution itself can be enormous: for $D = 61$ the period of $\sqrt{61}$ has length $11$, odd, so the answer waits until the end of the second period, at $x_1 = 1766319049$, $y_1 = 226153980$.
