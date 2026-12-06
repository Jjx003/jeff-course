# The Formal Definition of Divisibility

Everything in this course is built on one relation between integers, so it pays to pin it down exactly. In everyday language you say "$2$ divides $6$" because $6 \div 2 = 3$ leaves no remainder. Number theory avoids fractions altogether and defines divisibility using only multiplication of integers, which is what lets every later proof stay inside $\mathbb{Z}$ (the set of all integers $\ldots, -2, -1, 0, 1, 2, \ldots$).

**Definition (divisibility):** Let $a$ and $b$ be integers with $a \neq 0$. We say that **$a$ divides $b$**, written $a \mid b$, if there is an integer $k$ with $b = a \cdot k$. If no such integer exists, we write $a \nmid b$. Equivalent phrasings: $a$ is a *divisor* (or *factor*) of $b$, and $b$ is a *multiple* of $a$.

For example:
- $3 \mid 12$ because $12 = 3 \cdot 4$.
- $-5 \mid 30$ because $30 = (-5) \cdot (-6)$.
- $7 \mid 0$ because $0 = 7 \cdot 0$. Every nonzero integer divides $0$.
- $7 \nmid 16$ because $7 \cdot 2 = 14$ and $7 \cdot 3 = 21$ straddle $16$, so no integer $k$ gives $16 = 7k$.

**Pitfall:** $a \mid b$ is a *statement* (true or false), not a number. Writing $3 \mid 12 = 4$ mixes it up with the fraction $12/3$. When you are unsure, translate $a \mid b$ back into its definition, "$b = ak$ for some integer $k$", and work with that equation.

### Fundamental Properties of Divisibility

From this single definition you can prove the two facts you will use most often. Each proof follows the same recipe: write every hypothesis as an equation $b = ak$, substitute, and factor until the conclusion has the form (divisor) $\times$ (integer).

**Theorem 1 (Transitivity):** For any integers $a, b, c$ with $a \neq 0$ and $b \neq 0$, if $a \mid b$ and $b \mid c$, then $a \mid c$.

Try it before opening the box: write $b$ and $c$ using two different integers $k_1, k_2$, then substitute.

> **Proof (transitivity):** Since $a \mid b$, there is an integer $k_1$ with $b = a k_1$. Since $b \mid c$, there is an integer $k_2$ with $c = b k_2$. Substituting the first equation into the second,
>
> $$
> c = (a k_1) k_2 = a (k_1 k_2).
> $$
>
> The product $k_1 k_2$ of two integers is an integer, so $c$ is $a$ times an integer, which is exactly $a \mid c$. $\blacksquare$

**Theorem 2 (Linear Combinations):** For any integers $a, b, c, x, y$ with $a \neq 0$, if $a \mid b$ and $a \mid c$, then $a \mid (bx + cy)$.

An expression $bx + cy$ with integer coefficients $x, y$ is called an **integer linear combination** of $b$ and $c$. The theorem says a common divisor of two numbers divides every such combination. Same recipe as before:

> **Proof (linear combinations):** Write $b = a k_1$ and $c = a k_2$. Then
>
> $$
> bx + cy = (a k_1)x + (a k_2)y = a(k_1 x + k_2 y).
> $$
>
> Integers are closed under addition and multiplication, so $k_1 x + k_2 y$ is an integer and $a \mid (bx + cy)$. $\blacksquare$

**Key idea:** Theorem 2 is the engine of the whole first half of the course. If $d$ divides $a$ and $b$, then $d$ also divides $a - b$, $a - qb$, and any other combination, which is exactly why the Euclidean algorithm (module 03) can replace a pair of numbers by a smaller pair without changing their common divisors.

## The Division Algorithm

When $a \nmid b$ you still want to say *how far* $b$ is from a multiple of $a$. That is the job of the Division Algorithm. Despite its name it is not a procedure but an existence-and-uniqueness theorem: it guarantees the quotient and remainder of school long division always exist and are unambiguous.

**Theorem (The Division Algorithm):** Let $a$ and $b$ be integers with $a > 0$. Then there exist unique integers $q$ (the **quotient**) and $r$ (the **remainder**) such that

$$
b = a \cdot q + r \quad \text{and} \quad 0 \leq r < a.
$$

**Example:** Let $b = 42$ and $a = 8$. Then $42 = 8 \cdot 5 + 2$, so $q = 5$ and $r = 2$, and $0 \leq 2 < 8$. For a negative $b$ the rule is the same: $-42 = 8 \cdot (-6) + 6$, so $q = -6$ and $r = 6$, not $q = -5$, $r = -2$, because the remainder must be non-negative.

Why should such a pair always exist, and why only one? The idea: look at all the non-negative numbers of the form $b - aq$ and take the smallest one. Try to see why it must be less than $a$ before reading on.

> **Proof (existence and uniqueness):** *Existence.* Let $S = \{\, b - a q : q \in \mathbb{Z},\ b - aq \ge 0 \,\}$. The set is non-empty: taking $q = -|b|$ gives $b + a|b| \ge b + |b| \ge 0$ because $a \ge 1$. By the **well-ordering principle** (every non-empty set of non-negative integers has a least element), $S$ has a smallest element $r = b - aq$. By construction $r \ge 0$. If $r \ge a$, then $r - a = b - a(q+1)$ would be a smaller element of $S$, a contradiction. So $0 \le r < a$.
>
> *Uniqueness.* Suppose $b = aq + r = aq' + r'$ with $0 \le r, r' < a$. Subtracting, $a(q - q') = r' - r$, so $a \mid (r' - r)$. But $-a < r' - r < a$, and the only multiple of $a$ strictly between $-a$ and $a$ is $0$. Hence $r = r'$, and then $q = q'$. $\blacksquare$

The Division Algorithm is the cornerstone of what follows. It gives base representations (binary, hexadecimal), it defines "remainder mod $m$" for modular arithmetic (module 08), and repeated division is the Euclidean algorithm (module 03).
