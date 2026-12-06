### The Discriminant

To decide which integers a form represents, you first need to know its overall shape: does it only take positive values, or both signs? One number decides that.

**Definition (discriminant):** The **discriminant** of $f(x, y) = ax^2 + bxy + cy^2$ is
$$
\Delta = b^2 - 4ac,
$$
the same expression as in the quadratic formula. (Completing the square, $4a f(x,y) = (2ax + by)^2 - \Delta y^2$, which is where it comes from.)

- If $\Delta < 0$, the form is **definite**: $4af = (2ax+by)^2 + |\Delta| y^2$ is a sum of squares, so $f$ never changes sign. If $a > 0$ it is **positive definite** (positive for every $(x,y) \neq (0,0)$); if $a < 0$, **negative definite**.
- If $\Delta > 0$ and is not a perfect square, the form is **indefinite**: it takes both positive and negative values, but never $0$ except at $(0, 0)$.

The level sets $f(x, y) = n$ show the difference. For a definite form they are ellipses, so only finitely many lattice points lie on each; for an indefinite form they are hyperbolas, and a value that is hit once is typically hit infinitely often (that is Pell's equation, module 24):

![Level curves of x squared plus xy plus y squared (nested ellipses, values 1, 3, 4, 7) and of x squared minus 2 y squared (hyperbolas, values minus 2, minus 1, 1, 2), with the lattice points lying on each curve marked](/courses/number-theory/quadratic-form.svg)

**Theorem:** The discriminant of an integral binary quadratic form is always congruent to $0$ or $1 \pmod 4$. This is because $b^2 \equiv 0$ or $1 \pmod 4$, and $4ac \equiv 0 \pmod 4$. Conversely, every integer $\Delta \equiv 0$ or $1 \pmod 4$ that is not a perfect square is the discriminant of some form: $x^2 - \frac{\Delta}{4} y^2$ when $\Delta \equiv 0$, and $x^2 + xy + \frac{1 - \Delta}{4} y^2$ when $\Delta \equiv 1 \pmod 4$.

### Equivalence of Forms

Two forms might look different but represent the exact same set of integers. For example, $x^2 + y^2$ and $(x+y)^2 + y^2 = x^2 + 2xy + 2y^2$ clearly represent the same values, just with a substitution of variables.

We formalize this using matrices. A form $ax^2 + bxy + cy^2$ can be written as:

$$
\begin{pmatrix} x & y \end{pmatrix}
\begin{pmatrix} a & b/2 \\ b/2 & c \end{pmatrix}
\begin{pmatrix} x \\ y \end{pmatrix}
$$

Two forms $f$ and $g$ are **equivalent** (written $f \sim g$) if there is an invertible integer matrix $M = \begin{pmatrix} \alpha & \beta \\ \gamma & \delta \end{pmatrix}$ with determinant $+1$ such that:

$$
\begin{pmatrix} x \\ y \end{pmatrix}
= M
\begin{pmatrix} X \\ Y \end{pmatrix}
$$

transforms $f(x,y)$ into $g(X,Y)$. A key property is that equivalent forms have the **same discriminant** and represent the **same set of integers**.

### Reduced Forms

To understand all forms of a given discriminant $\Delta < 0$, Gauss introduced the idea of a **reduced form**. A positive definite form $(a, b, c)$ is reduced if:

$$
|b| \le a \le c
$$

And if $|b| = a$ or $a = c$, then $b \ge 0$.

**Theorem (Gauss, reduction):** Every positive definite binary quadratic form is properly equivalent to exactly one reduced form. For a fixed discriminant $\Delta < 0$ there are only **finitely many** reduced forms, so there are only finitely many proper equivalence classes. Their number is the **class number** $h(\Delta)$.

Why finitely many? Try to bound $a$ using $|b| \le a \le c$ before opening the box.

> **Proof (finiteness):** For a reduced form, $b^2 \le a^2$ and $a \le c$, so $|\Delta| = 4ac - b^2 \ge 4a^2 - a^2 = 3a^2$. Hence $a \le \sqrt{|\Delta|/3}$, then $|b| \le a$, and $c = (b^2 - \Delta)/(4a)$ is determined by $a$ and $b$. Only finitely many triples survive. For $\Delta = -4$: $a \le 1.15$, so $a = 1$, $b \in \{0, 1\}$, and $b = 0$ is forced by parity ($b^2 \equiv \Delta \pmod 4$); the only reduced form is $x^2 + y^2$, and $h(-4) = 1$. $\blacksquare$

### Algorithm for Reduction

If we are given a positive definite form $(a, b, c)$, how do we find its equivalent reduced form? We repeatedly apply two operations (corresponding to matrix transformations) until the form is reduced:

1. **Translation:** If $|b| > a$, we can replace $x$ with $x + ky$ for some integer $k$ to shift $b$ into the range $(-a, a]$. Specifically, let $k$ be the integer closest to $-b / (2a)$. The new form $(a', b', c')$ is:

   $$
   a' = a,\quad b' = b + 2ak,\quad c' = ak^2 + bk + c
   $$
   
2. **Inversion:** If $a > c$, we swap $x$ and $y$, and negate one of them to keep the determinant $+1$ (e.g., $(x, y) \to (-y, x)$). The new form $(a', b', c')$ is:

   $$
   a' = c,\quad b' = -b,\quad c' = a
   $$

Because each inversion strictly decreases $a$, this process must terminate in a finite number of steps, yielding a reduced form in the same equivalence class.
