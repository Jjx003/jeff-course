# The arithmetic of inscribed polygons

## Side length from radius

A regular $n$-gon inscribed in a circle of radius $r$ has side

$$s = 2r \sin\!\left(\frac{180°}{n}\right).$$

| $n$ | $s / r$ | note |
|---:|---:|---|
| 3 | 1.7321 | $= \sqrt3$ |
| 4 | 1.4142 | $= \sqrt2$ |
| 5 | 1.1756 | $= \sqrt{(5-\sqrt5)/2}$ |
| 6 | **1.0000** | the side *is* the radius |
| 8 | 0.7654 | |
| 10 | 0.6180 | $= 1/\varphi$ |
| 12 | 0.5176 | |

Two rows are worth staring at. The hexagon's side equals the radius exactly, which is what makes it free. And the **decagon's** side is $1/\varphi$ times the radius — the golden section again, now as a length on a circle.

## Why the pentagon is the golden ratio

Everything about five-fold symmetry reduces to $\varphi$:

$$\cos 36° = \frac{\varphi}{2} = \frac{1+\sqrt5}{4}, \qquad \cos 72° = \frac{\varphi - 1}{2} = \frac{\sqrt5 - 1}{4}.$$

So the diagonal of a regular pentagon is $\varphi$ times its side (module 7), the decagon's side is $r/\varphi$, and the pentagram's nested pentagon is smaller by $\varphi^2$. All of these are the same fact in different clothes: **$\varphi$ is the number that five-fold rotational symmetry is built from**, in the same way that $\sqrt3$ belongs to six-fold and $\sqrt2$ to four-fold.

This is the honest, provable home of the golden ratio, and it is worth holding on to precisely because so many *other* claims about $\varphi$ are not provable.

## Compass-and-straightedge reach, restated

By Gauss–Wantzel, a regular $n$-gon is constructible exactly when

$$n = 2^k \cdot p_1 p_2 \cdots p_m$$

with the $p_i$ distinct Fermat primes ($3, 5, 17, 257, 65537$).

So from the three constructions in this module you can reach, by bisecting arcs:

- from the square: 8, 16, 32, …
- from the hexagon: 12, 24, 48, …
- from the pentagon: 10, 20, 40, …
- combining 3 and 5: the **15-gon** (Elements IV.16 — Euclid's last proposition of Book IV, and he clearly enjoyed it)

And you can never reach 7, 9, 11, 13, 14, 18, 19, 21, 22, 23, or 25.

## The 15-gon, since it is charming

Inscribe an equilateral triangle and a regular pentagon in the same circle, sharing one vertex. The triangle steps $1/3$ of the way round; the pentagon steps $1/5$. The gap between the triangle's first vertex and the pentagon's first vertex is

$$\frac{1}{3} - \frac{1}{5} = \frac{5 - 3}{15} = \frac{2}{15}$$

of the circle. Bisect that arc and you have $1/15$. Step it round and you have the pentadecagon.

The number-theoretic content is that $\gcd(3,5) = 1$, so some combination of thirds and fifths reaches fifteenths — which is Bézout's identity showing up in Book IV of the *Elements*, several centuries before anyone wrote it down as arithmetic.

## Approximating what you cannot construct

Sometimes you need a heptagon anyway. Options, in rough order of practicality:

1. **Protractor.** $360°/7 = 51.43°$. Honest, fast, accurate to whatever your protractor is.
2. **Step and correct.** Set the compass to a guess at the side, walk it round seven times, see how much you miss the start by, and adjust by a seventh of the error. Two or three rounds converges beautifully. This is what workshop practice actually does.
3. **A named approximation.** Dürer gives one in the *Underweysung* — he uses half the side of the inscribed equilateral triangle as the heptagon's side, which is out by about 0.2%. Invisible at any real scale, and geometrically a fudge; he does not tell you it is a fudge.

Option 2 is the one to internalise. It converges, it needs no tables, and it works for any $n$.
