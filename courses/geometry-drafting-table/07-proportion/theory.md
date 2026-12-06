# Book VI, and the numbers behind it

## The propositions that earn their keep

| Proposition | Statement | Where you use it |
|---|---|---|
| VI.1 | Triangles of the same height are to one another as their bases | area reasoning, shearing a shape without changing its area |
| VI.2 | A parallel to one side cuts the other two proportionally | dividing a length; every perspective construction |
| VI.4 | Similar triangles have proportional sides | sight-size measuring, scaling a study |
| VI.9 | Cut off a prescribed fraction of a line | the thirds construction in the next module |
| VI.13 | Construct the mean proportional (geometric mean) of two lengths | square roots with a compass |
| VI.19 | Similar figures are as the **squares** of corresponding sides | area scaling, the inverse-square law |
| VI.30 | Cut a line in extreme and mean ratio | the golden section |
| VI.31 | Pythagoras, generalised to similar figures on the three sides | a nicer proof than I.47 |

## The geometric mean, and square roots with a compass

> **Theorem (VI.13):** the altitude to the hypotenuse of a right triangle is the geometric mean of the two segments it divides the hypotenuse into.

In symbols: if the foot of the altitude splits the hypotenuse into lengths $p$ and $q$, the altitude has length $h = \sqrt{pq}$.

This gives you square roots. Lay $p$ and $q$ end to end, draw the semicircle on the total length, erect a perpendicular at the join, and its height to the semicircle is $\sqrt{pq}$. Set $q = 1$ and you have constructed $\sqrt{p}$.

```geom
size 540 300
point A 12 20
point J 58 20
point B 96 20
seg A B
point Mid 54 20
circle sc Mid A
ghost sc
point Up 58 90
line v J Up
ghost v
meet H v sc 1
seg J H
seg A H
seg B H
right A H B
accent seg_JH
label J below
label H above
nolabel Up
nolabel Mid
hide Mid Up
caption The altitude JH is the geometric mean of AJ and JB: JH = sqrt(AJ x JB). Thales guarantees the angle at H is right.
```

The right angle at H is guaranteed by **Thales' theorem**: any angle inscribed in a semicircle is a right angle. That is Elements III.31, and it is the reason this construction works no matter where along $AB$ you put the join.

Practical use: you now have $\sqrt{2}$, $\sqrt{3}$, $\sqrt{5}$ as constructible lengths, which is exactly what the root rectangles of module 10 need.

## The golden section, defined

> **Definition (VI, def. 3):** a straight line is cut in **extreme and mean ratio** when the whole is to the greater part as the greater is to the lesser.

If the whole is $1$ and the greater part is $x$:

$$\frac{1}{x} = \frac{x}{1-x} \quad\Longrightarrow\quad x^2 + x - 1 = 0 \quad\Longrightarrow\quad x = \frac{\sqrt{5}-1}{2} \approx 0.6180.$$

The ratio of whole to greater part is $\varphi = \dfrac{1+\sqrt{5}}{2} \approx 1.6180$.

Note that $\varphi$ involves a single square root. By Wantzel's criterion that makes it constructible, which is why the next module can build it exactly in seven steps.

Two properties that make $\varphi$ genuinely special rather than merely famous:

- $\varphi^2 = \varphi + 1$. Squaring it is the same as adding one. No other positive number does this.
- $1/\varphi = \varphi - 1 = 0.6180\ldots$ Its reciprocal is itself minus one.

Those two identities are why $\varphi$ keeps turning up in anything self-similar — a shape that reproduces itself at a smaller scale needs a number that behaves like this under scaling.

## Where $\varphi$ actually lives

In the regular pentagon, the diagonal-to-side ratio is exactly $\varphi$. This is a theorem, provable in a few lines from similar triangles. The pentagram was a Pythagorean emblem, which is well attested; whether that had anything to do with this ratio is a guess people like to make.

![A regular pentagon with all five diagonals drawn, forming a pentagram. One side is highlighted. Printed beside it: diagonal divided by side equals 1.618034, and phi equals 1.618034.](/courses/geometry-drafting-table/04-pentagon-phi.svg)

**Derivation.** Write $s$ for the side and $d$ for the diagonal of a regular pentagon $ABCDE$, and let $P$ be the point where the diagonals $AC$ and $BD$ cross.

Every interior angle is $108°$. Triangle $ABC$ has $AB = BC = s$ and apex $108°$ at $B$, so its base angles are $36°$: in particular $\angle BAC = 36°$. The same argument in triangle $BCD$ gives $\angle CBD = 36°$, so $\angle ABD = 108° - 36° = 72°$.

*First triangle.* In $ABP$ the angles are $36°$ at $A$, $72°$ at $B$, and therefore $72°$ at $P$. Two equal angles, so it is isosceles the other way up: $AP = AB = s$. Hence $PC = d - s$.

*Second triangle.* In $BPC$ the angles are $36°$ at $B$, $36°$ at $C$, and $108°$ at $P$ — the same three angles as $ABC$, so the two **are** similar. Matching apex to apex, the legs of $ABC$ are $AB = BC = s$ on base $AC = d$; the legs of $BPC$ are $BP = PC = d - s$ on base $BC = s$. Legs to base:

$$\frac{s}{d} = \frac{d-s}{s}.$$

That is the extreme-and-mean-ratio equation, so $d/s = \varphi$. $\blacksquare$

Everything else you may have heard about $\varphi$ — in the Parthenon, in the Mona Lisa, in the nautilus — is a separate question, and track III measures several of those claims rather than repeating them.

## Fibonacci, briefly and accurately

The Fibonacci sequence $1, 1, 2, 3, 5, 8, 13, 21, \ldots$ has ratios of consecutive terms converging to $\varphi$:

$$\frac{1}{1} = 1,\quad \frac{2}{1} = 2,\quad \frac{3}{2} = 1.5,\quad \frac{5}{3} = 1.667,\quad \frac{8}{5} = 1.6,\quad \frac{13}{8} = 1.625,\quad \frac{21}{13} = 1.6154,\ \ldots$$

This is a real and provable fact, and it is useful: it means $3:5$ and $5:8$ are good rational approximations to the golden section, which is handy when you are dividing a canvas by counting rather than constructing. The $5:8$ mark lands $0.7\%$ of the line's length away from the true golden cut — that is the figure this course quotes throughout, and it is the one that matters at an easel. (As a relative error in the *ratio* the same approximation is $1.1\%$; both numbers are correct and they measure different things.)

What it does not establish is that $\varphi$ is aesthetically privileged. Leonardo of Pisa introduced the sequence in the *Liber Abaci* (1202) as a toy problem about breeding rabbits; the connection to $\varphi$ was noticed later, and the connection to art later still, largely in the nineteenth century.
