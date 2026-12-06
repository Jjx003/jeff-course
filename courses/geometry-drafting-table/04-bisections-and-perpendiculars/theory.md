# The one theorem behind all four

> **Theorem (perpendicular bisector):** a point is the same distance from A and from B **if and only if** it lies on the perpendicular bisector of AB.

Every task in this module is that theorem, used in a different direction.

| Task | What you know | What you get |
|---|---|---|
| Halve a segment | two equal circles give two equidistant points | the bisector, hence the midpoint *and* the perpendicular |
| Halve an angle | one circle makes the arms symmetric | the axis of that symmetry |
| Perpendicular at a point | one circle makes the point a midpoint | the bisector through it |
| Perpendicular from a point | one circle makes the point equidistant | the bisector, which must pass through it |

## Why the bisector is also the shortest route

Dropping a perpendicular is not just a way to make a right angle; it produces the *nearest* point on the line.

**Derivation.** Let $F$ be the foot of the perpendicular from $P$, and let $X$ be any other point on the line. Then $PFX$ has a right angle at $F$, so by Pythagoras $PX^2 = PF^2 + FX^2 > PF^2$ whenever $X \ne F$. So $PF$ is strictly the shortest. $\blacksquare$

This is why "perpendicular distance" and "distance to a line" mean the same thing, and why a plumb line finds the point directly below.

## Three centres you get for free

Run the bisection constructions on a triangle and interesting points fall out. Each is the meeting of three lines that had no obvious reason to meet at all.

- **Circumcentre** — the three *perpendicular bisectors of the sides* meet here. It is equidistant from all three vertices, so it is the centre of the circle through them. Practical use: you are given three points on a curve and need the centre of that curve.
- **Incentre** — the three *angle bisectors* meet here. It is equidistant from all three sides, so it is the centre of the circle tucked inside the triangle, touching all three.
- **Orthocentre** — the three *altitudes* (perpendiculars from each vertex to the opposite side) meet here.

> **Theorem (Euler line, 1765):** in any triangle, the orthocentre, the centroid, and the circumcentre are collinear, and the centroid sits exactly one third of the way from the circumcentre to the orthocentre.

There is no reason to expect that, and it is true of every triangle you will ever draw. Euler found it; it is one of the results that convinced people elementary geometry was not finished.

## Bisect, yes. Trisect, no.

You can halve any angle in four steps. You can halve the halves, and again, so you can cut any angle into $2$, $4$, $8$, $16$ equal parts.

You cannot cut an arbitrary angle into three, and this is not a gap in anyone's ingenuity.

**Why bisection is easy and trisection is impossible.** Constructible lengths are exactly those reachable from the given ones by $+$, $-$, $\times$, $\div$ and square roots (Wantzel, 1837). Bisecting an angle corresponds to taking a square root — half-angle formulas involve $\sqrt{(1+\cos\theta)/2}$ — which is inside the toolkit. Trisecting corresponds to solving a *cubic*: $\cos\theta = 4\cos^3(\theta/3) - 3\cos(\theta/3)$. For $\theta = 60°$ that cubic has no rational root, so its solutions have degree 3 over the rationals, and 3 is not a power of two.

Practical consequence for a draughtsman: if a layout needs thirds of an angle, do not hunt for a clever compass trick. Use a protractor, use a marked ruler (which *can* trisect — the restriction really is about the tools), or restructure the layout around something you can build.
