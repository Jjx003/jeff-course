# Dividing a circle

## What is reachable

By Gauss–Wantzel (track I), a regular $n$-gon is constructible exactly when $n$ is a power of two times a product of distinct Fermat primes (3, 5, 17, 257, 65537).

In practice, the constructions in this module get you:

| Start from | Construction | Divisions reached |
|---|---|---|
| radius stepped round the rim | free | 6 |
| every second point | [track I, module 11](/tracks/geometry-drafting-table/problems/polygons-in-a-circle) | 3 |
| two perpendicular diameters | [track I, module 11](/tracks/geometry-drafting-table/problems/polygons-in-a-circle) | 4 |
| arc bisection, repeatedly | [track I, module 11](/tracks/geometry-drafting-table/problems/polygons-in-a-circle) | doubles anything |
| the pentagon side | [track I, module 11](/tracks/geometry-drafting-table/problems/polygons-in-a-circle) | 5, 10 |
| combining 3 and 5 | Elements IV.16 | 15 |

So: 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 30, 32... and **never** 7, 9, 11, 13, 14, 18.

If a design needs seven-fold or nine-fold symmetry, plan for a protractor or a stepped approximation. Knowing this before you start saves an afternoon.

## Chord length and arc

A chord subtending angle $\theta$ at the centre of a circle of radius $r$ has length

$$c = 2r\sin(\theta/2).$$

| $\theta$ | $c/r$ |
|---:|---:|
| 36° | 0.618 (= $1/\varphi$) |
| 60° | **1.000** |
| 72° | 1.176 |
| 90° | 1.414 ($\sqrt2$) |
| 120° | 1.732 ($\sqrt3$) |

The $60°$ row is the hexagon fact. The $36°$ row is the decagon, and the appearance of $1/\varphi$ there is the same phenomenon as the pentagon's diagonal ratio — five-fold symmetry is built out of the golden ratio.

## Two theorems worth having

> **Theorem (Elements III.1, corollary):** the perpendicular bisector of a chord passes through the centre.

This gives you the standard method for **finding the centre of a circle you did not draw**: take any two chords, bisect both perpendicularly, and the crossing is the centre. Useful on a photograph, on an arc of a broken pot, or on a curve traced from a reference.

> **Theorem (Elements III.18):** the tangent at a point is perpendicular to the radius there.

*Why:* every point of the tangent except the point of contact lies outside the circle, so it is further than $r$ from the centre. The radius is therefore the shortest distance from the centre to the line, and the shortest distance from a point to a line is the perpendicular.

## Strapwork, and why tangency matters

Islamic and Celtic interlace are drawn as *bands* rather than lines — a pair of parallel curves with an over-under crossing pattern. For the band to read as continuous, every junction between an arc and a straight, or between two arcs, must be **tangential**.

Two curves meeting tangentially share a tangent line at the meeting point. If they do not, there is a visible corner, and a band with a corner in it reads as broken rather than woven.

This is the same continuity requirement that [module 7](/tracks/geometry-form-and-pattern/problems/curves-you-already-use) calls $G^1$, and it is worth noticing that the craft tradition had it as a rule of practice centuries before anyone wrote down the derivative condition.

The two tangency constructions in this module are the two cases that come up. **The tangent from an outside point** is how you find where a straight can meet a circle at all — and, away from ornament entirely, it is how the silhouette of a round form is determined. **The circle tangent to a line at a named point** is how you turn a straight into a curve at a place you have chosen, which is the arch, the fillet, and the corner of a band.

## Square roots with a compass

The third construction in this module is the odd one out, and it is the most powerful thing in the track.

> **Theorem (Elements VI.13):** if $H$ is on the semicircle over $AB$ and $J$ is the foot of the perpendicular from $H$, then $JH^2 = AJ \times JB$.

$JH$ is the **mean proportional** between $AJ$ and $JB$: the middle term of a three-term progression $AJ : JH : JB$ in which both ratios are equal.

Set $JB = 1$ and the construction returns $\sqrt{AJ}$. That is a square root, drawn. The two tools cannot add, multiply or divide numbers *as numbers*, but given a unit length they can do all four operations and extraction of square roots as lengths — which is the whole content of the constructibility result quoted at the top of this page. Degree-two problems are reachable because this figure exists; degree-three ones (the heptagon, doubling the cube, trisecting a general angle) are not.

### Root rectangles

Chain it and you get the **root rectangles**, which is the working half of Jay Hambidge's dynamic symmetry.

| Rectangle | Short : long | How |
|---|---|---|
| square | $1 : 1$ | — |
| root-two | $1 : 1.414$ | swing the square's diagonal down to the baseline |
| root-three | $1 : 1.732$ | swing the root-two rectangle's diagonal down |
| root-four | $1 : 2$ | two squares |
| root-five | $1 : 2.236$ | swing the root-four diagonal down; also two golden rectangles back to back |

![Root rectangles built by swinging each diagonal down to the baseline, beside the measured aspect ratios of A4, 35mm, 4:3, 16:9 and the square.](/courses/geometry-drafting-table/02-root-rectangles.svg)

Each is the previous one's diagonal laid flat, because the diagonal of a $1 \times \sqrt{n}$ rectangle is $\sqrt{n+1}$ by Pythagoras. The useful property is that a root rectangle subdivides into copies of itself in a way a general rectangle does not — a root-two sheet halved across is another root-two sheet, which is why A4 exists.

Hambidge's *constructions* are sound and his *history* is not: he claimed the Greeks designed vases on this system and the evidence does not carry it. [Module 9](/tracks/geometry-form-and-pattern/problems/the-golden-ratio-measured) has the general test to apply to claims of that shape. Use the tool, discount the provenance.

## Girih: the system approach

The five girih tiles, all with edges of equal length and all angles multiples of $36°$:

| Tile | Angles |
|---|---|
| regular decagon | ten of 144° |
| regular pentagon | five of 108° |
| elongated hexagon | 72°, 144°, 144°, 72°, 144°, 144° |
| bowtie | 72°, 72°, 216°, 72°, 72°, 216° |
| rhombus | 72°, 108°, 72°, 108° |

Because they share an edge length and their angles are all multiples of $36°$, they combine freely. Patterns built from them carry five- and ten-fold motifs that no periodic tiling can produce, and the strapwork drawn over the top hides the tiling entirely.

Each tile also carries prescribed line segments crossing its edges at fixed angles; when tiles are joined, those segments connect across the shared edges into the continuous strapwork. That is the mechanism, and it is why the finished patterns look nothing like the tiles underneath.

## Practical rosette layout

1. Circle, and mark the centre.
2. Step the radius round the rim: six points, free.
3. Bisect arcs as needed for 12 or 24.
4. Join points to make polygons, or use them as centres for further circles.
5. For petal motifs: circles of the *same* radius centred on each rim point. The lens shapes where they overlap are the petals.

Step 5 is the flower-of-life construction, and it is probably the most widely produced geometric motif in human history — because it is what a pair of dividers does most naturally.
