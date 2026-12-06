# Why the diagonals work

## What projection keeps

A perspective projection destroys a great deal:

| Quantity | Survives projection? |
|---|---|
| length | no |
| ratio of lengths on a line | no |
| midpoint | no |
| parallelism | no — parallels converge |
| angle | no |
| straightness of a line | **yes** |
| incidence — which things meet where | **yes** |
| cross-ratio of four collinear points | **yes** |

The right-hand column is short, and everything constructible in perspective is built out of it.

So the working method is: **state your scene fact as an incidence and it transfers for free.** "The diagonals of a rectangle cross at its centre" is an incidence statement, so it is true in the picture too. "The centre is halfway along the edge" is a metric statement, and it is false in the picture.

## The centre of a receding rectangle

In the scene, a rectangle's diagonals bisect each other, so they cross at its centre. In the picture, the images of those diagonals are straight lines (projection keeps straightness) and they cross at the image of the crossing (projection keeps incidence). One sentence, no calculation.

Notice what this buys: **you never need the viewing distance, the horizon height, or the vanishing point** to find the centre of a receding rectangle. The construction is free of all three, which is why it works on a photograph of a building whose geometry you know nothing about.

## Doubling, in scene coordinates

Take the wall with depth $d$ running away and height $h$ up:

$$N_1 = (0,0),\quad N_2 = (0,1),\quad F_1 = (1,0),\quad F_2 = (1,1).$$

The midpoint of the far edge is $M = (1, \tfrac12)$. The line $N_1M$ is $h = d/2$, which reaches $h = 1$ at $d = 2$.

So: **near bottom corner, through far-edge midpoint, continued to the top edge, lands one full bay beyond.** Repeat from the new far edge and you tile the whole street.

The far edge's midpoint is findable at all because that edge is **frontal** — parallel to the picture plane, so not foreshortened, so its picture-midpoint really is its midpoint. Bisect it with the ordinary track I construction.

**Pitfall:** this only works for frontal edges. Bisecting a receding edge with two equal circles gives the picture-midpoint, which is a different point from the scene-midpoint and will put your post in the wrong place.

## Cross-ratio, just enough of it

Four points on a line, at parameters $a, b, c, d$:

$$(A,B;C,D) = \frac{(c-a)(d-b)}{(c-b)(d-a)}.$$

Projection changes $a$, $b$, $c$ and $d$ but leaves this combination alone. [Module 13](/tracks/geometry-picture-plane/problems/the-invariant) proves it. Here is what it buys.

Along a receding edge, let the vanishing point stand in for the point at infinity. Then:

- Points at scene depths $0,\ \tfrac12,\ 1,\ \infty$ have cross-ratio $2$. That is *halfway*.
- Points at scene depths $0,\ 1,\ 2,\ \infty$ also have cross-ratio $2$. That is *one bay further*.

Both are the same statement seen from opposite ends, which is why both tasks in this module check the same number — and why the grader can confirm a scene measurement from the picture alone.

## The compression, quantified

How much further along is the true centre than the flat middle? It depends on how steeply the plane recedes.

Normalise so the vanishing point sits at picture parameter $u = 1$ and the near edge at $u = 0$. A point at scene depth $t$ then images at

$$u(t) = \frac{t}{t + k}$$

for a constant $k$ fixed by the geometry — small $k$ means violent foreshortening, large $k$ means a gentle one.

With the far edge at depth $L$, the scene midpoint $t = L/2$ images at $u(L/2)$, while the flat middle of the drawn edge sits at $\tfrac12\big(u(0) + u(L)\big)$. The first is always the larger of the two, so **the true centre always sits further from you than the flat middle**, and the gap grows as $k$ shrinks.

For a strongly foreshortened plane the true centre can land at 60-65% of the drawn width. That is a large, visible error to commit by eye, and it is the reason this construction exists rather than a rule of thumb.

## Where else the same construction turns up

- **A rectangular panel in a turned object.** Its projected centre follows from its diagonals. A curved face does not satisfy this planar model; locate eyes by observation and anatomy instead.
- **The far leg of a table.** Same construction, run on the tabletop.
- **Windows in a receding facade.** Repeat the bay.
- **Reflections in a floor.** The reflection is a second projection sharing the same vanishing point, and its depths repeat the same intervals mirrored.

One construction, four jobs. That ratio is typical of this track.
