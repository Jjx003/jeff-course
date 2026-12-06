# The orthographic net

## What orthographic projection is

Rays parallel, all square to the sheet. The image of a point is its shadow cast
by a light infinitely far away. Two consequences run through everything below:

1. **Parallel stays parallel, and ratios along a line are preserved.** There is
   no vanishing point, and no foreshortening that depends on distance.
2. **Anything lying in a plane parallel to the sheet is drawn at true size.**
   Anything tilted out of that plane is shortened, by a factor that depends only
   on the tilt.

This is not how a camera sees, and it is not what you want for a room interior
— that is [track II](/tracks/geometry-picture-plane/problems/the-pavement)'s
job. It *is* what you want for a head, a hand or a machine part: a compact
object, seen from far enough away that the perspective convergence across it is
small, which you want to **construct** rather than observe.

## The two numbers

Take a ball of radius $R$ with an axis through it — the crown-to-chin axis of a
head. Write the axis as a unit vector $\mathbf{a}$, with the sheet as the $xy$
plane and $z$ pointing at you, so projection just drops $z$.

Everything you draw is decided by **two numbers**:

| quantity | what it is | what it means |
|---|---|---|
| the axis's **direction on the page** | the direction of $(a_x, a_y)$ | where the crown points |
| the **squash** $k = \lvert a_z \rvert$ | a number in $[0, 1]$ | how far the axis leans toward you |

![Three orientations of the same ball; each is fixed by the direction its axis takes on the page and by k, the equator ellipse's height over its width.](/courses/geometry-form-and-pattern/ortho-net-1.svg)

$k = 0$ is the axis lying flat in the sheet — a face looking straight at you, or
straight to the side. $k = 1$ is the axis pointing at you: the top of the head,
seen from directly above.

If you set the pose as a **turn** $t$ about the vertical, followed by a **nod**
$n$ about the turned side-to-side axis, then

$$k = \sin n \cos t, \qquad \text{lean from vertical} = \arctan\frac{\sin n \sin t}{\cos n}.$$

Both numbers move when either setting moves. That is worth knowing precisely,
because it is what intuition gets wrong: **a nod on top of a large turn opens
the rings less than the same nod with no turn, and it tips the axis sideways on
the page.** At a turn of $64°$, a $12°$ nod gives $k = 0.09$; with no turn the
same nod gives $k = 0.21$, more than twice as open.

You never compute either number in practice. You read them off two views.

### The order you can construct is not the order a head moves, and it does not matter

A person turns about the spine and *then* nods about their own ear-to-ear axis,
which has turned with them. A draughtsman can only rotate one view at a time: a
nod is a rotation of the side view about a picture-horizontal axis, a turn is a
rotation of the plan about the vertical. Those look like different motions.

They compose to the same thing. With $R_y$ the turn and $R_x$ the nod,

$$R_y(t)\,R_x(n) = \bigl(R_y(t)\,R_x(n)\,R_y(t)^{-1}\bigr)\,R_y(t),$$

and the bracket is exactly "nod about the *turned* side-to-side axis". So
**nod first in the side view, then turn in the plan**, and you land on the pose
a real head would reach by turning and then nodding. Both routes give
$\mathbf{a} = (\sin n \sin t,\ \cos n,\ \sin n \cos t)$, hence the two formulas
above.

## The latitude family

A latitude ring at height $h$ along the axis is a circle of radius
$r = \sqrt{R^2 - h^2}$, lying in a plane square to the axis. Its image is an
ellipse with

- **centre** on the projected axis, at distance $h\sqrt{1-k^2}$ from the
  projected centre;
- **semi-major axis** $r$, square to the projected axis;
- **semi-minor axis** $rk$, along the projected axis.

![Four steps that build one latitude ring: the station on the axis, its centre, the major axis square to the axis, the minor axis shrunk by k.](/courses/geometry-form-and-pattern/ortho-net-2.svg)

Read that list again and notice what is *not* in it. The station $h$ appears
only in the centre and in $r$. The **direction** of the major axis and the
**ratio** of the two axes are the same for every ring in the net. Computed over
four orientations, the spread across five rings is $10^{-16}$ — machine zero.

> **Establish the shape of one ring, and every other ring in the net is that
> same shape, scaled and slid along the axis.**

That is why a net with thirty curves in it takes about as long to draw as a net
with three.

Two corollaries that matter at the drawing board.

**Equal stations stay equal.** The centre sits at $h\sqrt{1-k^2}$, which is
*linear* in $h$. So brow, eye line, nose base and chin keep their spacing: the
set is compressed by one factor and nothing inside it redistributes. Under
perspective that is false. Under orthography it is exactly true.

**The equator is the only ring whose ellipse touches the outline.** Every other
ring is strictly inside the silhouette, tangent to it at two points. If you have
drawn a latitude that runs off the edge, the station is wrong.

## The meridian family

Meridians are the other half of the net — the curves running pole to pole, one
of which is the centre line of the face.

Each is a great circle through both poles, so each images as an ellipse with
semi-major axis exactly $R$, centred on the projected ball centre, **passing
through both projected poles**. Checked over nine meridians at two orientations:
semi-majors all $1.000000$, and every meridian meets both poles to $10^{-16}$.

![The full net of an ovoid at a turn of 34 degrees and a nod of 27, and the two facts that make it quick: latitudes share a shape, meridians share two points.](/courses/geometry-form-and-pattern/ortho-net-3.svg)

So the meridians form a **pencil of ellipses through two fixed points** — the
structure a draughtsman exploits when drawing the gores of a globe. Fix the
poles, and each meridian needs only one further point to be determined.

### Where the pole actually is

The projected pole sits at distance $R\sqrt{1-k^2}$ from the centre — **inside
the outline**, not on it, unless $k = 0$.

This is the commonest error in freehand head construction: the crown gets put at
the top of the circle. It belongs there only when the head is neither nodded nor
tipped toward you. At $k = 0.4$ the pole is at $0.92R$ — visibly short of the
edge, and that gap is where the back of the skull goes.

You can construct it with tools you already have. The equator's semi-minor end
$N$ is at distance $Rk$ along the axis. Raise the perpendicular to the axis at
$N$, take the point $Q$ where it crosses the outline, and swing $NQ$ from the
centre along the axis. That lands on the pole, because $NQ^2 = R^2 - (Rk)^2$ by
Pythagoras. Five drawing actions, no angle measured.

## The ovoid

A head is not a ball. Make the axis longer than the width: an **ovoid** of
half-width $b$ across the axis and half-length $c$ along it, with $c > b$.

![The same net on a sphere and on an ovoid: the ovoid's silhouette becomes an ellipse and its meridians lose their common length, while the latitudes and the poles behave exactly as before.](/courses/geometry-form-and-pattern/ortho-net-5.svg)

Three things change; the two that matter do not.

| | sphere | ovoid |
|---|---|---|
| silhouette | circle of radius $R$ | **ellipse**, short semi-axis exactly $b$ |
| meridians share a semi-major | yes, all $R$ | **no** — at $c = 1.35b$ they run $1.28b$ to $1.32b$ |
| poles sit at | $R\sqrt{1-k^2}$ | $c\sqrt{1-k^2}$ |
| latitudes share a direction and a ratio | yes | **yes, unchanged** |
| meridians pass through both poles | yes | **yes, unchanged** |

The two invariants that make the method fast survive intact. The real loss is
that you can no longer strike every meridian with one compass span; the real
gain is that the silhouette is now an ellipse you must construct rather than a
circle you can strike.

That silhouette deserves a sentence of its own, because the intuitive guess is
wrong: it is *not* the ellipse inscribed in the $b \times c$ rectangle. An ovoid
is a linear image $M$ of the unit sphere, so its shadow is the image of the unit
disc under the $2 \times 3$ matrix $PM$ — an ellipse whose semi-axes are the
square roots of the eigenvalues of $PM(PM)^{\mathsf T}$. At $b = 1$, $c = 1.35$,
turn $30°$, nod $22°$ those come out $1.318$ and $1.000$. The short semi-axis is
exactly $b$ at every orientation; the long one moves between $b$ and $c$.

## Why two views, and not one

One view of a ball tells you nothing about its rotation — that was
[module 13](/tracks/geometry-form-and-pattern/problems/turning-solids). Two
aligned views tell you everything, because of a single fact:

> **Aligned orthographic views share a coordinate.**

Front and side elevations are both taken along directions square to the
baseline, so neither changes a point's *height above the baseline*. Transfer is
therefore a straight line square to the baseline — a T-square in a drawing
office, a dropped perpendicular with two tools.

That one fact does all three transfers this module asks for.

| the front view needs | the side view already holds it as |
|---|---|
| the ring's **centre** | the station's height — transfer it across |
| the ring's **semi-major** | the latitude chord's half-length — carry it with the compass |
| the ring's **semi-minor** | the same chord's two ends — transfer both across |

The chord's half-length is $r$ at true size, because the latitude plane is seen
edge-on in the side view, and nothing lying in the plane of a view is
foreshortened by that view. You never evaluate $\sqrt{R^2 - h^2}$: the side view
has already drawn it.

Put a **plan** above the front view and the turn arrives the same way, sharing
the horizontal coordinate instead of the vertical one. Three views, two shared
coordinates, every pose.

![Six poses of the same ovoid: turn increasing across, nod increasing down.](/courses/geometry-form-and-pattern/ortho-net-4.svg)

## Rabatment: reading a drawing backwards

The last construction runs the machinery in reverse. Given a drawn head you know
where a station landed — $C$, at $h\sqrt{1-k^2}$ — and the side view gives its
true distance $h$. Raise the perpendicular at $C$, swing $h$ from the centre,
and the triangle you have closed has hypotenuse $h$ and adjacent side
$h\sqrt{1-k^2}$. Its angle at the centre is the nod, at true size.

Folding a foreshortened length back into the picture plane so it can be read at
true size is called **rabatment**, and it is the standard draughting move for
recovering a real dimension from a drawing.

Two things follow.

**The answer comes in a pair.** The circle cuts the perpendicular twice. A head
nodded forward by $\theta$ and one nodded back by $\theta$ give the same front
view; a single orthographic view genuinely cannot tell them apart, and no
construction can invent the missing information. Module 13 resolved the same
ambiguity by choosing a front.

**It is a test.** Put two different stations on the axis and recover the nod
from each. If they disagree, the drawing is not a projection of a rigid form.
That is a diagnosis, not an opinion.
