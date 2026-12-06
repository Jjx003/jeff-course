# Descriptive geometry, in one page

## Three views are three coordinates

Put the head in a right-handed frame: $x$ across, $y$ up, $z$ toward the
viewer. Each principal orthographic view drops exactly one coordinate.

| view | drops | keeps | placed |
|---|---|---|---|
| front elevation | $z$ | $(x, y)$ | bottom left |
| side elevation | $x$ | $(z, y)$ | right of the front |
| plan | $y$ | $(x, z)$ | above the front |

Any two of those three pairs cover all of $x, y, z$. So:

> **A point known in any two views is already determined in the third.**

That is the whole of multiview drawing, and every transfer in the module is a
consequence of it. There is nothing to measure because there is nothing left
free.

The transfers themselves are straight lines because of how the views are
placed. Plan above front share $x$, so the transfer is vertical. Front and side
share $y$, so it is horizontal. What is left is depth.

## Why depth needs a miter

Plan and side both carry $z$, but along different directions on the page. Write
$y_0$ for the plan's datum and $x_0$ for the side view's, both measured from the
folding lines. A point of depth $d$ sits at

$$\text{plan: } y = y_0 - d, \qquad \text{side: } x = x_0 - d.$$

Eliminate $d$: $x - x_0 = y - y_0$. That is a line of slope $1$ through the
corner where the two folding lines cross — the **miter line**. Run across from
the plan point to the miter, turn, drop into the side view, and the depth has
been carried with no dividers and no arithmetic.

The miter is exact only if the two folding lines are genuinely square and the
two views are at the same scale. Both are things you construct, not things you
assume: task 2's setup builds the second fold square to the first with arcs,
which is what you should do at the board.

## A rotation is drawable in exactly one view

This is the load-bearing idea.

> An orthographic view shows a rotation as a **true rotation** — circles stay
> circles, angles stay angles — if and only if the rotation axis is
> perpendicular to that view's picture plane.

*Why.* Let the axis be the $y$ direction and the view the plan, which drops
$y$. A rotation $R_y(\theta)$ acts on $(x, z)$ as a plane rotation and leaves
$y$ alone, so the plan's coordinates are rotated among themselves: the image is
the plan, rotated bodily. Any other view mixes the fixed coordinate into the
rotating pair, and what you see is a projected rotation — an ellipse-valued
motion with no compass construction.

So each of the two head rotations has exactly one view in which it is easy:

| rotation | axis | true in | untouched |
|---|---|---|---|
| **nod** | ear to ear, $x$ | the **side** view | widths |
| **turn** | spine, $y$ | the **plan** | heights |

Rotate that one view, then rebuild the other two by transfer. That procedure
has a name in descriptive geometry — **revolution** — and it is the standard
way of getting an object into a position no principal view shows.

## The order is reversed, and it does not matter

A person turns about the spine and *then* nods about their own ear-to-ear axis,
which turned with them. That second axis is not end-on in any of your views, so
you cannot draw that rotation.

You do not have to. With $R_y$ the turn and $R_x$ the nod,

$$R_y(t)\,R_x(n) \;=\; \Bigl(R_y(t)\,R_x(n)\,R_y(t)^{-1}\Bigr)\,R_y(t),$$

and the bracketed factor is a rotation by $n$ about the axis $R_y(t)\,\hat x$ —
precisely "nod about the *turned* ear-to-ear axis". The left-hand side is nod
first about the fixed $x$, then turn about the fixed $y$: two rotations you can
draw. The right-hand side is turn first, then nod about the turned axis: the
motion a neck actually makes.

They are the same matrix. So **nod in the side view, then turn in the plan**,
and you land on the anatomical pose. Both routes give the crown-to-chin axis

$$\mathbf{a} = (\sin n \sin t,\; \cos n,\; \sin n \cos t),$$

which is where module 14's two numbers come from: $k = \lvert a_z \rvert =
\sin n \cos t$, and the axis leans on the page by
$\arctan\bigl(\sin n \sin t / \cos n\bigr)$.

## Copying an angle: chord and radius together

Rotating a landmark means moving it along a circle through an angle you never
measured. The tool for that is the chord.

In a circle of radius $r$, a chord of length $c$ subtends a central angle
$\theta$ with

$$c = 2r\sin(\theta/2).$$

For fixed $r$ this is strictly increasing on $0 \le \theta \le \pi$, so **equal
chords mean equal angles** — on the same circle. That gives the two-step
rotation of task 1: strike the circle the landmark is already on, read the
chord the two rays cut from it, step it off.

The formula has two inputs, and forgetting the second one is the classic error.
Copying a turn from a head of radius $r_1$ to a head of radius $r_2$ by reusing
the chord copies $c$, not $\theta$ — and since $\sin(\theta/2) = c/2r$, the
smaller head comes out turned *further*. Task 4 fixes it by fixing the radius
first: strike $r_2$ about the first centre, read the chord there, step it on the
second head. That is *Elements* I.23 with a rigid compass.

Bisection follows for free. $L$ and $L'$ are both on the circle, so the centre
lies on the perpendicular bisector of the chord $LL'$, which is therefore a
diameter; it meets the circle at the two arc midpoints, and each halves the
turn. Repeat for quarters and eighths. Thirds are unreachable — trisecting a
general angle is not a straightedge-and-compass construction, which is the
same degree argument that rules out the regular heptagon in
[module 5](/tracks/geometry-form-and-pattern/problems/pattern-layout).

## The net as a surface coordinate system

A point on the cranial ovoid can be named two ways.

- By its **page position** in some view — which changes with every rotation,
  and has to be recomputed each time.
- By its **address on the surface**: latitude $v$ (how far up the axis) and
  meridian $\phi$ (how far round from the face). Rotating the head is an
  isometry of the surface, so the address does not change at all.

That is why the net pays for itself. Draw the rings and meridians once at the
target angle — and by module 14, that is one ring built properly plus a
repeated shape, since every ring in a net shares a direction and a ratio — and
then every surface landmark is a crossing you can point at.

Two facts about the rings are worth having in front of you, both checked
numerically over five turns and five nods on the spheroid used in the figures:

- every latitude ring's image lies **inside** the silhouette, to machine
  precision, and touches it at exactly **two** points;
- so a ring drawn running off the edge of the outline is a wrong station, not
  a wrong ellipse.

The points that are *not* on the surface — nose, mouth, chin, jaw angle,
cheekbone, occiput — have no address, and no amount of net will place them.
They are the irreducible six, and they are exactly the masses the cranial ovoid
does not model.

## What the method cannot do

**It is orthographic.** No convergence, no foreshortening with distance. Good
for a head at conversational distance or further; wrong for a face filling a
wide-angle frame. [Track II](/tracks/geometry-picture-plane/problems/the-pavement)
is the other case.

**It assumes a rigid head.** Jaw drop, expression and the soft tissue that
moves with a turn are all outside it. The construction gives you a correct
armature, not a likeness.

**The ovoid is a model.** Real crania are not solids of revolution. The fit is
good enough for the upper cranial mass to carry a net, and everything it gets
wrong has been pushed into the landmark list on purpose.

**It gives you no information you did not supply.** Three views of a head you
have not looked at carefully will produce a confident drawing of the wrong
head. The method removes the errors of *judgement*; it cannot remove the errors
of *observation*, and those are still yours.
