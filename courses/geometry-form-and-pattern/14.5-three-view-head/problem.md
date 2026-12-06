# Three views to any angle

**Studio goal:** take one head — three flat views of it, front, side and from
above — and construct that same head at any turn and nod you like, landmark by
landmark, with nothing posed, photographed or guessed.

The last module built the **net**: the grid of latitude and meridian ellipses
on a turned ovoid. This one builds the **pipeline** that feeds it. Together
they are the whole method, and the division of labour is this:

> Three views and two rotations give you the *pose*. The net gives you
> everything that lives on the cranial surface, for free. What is left — the
> nose, the mouth, the chin, the jaw, the cheekbone — is transferred point by
> point, and there is no way round that, because those points are not on the
> ball.

Allow 70 minutes. A large sheet, a T-square or a second straightedge, a rigid
compass, dividers, and three reference views of one head: front, profile, and
from above. Photographs work if they are taken from a distance; a cast or a
sculpted head is better, because you can put it down and look again.

You need [module 14](/tracks/geometry-form-and-pattern/problems/orthographic-head).

## 1. Lay the three views out

Three views, aligned. Not three drawings on a page — an *aligned* set, which is
a different thing and the reason the method works at all.

![Three aligned views of one head, the coordinate each pair shares, and the 45 degree miter line that converts depth between the plan and the side view.](/courses/geometry-form-and-pattern/three-view-1.svg)

1. Rule a **horizontal folding line** across the sheet and a **vertical
   folding line** square to it. Construct the second one square to the first
   (task 2 shows why by eye is not good enough).
2. **Front view** below the horizontal fold and left of the vertical one.
3. **Plan** — the view from above — directly above the front view.
4. **Side view** directly to the right of the front view, at the same height.
5. Rule the **miter**: the 45° line through the corner where the two folds
   cross, running out into the empty quadrant.

Now the three sharing rules, which is all the geometry there is:

| these two views | share | so the transfer is |
|---|---|---|
| plan and front | width, across the page | a vertical line |
| front and side | height | a horizontal line |
| plan and side | depth | across to the miter, then turn |

And the consequence that makes the rest possible:

> **A point known in any two views is already fixed in the third.**

Three coordinates, three views, each view showing two of them. Nothing is ever
measured; every transfer is a straight line ruled square to a fold.

## 2. Fit the cranial mass, and list the landmarks

![The cranial mass fitted as a spheroid of revolution in all three views, with the landmarks that lie on it and the ones that do not.](/courses/geometry-form-and-pattern/three-view-2.svg)

6. In each view, fit the **cranial mass** as an ovoid: a solid of revolution,
   circular in cross-section, with its axis running crown to chin. In the plan
   it is a true circle — that is the check that you have fitted a solid of
   revolution and not something else.
7. Mark the axis in all three views and the centre of the ovoid on it.
8. Mark your landmarks. Ten or a dozen is plenty:

| on the cranial surface | off it |
|---|---|
| crown, brow centre, outer brow, temple, ear | nose root, nose tip, mouth, chin, jaw angle, cheekbone, occiput |

Sort them into those two columns as you mark them. It is the single decision
that determines how much work the rest of the lesson is.

**A real skull is deeper than it is wide, and the ovoid is not.** That is not a
flaw in the fit, it is the fit doing its job: the cranial ball is the part that
behaves like a solid of revolution, and the extra depth belongs to the
**occipital mass behind** and the **face wedge in front**, which is why both are
in the right-hand column. Loomis's ball-with-side-planes is the same
decomposition; this one just keeps the ball honest enough to carry a net.

## 3. Nod: rotate the side view

Here is the move the whole module turns on.

> A rotation is drawable with a compass **in the one view that sees its axis
> end-on**, and nowhere else.

A nod is a rotation about the ear-to-ear axis. The side view looks straight
down that axis, so in the side view a nod is a true rotation: every point
travels on a circle about the view's centre, through the angle you chose.

![Nodding in the side view and turning in the plan, each a true rotation, then the front view rebuilt from the two.](/courses/geometry-form-and-pattern/three-view-3.svg)

9. Choose the nod by **drawing two rays** from the side view's centre. Do not
   measure the angle between them. That pair of rays *is* the nod now.
10. For each landmark: strike its circle about the centre, pick up the chord
    between the two rays on **that same circle**, and step it off. Two actions.
    (Task 1.)
11. Landmarks at the same radius share a circle, so draw the concentric
    circles first and then do all the stepping.

Then rebuild the other two views from the rotated side view:

12. **Heights** come straight across into the front view.
13. **Depths** go round the miter into the plan.
14. **Widths** are untouched by a nod — carry them down from the old plan.

## 4. Turn: rotate the plan

A turn is a rotation about the vertical axis, and the plan looks straight down
*that*. Same move, different view.

15. Choose the turn by drawing two rays from the plan's centre. Again, no
    measurement.
16. Rotate every plan landmark by that angle, exactly as in step 10.
17. Rebuild the front view: **width** from the rotated plan, dropped straight
    down; **height** from the side view, carried straight across. Two lines per
    landmark, and their crossing is the point.

That is the whole pipeline. Everything else in this lesson is either a saving
or a check.

**Nod first, then turn.** The order matters and the reason is worth knowing: it
is the *reverse* of the anatomical order and lands on the same pose. A person
turns about the spine and then nods about their own ear-to-ear axis, which has
turned with them. You cannot draw that second rotation, because its axis is no
longer end-on in any of your views. But nodding about a picture-horizontal axis
first and then turning about the vertical gives an identical result — the two
compositions are equal — and both of *those* rotations are end-on in a view you
have. The theory page has the one-line proof.

## 5. Let the net do the surface points

Everything so far costs two transfers per landmark. For the points on the
cranial surface, it does not have to.

![A surface landmark keeps its ring-and-meridian address through any rotation, so once the net is drawn it costs nothing.](/courses/geometry-form-and-pattern/three-view-4.svg)

A point on the ovoid has an **address**: which latitude ring it sits on, and
which meridian. Rotate the head and the address does not change — it is a
property of the point *on the surface*, not of the view.

18. In the reference views, read each surface landmark's address: its ring
    (how far up the axis) and its meridian (how far round from the face).
19. In the target view, build the net — module 14, four steps per ring.
20. Place each surface landmark where its ring crosses its meridian.

The outer brow is at ring 0.28, meridian 52°, before and after. So is the ear,
so is the temple, so is every point you care to add later — the hairline, the
back plane, the ear's top and bottom. **The net is a coordinate system that
travels with the form,** and that is the actual reason the reference drawings
are covered in ellipses. They are not decoration and they are not shading
guides. They are the grid the features are addressed in.

21. Transfer only the off-surface points the hard way: nose, mouth, chin, jaw
    angle, cheekbone, occiput. Six points, twelve lines. That is the
    irreducible work.

## 6. Two heads, the same turn

Draw a second head at a different size and you cannot reuse the first head's
chord: a chord carries an angle only together with its radius, and
$c = 2r\sin(\theta/2)$ has two inputs.

22. Take the second head's radius with the rigid compass, strike it about the
    *first* head's centre, and read the chord there. Now step that chord on the
    second head. (Task 4.)

Run it backwards and it becomes a test: strike one common radius about both
plan centres and compare the chords with dividers. Equal chords, equal turns.
That is how you check a page of studies, and it answers a question that
otherwise has no answer at all.

23. For a **sequence** of poses, bisect: the halfway pose is the arc midpoint
    between the two you have. (Task 3.) Repeat for quarters and eighths. You
    cannot get thirds — trisecting a general angle is the classic
    impossibility — so plan your sequence in halves.

## 7. The payoff

![Four poses of one head, all built from the same three views by the same two rotations.](/courses/geometry-form-and-pattern/three-view-5.svg)

24. Do four: front, a modest three-quarter, a strong three-quarter looking
    down, and one nodded *back*. Same three views, same two rotations, four
    drawings.

The fourth one is the test of whether you believe any of this, because a head
tipped back is the pose nobody can draw from imagination and almost no
reference photograph gives you. Constructed, it is no harder than the first.

## Working the tasks

Four constructions, all short: turn a point by an angle you chose, build the
miter, halve a turn, and copy a turn onto a head of a different size. Pars of
two and three, because the moves themselves are two or three actions — the
labour in this method is repetition, not difficulty, and the tasks are there so
that the move you repeat is the right one.

The table replays each construction on shifted givens. Rays, centres and radii
all move, so a point stepped off by eye will fail however right it looks.

## Transfer to a drawing

One sheet, three views, a dozen landmarks, four target poses. Keep every
transfer line: they are the evidence, and they are how you find the error when
a landmark lands wrong.

Then cover the whole construction and draw the strongest of the four poses
freehand. Compare. The [next lesson](/tracks/geometry-form-and-pattern/problems/joining-forms)
hangs the rest of the masses on what you have built.
