# The head at any angle, constructed

**Studio goal:** draw the full net of an ovoid — every latitude, every meridian,
in colour — at an angle you never measured and could not pose. Then hang a
head's stations on it.

You need the previous lesson's turned sphere, and the perpendicular
constructions from [track I, module 4](/tracks/geometry-drafting-table/problems/bisections-and-perpendiculars).
Allow 65 minutes. A ball, a hard pencil, and three coloured pencils — one for
latitudes, one for meridians, one for the axis and poles. A sheet wide enough
for two drawings side by side with room above one of them.

The last lesson gave a sphere a front and asked you to check the result against
an object in your hand. That is the right way to learn what a turn *looks* like.
It is not a way to draw a head at an angle you cannot pose, and it is not a way
to be sure that two drawings on the same page are turned by the same amount.

This lesson replaces the judgement with a construction. The claim being tested
is a strong one, and it is the caption on the reference drawing this module was
built from: **with orthography and the ovoid there are no difficult angles.**

## 1. The two numbers

Before any drawing, know what you are aiming at. A ball with an axis through it,
seen in parallel projection, is fixed on the page by exactly two quantities:

- **the direction the axis takes on the page** — where the crown points;
- **$k$, the squash** — how flat the rings are, from $0$ (axis lying in the
  sheet) to $1$ (axis pointing at you).

![Three orientations of the same ball; each is fixed by the direction its axis takes on the page and by k, the equator ellipse's height over its width.](/courses/geometry-form-and-pattern/ortho-net-1.svg)

Everything in the net — every ellipse, at every angle, in every colour — comes
out of those two numbers. The rest of this lesson is about getting them without
guessing, and then spending them.

Do not try to feel $k$. The whole point of the next section is that you can
extract it from a drawing you *can* make honestly.

## 2. Set up the views

1. Rule a light horizontal **baseline** across the middle of the sheet.
2. On it, mark two centres about 12 cm apart: **$O_f$** on the left for the
   front view, **$O_s$** on the right for the side view.
3. Draw both circles, radius about 5 cm. Same radius, and set the compass once
   for both — the two views are of the *same* ball and any difference between
   them is an error you will chase all afternoon.
4. In the **front** view, construct the vertical through $O_f$: bisect the
   diameter along the baseline. Do not eyeball it and do not use the edge of the
   sheet.
5. In the **side** view, rule the axis through $O_s$ leaning by however much you
   like. **Do not measure it.** That is the nod, and you are about to read it
   off rather than set it.

You now have a front view that is square and honest, and a side view that
carries the pose. Task 1 in the table is exactly step 7 below.

## 3. Carry one station across

The whole method is one fact:

> Two aligned orthographic views share a coordinate. A point's height above the
> baseline is the same in both, because both views look at it along directions
> square to that baseline.

So the transfer is a straight line square to the baseline — a T-square in a
drawing office, a dropped perpendicular here.

6. Mark a station **$S$** on the side view's tilted axis — the brow line, say.
7. Drop a perpendicular from $S$ to the front view's axis. Call the foot **$C$**.
   That is the centre of the brow ring in the front view. It is exact.

Repeat for as many stations as you want. Because the transfer is linear, equal
divisions on the side axis arrive as equal divisions on the front axis — the
whole set compressed by one factor, with nothing inside it redistributing. Mark
crown, brow, eye line, nose base and chin on the side view and carry all five
across before you draw a single ellipse.

## 4. Build one ring, then all of them

8. At $S$, rule the **latitude chord**: the line square to the tilted axis,
   running across the ball from $E_1$ to $E_2$. That chord *is* the latitude
   circle seen edge-on, so its half-length is the ring's true radius $r$. You
   never calculate $\sqrt{R^2 - h^2}$; the side view has drawn it for you.
9. Raise the perpendicular to the axis at $C$ in the front view. Pick up $SE_1$
   with the compass and strike it both ways from $C$. Those are the ends of the
   ring's **major axis**. (Task 2.)
10. Transfer $E_1$ and $E_2$ straight across, the same way you transferred $S$.
    They land on the front axis as the ends of the **minor axis**.

![Four steps that build one latitude ring: the station on the axis, its centre, the major axis square to the axis, the minor axis shrunk by k.](/courses/geometry-form-and-pattern/ortho-net-2.svg)

Four points, and the ellipse is determined. Draw it in your latitude colour.

Now the part that makes this practical rather than laborious. Measure the ring
you just drew: minor over major. That is $k$, and **it is the same for every
ring in the net**. So is the direction of the major axis. Computed over four
orientations, the spread across five rings is $10^{-16}$ — they genuinely are
one shape.

11. For every other station, you need only the centre (already transferred) and
    the half-width (compass, from its own chord). The tilt and the ratio are
    settled. Run all five rings.

**Check as you go:** each ring must sit strictly inside the outline, touching it
at two points. The equator is the only one that spans the full width. A latitude
that runs off the edge means the station is wrong, not the ellipse.

## 5. The poles, and why the crown is not at the top

The meridians all pass through both poles, so find the poles before drawing any
of them.

12. The equator's minor-axis end $N$ sits at distance $Rk$ from $O_f$ along the
    axis. Raise the perpendicular to the axis at $N$, mark $Q$ where it crosses
    the outline, and swing $NQ$ from $O_f$ along the axis. That is the pole.

It lands at $R\sqrt{1-k^2}$ — **inside the outline**, not on it. At $k = 0.4$ it
is at $0.92R$, visibly short of the edge, and that gap is where the back of the
skull goes. Putting the crown at the top of the circle is the commonest error in
freehand head construction, and this is the five-action fix. (Task 3.)

The length you are swinging is the **mean proportional** between the two pieces
$N$ cuts the axis diameter into, because $R^2 - (Rk)^2 = (R - Rk)(R + Rk)$. It is
the same figure that squares a rectangle in
[module 5](/tracks/geometry-form-and-pattern/problems/pattern-layout), reappearing
here because a projection that needs $sqrt{R^2 - h^2}$ will always reach for the
one square root the two tools can extract.

Mark both poles in your axis colour and rule the dashed line between them.

## 6. Run the meridians

13. Every meridian is an ellipse through both poles, centred on $O_f$, with
    semi-major $R$ (on a sphere). Draw the centre line of the face first: choose
    where the face points on the equator ellipse, and draw the meridian through
    that point and the two poles.
14. Then fill in five or six more, fanning evenly round. Meridian colour.

![The full net of an ovoid at a turn of 34 degrees and a nod of 27, and the two facts that make it quick: latitudes share a shape, meridians share two points.](/courses/geometry-form-and-pattern/ortho-net-3.svg)

That is the drawing the reference image is full of: a dense grid at a dozen
different angles, none of them measured. **Latitudes share a shape; meridians
share two points.** Between them, those two facts turn thirty curves into about
as much work as three.

## 7. Turn as well as nod

So far the side view gave you the nod. The turn comes from a **plan** — a top
view — placed directly above the front view, sharing the *horizontal* coordinate
instead of the vertical one.

The general rule behind all of it: **a point known in any two views is
determined in the third.** Plan and front share the across-the-page coordinate;
front and side share the height. Two straight transfers and the third view has
no freedom left.

Each rotation is done by rotating *one* view and rebuilding the others:

- rotating the **side** view nods the form about a horizontal axis square to the
  side view — heights change, widths do not;
- rotating the **plan** turns the form about the vertical — widths change,
  heights do not.

15. Nod first, which is what you have already been doing: the side view's leant
    axis, sections 3 to 6, front view rebuilt.
16. Now draw the plan circle above the front view, same radius, centre
    vertically above $O_f$, and rotate *it* by however much you want the face to
    turn. Do not measure that either.
17. Drop each plan point straight down into the front view and pick up its
    height from the side view. Two transfers, one point. Do it for the face's
    front point and you have where the centre meridian meets the equator.

**Nod first, then turn, is the reverse of the anatomical order — and it gives
the same result.** A person turns about the spine and then nods about their own
ear-to-ear axis; a draughtsman nods about a picture-horizontal axis and then
turns about the vertical. The two compositions are equal, which is why you are
free to use whichever one you can actually construct.

Three views, two shared coordinates, and every pose is reachable.

![Six poses of the same ovoid: turn increasing across, nod increasing down.](/courses/geometry-form-and-pattern/ortho-net-4.svg)

Notice something in that grid which intuition gets backwards: a nod on top of a
large turn opens the rings *less*, and leans the axis sideways on the page.
Precisely, $k = \sin(\text{nod}) \times \cos(\text{turn})$. At a $64°$ turn a
$12°$ nod gives $k = 0.09$; with no turn the same nod gives $0.21$. This is
exactly the sort of thing that is impossible to feel and trivial to transfer.

## 8. Make it an ovoid

A head is not a ball. Stretch the form along its axis — half-length $c$, greater
than the half-width $b$.

![The same net on a sphere and on an ovoid: the ovoid's silhouette becomes an ellipse and its meridians lose their common length, while the latitudes and the poles behave exactly as before.](/courses/geometry-form-and-pattern/ortho-net-5.svg)

Almost nothing about the method changes:

- **latitudes** still share one direction and one ratio $k$ — unchanged;
- **meridians** still pass through both poles — unchanged;
- **poles** move out to $c\sqrt{1-k^2}$;
- **the silhouette** becomes an ellipse, so you construct it instead of striking
  it;
- **meridians** no longer all share a semi-major, so each wants its own span.

Two losses, both minor, against a form that actually looks like a cranium. This
is why the reference caption pairs orthography *with* the ovoid rather than with
the sphere.

## 9. Hang the head on it

18. Eyes on the eye-line ring. Nose base on its ring. Mouth between. Each
    feature **on its ring**, following that ring's curve rather than sitting on
    a straight line across the face. That single habit is most of what separates
    a constructed head from a flat one.
19. The face's centre meridian gives you the centre of the brow, the nose and
    the chin, and where it crosses each latitude is where the symmetry of the
    face lives.
20. Ears go behind the centre meridian, on the ring at the eye line.

## 10. Read it back

The last construction runs everything backwards, and it is the one you will use
most often — on other people's drawings, and on your own from last week.

21. Pick a station on a drawn head. You know where it landed on the axis ($C$)
    and, from the side view, its true distance from the centre. Raise the
    perpendicular at $C$, swing the true distance from $O_f$, and the angle you
    have just closed at $O_f$ is the nod, at true size.

That fold is called **rabatment**. Two things about it are worth keeping.

**It answers in pairs.** The circle cuts the perpendicular twice: forward and
back by the same amount give the same front view. One orthographic view cannot
distinguish them and no construction can invent the difference.

**It is a test.** Recover the nod from two different stations. If they disagree,
the drawing is not a projection of a rigid head. That is a diagnosis, not an
opinion, and it is the kind of thing the critique table exists to train.

## Working the tasks

Four constructions, in order: carry a station across, lay off the half-width,
find the pole, then recover the tilt. Try each on paper first.

The table replays your construction on shifted givens. The two views stay the
same size as each other and the front axis stays square to the baseline, because
those are what make them *views* rather than two unrelated drawings. Everything
else moves, including the nod — so a point placed by eye will fail however right
it looks on the first configuration.

## Transfer to a drawing

Do the whole thing once, large, in colour: three views, five stations, six
meridians, ovoid rather than sphere. Then cover the construction and draw the
same pose freehand.

Compare them. The gap between the two is the thing this lesson is training away,
and it closes faster than you expect once you have seen the constructed version
half a dozen times.

The [next lesson](/tracks/geometry-form-and-pattern/problems/three-view-head)
puts a third view beside these two and turns the head as well as nodding it,
which is what lets you draw a pose from reference rather than only a net.
