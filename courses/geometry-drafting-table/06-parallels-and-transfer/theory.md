# Parallels, and the postulate that would not go away

## What "parallel" actually asserts

Euclid's definition (I, def. 23) is negative: parallel lines are straight lines in the same plane which, extended indefinitely in both directions, **never meet**. That is a statement about infinity, which is why it is awkward to work with directly — you cannot check it by looking.

So the *Elements* immediately trades it for something checkable. A transversal crossing two lines makes pairs of angles, and:

> **Theorem (I.27):** if a transversal makes equal alternate angles with two lines, the lines are parallel.

> **Theorem (I.29, the converse):** if two lines are parallel, a transversal makes equal alternate angles with them.

The first is proved without the parallel postulate. The second *needs* it. That asymmetry is the whole history of the fifth postulate in one sentence.

```geom
size 540 300
point A 10 24
point B 96 24
point C 14 62
point D 100 62
line l A B
line m C D
point T1 30 12
point T2 76 76
line t T1 T2
meet P t l 0
meet Q t m 0
angle B P Q 1
angle C Q P 1
label P below-right
label Q above-left
nolabel T1
nolabel T2
ghost t
accent l m
caption Alternate angles across a transversal. Equal angles force the lines parallel (I.27); parallel lines force the angles equal (I.29, which needs the fifth postulate).
```

## The fifth postulate

> **Postulate 5:** if a straight line falling on two straight lines makes the interior angles on the same side less than two right angles, the two straight lines, if produced indefinitely, meet on that side.

Compare that to the other four — "a line may be drawn between two points" — and the discomfort is obvious. It reads like a theorem someone failed to prove.

For two thousand years people tried. Proclus in the fifth century, Ibn al-Haytham and Omar Khayyam in the medieval Islamic world, Saccheri in 1733 (who derived a long list of strange consequences from its denial, decided they were absurd, and published under the title *Euclid Freed of Every Flaw*), Lambert, Legendre. Every attempt either failed or turned out to assume something equivalent to the postulate itself.

The resolution, arrived at independently by Gauss (unpublished), János Bolyai (1832) and Nikolai Lobachevsky (1829): **the postulate is independent.** You can deny it and get a perfectly consistent geometry, in which through a given point there are infinitely many lines parallel to a given line, triangles have angles summing to less than $180°$, and there are no similar figures of different sizes at all. Riemann later supplied the other variant, where there are no parallels and angles sum to more than $180°$.

**Key idea for an artist:** the fifth postulate is the assumption that space is *flat*. Deny it and you get the geometry of a saddle or of a sphere — and you have seen both, because a fisheye lens and a wide-angle photograph are showing you what happens when straight lines in space stop projecting to straight lines on your picture. Track II returns to this when it gets to curvilinear perspective.

## An equivalent worth knowing

Playfair's axiom (1795), which is how most people meet the postulate today:

> Through a point not on a given line, there is **exactly one** line parallel to it.

That is logically equivalent to Euclid's fifth, and it is what task 2 of this module constructs. The word *exactly* is doing double duty: "at least one" is what the construction gives you, and "at most one" is what the postulate adds.

## Angle sum, and why it matters for drawing

> **Theorem (I.32):** the three angles of a triangle sum to two right angles.

The proof is one parallel line: draw the parallel to one side through the opposite vertex, and the three angles at that vertex are the triangle's three angles rearranged along a straight line.

This is more useful at the easel than it looks. It means that in any triangle, **knowing two angles gives you the third for free** — so when you are checking a drawn triangle against a subject, you only ever have to judge two angles. It also means the angle sum can serve as a check: if your three measured angles do not come to $180°$, one of them is wrong, and usually it is the most foreshortened one.

## The interior angle of a regular polygon

A regular $n$-gon splits into $n-2$ triangles, so its angles sum to $(n-2) \times 180°$ and each one is

$$\frac{(n-2) \times 180°}{n}.$$

Triangle $60°$, square $90°$, pentagon $108°$, hexagon $120°$, octagon $135°$. Module 10 uses this to settle which polygons tile a floor, and it is worth being able to reconstruct rather than remember.
