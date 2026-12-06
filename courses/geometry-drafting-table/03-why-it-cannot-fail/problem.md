# Why It Cannot Fail

You have now built three constructions and watched the drafting table shake them. Something worth naming happened there.

When the table nudges the givens and your construction still works, that is *evidence*. Sampling is useful for catching placements that only work by eye, but it cannot prove that every configuration works. A proof explains the relationships that make the method hold under its stated assumptions.

This module is about that difference, and about the specific machine Euclid uses to get there: **congruence**.

## What a proof buys you at the easel

It is fair to ask whether this matters for drawing. Two answers.

The first is diagnostic. When a construction fails — on paper, in a drawing, in a layout — knowing *why* it should have worked tells you where to look. If you know the bisector works because two triangles are forced identical, then when your bisector comes out crooked you know to check whether your two arcs really had the same radius. Without the argument you are just trying again.

The second is that proofs generalise. A construction you have only ever *seen* work is a construction you can only use in the situation you saw. A construction you understand is one you can modify — and modifying constructions is most of what practical drafting is.

## Congruence

> **Definition:** two triangles are **congruent** when one can be laid exactly on top of the other — every side matching a side, every angle matching an angle. Euclid's word is that they are *equal in all respects*.

The useful fact is that you do not have to check all six of those things. Three are enough, if they are the right three.

> **Theorem (SSS):** if the three sides of one triangle equal the three sides of another, the triangles are congruent.

> **Theorem (SAS):** if two sides and the angle *between them* match, the triangles are congruent.

> **Theorem (ASA):** if two angles and the side *between them* match, the triangles are congruent.

Euclid proves SAS as I.4, SSS as I.8, and ASA as I.26. Notice what is missing from the list: **SSA is not on it.** Two sides and an angle not between them do not determine a triangle — there are generally two different triangles with those measurements. This is not a technicality; it is the reason a hinged linkage with two fixed arms can flop into two positions, and the reason "I matched three measurements" is sometimes not enough to copy a shape.

Here is the ambiguous case drawn. The side $AB$, the length $BC$, and the angle at $A$ are the same for both triangles, and the triangles are different:

```geom
size 540 300
point A 10 18
point B 72 18
point Rad 72 50
point Dir 80 48
circle k B Rad
ray arm A Dir
meet C1 arm k 0
meet C2 arm k 1
ghost k
ghost arm
hide Rad
nolabel Dir
seg A B
seg B C1
seg B C2
tick B C1
tick B C2
angle B A Dir 1
accent seg_BC1 seg_BC2
label C1 below-right
label C2 above-right
label Dir
caption Same side AB, same angle at A, same length BC — and two different triangles. SSA is not a congruence test.
```

## The bisector, proved

Take the construction you will build in the next module: bisecting an angle. You draw a circle centred at the vertex $V$, cutting the two arms at $P$ and $Q$; then two equal circles at $P$ and $Q$ crossing at $R$; then the line $VR$.

Why is the angle exactly halved?

> **Derivation:** compare triangles $VPR$ and $VQR$.
>
> - $VP = VQ$, because both are radii of the first circle.
> - $PR = QR$, because both circles at $P$ and $Q$ were given the same radius.
> - $VR = VR$ — the two triangles share it.
>
> Three sides match, so by SSS the triangles are congruent. Congruent triangles have equal corresponding angles, so $\angle PVR = \angle QVR$. The line $VR$ splits the angle into two equal parts. $\blacksquare$

Read that again and notice what it does *not* say. It does not mention where $V$, $P$ or $Q$ are. It does not care whether the angle is sharp or blunt, or which way up the drawing is. The argument runs on the three equalities, and those were forced by the tools rather than measured.

That is why the construction survives the shake test — and it is a better reason than "I tried it and it held."

```geom
size 540 320
point V 14 16
point P 63 26
point Dq 43 57
circle arc V P
ray armQ V Dq
meet Q armQ arc 1
hide arc
hide armQ
hide Dq
circle cp P Q
circle cq Q P
hide cp cq
meet R cp cq 1
seg V P
seg V Q
seg V R
seg P R
seg Q R
tick V P
tick V Q
tick P R 2
tick Q R 2
accent seg_VR
label R right
caption Two triangles sharing VR, with VP = VQ and PR = QR. SSS forces them congruent, so the angles at V match.
```

## The gap Euclid left

In the very first proposition — the equilateral triangle — Euclid asserts that the two circles meet. Look at the drawing and it is obvious. That is exactly the problem: he is reading it off the picture, and the postulates never granted him that.

For two thousand years this was regarded as a triviality. It is not. If you build a geometry where the plane has "holes" in it — say, only points with rational coordinates — the two circles genuinely miss each other, and Proposition 1 is false. The completeness of the line is a real assumption, and Euclid never states it.

David Hilbert repaired the whole thing in 1899 in *Grundlagen der Geometrie*, replacing Euclid's five postulates with about twenty axioms in five groups — incidence, order, congruence, parallels, continuity — the last of which finally makes intersections exist. (The exact count moved between editions as redundant axioms were found and removed, so the number is worth less than the grouping.) Modern rigour is Hilbert's, not Euclid's.

**Key idea:** the *Elements* is not flawless, and it is more interesting once you know that. It is the first sustained attempt in history to derive a large body of knowledge from a small set of stated assumptions — and the places where it leaks are exactly where later mathematics grew.

## What the drafting table is really doing

The perturbation grader is a cheerful empiricist. It cannot prove anything. What it can do is refute — and refutation is the half you need most while learning, because the failure mode it catches is the one you will actually commit.

So the division of labour in this course is:

- **The table** tells you, in four seconds, whether your construction is a method or a coincidence.
- **The proof panel**, which unlocks when you solve a task, tells you why the method works.

Read the proofs. They are short, they are written in the same voice as this page, and each one names the congruence it leans on. After four or five of them you will start predicting them before you open the panel, which is the point at which you have the thing your instructor meant by "a sense of geometry."
