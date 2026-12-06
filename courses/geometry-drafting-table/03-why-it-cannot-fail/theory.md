# The congruence tests, stated carefully

| Test | What must match | Euclid | Works? |
|---|---|---|---|
| SSS | all three sides | I.8 | yes |
| SAS | two sides and the angle *between* them | I.4 | yes |
| ASA | two angles and the side *between* them | I.26 | yes |
| AAS | two angles and a side *not* between them | I.26 | yes (the third angle is forced) |
| SSA | two sides and an angle not between them | — | **no** |
| AAA | all three angles | — | **no** — this gives *similarity*, not congruence |

The last row is the one that matters most for drawing. Matching all three angles does not fix the size; it fixes the *shape*. That is the entire content of similar triangles, and it is why a small sketch can be scaled up to a mural and stay correct. Track I's second half is about exactly that.

## Why SAS is the awkward one

Euclid proves SAS (I.4) by *superposition*: pick up one triangle, lay it on the other, observe the fit. Every generation of commentators since antiquity has been uncomfortable with this, because nothing in the postulates says you may pick up a figure and move it. Motion is being smuggled in.

Hilbert's response in 1899 was to stop apologising and assume most of it. One of his axioms of congruence (numbered III.5 in the later editions) says: if two triangles have two sides and the included angle equal, then their remaining angles are equal too. The rest of SAS, that the third sides are equal as well, he then derives as a theorem (Theorem 12). That is honest: some statement of this kind has to be assumed, because "figures keep their shape when moved" is a genuine assumption about the space you are drawing in, not a logical necessity. On a sphere or a saddle it fails in interesting ways.

**Intuition:** the postulate you cannot avoid, at bottom, is that *space is the same everywhere*. Every congruence test is a consequence of that, and every construction in this course quietly relies on it. A draughtsman assumes it without noticing; a geometer states it.

## The perpendicular bisector, characterised

One theorem does a disproportionate amount of work in this course, so it is worth isolating.

> **Theorem:** a point is equidistant from A and B if and only if it lies on the perpendicular bisector of AB.

**Derivation (one direction).** Let $M$ be the midpoint of $AB$ and $P$ any point with $PA = PB$. Triangles $PAM$ and $PBM$ have $PA = PB$, $AM = BM$, and share $PM$ — three sides, so SSS gives congruence. Therefore $\angle PMA = \angle PMB$. Those two angles sit on a straight line, so they sum to two right angles; being equal, each is a right angle. So $PM \perp AB$, and $P$ lies on the perpendicular bisector. The converse runs the same way backwards. $\blacksquare$

Three consequences you will use constantly:

1. **Two circles of equal radius, centred at A and B, meet on the perpendicular bisector of AB.** Both crossings are equidistant from A and B by construction. This is why nearly every construction in the next module starts with two equal circles.
2. **The three perpendicular bisectors of a triangle meet at one point** — the *circumcentre*, equidistant from all three vertices, hence the centre of the circle through them. That is how you find the centre of a circle you did not draw: take any three points on it.
3. **Equidistance is constructible; measurement is not.** You can never ask the tools "how long is this?" You can always ask them "is this the same as that?" Most of the craft is converting the first question into the second.

## Notation you will meet

| Symbol | Means |
|---|---|
| $\overline{AB}$ | the segment from A to B |
| $AB$ | its length (context decides) |
| $\angle ABC$ | the angle at vertex B, between rays BA and BC |
| $\triangle ABC \cong \triangle DEF$ | the two triangles are congruent, **in that vertex order** |
| $\triangle ABC \sim \triangle DEF$ | similar — same shape, possibly different size |
| $\perp$ | perpendicular to |
| $\parallel$ | parallel to |

The vertex order in a congruence statement is not decoration. $\triangle ABC \cong \triangle DEF$ asserts $A \leftrightarrow D$, $B \leftrightarrow E$, $C \leftrightarrow F$; written in a different order it says something different and usually false.
