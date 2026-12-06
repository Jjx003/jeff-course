# First constructions: equal lengths you can trust

**Make today:** an equilateral triangle and a repeated border unit. Follow each example, then rebuild with different-sized givens. Allow 35–50 minutes including paper practice.

## 1. Equilateral triangle

Circle A through B; circle B through A; mark either crossing P. Joining A-P-B gives the triangle. In the table the answer is **P**. Each new side is a radius equal to AB.

![Draw equal circles and locate their crossing.](/courses/geometry-drafting-table/method-bisector-1.svg)

![Join the crossing to both ends of the segment.](/courses/geometry-drafting-table/method-bisector-2.svg)

## 2. Double a length

Extend line AB beyond B. Circle B through A meets it again at C. AB = BC, so AC is twice AB. Select the crossing beyond B, not A again. This gives repeated border units.

```geom
size 520 230
point A 20 35
point B 50 35
line l A B
circle k B A
meet C l k 1
seg first A B
seg second B C
accent first second
tick A B
tick B C
caption Circle B through A locates C one unit beyond B.
```

## 3. Carry a length to a new starting point

This extension explains how a compass that loses its opening can transfer a length (Euclid I.2). BC is the length to copy; A is the new start.

1. Join A to B and build equilateral DAB.

![Build equilateral DAB beside length BC.](/courses/geometry-drafting-table/method-transfer-1.svg)

2. Extend DB beyond B. Circle B through C meets that extension at G, so BG = BC.

![Circle B locates G on extended DB.](/courses/geometry-drafting-table/method-transfer-2.svg)

3. Extend DA beyond A. Circle D through G meets that extension at L. AL is the transferred length.

![Swing DG to extended DA to locate L.](/courses/geometry-drafting-table/method-transfer-3.svg)

**Reason:** DL = DG and DA = DB. Subtracting equals leaves AL = BG = BC. If you chose a crossing between D and A, recheck the ray.

## Paper transfer

Construct three triangles with the same baseline length, or step a unit along a border. Keep circles thin and darken the outline. Check three lengths with a ruler afterwards, record the largest mismatch, and repeat. Paper errors give feedback about tool handling; the ideal method remains exact.
