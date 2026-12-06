# Six ways to force a line

**Make today:** a symmetric vase scaffold with a centre line, two perpendicular width guides, and a shoulder curve struck as a true arc. Learn these methods, then work the table without the example open.

## Halve a segment

Circle A through B, circle B through A. Mark both crossings P and Q. Join P-Q and intersect it with AB at M. Mark **M**. Equal distances to A and B force PQ to be the perpendicular bisector.

![Both circle crossings determine midpoint M and a right angle to AB.](/courses/geometry-drafting-table/method-bisector-3.svg)

On paper, equal arcs with radius greater than half AB suffice. Keep the opening unchanged between centres.

## Halve an angle

1. Circle about vertex V cuts both forward rays at P and Q. VP = VQ.
2. Circle P through Q and circle Q through P. Choose the crossing R inside the angle, away from V.
3. Draw V-R and mark the **line**. Triangles VPR and VQR have matching sides, so their angles at V agree.

```geom
size 520 320
point V 15 30
point P 55 30
point Q 35 64.6410161514
circle c V P
circle p P Q
circle q Q P
meet R p q 1
ray a V P
ray b V Q
line bis V R
accent bis
caption Equalize VP and VQ; equal circles at P and Q locate the internal bisector.
```

## Raise a perpendicular at A on a line

Circle A through a point B on the line. Its opposite crossing is B'. Now A is the midpoint of BB'. Build the perpendicular bisector of BB' by the first method. This gives a rectangular frame's side at an existing corner.

## Drop a perpendicular from P to a line

Circle about P large enough to cut the line twice, at G and H. Build the perpendicular bisector of GH. Since PG = PH, it passes through P. A circle that only touches the line is insufficient.

```geom
size 520 320
point A 15 20
point B 85 20
point P 45 65
line base A B
circle k P A
meet H base k 1
circle a A H
circle b H A
meet R a b 0
meet S a b 1
line perp R S
accent perp
caption A and H are equally far from P. Their perpendicular bisector passes through P.
```

## Tangent at a point on a circle

The tangent meets the radius square on, so this is the perpendicular-at-a-point method with the radius as the line.

1. Draw the radius O-P and extend it past P.
2. Circle P through O. It cuts the extended radius again at O'. Now P is the midpoint of O-O'.
3. Perpendicular bisector of O-O'. Mark the **line**.

```geom
size 520 320
point O 30 44
point P 58 58
circle k O P
line rad O P
circle c P O
meet Oq rad c 1
circle t1 O Oq
circle t2 Oq O
meet T1 t1 t2 0
meet T2 t1 t2 1
line tan T1 T2
accent tan
ghost c
hide t1 t2
hide T1 T2
tick O P
tick P Oq
right O P T1
label Oq right
caption P is the midpoint of O-O'. The perpendicular bisector of O-O' is the tangent at P.
```

Use it wherever a straight has to leave a curve without a kink: a band leaving a roundel, an arch springing from a column, a handle meeting a pot.

## A circle through three points

Three points fix a circle. Two perpendicular bisectors find its centre.

1. Perpendicular bisector of A-B. Every point on it is equidistant from A and B.
2. Perpendicular bisector of B-C.
3. Their crossing O is equidistant from all three. Circle O through A, and mark the **circle**.

```geom
size 520 340
point A 20 26
point B 78 20
point C 62 80
circle a1 A B
circle a2 B A
meet P1 a1 a2 0
meet P2 a1 a2 1
line mAB P1 P2
circle b1 B C
circle b2 C B
meet Q1 b1 b2 0
meet Q2 b1 b2 1
line mBC Q1 Q2
meet O mAB mBC
circle circ O A
accent circ
hide a1 a2 b1 b2
hide P1 P2 Q1 Q2
aux mAB mBC
seg A B
seg B C
label O below
caption Two chord bisectors cross at the one point equidistant from all three.
```

Run it backwards to find the centre of a circle you did not draw: mark any three points on the rim and construct. That is the move for a wheel half-hidden behind a cart, a plate in a photograph, or a curve traced from a reference. It fails only when the three points are in a straight line, and then it fails honestly — the bisectors come out parallel and never cross.

## Transfer to a drawing

Draw a front-view vase envelope, 6 cm wide and 10 cm high. Construct the middle of its width and erect the centre line. At two chosen heights construct perpendicular width guides. Transfer equal half-widths left and right; sketch a curve through the landmarks.

Then pick three points off your shoulder curve and put a true circle through them. Where the arc and your freehand line part company is worth looking at: either the curve is not circular — which is fine and usually better — or your hand drifted, which is not.

Check paired widths and perpendicular guides before refining the contour. Then observe a real vessel: it may be asymmetric, and perspective can prevent equal image widths. Use the scaffold as a check, not a reason to override observation.
