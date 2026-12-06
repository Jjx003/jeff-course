# Copy a direction; build a square

**Make today:** a rectangular frame and a border motif with repeated angles. Reuse module 4's perpendiculars. Keep guide lines light.

## Copy an angle by copying a triangle

1. Circle about source vertex V cuts both rays at B and P. Radius VB and chord BP record the opening.

![Equal-radius points on the rays make a triangle whose chord captures the angle.](/courses/geometry-drafting-table/method-angle-copy-1.svg)

2. At vertex W use the rigid compass to copy radius VB. Its crossing with the supplied ray is P'.
3. Centre the rigid compass at P' and copy chord BP. Its intersection R with the circle about W gives arm WR.

![Rebuild both radii and the chord at W.](/courses/geometry-drafting-table/method-angle-copy-2.svg)

Three matching sides give matching angles. The diagram uses 60°; the table varies the angle. Copy the actual chord. Mark R.

## Parallel through P

On paper, drop a perpendicular from P to the given line, then erect a second perpendicular through P to that perpendicular. Two right-angle turns produce a parallel. This costs more than the table's reference method; correctness comes before par.

The shorter method builds a parallelogram. Choose Q on the given line through A. Locate R so PR = AQ and QR = AP with transferred-radius circles. Choose the crossing for which A-Q-R-P is a simple parallelogram. Join P-R.

```geom
size 520 280
point A 15 20
point Q 70 20
point P 32 62
point R 87 62
seg A Q
seg Q R
seg R P
seg P A
seg P Q
tick A Q
tick R P
accent seg_RP
caption Matching triangles across PQ force opposite directions to agree.
```

## Square on AB

1. Extend AB and erect a perpendicular at A.
2. Circle A through B meets it at C: AC = AB.
3. Circles with radius AB centred at B and C meet at A and a second point D. Choose D.
4. Join A-B-D-C-A. For the table mark C first and D second.

```geom
size 420 300
point A 20 20
point B 60 20
point C 20 60
point D 60 60
seg A B
seg B D
seg D C
seg C A
circle b B A
circle c C A
accent seg_AB seg_BD seg_DC seg_CA
caption With AC equal and perpendicular to AB, the other circle crossing supplies D.
```

## Paper transfer

Construct a frame and copy a chevron into each corner. Check right angles and diagonals; equal diagonals alone do not prove an arbitrary quadrilateral is rectangular. Change size and orientation and rebuild. These methods construct flat designs; perspective squares need the next track.
