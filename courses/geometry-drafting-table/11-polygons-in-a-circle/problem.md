# Lay out circular ornament

**Make today:** a six-part rosette with a repeated motif. First construct the stations exactly, then design the petal freely. The table grades the geometric stations, not the artistic quality of the motif.

## Square: four stations

Draw a diameter through the given centre O. Construct its perpendicular through O. Mark the four crossings with the circle and join them in order around the rim. The equal quarter-turns give equal chords. A freehand horizontal and vertical cross is only an approximation.

## Hexagon: keep the compass at the radius

Choose a starting point on the rim. Set the compass to the radius. A circle centred at that point cuts the original circle at the next station. Repeat, always selecting the crossing ahead rather than the previous point. Six equal chords return to the start. Each centre-to-centre triangle is equilateral, hence each step turns 60°.

```geom
size 460 320
point O 50 45
point A 80 45
circle rim O A
circle step A O
meet B rim step 0
seg O A
seg O B
seg A B
accent seg_AB
caption One radius step makes an equilateral triangle and a 60-degree sector.
```

Mark vertices in order around the rim in multi-point tasks. Joining every second vertex draws a different figure; a correct set in the wrong order is not a hexagon boundary.

## Triangle: take every second hexagon station

The hexagon is free, and the triangle is inside it. Step the radius twice rather than once and you land on every second station: the turn is 120° instead of 60°.

1. Step the radius from P to the next station, then step again. That second landing is the triangle's second vertex.
2. Step twice the other way round for the third.
3. Mark P and the two landings.

```geom
size 460 330
point O 50 46
point P 84 46
circle rim O P
circle s1 P O
meet N1 s1 rim 0
circle s2 N1 O
meet N2 s2 rim 0
meet M1 s1 rim 1
circle s3 M1 O
meet M2 s3 rim 1
seg P N2
seg N2 M2
seg M2 P
accent seg_PN2 seg_N2M2 seg_M2P
ghost s1 s2 s3
nolabel N1
nolabel M1
caption Two radius steps per side: the triangle is the hexagon taken alternately.
```

There is no separate trisection of a circle to learn. Three, six and twelve are all the same compass setting used a different number of times.

## Halve an arc to double a division

Any division can be doubled, as often as you like.

1. A and B are two stations on the rim. Build the perpendicular bisector of the chord A-B.
2. It passes through the centre — every chord bisector does — and cuts the rim at both arc midpoints.
3. Either crossing is a new station, halfway round its arc.

Six goes to twelve to twenty-four; four to eight to sixteen. With the previous tasks that reaches 3, 4, 6, 8, 12, 16 and 24 stations, which covers essentially all rosette and mandala layout. Five and ten come from the pentagon below; seven and nine are out of reach exactly, which is [module 10](/tracks/geometry-drafting-table/problems/polygons-and-tilings)'s subject.

## Pentagon: construct the chord before stepping

1. With top point B and horizontal diameter A2-A given, construct the midpoint M of the left radius OA2.

![Locate M halfway along the radius OA2.](/courses/geometry-drafting-table/method-pentagon-1.svg)

2. Circle M through B cuts the diameter at C inside the original circle, on the opposite side of O from M.

![Circle M through B locates C; BC is the required chord.](/courses/geometry-drafting-table/method-pentagon-2.svg)

3. Set the compass to BC and step that chord around the original rim. Five steps close a regular pentagon.

![Five equal BC chords close the pentagon.](/courses/geometry-drafting-table/method-pentagon-3.svg)

The screen task asks for C on the diameter; complete the five sides on paper. If the last side misses the first point, keep the opening fixed and rebuild; do not hide accumulated error in one altered side.

## Apply it

Construct the hexagon's stations on a second circle, then halve each arc for a twelve-part scaffold. Draw one petal inside a sector, then rotate or trace it into the other five. Distinguish the exact radial scaffold from the designed petal curve. Check equal spacing, common centre and motif orientation before adding detail. Track III develops this into pattern design.
