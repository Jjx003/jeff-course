# Polygons, Tilings, and What Closes

Here is a question with a surprisingly short answer: **which regular polygons tile a floor, all by themselves, with no gaps?**

Triangles do. Squares obviously do. Hexagons do — bathroom floors, honeycombs, graph paper for chemists. Pentagons do not, and neither does anything above six.

That is the whole list, and the reason is one division.

## The angle that has to close

At any point where tiles meet, the angles around that point must total exactly $360°$. Less and there is a gap; more and they overlap. Since the interior angle of a regular $n$-gon is

$$\frac{(n-2) \times 180°}{n},$$

the number of tiles meeting at a vertex is $360°$ divided by that — and for the tiling to work, **it has to come out a whole number**.

![Left: a curve plotting 360 degrees divided by the interior angle, for polygons from 3 to 12 sides. It passes through whole numbers only at 3 sides (6 copies), 4 sides (4 copies) and 6 sides (3 copies); every other value is fractional. Right: the three vertex figures drawn — six triangles, four squares, three hexagons meeting at a point.](/courses/geometry-drafting-table/03-tiling-angles.svg)

| $n$ | interior angle | $360 \div$ angle |
|---:|---:|---:|
| 3 | $60°$ | **6** |
| 4 | $90°$ | **4** |
| 5 | $108°$ | 3.33… |
| 6 | $120°$ | **3** |
| 7 | $128.57°$ | 2.80… |
| 8 | $135°$ | 2.67… |

Three whole numbers. After the hexagon the interior angle passes $120°$, so you cannot fit three tiles at a vertex, and two is never enough to close. The list is finished before it starts.

**Key idea:** this is a genuine impossibility proof, reached by arithmetic you can do in your head, and it settles a practical question about floor tiles. Most of the pleasure of geometry is in arguments of exactly this shape — a small calculation that closes off an infinite search.

## What the pentagon does instead

Five-fold symmetry leaves a $36°$ gap at every vertex: three pentagons take up $324°$ of the $360°$.

For a European tiler that was a dead end. For the geometric traditions of the Islamic world it was an invitation, and the response is one of the great episodes in the history of applied geometry.

Rather than forcing pentagons to tile, the designers of Persian, Moorish and Anatolian ornament built patterns from *systems* of shapes that fit together around a common circle — and then drew a second layer of interlacing strapwork over the top, so that the underlying tiling is invisible in the finished work. The scholarly name for the underlying shapes is **girih tiles**: a decagon, a pentagon, an elongated hexagon, a bowtie and a rhombus, all of whose angles are multiples of $36°$, all with edges of the same length.

Because all five shapes share an edge length and their angles are multiples of $36°$, they combine freely, and the resulting patterns carry five-fold and ten-fold motifs that no single regular tiling can produce. The Darb-i Imam shrine in Isfahan (1453) and the Gunbad-i Kabud tomb tower in Maragha (1197) are the cases most often cited; a 2007 paper by Peter Lu and Paul Steinhardt in *Science* argued that some fifteenth-century examples show quasi-crystalline structure, which was controversial and remains debated. The uncontroversial part is the craft: these are geometrically exact constructions, laid out with compass and straightedge, by people who understood what they were doing.

The lesson for a designer is worth stating plainly. **A constraint you cannot satisfy is a design direction.** Pentagons will not tile; the answer is not to fake it but to build a system in which five-fold motifs can live.

## Star polygons

Connect every second vertex of a regular pentagon and you get the pentagram. Every second vertex of a heptagon gives one star; every third gives a different one. These are the **star polygons**, written $\{n/k\}$ — take $n$ points on a circle and join every $k$-th.

```geom
size 540 300
point O 50 45
point V1 50 83
circle k O V1
ghost k
point V2 86 57
point V3 72 15
point V4 28 15
point V5 14 57
seg V1 V3
seg V3 V5
seg V5 V2
seg V2 V4
seg V4 V1
accent seg_V1V3 seg_V3V5 seg_V5V2 seg_V2V4 seg_V4V1
nolabel O
label V1 above
caption The pentagram {5/2}: five points on a circle, joined every second one. The inner pentagon it encloses is smaller by a factor of phi squared.
```

The star closes into a single continuous path exactly when $n$ and $k$ share no common factor. If they do share one — $\{6/2\}$, say — the path closes early and you get two overlaid triangles (the Star of David) rather than one line. That is a small, complete piece of number theory sitting inside a decorative motif, and it tells you in advance which stars will draw in one stroke.

## Root rectangles

Polygons are one way to proportion a surface. Rectangles are the other, and there is a family of them that a compass generates naturally.

Start with a square. Its diagonal is $\sqrt2$ times its side; swing that diagonal down to the baseline and you have a $\sqrt2 : 1$ rectangle. Take *its* diagonal, swing it down, and you have $\sqrt3 : 1$. And so on.

![Left: nested rectangles of ratios root 2, root 3, root 4 and root 5, each built by swinging the previous diagonal down to the baseline with a compass arc. Right: a bar chart of common format ratios — A4 paper at 1.414, the square at 1.0, 35mm film at 1.5, 4 by 3 at 1.333, 16 by 9 at 1.778 — against dashed lines marking the root ratios and phi.](/courses/geometry-drafting-table/02-root-rectangles.svg)

The $\sqrt2$ rectangle has a property you use every day without noticing: **cut it in half across the long side and you get another $\sqrt2$ rectangle.** That is why A4 folds to A5 folds to A6 with no change in proportion, and it is why the A series is defined that way — the standard fixes the ratio at $\sqrt2$ and the area of A0 at one square metre, and everything else follows.

Jay Hambidge built a whole compositional system on root rectangles in the 1910s and 1920s, under the name **dynamic symmetry**, and claimed to find it throughout Greek vase painting and architecture. The constructions are real and genuinely useful for laying out a canvas; the historical claims are much weaker than he presented them, which is a pattern you will meet again. Track III returns to it with measurements.

## What is coming

The next module builds three of these inside a circle: the square, the hexagon, and the side of the pentagon. Between them they cover rosettes, mandalas, compass roses, repeat patterns and most geometric ornament you are likely to want to lay out.

After that the track closes with a vocabulary deck, a critique table where you diagnose faults in drawings, and a final test.
