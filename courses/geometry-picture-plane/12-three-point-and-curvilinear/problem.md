# Turn a box: two points before three

**Make today:** a two-point box, then a small tilted-view study. Allow 30 minutes. The box is the scaffold for buildings, furniture and grouped still-life objects.

## Build a two-point box in six actions

Tape a strip of spare paper on either side if needed. Put **L and R far apart on one horizon**, with the main box between them. They are the vanishing points for its two horizontal edge directions. This exercise chooses a plausible box by construction; it does not prescribe a measured cube.

1. Draw a vertical foreground edge A-B below the horizon. A is its bottom, B its top.
2. Join both A and B to **both** L and R. These four light rays set the two side faces.
3. Choose a point on A-L and erect a vertical to B-L. These are the left back corners.
4. Choose a point on A-R and erect a vertical to B-R. These are the right back corners.
5. From the left back corners, rule toward **R**. From the right back corners, rule toward **L**. Corresponding top and bottom crossings give the far edge.
6. Keep hidden edges light. The far top and bottom must align vertically. Darken the visible silhouette only after checking.

```geom
size 560 360
point L 2 78
point R 98 78
line horizon L R
point A 50 12
point B 50 53
point X 29 40.875
point Y 29 63.9375
point U 74 45
point W 74 65.5
seg A B
seg A X
seg B Y
seg X Y
seg A U
seg B W
seg U W
line p X R
line q U L
meet F p q
line s Y R
line t W L
meet G s t
seg F G
seg X F
seg U F
seg Y G
seg W G
ghost p q s t horizon
accent seg_AB
nolabel X
nolabel Y
nolabel U
nolabel W
label L above
label R above
label A below
label B above
label F below
label G above
caption The foreground edge A-B sets height. Each family of horizontal edges uses one horizon point; the far edge F-G closes vertically.
```

**Read the figure:** the outside vertices are chosen side widths. F-G is the result of closing the back, not another guessed edge. A box with plausible individual slopes can still fail this final closure.

**Check:** extend three edges in each family; each family must share its own vanishing point, and both points must lie on the same horizon. Choosing very close points can imply an uncomfortable wide view. Move them farther apart and compare.

## Now tilt the picture plane

A direction parallel to the picture plane has no finite vanishing point. Tilting the plane makes world-vertical lines converge, usually upward for an upward-looking camera and downward for a downward-looking one. Merely turning your eyes while keeping the same drawing window does not require rebuilding the projection.

One-point, two-point and three-point name how many of a box's three edge directions have finite vanishing points. A level, square-on box has one; a level turned box has two; a general tilted orientation has three. Special alignments can still leave one direction parallel to the plane.

![Identical towers in level and tilted picture-plane views; vertical convergence increases with tilt.](/courses/geometry-picture-plane/09-three-point.svg)

Make a small view up at a building. Mark the vertical vanishing direction before the windows. Compare it with an upright-window study. Keep whichever projection serves your intended view; there is no universal ten-degree threshold at which artists must suppress convergence.

## Wider projection systems are an extension

Rectilinear perspective keeps scene lines straight on a flat picture. Curvilinear drawings use a different mapping for broad fields, often bending lines. There are several such mappings; they do not all have equal distortion or reproduce human perception exactly. Learn the straight box first so that a later curved system is a deliberate choice.

A camera's optical distortion is also distinct from perspective. From one fixed viewpoint, ideal rectilinear images at different focal lengths agree after scale and crop changes. Moving closer changes near/far relationships.

**Independent drawing:** arrange a box and tin on a table. Construct the box, use its top plane to place the tin, and use one lamp to construct the shadow. Keep the construction as evidence; add a second freehand version with fewer guides.
