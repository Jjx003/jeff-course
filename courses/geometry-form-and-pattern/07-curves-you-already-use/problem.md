# Fair a curve through observed landmarks

**Studio goal:** turn a measured block-in into a controlled vessel outline. This works in pencil; the optional digital extension explains Bézier handles. Bring a simple vase or bottle and allow 30 minutes.

**Study 1.** Place the overall height and the central axis.

![Place the overall height and the central axis.](/courses/geometry-form-and-pattern/studio-proportion-1.svg)

**Study 2.** Compare widths at selected heights before drawing the contour.

![Compare widths at selected heights before drawing the contour.](/courses/geometry-form-and-pattern/studio-proportion-2.svg)

**Study 3.** Fair the observed outline through the chosen landmarks.

![Fair the observed outline through the chosen landmarks.](/courses/geometry-form-and-pattern/studio-proportion-3.svg)

1. Compare total height with maximum width. Draw an envelope and centre axis lightly.
2. Mark the rim, narrow neck, shoulder, widest body, and base levels. Compare their vertical positions as fractions of total height; do not choose attractive ratios before observing.
3. At each level, compare left and right distances from the axis. A handmade object may be asymmetric. Keep the asymmetry you observe.
4. Join landmarks with a few light sweeps. Look for changes in turning direction: a bulge becomes a hollow at an inflection. Do not connect every point with a new tiny bump.
5. Compare the negative space outside the curve with the object. Correct the largest departure, then strengthen one clean line.

The scaffold locates a few points. It does not uniquely determine the curve between them. Observation makes that choice.

## A compass tangent you can use

Where a straight edge meets a circular arc at P, draw the radius OP. The tangent is perpendicular to OP. Construct that perpendicular using Geometry I's method. A line along it meets the arc without an angular corner. This gives matching direction, not matching curvature: a straight line has zero curvature and a finite-radius circle does not.

Try it on a border corner: draw a quarter-circle fillet between two perpendicular straight guides. Locate its centre at the intersection of two parallels offset by the chosen radius. Drop perpendiculars to locate the contact points, then draw the arc between them. This exact construction is more reliable than rounding the corner by eye.

## Optional digital extension

A cubic Bézier has endpoint anchors P0 and P3, with control points P1 and P2. With nonzero handles, it leaves P0 toward P1 and arrives at P3 from P2. It passes through its endpoints; it generally does not pass through the controls. Degenerate exceptions exist, so 'never' is too strong.

Use a few anchors near useful extrema or inflections. At a smooth join, the handles lie on opposite sides of the shared anchor along one line. This matches tangent direction (G1). Matching curvature (G2) requires more: the nearby control geometry matters too. Adjust and inspect instead of memorising a universal handle length.

A polynomial cubic only approximates a circular arc. Four quarter-circle segments with handle length about 0.5523 times the radius are a common close approximation. A CAD circle or rational curve can represent an exact circle.

## Self-check

Overlay your first envelope and final outline. Did refining the curve accidentally change the overall proportion? Mark one convex part, one concave part if present, and one tangent direction. Draw the vessel again at half the size while preserving those relationships.
