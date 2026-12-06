# Continuity in plain language

G0 means endpoints coincide; a corner is allowed. G1 means the directed tangent is continuous; there is no angular corner. G2 means curvature also agrees. A tangent line and circle meet with G1 but not G2 continuity.

For a cubic Bézier,

$$B(t)=(1-t)^3P_0+3(1-t)^2tP_1+3(1-t)t^2P_2+t^3P_3.$$

The endpoint derivatives are $3(P_1-P_0)$ and $3(P_3-P_2)$. These explain the handle directions when the vectors are nonzero. The curve stays in the convex hull of its controls. These are useful constraints; they do not make the controls points on the finished outline.

Optional construction: for t = 1/2, mark the midpoint of each edge of the four-point control polygon, then the midpoints between those three points, then the midpoint between those two. The last point lies on the Bézier curve. Repeated interpolation works for any t between 0 and 1.
