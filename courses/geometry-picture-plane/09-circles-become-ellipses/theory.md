# Exact projection and useful approximations

A plane circle under nondegenerate central projection becomes a conic. If every point of the circle has positive camera depth, the finite image is bounded, hence an ellipse. An edge-on circle degenerates to a line. Parabolic or hyperbolic full-conic cases concern a circle crossing the plane **through the eye parallel to the picture plane**, where the projection denominator vanishes. Passing through the picture plane itself does not cause that change.

Orthographic projection of a unit circle viewed at elevation $\delta$ can be parameterised as $(\cos t,\sin\delta\sin t)$. Its semiaxes are 1 and $|\sin\delta|$. The sine relation follows immediately. Perspective introduces a depth-dependent denominator, so this derivation no longer applies unchanged.

## Why axis rules need conditions

For orthographic projection, the projected circle normal gives the ellipse's minor-axis direction (except when that direction degenerates). In a centred, symmetric level perspective view of an upright cylinder, reflection symmetry also gives horizontal and vertical ellipse axes. General off-centre perspective need not preserve that symmetry. There is no universal “under six degrees of error” bound without specifying the object size, depth and placement.

The robust method is to project a square and circle landmarks. Straightness, incidence and tangency survive a nondegenerate planar projective transformation; midpoint and angle measurements generally do not. The square's diagonal crossing gives the **projected object centre**, not generally the ellipse centre.

## Optional numerical check

The illustration projects a horizontal unit circle centred at $(x,z)=(0,4)$, with eye height 3 and picture distance 2. Its near and far points have image heights $-2$ and $-6/5$ relative to the horizon, while the circle centre projects to $-3/2$. The ellipse centre lies halfway between those near/far extrema at $-8/5$, not at $-3/2$. This is a checkable example of the two-centres distinction.
