# Why crossings survive: an optional proof lesson

You can draw the measured box, tin and shadow without calculating a cross-ratio. This extension explains why the constructions transfer reliably from object to picture.

For a nondegenerate projection between planes, straight lines, intersections, collinearity, tangency and conics are preserved. Lengths, angles, parallelism and midpoints are **not generally** preserved. Special frontal cases preserve more; avoid interpreting “not generally” as “never”.

## Four points retain a ratio of ratios

For four distinct collinear points with signed coordinates $a,b,c,d$, define

$$(A,B;C,D)=\frac{(c-a)(d-b)}{(c-b)(d-a)}.$$

A nondegenerate projective map of the line preserves this cross-ratio. It does not preserve every ratio of ratios; this specific arrangement cancels the projection's depth factors.

![Four unequally spaced image points retain the cross-ratio of their scene points.](/courses/geometry-picture-plane/08-cross-ratio.svg)

If the fourth scene point is at infinity, the expression becomes $(c-a)/(c-b)$. For depths $0,1/2,1,\infty$ this is 2. Their images have the same cross-ratio with the vanishing point as the fourth point. That is why the construction grader can check a true scene midpoint without requiring the drawn segment to be bisected.

## Try a numerical check

Take scene positions 0, 1, 2, 4. Their cross-ratio is $2\cdot3/(1\cdot4)=3/2$. Under $u=t/(t+1)$ they become 0, 1/2, 2/3, 4/5. Substitution gives $3/2$ again, although their consecutive spacings have changed.

You do not need to do this at an easel. A diagonal construction performs the needed transfer by intersections. Its reliability comes from the known structure of the scene — for example, that your wall really is a rectangle — plus preserved incidence. An arbitrary quadrilateral's diagonal crossing is not evidence of a rectangular object.

## What this means for drawing practice

When a construction seems difficult, ask what known scene relation you can encode with lines: equal bays, a square containing a circle, a vertical above a ground point. Then carry that relation through intersections. This is how a ruler becomes useful in depth without treating picture lengths as real lengths.

**Transfer exercise:** in a reference photograph of a rectangular window, find its diagonal crossing and compare it with the paper midpoint. Explain the difference. Then place a centre mullion using the projected vertical direction. Do not try to recover arbitrary real-world dimensions without a reference scale and justified scene geometry.
