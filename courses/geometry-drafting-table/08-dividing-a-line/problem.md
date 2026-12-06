# Divide a line before laying out a border

**Make today:** a five-part ornament strip on a baseline of any length. Learn thirds first; the same method supplies fifths. A ruler is for checking afterwards.

## Quarters: halve twice

Construct midpoint M of AB. Construct the midpoint of AM for the first quarter and the midpoint of MB for the third. Check that the four gaps are equal. Use this for centre lines and paired margins.

## Thirds: equal strides, then parallels

1. From A draw a sloping ray that is not on AB. Choose D on it. Step the same opening AD along that ray to E, then F. Now AD = DE = EF. Their particular length does not matter.

![Three equal strides along an auxiliary ray.](/courses/geometry-drafting-table/method-thirds-1.svg)

2. Join the final point F to B.

![Join the third stride F to the end B of the baseline.](/courses/geometry-drafting-table/method-thirds-2.svg)

3. Through D and E **construct** parallels to FB using module 6. Their crossings K and J with AB divide AB into thirds.

![Parallels through D and E divide AB at K and J.](/courses/geometry-drafting-table/method-thirds-3.svg)

**Why:** triangles ADK and AFB share an angle at A and corresponding angles at their parallel sides. Their scale factor is AD/AF = 1/3, so AK/AB = 1/3. Similarly AJ/AB = 2/3. In the table you need only the requested first-third point K.

**Pitfall:** equal strides alone do not divide AB. The transfer lines must be parallel to FB. Sliding a straightedge by eye is not an exact construction.

## Golden section: optional proportion study

With AB = 1, erect a perpendicular at B. Locate C on it with BC = 1/2, using the constructed midpoint of AB and a transferred compass radius. Join A-C. Circle C through B cuts AC at D between A and C. Finally circle A through D cuts AB at S. The longer part AS is about 0.618 of AB.

```geom
size 520 300
point A 15 20
point B 75 20
point C 75 50
seg A B
seg B C
seg A C
circle cd C B
meet D seg_AC cd 0
circle transfer A D
meet S transfer seg_AB 1
accent seg_BC
caption Remove CB from AC, then transfer AD onto AB to locate S.
```

The right triangle gives AC = sqrt(5)/2, so AD = (sqrt(5)-1)/2. This constructs a particular ratio; it does not prove that a composition using it will be beautiful.

## Transfer and diagnose

Make five equal strides on an auxiliary ray and transfer fifths to a new baseline. Place the same simple leaf inside each division. Check all spacing against the original baseline, not only the previous leaf. Repeat on a tilted baseline.

These are divisions of a **flat** design. Equal fence bays receding in a picture need projected division, not equally spaced marks on the paper.
