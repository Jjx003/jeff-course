# Build a measured pavement

**Make today:** a four-tile-wide floor, then place a small box on it. Allow 35 minutes with ruler, pencil and paper. The useful achievement is controlling depth rather than guessing the shrinking gaps.

Alberti's *De pictura* (1435/1436) presents the open-window picture and a pavement construction using an auxiliary side view. Our first method below uses **distance points**, a convenient later formulation of the same projection geometry; it is not a verbatim reconstruction of Alberti's recipe. The second method makes the plan-and-elevation principle explicit, in the spirit of Piero's systematic constructions.

## 1. Set the frame and units

Use landscape paper. Draw a baseline 8 cm wide and divide it into four 2 cm units. Name the left end A. Place the horizon 4 cm above it. Put C directly above A and D **8 cm to the right of C**. You have chosen an eye height of two units and a viewing distance of four units.

Join every baseline division to C. These lines are the images of parallel floor edges running straight away from the eye. C need not be in the middle of your paper.

![Stage 1: four equal baseline units, rays to C, and distance point D.](/courses/geometry-picture-plane/workshop-floor-1.svg)

## 2. Let one diagonal determine depth

Draw A-D. Mark where it crosses the ray from baseline mark 1; that is one unit deep. The crossings with rays 2, 3 and 4 give depths two, three and four. This works because a square's diagonal moves equally sideways and backward in the real floor.

![Stage 2: the diagonal A-D crosses the receding lines at successive unit depths.](/courses/geometry-picture-plane/workshop-floor-2.svg)

## 3. Carry each depth across

Through each crossing draw a line parallel to the baseline. Stop at the outside rays. These are the row boundaries. Darken the tile grid and leave the diagonal light.

![Stage 3: horizontal row lines complete the square-tiled pavement.](/courses/geometry-picture-plane/workshop-floor-3.svg)

**Check:** the row lines should be 8, 13⅓, 17⅐ and 20 mm above the baseline (rounding is fine). Their gaps shrink, but not by a fixed fraction. A line through successive opposite tile corners must be straight. This independent diagonal is a much better check than “the floor looks deep”.

**Use it for art:** choose four grid intersections forming a one-by-two-unit footprint. At its near corner, draw a vertical equal to one baseline unit. Carry that height toward C along receding edges and horizontally across frontal edges. You now have a low plinth or box whose footprint and height have explicit dimensions.

## 4. Piero-inspired point construction: plan + elevation

Piero's [*De prospectiva pingendi*, presented by Museo Galileo](https://www2.museogalileo.it/en/library-and-research-institute/digital-library/thematic-collections/765-de-prospectiva-pingendi.html), is a systematic manual of perspective drawing. The following small coordinate example is a **modern reconstruction of the point-projection principle**, not a facsimile of a particular manuscript plate.

Use one scale, such as 2 cm per unit, on a fresh sheet. Think of a corner A that is **2 units right, 1 unit high, and 2 units behind the picture plane**. The eye E is 4 units in front of the picture plane and 2 units high.

1. **Plan (view from above):** draw the picture-plane line and the ground positions of E and A. Join E to A. Mark Q where this ray crosses the plane. Q gives the picture's sideways coordinate: 1⅓ units right of the centre line.

![Plan view: the eye-to-point ray crosses the picture plane at Q.](/courses/geometry-picture-plane/workshop-point-projection-1.svg)

2. **Side elevation:** draw ground and picture plane. Put E at height 2, distance 4 in front; put A at height 1, distance 2 behind. Join E-A and mark R at the picture plane. R gives the picture height: 1⅓ units above ground.

![Side elevation: the eye-to-point ray gives the image height R.](/courses/geometry-picture-plane/workshop-point-projection-2.svg)

3. **Picture:** transfer Q's sideways distance and R's height. Their crossing is A'. It is below the horizon because A is below the eye. Repeat for each corner of a box; connect only corners connected in the object.

![Picture view: transferred sideways position and height locate A prime.](/courses/geometry-picture-plane/workshop-point-projection-3.svg)

**Now do one yourself:** keep A's sideways position and depth but raise its height from 1 to 2. The new image must be directly above A', on the horizon. Raise it to 3: its image height is 2⅔. Join these points into a vertical post. If they do not align, you transferred the wrong plan position.

This point-by-point method scales to measured heads, capitals and complex objects, but begin with a box. Mastery means reconstructing the method from a new set of dimensions, not copying a dense historical diagram.
