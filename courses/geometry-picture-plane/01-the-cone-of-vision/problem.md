# One eye, one window: learn to see a construction

**Make today:** a measured outline of a box from a fixed viewpoint. You need paper, a pencil, a ruler, a small box and a simple empty frame. A transparent sheet in a stable frame is useful but optional. Allow 25 minutes. No software or specialist equipment is required.

Perspective is a way to make a flat drawing agree with the directions seen from **one chosen eye position**. It does not supply anatomy, proportion, composition or beautiful line by itself. Here we use it to place forms confidently before modelling them with light.

## Four words you will use at the drawing board

- **Station point E:** the position of the eye, including its height and distance.
- **Picture plane:** the imaginary flat window between the eye and the subject.
- **Centre of vision C:** where a perpendicular from the eye meets that window.
- **Horizon:** the image of horizontal directions. For our upright, level picture plane it is a horizontal line at eye height and passes through C.

Keep the picture plane upright throughout the first eleven modules. Looking upward with your eyes does not by itself change a drawing's geometry: tilting the chosen picture plane does.

```geom
size 540 300
point E 10 45
point A 90 81
point B 90 9
point Q 50 63
point R 50 27
seg E A
seg E B
seg A B
seg Q R
accent seg_QR
label E left
label A right
label B right
label Q above-left
label R below-left
note 25 84 SIDE VIEW, not the finished picture
note 35 15 Q-R: picture-plane section
caption The rays E-A and E-B meet the picture plane at Q and R. The smaller Q-R segment subtends exactly the same angle at E as A-B.
```

**Read the figure:** the blue/amber section is the drawing surface seen from its edge. Q and R are not guesses about apparent size; they are intersections. The same idea will place every corner of a building.

## Dürer's lesson: hold the viewpoint still

Dürer illustrated devices that make the fixed eye and intervening screen explicit. His drawing apparatus makes an abstract ray tangible. The [Library of Congress record for the draughtsman and reclining woman](https://www.loc.gov/pictures/item/92518203/) is a historical reference; the following frame exercise is a **modern classroom adaptation**, not a claim that every artist used that exact device.

1. Place the box beyond a stable upright frame. Close one eye. Choose a chair position and a head reference you can return to without strain.
2. Choose four unmistakable box corners. Notice where each appears relative to the frame: halfway across, one quarter down, and so on. If using a transparent sheet, mark the intersections on it with a suitable erasable pen.
3. Divide a paper rectangle into the same four-by-four grid as your reference frame. Transfer each landmark by its position within a cell. Copy **points first**, then connect points belonging to the same edge.
4. Draw lightly enough that the grid stays visible. Do not straighten a sloping edge merely because you know the real box has right angles.
5. Move your head sideways by a few centimetres. The subject shifts relative to the marks. Return to the reference position and see them agree again.

**Check before continuing:** from your chosen eye position, do all four corners agree simultaneously? If one only agrees after you move your head, you have mixed viewpoints. Re-measure that corner. The goal is a repeatable procedure, not a fast sketch.

## What the older sources contribute

Euclid's *Optics* treats visual rays and apparent size; the *Elements* supplies the straightedge, compass and similar-triangle reasoning used in construction. Neither should be treated as a modern drawing manual. Renaissance perspective developed within a much longer history of optics and practical depiction.

Alberti's *De pictura* explains the picture as an open window and constructs a receding pavement. Piero della Francesca develops systematic geometric drawing in *De prospectiva pingendi*. Dürer makes measurement and drawing apparatus teachable through printed demonstrations. Leonardo's writings connect observation, perspective, light and the appearance of forms. These are different contributions, not one secret handed down unchanged.

## A useful horizon test

Place the top of a horizontal card at your eye height: it becomes edge-on. Lower it: you see its top. For people of **the same eye height on level ground**, the horizon crosses their eyes at every distance. It does not cross everybody's eyes regardless of height or terrain.

Keep your first box drawing. At the end of the course, repeat it from a new viewpoint and compare the evidence: shared vanishing directions, deliberate depths, convincing ellipses and attached shadows. See the drawing practice guide in `docs/geometry-for-artists.md` for the whole sequence.
