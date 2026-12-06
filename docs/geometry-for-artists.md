# Geometry for drawing: course spine and review

These three tracks serve a beginning or returning artist who wants to make
convincing drawings using proportion, construction, perspective, and solid
form. They teach a foundation for studying historical drawing; they do not
promise an Old Master style or replace observation, anatomy, composition,
materials, and sustained studio practice.

## Tools, vocabulary, and working method

The app needs only a browser. For transfer practice, use paper, a pencil,
eraser, straightedge, and compass. A ruler is useful for checking a finished
study, even when the construction itself uses an unmarked straightedge.
Python is only an authoring tool for generating the bundled figures.

Keep three kinds of claim separate:

- **Construction:** a relation is forced by dependencies, such as the equal
  radii that locate a perpendicular bisector.
- **Projection:** a specified eye and picture plane turn spatial points into
  picture points. Parallel edges share a vanishing point when they have a
  finite one; equal spatial intervals generally do not stay equal on paper.
- **Observation or approximation:** a useful estimate for a drawing, with
  assumptions stated. Orthographic ellipse checks are not universal theorems
  about perspective pictures.

For each method: follow a worked example, cover it and reconstruct it at a
different size, then apply it to an object or motif. Keep construction lines
light and the selected result clear. Label the error you find before redrawing.
Short drills train recognition; leave enough untimed paper practice to build
the method itself.

## Course spine

| Track | Core drawing outcomes | Practice evidence | Later extensions |
|---|---|---|---|
| I: The Drafting Table | Transfer a motif by a grid; construct equal lengths, centre lines, right angles and proportional divisions; lay out simple ornament | A scaled copy with landmarks checked, a symmetric design, a divided border, and a circular motif rebuilt at a new size | Collapsing-compass proof, constructibility limits, golden-section construction and polygon theory |
| II: The Picture Plane | Fix a viewpoint; build a measured floor or box; find projected centres; fit round forms and construct simple shadows | A tiled plane, divided wall, boxed circular form and shadow study with visible checking lines | Cross-ratio, curvilinear projection, and more demanding projection problems |
| III: Form, Pattern & Curve | Block in objects, turn and join masses, build head and face scaffolds, construct a figure mannequin and simple hands/feet; measure proportion and control curves | Observed still life; head in two views; face with attached features; mannequin or hand study with a diagnosed error and corrected redraw | Classification of solids/symmetry groups, digital curve algorithms and spiral families |

Read the opening lesson of each track for its learner-facing route. Stable
module and task IDs preserve existing progress. Extension readings enrich the
full syllabus; a learner can prioritize the studio route without treating a
full-track score as a prerequisite for drawing.

### From geometry to recognizable subjects

The core route now continues beyond the still-life checkpoint in module 12.
Numbers below are the positions shown in the course list (the
`14.5-three-view-head` folder displays as module 15, so every later folder
displays one higher than its prefix):

1. **Turn Solids in Space (13):** give spheres orientation with surface bands;
   select and rotate boxes, ellipsoids, tapered cylinders and wedges.
2. **Orthography: the Head at Any Angle (14)** and **Three Views to Any Angle
   (15):** transfer stations between views and recover a turned or tilted head
   from front, side and top views.
3. **Join Forms (16):** test attachments with sections, distinguish intersection
   from overlap, and preserve physical form through foreshortening.
4. **Head Masses (17):** cranial ball, side slice, jaw wedge and neck attachment;
   adjust the construction to an observed head.
5. **Face Construction (18):** socket regions, eyeballs and wrapping lids, nose
   wedge, mouth mass, cheek planes and ears; repeat with a changed head angle.
6. **Figure Mannequin (19):** gesture, ribcage egg, pelvis block, limb segments,
   joints, palm/fingers and foot wedge.
7. **Independent Construction Study (20):** two head orientations plus a figure
   or hand study; diagnose, correct and try a fresh reference later.
8. **Construction Check (21):** assess reasoning separately from paper skill.

The head sequence uses modern ball-and-plane teaching, documented in
[Proko's Loomis lesson](https://www.proko.com/course-lesson/how-to-draw-the-head-from-any-angle),
alongside the older construction and projection foundations. It is not
attributed to Leonardo or presented as a single ancient-to-modern lineage.
The diagrams are original simplified 3D models under orthographic projection.
Transparent study views retain internal lines intentionally. Matching PNG
previews and SVGs are generated by
`tools/generate-constructed-drawing-figures.py` (optional authoring dependency:
Pillow through `uv run --with pillow python ...`). No runtime dependency was
added for learners. Anatomy, likeness and expressive finish require continued
observation and study beyond these scaffolds.

## Historical grounding

There is no single secret construction system passed unchanged from Egypt
through Greece to the Renaissance. The lessons bring together distinct,
documented practices and label modern adaptations as exercises.

- **Egyptian grids:** the Met's [Artist's Scaled Drawing of Hieroglyphs](https://www.metmuseum.org/art/collection/search/545148)
  documents a grid used to scale a design. Our motif-transfer exercise uses
  that practical idea; it is not a reconstruction of a particular workshop
  or a claim that one body canon fits all Egyptian periods.
- **Greek constructions:** [Euclid's Elements, Book I](https://mathcs.clarku.edu/~djoyce/elements/bookI/bookI.html)
  supplies explicit constructions and reasons: I.1, I.9–12, I.31 and I.46
  underpin triangles, bisections, perpendiculars, parallels and squares.
  The artist's applications are modern teaching examples.
- **Piero della Francesca:** Museo Galileo's [De prospectiva pingendi collection](https://www2.museogalileo.it/en/library-and-research-institute/digital-library/thematic-collections/765-de-prospectiva-pingendi.html)
  provides the historical reference for systematic perspective instruction.
  Our coordinate labels and simplified worked examples are teaching aids,
  not facsimiles of his plates.
- **Dürer:** the Library of Congress record for [Draftsman drawing a lute](https://www.loc.gov/pictures/item/92518203/)
  identifies a perspective apparatus in his *Underweysung der Messung*.
  The fixed-viewpoint exercise teaches the sight-line principle without
  requiring the learner to build that apparatus.
- **Leonardo:** the Royal Collection's [account of his anatomical studies](https://www.rct.uk/collection/stories/leonardo-in-the-royal-collection/leonardos-study-of-anatomy)
  describes his use of layers and multiple views. This supports learning to
  investigate form through drawing; it does not make our simplified solids
  studies Leonardo's own lesson plan.

Historical references are for provenance and optional inspection. All required
instruction and diagrams are bundled locally. Consult the lesson-specific
sources for additional attribution and the distinction between Alberti's
procedure and later distance-point formulations.

## Drawing assessment

Keep a baseline drawing of a box, cup and simple border. After working through
the core lessons, draw a different arrangement from observation and retain
both sheets. Assess the following without awarding points for time spent:

| Criterion | Observable check | If it fails |
|---|---|---|
| Proportion | Compare at least three landmarks against a chosen unit, with the same viewpoint | Re-establish the large height/width envelope before details |
| Construction | Explain which equalities or intersections force the result; rebuild at another size | Repeat the relevant two-tool method with fewer marks |
| Perspective | Extend each family of parallel edges and check its shared vanishing point/horizon assumptions | Correct the box or plane before fitting objects into it |
| Round form | Check rim tangencies, enclosing planes, centre lines and the stated projection model | Rebuild the enclosing square or observe the rim afresh |
| Volume | Use a section or second view to explain the object's orientation | Return to simple masses and visible/hidden boundaries |
| Head and features | Brow, sockets, nose, mouth and jaw share the observed turn; lids wrap and the neck attaches behind the chin | Correct large orientation and attachment before feature detail |
| Figure construction | Gesture connects torso masses and joint landmarks; limb sections and overlaps explain depth | Reposition masses and joint centres before refining the contour |
| Diagnosis | Name one specific error, show its correction, and explain the check used | Compare a worked example, then retry on a new arrangement |

A useful milestone is completing these checks on two different studies,
including one made later without the worked example open. This is a suggested
studio rubric, not a validated proficiency threshold. The app grades its
construction relations and assessment answers; it does not grade the paper
portfolio or certify drawing mastery.

## Revision and verification record

Revision date: 2026-09-20. AI-assisted editorial and figure revision; human
learner review remains outstanding. This revision addresses overloaded
diagrams, missing intermediate steps, history presented as a continuous
lineage, drawing transfer gaps, and projection rules stated without their
assumptions. Keep lesson-specific asset attribution with each track.

Run `node tools/geometry-selfcheck.ts`, `node tools/geometry-course-check.ts`,
`npm run course:validate`, and `npm run check`. The geometry content checker
verifies inline figures, local Markdown image paths, construction references
under perturbed givens, step costs and sampled drill outputs. These checks
cannot establish historical accuracy, diagram legibility or learner transfer.
Preview the revised lessons in the app and inspect figures at a narrow width.

Initial revision checks passed: 32 kernel self-checks; content validation across 189
files, 37 inline figures, 50 bundled figure references and 23 construction
tasks; course-pack validation across 19 tracks. Svelte checking reported zero
errors and two existing local-state capture warnings. Representative drafting,
perspective and vessel lessons were reviewed in the browser, including a
390-pixel viewport. Individual construction stages replace compressed sheets
where the sequence needs close inspection. This is sampled visual review,
not evidence that a beginner has successfully learned every lesson.

Constructed-drawing extension checks: all 216 geometry content files passed,
including 76 distinct bundled figure references and the existing 23
construction tasks. The extension adds six readings, a ten-question quiz and
26 original diagrams with matching PNG previews. Course validation and all
32 kernel self-checks passed again; Svelte checking remained at zero errors
and the same two warnings. Head, eye and mannequin plates received visual
review; the face lesson also passed a 390-pixel browser check with all eight
images loaded and no horizontal overflow. The projection generator checks
its frustum silhouette normals against the viewing direction. These checks
verify content plumbing and selected geometry/layout properties, not human
learning outcomes or anatomical fidelity.

Ask the first learner to identify the next pencil action without extra help,
then try the transfer study. Record where they pause, what they misread, and
whether the checking method helps them fix it. Do not call this course
publication-approved until that human review is recorded.
