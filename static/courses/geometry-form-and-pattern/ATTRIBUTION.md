# Figure attribution

The figures are original computed teaching diagrams, not reproductions or
tracings of historical artwork. Historical references are linked in the lessons.

## Current studio figures

Run `uv run python tools/generate-geometry-form-figures.py`.
The script uses Python's standard library and writes SVGs.

- `studio-box*`: block-in, centre lines and an octahedron scaffold.
- `studio-round*`: enclosing mass and cross-contour stages.
- `studio-rosette*`: circular division and selected ornament.
- `studio-proportion*`: measured vessel landmarks and a smooth interpolated contour.
- `studio-spirals*`: comparison of constructed spiral families.

Numbered stage files isolate actions for narrow screens; the box and
cylinder plates are written only as those stages. These are simplified
modern studio exercises, not historical artists' own lesson plans. The vessel
is an invented example; spiral models do not establish how a natural shell
grew or what proportion a historical artist intended.

## Constructed drawing figures

Run `uv run --with pillow python tools/generate-constructed-drawing-figures.py`.
The `sphere-turns-*`, `solid-vocabulary-*`, `joining-forms-*`,
`foreshortening-*`, `head-masses-*`, `face-construction-*`, `head-turn-*`,
`eye-wrap-*` and `figure-mannequin-*` assets are original computed SVGs with
matching PNG previews. They use orthographic projection. Sphere visibility
uses surface normals; the centred sphere/cylinder seam and sphere lid paths
are computed on their surfaces. Other head and body masses are simplified
teaching models, not anatomical reconstructions or historical facsimiles.
Transparent scaffolds deliberately retain rear/internal lines; learners must
select visible contours using the reference. Equal-size orthographic tube
ends should not be read as a rule for close perspective views.

## Orthographic net figures

`ortho-net-1` to `ortho-net-5` are original computed SVGs from
`tools/course-figures/geometry_for_artists_figures.py`,
for the orthographic-head module. Every curve is a true parallel
projection of a sphere or of an ovoid (a linearly stretched sphere): latitude
and meridian curves are sampled on the surface and projected by dropping the
depth coordinate, and the ovoid silhouette is the exact image of the unit disc
under the projected stretch matrix, not a drawn approximation. The numerical
claims quoted in the captions and in the module's theory page -- that all
latitude ellipses in one net share a major-axis direction and an axis ratio to
machine precision, that every meridian passes through both projected poles,
that a sphere's meridians all have semi-major R and an ovoid's do not -- were
computed over several orientations before being written down. The head poses
are teaching models of a rigid ovoid, not anatomical reconstructions; a real
cranium is not an ovoid, and a photographed head is not a parallel projection.

## Three-view head figures

`three-view-1` to `three-view-5` are original computed SVGs from the same
generator, for the three-view-head module. The head is a teaching model, not
anatomy: a cranial spheroid of revolution (circular in cross-section, so that
it can carry the latitude net) plus a short list of landmarks, some on that
surface and some standing for the masses in front of and behind it. The
landmark coordinates were chosen so the diagrams read clearly; they are not
measurements of a skull, and a real cranium is neither a solid of revolution
nor rigid. Everything geometric in the figures is computed rather than drawn:
the three views are exact parallel projections dropping one coordinate each,
the rotations are the matrices named in the captions, and each silhouette is
the exact image of the unit disc under the projected stretch matrix. The claim
that every latitude ring lies inside the silhouette and touches it at exactly
two points was checked numerically over five turns and five nods before it was
written down.
