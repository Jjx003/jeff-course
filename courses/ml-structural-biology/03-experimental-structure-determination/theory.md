## The phase problem, with a worked intuition

It is worth seeing why phases dominate, because the same fact reappears in
cryo-EM and in every Fourier-domain method in this track.

Take two images, $A$ and $B$. Fourier transform both. Now build a hybrid: use the
*amplitudes* of $A$ with the *phases* of $B$, and inverse transform. The result
looks like $B$. Amplitudes carry how much energy sits at each spatial frequency;
phases carry where the features are. Structure is location.

Crystallographic detectors integrate photon counts, and a photon count is
proportional to $|F|^2$. The phase information is destroyed at the moment of
detection. Hence:

$$I(\mathbf{h}) \propto |F(\mathbf{h})|^2, \qquad \alpha(\mathbf{h}) \text{ unmeasured.}$$

**Molecular replacement** works because a homologous structure, correctly
positioned in the unit cell, produces approximately correct phases. Formally you
search over the rotation and translation of the search model to maximise
agreement with observed amplitudes, then use the placed model's calculated
phases as a starting point. Success depends on the search model's accuracy;
roughly, sequence identity above 30% used to be the rule of thumb.

This is why AlphaFold2 changed experimental crystallography rather than merely
competing with it. A predicted model with a good pLDDT is often a better
molecular-replacement search model than any available homolog, and structures
that had resisted phasing for years were solved within months of AF2's release.
Prediction and determination are complements, not rivals — a point worth
remembering when a paper frames them as competing.

Cryo-EM, by contrast, **has no phase problem**. The microscope forms a real-space
image, so both amplitude and phase survive. Its difficulty is elsewhere: unknown
pose, terrible signal-to-noise, and the contrast transfer function. Module 18
takes this apart.

## Fourier shell correlation in detail

The FSC between two half-maps $V_1, V_2$ at spatial frequency shell $S_k$ is

$$\mathrm{FSC}(k) = \frac{\sum_{\mathbf{q} \in S_k} V_1(\mathbf{q}) \overline{V_2(\mathbf{q})}}{\sqrt{\sum_{\mathbf{q} \in S_k} |V_1(\mathbf{q})|^2 \sum_{\mathbf{q} \in S_k} |V_2(\mathbf{q})|^2}}$$

a normalised cross-correlation computed shell by shell in Fourier space. It
starts near 1 at low frequency and decays; the resolution is quoted where it
crosses a threshold.

The threshold conventions matter and are a recurring source of confusion:

| Threshold | Use |
|---|---|
| 0.143 | Half-map FSC, standard for reporting cryo-EM resolution |
| 0.5 | Map-to-model FSC, or older half-map convention |
| 0.333 | Occasionally used for map-to-model |

The 0.143 value comes from an argument by Rosenthal and Henderson relating
half-map correlation to full-map signal-to-noise; the different thresholds exist
because a full map built from both halves has more signal than either half.

Two failure modes to know:

- **Overfitting inflates FSC.** If the two half-map reconstructions were not kept
  fully independent — for instance if a common reference or a common mask was
  used aggressively — noise correlates and resolution is overstated. "Gold
  standard" refinement means the halves were separated from particle picking
  onward, and masking effects are corrected by phase randomisation.
- **Global resolution is a summary of a heterogeneous quantity.** A map can be
  2.8 Å in a rigid core and 6 Å at a flexible periphery. Local resolution
  estimation exists for exactly this reason, and any claim about a specific
  region should cite local, not global, resolution.

## What refinement adds that the data does not contain

A useful exercise: count degrees of freedom against observations.

A 300-residue protein has about 2,400 non-hydrogen atoms, hence about 9,600
parameters if you refine $x, y, z$ and an isotropic B-factor per atom. How many
unique reflections does a 3 Å dataset provide? For a typical unit cell it might
be on the order of 15,000–25,000. The ratio of observations to parameters is
therefore around 2:1 — very low by any statistical standard.

At 1.5 Å the reflection count grows roughly as $d^{-3}$, giving eight times as
many, and the problem becomes comfortably overdetermined. At 3.5 Å and worse, it
does not, which is why **stereochemical restraints are essential**: bond lengths,
angles, planarity, chirality and non-bonded contacts are added as pseudo-
observations from small-molecule crystallography, contributing thousands of
effective observations.

The consequence for machine learning is direct. A network trained to reproduce
PDB coordinates at low resolution is partly learning the restraint library used
by the refinement software. Perfect bond geometry in a predicted structure is
therefore weak evidence of physical understanding — which is exactly why
validation suites like **PoseBusters** (module 26) check chemistry separately
from accuracy, and why AlphaFold3's authors had to address the fact that a
generative decoder can produce chemically implausible output that an
equivariant, frame-based decoder could not.

## A short note on other techniques

The PDB is not the whole story, and several sources of structural information
appear in the papers ahead:

- **Cryo-electron tomography (cryo-ET).** Images a thick specimen at many tilt
  angles to reconstruct a 3-D volume of a region of a cell, then averages
  repeated copies of a complex found inside it (subtomogram averaging). Lower
  resolution than single-particle cryo-EM, but *in situ* — the molecule is in its
  cellular context. CryoDRGN-AI's demonstration on in-situ data (module 20) is
  significant for this reason.
- **Mass spectrometry crosslinking and hydrogen–deuterium exchange.** Give sparse
  distance and solvent-accessibility constraints. Low information content per
  experiment, but applicable to systems that resist everything else.
- **Small-angle X-ray scattering (SAXS).** Gives a low-resolution shape envelope
  and, importantly, is sensitive to the *ensemble* in solution. It is one of the
  few experimental handles on the questions in module 25.
- **AlphaFold DB and ESM Atlas.** Hundreds of millions of *predicted* structures.
  These are not experimental data, and training on them is self-distillation
  (module 6) or knowledge transfer (ESM-IF1, module 15) — useful, but not an
  independent source of truth. Papers that evaluate against predicted structures
  are measuring agreement with another model.
