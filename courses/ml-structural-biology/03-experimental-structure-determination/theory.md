## The phase problem, with a worked intuition

It is worth seeing why phases dominate, because the same fact reappears in
cryo-EM and in every Fourier-domain method in this track.

Take two images, $A$ and $B$. Fourier transform both. Now build a hybrid: use the
*amplitudes* of $A$ with the *phases* of $B$, and inverse transform. The result
looks like $B$.

**Key idea:** Amplitudes carry how much energy sits at each spatial frequency;
phases carry where the features are. Structure is location, so losing the phases
loses most of the structure.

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

Resolution needs a number you can compute from the data alone, without knowing
the answer. FSC supplies it by comparing two independent reconstructions.

> **Definition (Fourier shell correlation):** For two half-maps whose Fourier
> transforms are $V_1, V_2$, and a shell $S_k$ of Fourier-space points
> $\mathbf{q}$ at spatial frequency $|\mathbf{q}| \approx k$,
>
> $$\mathrm{FSC}(k) = \frac{\sum_{\mathbf{q} \in S_k} V_1(\mathbf{q}) \overline{V_2(\mathbf{q})}}{\sqrt{\sum_{\mathbf{q} \in S_k} |V_1(\mathbf{q})|^2 \sum_{\mathbf{q} \in S_k} |V_2(\mathbf{q})|^2}}$$
>
> — a normalised cross-correlation computed shell by shell (the bar is complex
> conjugation; the real part is reported). It starts near 1 at low frequency and
> decays; the resolution is quoted where it crosses a threshold.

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
parameters if you refine $x, y, z$ and an isotropic B-factor per atom.

How many unique reflections does a 3 Å dataset provide? Take a 33 kDa protein
(about 300 residues) crystallised in the common space group $P2_12_12_1$ with one
molecule per asymmetric unit, and try it before opening the box.

> **Derivation (counting reflections):** Reciprocal-lattice points have density
> $V_{\text{cell}}$ per unit reciprocal volume, and the data extend to a sphere of
> radius $1/d$, so there are $\frac{4\pi}{3d^3}V_{\text{cell}}$ points. Friedel
> symmetry ($I(\mathbf{h}) = I(-\mathbf{h})$) halves that, and the
> $n_{\text{sym}}$ symmetry operators of the space group divide it again:
>
> $$N_{\text{unique}} \approx \frac{4\pi}{3d^3}\cdot\frac{V_{\text{cell}}}{2\,n_{\text{sym}}}$$
>
> The Matthews coefficient — crystal volume per dalton of protein — is typically
> 2.4 Å³/Da, so one molecule occupies $33{,}000 \times 2.4 \approx 7.9\times10^4$
> Å³. $P2_12_12_1$ has $n_{\text{sym}} = 4$ copies per cell, so
> $V_{\text{cell}} \approx 3.2\times10^5$ Å³. At $d = 3$ Å:
> $\frac{4\pi}{81} \times \frac{3.2\times10^5}{8} \approx 0.155 \times 4.0\times10^4 \approx 6{,}200$.

That is roughly **6,000** unique reflections at 3 Å.

Compare that with 9,600 parameters. The ratio of observations to parameters is
**below one** — there is strictly less data than there are things to fit, and no
amount of care in the refinement changes that.

At 1.5 Å the reflection count grows as $d^{-3}$, giving eight times as many —
around 49,000, or a comfortable 5:1 — and the problem becomes properly
overdetermined. At 3 Å and worse it does not, which is why **stereochemical
restraints are essential** rather than merely helpful: bond lengths,
angles, planarity, chirality and non-bonded contacts are added as pseudo-
observations from small-molecule crystallography, contributing thousands of
effective observations.

**Key idea:** A network trained to reproduce PDB coordinates at low resolution
is partly learning the restraint library used by the refinement software.

Perfect bond geometry in a predicted structure is
therefore weak evidence of physical understanding — which is exactly why
validation suites like **PoseBusters** (modules 8 and 26) check chemistry separately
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
