# Every structure is an inference

The Protein Data Bank holds roughly a quarter of a million entries, and every
machine-learning result in this track is trained on, validated against, or
compared to them. So it matters what they are.

A PDB entry is not a photograph of a molecule. It is a **model** — a list of
atom types and coordinates, plus occupancies and B-factors — that some
combination of a human and a refinement program adjusted until it explained an
experimental measurement well enough, subject to chemical restraints that were
imposed rather than observed. The measurement itself is never of a single
molecule and never of position directly.

Understanding what was measured, and what the fitting procedure added, is the
difference between reading a benchmark table correctly and reading it
credulously.

![Comparison of X-ray crystallography, NMR, and cryo-EM as pipelines from sample to raw data to fitted atomic model](/courses/ml-structural-biology/03-methods-comparison.svg)

*Three routes to an atomic model. Each measures something other than position,
and each inserts a distinct inverse problem between the data and the deposited
coordinates.*

## Learning objectives

By the end of this module you should be able to:

- describe what each of the three main techniques actually measures;
- state the phase problem and how it is solved in practice;
- explain resolution as a property of the data, not of the coordinates;
- read B-factors, occupancy, and missing residues as information rather than
  noise;
- list the biases the PDB carries into any model trained on it.

## X-ray crystallography: measuring intensities, not positions

Roughly four in five entries in the archive come from crystallography, but the
share of *new* depositions is falling fast: in 2025, 53% of depositions were
crystallographic and 45% came from 3-D electron microscopy (RCSB PDB newsletter,
2026 Q1). Check the figure rather than quoting this sentence in two years' time.
The pipeline: purify the
protein, coax it into a crystal — an ordered lattice of $10^{12}$ or more
identical copies — shoot X-rays through it, and record the diffraction pattern.

![X-ray diffraction pattern from a protein crystal, showing discrete reflections arranged in lattice rows against a diffuse background](/courses/ml-structural-biology/xray-diffraction-3clpro.jpg)

*A diffraction image from a protein crystal. Each spot is one Fourier component
of the crystal's electron density; the spacing encodes the lattice, and how far
out the spots persist sets the resolution limit.*

What you measure is the **intensity** of each reflection, $I(\mathbf{h})$. What
you need is the electron density $\rho(\mathbf{r})$, which is the inverse Fourier
transform of the structure factors:

$$\rho(\mathbf{r}) = \frac{1}{V}\sum_{\mathbf{h}} |F(\mathbf{h})|\, e^{i\alpha(\mathbf{h})}\, e^{-2\pi i \mathbf{h}\cdot\mathbf{r}}$$

Here $\mathbf{h}$ indexes the reflections (the reciprocal-lattice points),
$F(\mathbf{h}) = |F(\mathbf{h})|e^{i\alpha(\mathbf{h})}$ is the complex structure
factor, $V$ the unit-cell volume and $\mathbf{r}$ a position in the cell.

**Definition (the phase problem):** The detector gives you
$|F(\mathbf{h})| = \sqrt{I(\mathbf{h})}$. It does not give you the phase
$\alpha(\mathbf{h})$, and without it the sum above cannot be evaluated.

It is severe: phases carry most of the structural information, so a map computed
with correct amplitudes and wrong phases looks like the wrong molecule.

Phases are recovered by one of:

- **Molecular replacement** — use a known homologous structure to estimate
  starting phases. This is now the dominant method, and since 2021 AlphaFold2
  models are routinely used as the search model, which is one of the most
  concrete practical impacts of the whole field.
- **Experimental phasing** — introduce heavy atoms or exploit anomalous
  scattering (SAD/MAD) to break the ambiguity.

Then a model is built into the resulting map and **refined**: coordinates,
B-factors and occupancies are adjusted to minimise disagreement with the
observed amplitudes, subject to stereochemical restraints (bond lengths, angles,
planarity, no clashes). The reported $R$ and $R_{\text{free}}$ measure how well
the final model's predicted amplitudes match the observed ones,
$R_{\text{free}}$ on a held-out set of reflections.

**History:** Brünger introduced $R_{\text{free}}$ in 1992, for exactly the reason
a machine-learning audience will recognise: a refinement with enough parameters
can drive $R$ down by fitting noise, and only a held-out set reveals it.
Crystallography adopted cross-validation as a *mandatory* reporting standard
well before most of machine learning did, which is worth remembering when the
two fields' methodological habits are being compared.

Three consequences for anyone using these coordinates as labels:

1. **The restraints are prior knowledge, not measurement.** Bond lengths in a
   3 Å structure are essentially copied from small-molecule chemistry. A model
   that learns "bond lengths are exactly 1.33 Å" has learned the refinement
   library, not physics.
2. **Crystal packing perturbs conformation.** Loops and surface side chains are
   pushed into positions dictated by lattice neighbours. Some observed
   conformations are crystallographic artefacts.
3. **What did not crystallise is invisible.** Flexible regions and disordered
   proteins are systematically absent, which biases the PDB toward rigid,
   well-behaved, soluble proteins.

![Ribbon rendering of ubiquitin, a single compact domain of about seventy-six residues with a five-stranded beta sheet packed against one alpha helix and an extended C-terminal tail](/courses/ml-structural-biology/struct-ubiquitin-1ubq.png)

*What comes out the far end: PDB `1UBQ`, ubiquitin at 1.8 Å. A single set of
coordinates, one model, no error bars drawn. Structure image from PDBe/RCSB PDB.*

## NMR: measuring distances and angles in solution

Nuclear magnetic resonance works on protein in solution, so it sees the molecule
under conditions closer to physiological and it sees motion. What it measures is
not coordinates but *restraints*: nuclear Overhauser effects giving approximate
distances between nearby protons (under about 5–6 Å), scalar couplings giving
dihedral angles, and residual dipolar couplings giving bond-vector orientations.

A structure is then computed as an ensemble of conformations consistent with all
the restraints — typically 10 to 20 models deposited together. This is why NMR
entries have multiple models and crystallographic entries usually have one, and
the difference is meaningful: the NMR spread partly reflects real flexibility and
partly reflects underdetermination by the restraint set.

![Ribbon rendering of an NMR ensemble of ubiquitin, with all deposited models superposed: the beta sheet and helix core traces lie almost exactly on top of one another while the C-terminal tail fans out into a visible spread of conformations](/courses/ml-structural-biology/struct-ubiquitin-nmr-1d3z.png)

*The same protein as above, determined by NMR instead: PDB `1D3Z`, with every
deposited model drawn at once. The core is tightly determined and the
C-terminal tail — the part that gets conjugated to substrate proteins — is not.
Whether that fan is real motion or missing restraints is exactly the question
module 25 has to answer for generated ensembles too. Structure image from
PDBe/RCSB PDB.* Only about 6% of the
PDB is NMR, weighted toward small proteins (historically under ~30 kDa), which
biases the record again.

## Cryo-EM: measuring noisy projections

The technique that changed the field most in the last decade. Freeze a purified
sample in vitreous ice so molecules are trapped in random orientations, then
image with a transmission electron microscope at very low electron dose to avoid
destroying the sample.

![Cryo-electron micrograph of a cell lysate showing individual macromolecular particles as faint dark shapes against a heavily noisy ice background, with a 30 nanometre scale bar](/courses/ml-structural-biology/micrograph-lysate-cryoem.jpg)

*A raw micrograph. Each faint smudge is one macromolecule in an unknown
orientation, imaged at a signal-to-noise ratio well below 1. The reconstruction
problem is to recover a 3-D density from hundreds of thousands of these.*

Look carefully at that image, because it is the honest picture of what the data
is. Individual particles are barely distinguishable from noise.

**Key idea:** The low dose is not a technical shortcoming that better detectors
will fix — it is forced, since a dose high enough to give a clean single image
destroys the specimen. Cryo-EM is a statistics problem by physical necessity.

Each image is, to first order, a **2-D projection of the 3-D Coulomb potential**
of one molecule, at an unknown orientation, corrupted by the microscope's
contrast transfer function and by very large noise. Reconstruction must jointly
estimate the 3-D volume *and* the pose of every particle. Modules 18–20 develop
this properly; it is the central technical content of the structure-determination
section.

The payoff is that cryo-EM removed the crystallisation requirement. Large
complexes, membrane proteins, and assemblies that never crystallised became
tractable, and the "resolution revolution" of the mid-2010s — direct electron
detectors plus better algorithms — pushed routine resolutions from 8 Å to better
than 3 Å.

![Ribbon rendering of the 50S ribosomal subunit, with ribosomal RNA in green and orange and ribosomal proteins threading through it in pink](/courses/ml-structural-biology/struct-ribosome-50s-1ffk.png)


*The scale of assembly now routinely reached: the large ribosomal subunit,
roughly 1.5 MDa of RNA and protein. This particular entry is a reminder to check
what you are looking at — `1FFK` is Ban and colleagues' 2.4 Å **crystal**
structure from 2000, which took years of work on a notoriously difficult
crystallisation and won a Nobel Prize. Cryo-EM's contribution was to make targets
of this size approachable without that step, and most new ribosome structures are
now determined that way. Structure image from PDBe/RCSB PDB, PDB ID `1FFK`.*

## Resolution, properly

**Definition (resolution):** A property of the **data**, not of the model: the
finest spatial detail at which the experiment still holds reliable signal,
quoted as a length $d$ in Å (equivalently a spatial frequency $1/d$).

In cryo-EM it is established by **Fourier shell correlation**: split the particle
set in half, reconstruct independently, and measure the correlation between the
two volumes as a function of spatial frequency. The frequency at which
correlation falls to 0.143 is quoted as the resolution. This is a
reproducibility criterion — a form of cross-validation — not a measure of
correctness. Two half-maps can agree beautifully on the same systematic error.

| Resolution | What is interpretable |
|---|---|
| worse than 8 Å | Envelope, domain arrangement |
| 8–4 Å | Secondary-structure elements as rods and sheets |
| 4–3 Å | Backbone trace, bulky side chains |
| 3–2.5 Å | Most side chains, some waters |
| better than 2 Å | Waters, alternate conformations, occasionally hydrogens |

So a 3.5 Å structure has a backbone you should trust and side-chain rotamers you
should not, even though the deposited file gives every atom to three decimal
places. When a paper reports side-chain-level accuracy against a 3.5 Å reference,
be careful about what is being measured.

## Reading a PDB entry as evidence

Four fields carry information that a naive parser throws away:

**B-factor (temperature factor).** Models the spread of an atom's position,
combining genuine thermal motion, static disorder across the crystal, and model
error. Low values (10–20 Å²) mark a well-ordered core; high values (60+) mark
regions where the coordinates are barely determined. Treating all atoms as
equally reliable labels is a modelling error; AlphaFold2's FAPE loss and pLDDT
head are both partly responses to this. In cryo-EM entries the same field usually
holds a sharpening B-factor and means something different again.

**Occupancy.** The fraction of copies in which the atom occupies that position.
Values below 1 indicate alternate conformations or partially bound ligands.

**Missing residues.** A residue present in the construct but absent from the
coordinates is not missing from the protein — it was too disordered to model.
These absences are *data* about flexibility, and they are systematically
correlated with the regions that structure predictors also find hardest.

**Deposition and release dates.** The basis of temporal splits, and the reason
those splits are weaker than they look (module 8).

## What the PDB is biased toward

Any model trained on the PDB inherits its selection:

- **Soluble, stable, expressible proteins.** Anything hard to produce in
  quantity is underrepresented.
- **Rigid ones.** Flexible and intrinsically disordered proteins either do not
  appear or appear with their flexible parts deleted.
- **Medically and commercially interesting families.** Kinases, proteases,
  GPCRs, and viral proteins are enormously overrepresented relative to their
  share of sequence space.
- **Redundant.** Cluster at 40% sequence identity and $\sim 2.5\times10^5$
  entries collapse to a few tens of thousands of clusters. Lysozyme alone has
  well over a thousand entries.
- **A single conformation per entry**, usually with whatever ligand,
  crystallisation additive, or construct truncation was convenient.

None of this makes the PDB a bad resource; it is one of the great scientific
commons. But "trained on the PDB" means "trained on the proteins that were
tractable to a specific set of experimental techniques", and every failure mode
in the modules ahead traces back to some line in this list.

## Recap

- Crystallography measures diffraction intensities and must solve the phase
  problem; the deposited model is a refinement product constrained by
  stereochemical priors.
- NMR measures distance and angle restraints in solution and deposits an
  ensemble whose spread mixes real flexibility with underdetermination.
- Cryo-EM measures very noisy 2-D projections at unknown orientations, and must
  solve for volume and pose jointly.
- Resolution describes the data's reliable frequency content, established by a
  reproducibility criterion; it is not positional accuracy.
- B-factors, occupancies and missing residues carry information about
  reliability that most training pipelines discard.
- The PDB is redundant and selected, and its selection shapes every model
  trained on it.

Next: a checkpoint on the foundations, then the structure-prediction section
begins with the coevolutionary signal that made learned prediction possible.
