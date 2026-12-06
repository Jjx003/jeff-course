## Three habits to take from this module

**Pitfall (the "solved" narrative):** static single-chain prediction is solved.
Dynamics, multi-state proteins, assemblies and design are not. Anyone who uses
"AlphaFold solved protein folding" as the end of an argument rather than the
beginning of one is skipping the interesting part.

**Pitfall (unblinded accuracy numbers):** if a paper reports high accuracy on a
benchmark that is not CASP, CAMEO, or some other genuinely temporal split, assume
leakage until shown otherwise. Module 24 has the 2026 literature on exactly how
badly this bites for co-folding models — a model can score 76 % on a curated
benchmark and 40 % on live targets.

**Pitfall (the PDB is not a sample of protein space):** soluble globular proteins
are predicted much more reliably than membrane proteins, disordered regions or
transient complexes, and the confidence score only partly warns you.

## Going deeper

- Jumper et al., *Highly accurate protein structure prediction with AlphaFold*,
  Nature 2021 —
  [s41586-021-03819-2](https://www.nature.com/articles/s41586-021-03819-2). The
  paper. Dense; read it after modules 15–16, not before.
- Lin et al., *Evolutionary-scale prediction of atomic-level protein structure*,
  Science 2023 —
  [10.1126/science.ade2574](https://www.science.org/doi/10.1126/science.ade2574).
  The ESMFold paper, and the source for essentially every ESMFold number in this
  course.
- Hayes et al., *Simulating 500 million years of evolution with a language model*,
  Science 387:850–858 (2025);
  [preprint and launch post](https://www.evolutionaryscale.ai/blog/esm3-release).
  The esmGFP case study.
- [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/) — over 200
  million predicted structures, searchable by gene name or UniProt ID, with pLDDT
  colouring in the viewer.
- [CASP results](https://predictioncenter.org/) — every historical score and
  target. The CASP16 assessment papers (*Proteins*, vol. 94 issue 1, 2026) are the
  current state of the art on what is and is not solved; module 24 summarises them.
- Mohammed AlQuraishi,
  [*AlphaFold2 @ CASP14: It feels like one's child has left home*](https://moalquraishi.wordpress.com/2020/12/08/alphafold2-casp14-it-feels-like-ones-child-has-left-home/)
  — the best contemporaneous account of what December 2020 felt like from inside
  the field. Read it for the mood, which no paper captures.
