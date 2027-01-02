**What does “inverse” mean?** If you know a word, you can count its letters. If you only know the count, you cannot recover a unique word. Reversing a question does not guarantee a single correct answer.

The same distinction matters here: agreement with a reference sequence and agreement with a shape are different claims. In particular, the starter’s **stub** is a placeholder. It does not read the geometry. Its output illustrates the reporting format, not evidence that a model learned the relationship.

## What to build

Run **inverse folding** on a small backbone: given fixed 3-D coordinates for
N, CA, C and O only, generate candidate sequences that should fold into roughly
that shape. Print each candidate's summed per-residue log-probability and its
**recovery** — percent identity to the wild-type sequence.

Modules 11–19 went `sequence → structure`. This goes `structure → sequence`.
Together they let you **redesign** a protein: take a shape you like, generate
sequences for it, score them with module 22's PLL, and pick what goes to the
bench.

![Ribbon view of lysozyme, a mixed alpha-beta fold with four disulfide bridges](/courses/protein-folding/lysozyme-1lyz.png)

*Inverse folding starts from a backbone like this one and asks which sequences
are compatible with the shape. Structure image from PDBe/RCSB PDB, PDB ID
`1LYZ`.*

## What the real model sees

Two design decisions carry most of ProteinMPNN's behaviour, and the figure is
both of them:

![Two panels. Left, a synthetic sixty-residue alpha-carbon helical hairpin, drawn on its side, with every residue joined to its twelve nearest neighbours in space by faint grey edges (the released model uses forty-eight), including edges across the hairpin, showing that the input is a spatial graph rather than a chain. Right, a bar chart of a random decoding order over twenty-four positions, with an explanation that randomising the order is what allows any subset of positions to be held fixed.](/courses/protein-folding/21-proteinmpnn.svg)

The encoder sees a **k-nearest-neighbour graph in space**, and its edges carry
geometry — distances and orientations — not residue identities. It structurally
cannot cheat by reading the original sequence, because the original sequence is
not in the input.

The decoder uses a **random decoding order**, resampled every run. That is the
paper's key idea and the reason the same trained model can do partial redesign,
fixed-position design and symmetric multi-chain design. Theory.md explains why.

![Lysozyme structure, PDB ID 1LYZ](/courses/protein-folding/lysozyme-1lyz.png)

*Inverse folding starts from a backbone like this and asks which amino-acid
sequences are compatible with the shape. Structure image from PDBe/RCSB PDB,
PDB ID `1LYZ`.*

## Setup

- **Hardware**: the starter ships a deterministic NumPy stub that
  runs in a few milliseconds on CPU — no GPU required. The
  *real* ProteinMPNN model (used optionally as an extension)
  needs an NVIDIA GPU with ~2 GB VRAM. ProteinMPNN is small by
  ML standards — ~1.7 M parameters.
- **Software**: ProteinMPNN ([https://github.com/dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN)).
  Install instructions (only needed if you want to swap out the stub):

  ```bash
  git clone https://github.com/dauparas/ProteinMPNN
  python ProteinMPNN/protein_mpnn_run.py --help
  ```

  **Pitfall:** there is no `pip install`. The repository has no `setup.py` and
  no `pyproject.toml` — it is not a package, and both `pip install -e .` and
  `pip install git+...` will fail. You clone it and run
  `protein_mpnn_run.py` directly, which is what the README says.

  It is **MIT-licensed** and ships weights trained at four backbone-noise
  levels (0.02, 0.10, 0.20 and 0.30 Å) plus a `soluble_model_weights/`
  directory. The noise level is a real knob: more training noise gives you a
  model more tolerant of imperfect backbones, which matters when the backbone
  came out of a generative model rather than a crystal.

  If you cannot get it running, the **stub fallback** in the starter exercises
  the same data flow.

- **Inputs**: a small PDB structure (we embed a 12-residue toy
  backbone in the script) and a wild-type reference sequence.

## The stub fallback

If ProteinMPNN isn't installed (or `import protein_mpnn` fails),
the script falls back to a **stub** that simulates the inverse-folding flow:

1. For each of 5 candidates, walk the sequence position by position.
2. At each position, sample a residue from a backbone-conditioned
   distribution (we fake this with a slight bias toward the WT
   residue plus Gaussian noise).
3. Sum `log p(aa | backbone)` to get the candidate's total
   log-probability.
4. Report the candidate, its log-prob, and its recovery to WT.

The stub does not predict sequences from backbones — it exists so you can
exercise the data flow. Real ProteinMPNN recovers **52.4 %** of native residues
on 402 monomer backbones, against Rosetta's 32.9 %. The stub is nowhere near
that — with the default bias it recovers roughly 20 % on average, against the
5 % you would get from uniform sampling. It is a data-flow exercise, not a
model.

## What you should produce

```text
ProteinMPNN inverse folding (stub fallback)
Backbone: 12 residues (chain A)
Wild-type sequence: MAEGLKWIVASR

Sampling 5 candidates at temperature = 1.0 ...
  1. AAARGKWILALT  log_prob = -22.039  recovery =  5/12 ( 41.7%)
  2. NMPSHEWYSRVQ  log_prob = -28.316  recovery =  1/12 (  8.3%)
  3. IGQSYQWCIMGC  log_prob = -25.128  recovery =  1/12 (  8.3%)
  4. AGIGQFEVVTGL  log_prob = -33.344  recovery =  2/12 ( 16.7%)
  5. SIGMMYWVVKGR  log_prob = -21.485  recovery =  3/12 ( 25.0%)
```

Those are the reference solution's exact numbers — the stub seeds NumPy per
sample, so it is deterministic. Your own implementation will differ, because
the sequences depend on how many draws you take and in what order. The platform
does **not** grade exact values; `expected_output` is omitted. What should match
is the *shape*: recovery well above the 5 % you would get by chance, well below
100 %, and log-probabilities becoming more negative as recovery falls.

## Things to read off the output

- **Recovery** — fraction of positions where the sampled sequence
  matches the wild-type. Real ProteinMPNN typically achieves 40-60
  % on standard benchmarks; that's a noisy but useful proxy for
  "are we sampling biologically reasonable sequences?"
- **Log-probability** — total log-probability of the sampled
  sequence under the model. Higher (less negative) means the model
  is more confident the sequence will fold into the given backbone.
- **Sampling temperature** — the script samples at $\tau = 1.0$. Real
  ProteinMPNN runs typically use $\tau = 0.1-0.3$ for high-quality
  designs and $\tau = 1.0$ for diversity.

### Modern successor: LigandMPNN

The Dauparas / Baker lab published **LigandMPNN** (Nature Methods,
2025), a ProteinMPNN successor that adds small-molecule, nucleotide,
and metal-ion context to the input. The recovery jumps at constrained
sites are substantial — 63 % vs 50 % for small molecules, 50 % vs 35 %
for nucleotides, and **77 % vs 36 % for metals** — and LigandMPNN has
been used to design 100+ experimentally-validated binding proteins. A
parallel **SolubleMPNN** variant fixes plain ProteinMPNN's surface-
hydrophobic bias for cytosolic designs. For new work in 2026,
LigandMPNN is the right default whenever the binding site contains a
ligand or cofactor; ProteinMPNN remains the choice for plain backbones.
Module 29 covers the frontier of structure-aware design tools.

## What you should learn

- **Inverse folding is the dual problem.** Forward folding asks
  "what structure does this sequence make?"; inverse folding asks
  "what sequences fit this structure?". Both are learned by similar
  encoder-decoder transformers, just with different I/O.
- **Recovery as a benchmark.** Inverse folding is hard to evaluate
  because there are *many* valid sequences for any given backbone.
  Recovery (against the wild-type sequence) is a tractable proxy
  but mis-specifies the goal — the model isn't *trying* to recover
  WT exactly.
- **Connecting the loop.** ProteinMPNN -> ESMFold -> ESM-2 PLL is
  a complete *design* loop: sample sequences for a backbone, fold
  them, check that the fold matches the input backbone, and score
  the sequences with a fitness proxy. This is what de novo protein
  design pipelines look like in 2024-2025.
- **The Cradle pipeline (module 26) uses a similar pattern,** but
  conditioned on assay data instead of pure log-probabilities.

## Why expected_output is omitted

Three sources of variation:

1. The stub's random seed is set, but FP arithmetic across NumPy
   versions can drift in the 5-6th decimal.
2. Real ProteinMPNN inference is GPU-non-deterministic at the same
   level.
3. Different ProteinMPNN versions have different defaults (chunk
   sizes, masks).

The platform handles missing expected output gracefully and
returns a "pending" verdict.
