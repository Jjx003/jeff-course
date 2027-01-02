Several modules of architecture. Now thirty lines of Python that turn a string into
a structure you can open in PyMOL. It is worth noticing how ordinary this feels,
and how extraordinary it would have seemed in 2019.

## What to build

Load ESMFold, fold the same 30-residue myoglobin fragment from modules 11–12,
and print:

1. Time to load the model — dominated by download and disk I/O on the first run.
2. Time for the forward pass: the actual folding.
3. Mean pLDDT across all residues.
4. The first 8 lines of the predicted PDB string.

![Myoglobin structure, PDB ID 1MBN](/courses/protein-folding/myoglobin-1mbn.png)

*The exercise folds a short myoglobin fragment; this is the full reference
protein. Structure image from PDBe/RCSB PDB, PDB ID `1MBN`.*

## Hardware

- **Recommended:** an NVIDIA GPU with ≥ 16 GB VRAM. With the backbone in FP16,
  a 30-residue peptide needs roughly **6–7 GB**, and the requirement grows
  quickly with length — theory.md has the table.
- **Acceptable:** ≥ 8 GB VRAM with `model.trunk.set_chunk_size(64)`, trading
  time for memory.
- **Not recommended:** CPU. ESMFold on CPU is upwards of ten minutes per
  protein. Without a GPU, read the code and move to module 20, which runs fast
  on anything.

The HuggingFace port downloads a single **8.44 GB** `pytorch_model.bin` on first
use — the ESM-2 3B backbone plus the 690 M-parameter folding trunk and structure
module. That is the paper's model, not a reduced variant; see module 18.
Subsequent runs are instant, since the weights are cached in
`~/.cache/huggingface/`.

Where the 6–7 GB floor comes from, with plain arithmetic: FP16 stores each
number in 2 bytes, against 4 for ordinary 32-bit floats. About 3 billion
backbone weights × 2 bytes ≈ 6 GB before the protein contributes anything.
Length then adds pair tensors with one cell per residue pair, $L^2$ of them:
30 residues give 900 pairs, 300 residues give 90,000. Ten times the length
means a hundred times the pairs.

We use the HuggingFace port (`facebook/esmfold_v1` via
`transformers.EsmForProteinFolding`) rather than the original
`fair-esm` package because the install path is much simpler —
no openfold / nvidia-dllogger pinning headaches.

## The exercise

1. Load ESMFold:

   ```python
   import torch
   from transformers import EsmForProteinFolding

   model = EsmForProteinFolding.from_pretrained(
       "facebook/esmfold_v1",
       low_cpu_mem_usage=True,
   )
   model.eval()
   model = model.cuda()
   model.esm = model.esm.half()  # FP16 backbone for ~10 GB VRAM
   ```

   Optionally set `model.trunk.set_chunk_size(64)` to reduce the
   structure-module memory at the cost of slightly slower inference.

2. Fold the sequence:

   ```python
   sequence = "MGLSDGEWQLVLNVWGKVEADIPGHGQEVL"
   with torch.no_grad():
       pdb_str = model.infer_pdb(sequence)
   ```

   `infer_pdb` returns the predicted structure already formatted as
   a PDB string. It internally tokenises the input, runs the model,
   strips the `<cls>` / `<eos>` positions from the output, and
   formats the per-atom coordinates with pLDDT in the B-factor
   column. For batched inputs use `model.infer_pdbs([s1, s2, ...])`.

3. Compute and print stats:

   - Mean pLDDT across all residues. The structure module's output
     stores it in the B-factor column of the PDB; you can parse it
     out with `Bio.PDB` (module 8) or with a quick string scan.
   - Sequence length, time taken, model parameter count.

## Expected output (illustrative)

```text
Loading ESMFold v1 ...
Model loaded in 14.21 s
Parameters: 3,041,250,272

Sequence (length 30):
MGLSDGEWQLVLNVWGKVEADIPGHGQEVL

Folding (FP16 on cuda) ...
Forward pass: 1.23 s

Result:
  Sequence length: 30
  Mean pLDDT:      78.4
  pLDDT range:     [56.3, 89.2]

First 8 lines of predicted PDB:
PARENT N/A
ATOM      1  N   MET A   1      -2.347   1.890  -0.122  1.00 64.21           N
ATOM      2  CA  MET A   1      -1.456   2.701  -0.974  1.00 64.21           C
ATOM      3  C   MET A   1      -0.038   2.140  -0.853  1.00 64.21           C
ATOM      4  O   MET A   1       0.231   1.094  -1.434  1.00 64.21           O
ATOM      5  CB  MET A   1      -1.910   2.788  -2.444  1.00 64.21           C
ATOM      6  CG  MET A   1      -1.012   3.658  -3.314  1.00 64.21           C
ATOM      7  SD  MET A   1      -1.612   3.806  -5.024  1.00 64.21           S
```

(The exact coordinates and pLDDT values vary across versions; this
gives you the shape of correct output.)

The "B-factor" column of the PDB lines (the `64.21` in the example)
holds **pLDDT** — ESMFold reuses that field for its confidence
output. Higher = more confident. Every atom of a residue carries the same
value, so count each residue once when you average, not each atom.

Reading one `ATOM` line left to right: atom serial number (`2`), atom name
(`CA`), residue name (`MET`), chain (`A`), residue number (`1`), then the
x, y, z coordinates in Å (`-1.456 2.701 -0.974`), occupancy (`1.00`), the
B-factor slot (`64.21`), and the element (`C`). In an experimental file that
slot holds a B-factor, a measure of how much the atom smears out in the
crystal. Here it holds the model's confidence instead.

### Confidence is not coordinate error

A mean pLDDT of 78.4 does **not** mean the structure is 78 % correct, and it
does not mean the atoms are off by some number of Ångströms. pLDDT is the
model's prediction of a local-agreement score (lDDT, from *ESMFold:
replacing the MSA with a language model*) that it would get *if* a true
structure were available. Nothing in this exercise compares against a true
structure, so nothing here measures error. Picture two residues: one at
pLDDT 89 could still be misplaced, and one at 56 could happen to be right.
What the numbers support is "trust the 89 region more than the 56 region".
Measuring how far coordinates actually are from a reference is the next
module's job.

## What you should learn

- **One call to `infer_pdb`** is all it takes to fold a protein: no MSA
  search, no alignment database, no Evoformer. What that call runs inside
  is not a single pass — it is ESM-2 3B followed by a 48-block folding
  trunk that **recycles**, exactly as module 18 sets out. What ESMFold
  removes is the MSA, not the depth.
- **pLDDT is your friend.** It tells you which parts of the prediction
  to trust. A typical run on a well-folded peptide gives mean pLDDT
  in the 70-90 range; below 50 means the model has no idea.
- **Memory dominates.** The 30-residue peptide is the easy case — the
  weights alone set a ~6–7 GB floor. Past a few hundred residues the
  $O(L^2)$ terms take over and you need chunked attention; theory.md
  has the table.
- **The output is a standard PDB** — you can open it directly in
  PyMOL, ChimeraX, or any web-based 3-D viewer.

## Common runtime errors

- **`OutOfMemoryError`**: lower the chunk size
  (`model.trunk.set_chunk_size(32)` or `16`), use a shorter sequence,
  or make sure you called `model.esm = model.esm.half()` after moving
  to CUDA.
- **Sequence too long**: very long sequences (> 1500 residues) blow
  up memory regardless of chunk size; ESMFold isn't the right tool
  for them. Split into domains.
- **CPU inference hanging**: this is expected — ESMFold on CPU takes
  10+ minutes. Be patient or wait until you have a GPU.

## Saving the PDB

For real use, save the PDB string to disk:

```python
with open("predicted.pdb", "w") as f:
    f.write(pdb_str)
```

Then drop `predicted.pdb` into PyMOL: `pymol predicted.pdb`. Or open
it in your browser at [https://www.rcsb.org/3d-view](https://www.rcsb.org/3d-view) (paste the file
contents into "Custom data → Upload file"). The 3-D view is the most
satisfying part of this whole module.
