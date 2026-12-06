## Hints

1. Parse into a `MultipleSeqAlignment`:

   ```python
   from io import StringIO
   from Bio import AlignIO
   align = AlignIO.read(StringIO(MSA_FASTA), "fasta")
   n_seqs = len(align)
   n_cols = align.get_alignment_length()
   ```

2. `align[:, i]` returns column `i` as a string — exactly what `Counter` wants:

   ```python
   from collections import Counter
   column = align[:, i]      # e.g. 'VVMVVV'
   counts = Counter(column)
   ```

3. Entropy in bits:

   ```python
   import math
   H = -sum((n / n_seqs) * math.log2(n / n_seqs) for n in counts.values())
   ```

4. `counts.most_common(1)[0]` gives the `(letter, count)` tuple.

5. For the top-5 list, collect
   `(entropy, col_idx, letter, count)` tuples, sort by `(entropy, col_idx)`, and
   take the first five.

6. Formatting: `Col {i:>2}  H={H:.4f}  most_common={letter} ({count}/{N})`. Two
   spaces between the column index and `H=`; entropy to four decimals; index
   right-aligned to width two.

## Sanity checks

- The ten perfectly conserved columns should be exactly `0.0000`. A `nan` means
  you iterated over all twenty amino acids and hit $\log 0$ — `Counter` only
  holds residues that actually appear, so stick to it.
- Total information content $\sum_i (\log_2 20 - H_i) \approx 78.5$ bits for this
  alignment. Do not print it; use it as a check.
- The top-5 list should be columns `1, 2, 5, 6, 9` carrying `L S D K V`. If you
  get `H W K V A` you are sorting on entropy alone and not breaking ties on
  column index.

## Traps

**Pitfall (ties are the interesting part of this exercise):** ten of twenty
columns have entropy exactly zero, so "the five most conserved" is entirely
determined by the tie-break. Sorting on a float and hoping is how you get a
result that changes between Python versions. Sort on `(entropy, col_idx)`
explicitly.

**Pitfall (six sequences is not a sample):** a 5/1 split scores 0.65 bits, which
sounds meaningfully different from 0, but with six sequences that is one dissenter.
Real conservation analysis needs hundreds of *effective* sequences, and the word
"effective" is doing work — see the reweighting note in theory.md.

## Going deeper

- [HHblits](https://github.com/soedinglab/hh-suite) — the quality bar for MSA
  construction; emits Stockholm format, convertible to FASTA.
- [jackhmmer / HMMER](http://hmmer.org/) — the canonical iterative HMM search,
  and part of AlphaFold2's pipeline.
- [MMseqs2](https://github.com/soedinglab/MMseqs2) — far faster at similar
  recall. **ColabFold** uses it to build AlphaFold2-quality MSAs in seconds
  through its hosted server at `api.colabfold.com`. That is an API endpoint,
  not a web page — opening it in a browser gives you a 404, which is expected.
  Drive it from the [ColabFold notebook](https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb)
  instead. This is the practical route if you want a real MSA today without
  installing anything.
- Schneider & Stephens, *Sequence logos: a new way to display consensus
  sequences* (1990) — the origin of both the logo and the bits formulation.
- [Pfam](https://www.ebi.ac.uk/interpro/entry/pfam/) — curated pre-built
  alignments for every known protein family, each with its own logo.

## Things to try once it passes

1. Introduce a gap column — replace one residue per sequence with `-` — and see
   what your entropy does with it. Then implement strategy 2 from theory.md and
   compare.
2. Compute the frequency-of-most-common-residue score and confirm it tracks
   $-H$ closely here. The two diverge most for columns with three or more
   equally frequent residues, which this tiny alignment does not contain.
3. Pull the real globin seed alignment, Pfam `PF00042`, and run the same
   computation over thousands of sequences. The conserved core — including the
   `WGK` tryptophan from module 6 — shows up as a long low-entropy stretch, and
   the contrast with the surface loops is much starker than anything six
   sequences can show you.

Next: parsing real three-dimensional structures out of PDB files.
