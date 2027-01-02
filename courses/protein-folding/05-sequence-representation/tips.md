## Hints

1. The starter already imports `SeqIO` and `io`. Wrap the FASTA string in
   `io.StringIO`, pass it to `SeqIO.parse`, and take `list(...)[0]`.

2. `record.description` is the full header with the `>` already stripped, which
   is exactly what the expected output wants. Print it directly.

3. Counts are one line: `collections.Counter(str(record.seq).upper())`. The
   starter comment omits `.upper()`; on this all-upper-case input the result is
   the same, but keep the habit.

4. The formatting is fussy on purpose — matching exact output is a skill:

   ```python
   for aa in sorted("ACDEFGHIKLMNPQRSTVWY"):
       count = counts.get(aa, 0)
       pct = 100.0 * count / length
       print(f"  {aa}: {count:>3} ({pct:>5.1f}%)")
   ```

   `:>3` right-aligns the count in three characters; `:>5.1f` right-aligns the
   percentage in five, decimal point included.

5. `counts.most_common(1)[0]` returns a `(letter, count)` tuple.

6. Hydrophobic fraction:

   ```python
   HYDRO = set("AVLIMFW")
   hydro_pct = 100.0 * sum(counts[a] for a in HYDRO) / length
   ```

## Sanity checks

- The twenty counts should sum to the sequence length. Human myoglobin contains
  only standard residues — no `X`, no selenocysteine — so nothing should be
  unaccounted for.
- The twenty percentages should round to 100.0.
- The most frequent residue should be `K`, with 20 copies. If it is not, you are
  probably counting the header or the newlines — count `str(record.seq)`, not the
  raw `FASTA` string.

## Traps

**Pitfall (soft-masked lowercase):** some FASTA files lowercase low-complexity
regions as a masking convention. `Counter` will happily give you separate `l` and
`L` entries and your percentages will quietly be wrong. Always `.upper()` before
counting.

**Pitfall (the letters that are not residues):** real sequences contain `X` (any),
`B`, `Z`, `*` (stop) and `-` (alignment gap). Decide up front whether your code
skips them, errors on them, or counts them — and then be consistent, because
"percentage of residues" means something different under each choice.

**Pitfall (`record.id` is not the accession):** Biopython takes the first
whitespace-separated token as the id, which for a UniProt header is the whole
`sp|P02144|MYG_HUMAN` string. If you want the bare accession you have to split on
`|` yourself.

## Variations worth five minutes

Once the exact output matches, break it:

- `ProteinAnalysis(...).molecular_weight()` — about 17,184 Da for human myoglobin.
- `.gravy()` — negative, confirming it is soluble.
- `.isoelectric_point()` — the pH at which the net charge is zero; around 7 for
  myoglobin, close to cellular pH. Proteins are usually *least* soluble near their
  pI, so myoglobin's solubility comes from its many charged surface residues
  rather than from a large net charge.
- Swap in a **membrane** protein such as bacteriorhodopsin and watch the
  hydrophobic fraction jump past 50 %. That single number is a usable membrane
  detector, and it is a nice demonstration that composition carries real signal
  before any model is involved.

Next: pairwise alignment — line `MGLSDGEW…` up against a distant evolutionary
cousin and see what BLOSUM62 makes of it.
