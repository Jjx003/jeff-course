## The lookup table

One-letter codes, three-letter codes, names, and rough side-chain character.
Keep it open; do not memorise it.

| 1-letter | 3-letter | Name | Side-chain character |
|---|---|---|---|
| A | Ala | Alanine | Small hydrophobic |
| R | Arg | Arginine | Positively charged |
| N | Asn | Asparagine | Polar |
| D | Asp | Aspartate | Negatively charged |
| C | Cys | Cysteine | Polar; forms disulfides |
| E | Glu | Glutamate | Negatively charged |
| Q | Gln | Glutamine | Polar |
| G | Gly | Glycine | Smallest; flexible |
| H | His | Histidine | Mostly neutral at pH 7.4; easily protonated |
| I | Ile | Isoleucine | Hydrophobic |
| L | Leu | Leucine | Hydrophobic |
| K | Lys | Lysine | Positively charged |
| M | Met | Methionine | Hydrophobic, sulfur-containing |
| F | Phe | Phenylalanine | Aromatic, hydrophobic |
| P | Pro | Proline | Rigid kink |
| S | Ser | Serine | Polar |
| T | Thr | Threonine | Polar |
| W | Trp | Tryptophan | Aromatic, hydrophobic, largest |
| Y | Tyr | Tyrosine | Aromatic, polar |
| V | Val | Valine | Hydrophobic |

## The six missing letters

`B`, `J`, `O`, `U`, `X` and `Z` are absent from the standard alphabet because
IUPAC reserved them for uncertainty and for two rare extras:

- **B** — `D` or `N`, when the experiment cannot tell which.
- **Z** — `E` or `Q`, same idea.
- **J** — `I` or `L`, which have identical masses and are sometimes
  indistinguishable by mass spectrometry.
- **X** — any amino acid; the wildcard.
- **U** — selenocysteine, a genuine 21st amino acid in a handful of enzymes.
- **O** — pyrrolysine, rarer still, in some archaea and bacteria.

Protein language model vocabularies typically carry the 20 letters plus `X` and a
few of the ambiguity codes, plus the transformer's own `<mask>`, `<pad>` and
`<cls>` tokens. Module 9 takes ESM-2's vocabulary apart token by token.

## The genetic code, compressed

DNA is read in **codons** — nucleotide triplets like `ATG` or `TAC`. Each codon
maps to exactly one amino acid, with a few reserved for "stop". There are
$4^3 = 64$ codons and only 20 amino acids, so the code is **redundant**: most
amino acids have 2–6 codons.

`ATG` encodes methionine wherever it appears in the reading frame, and the first
in-frame `ATG` additionally serves as the start signal — which is why so many
proteins begin with `M`.

**Key idea:** Redundancy is why **synonymous mutations** — DNA changes that leave
the protein unchanged — are so common, and why most random single-letter DNA
changes either do nothing or swap one amino acid for a chemically similar one.
Evolution's mutational neighbourhood is gentler than random.

## pKa: the residues whose charge is negotiable

A few side chains are **titratable** — their charge depends on the local pH.
pH measures how many free protons (`H+`) are around: lower pH, more protons.
A group's **pKa** is the pH at which half its copies carry the extra proton.
Below the pKa it is mostly **protonated** (proton on), above it mostly
**deprotonated** (proton off). Inside a cell, at pH ≈ 7.4:

- `D` and `E` are deprotonated, carrying `−1`.
- `K` and `R` are protonated, carrying `+1`.
- `H` is the interesting one. Its imidazole side chain has a pKa near 6.0, so at
  pH 7.4 it is **mostly neutral** — but a small drop in local pH, or a nearby
  negative charge, flips it to `+1`.

> **Intuition (why histidine is everywhere in active sites):** an enzyme that needs
> to accept a proton at one step and release it at the next needs a side chain
> poised exactly at the boundary. Histidine is the only one of the twenty that sits
> there at physiological pH. Everything else is committed.

## Only L-amino acids

Every amino acid except glycine has a **chiral** alpha carbon — four different
groups attached, so the molecule is "handed" like a left and right glove, and its
mirror image cannot be rotated to match it — so it comes in two
mirror-image forms, L and D. Essentially all amino acids in living proteins are
the **L** form. D-amino acids exist — bacterial cell walls, a few peptide
antibiotics, certain neurotransmitters — but they are rare and specialised. When
you see a protein written as letters, assume L unless told otherwise.

This is not a cosmetic detail: chirality is what makes the Ramachandran plot in
module 2 asymmetric, and it is why right-handed α-helices dominate and
left-handed ones are a curiosity.

> **History:** Why life picked L rather than D is one of the oldest unresolved
> questions in origin-of-life chemistry. Circularly polarised starlight,
> amplification by crystallisation, and pure frozen accident have all been argued
> for. Nobody knows.
