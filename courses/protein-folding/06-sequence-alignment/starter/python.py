"""
Pairwise global alignment of two protein fragments using BLOSUM62.
See problem.md for a walk-through of every TODO and the exact expected output.

You do NOT implement the alignment algorithm here: Biopython does that.
Your job is to configure the aligner, read its answer, and count.
"""

from Bio import Align
from Bio.Align import substitution_matrices

# Do not change these: the expected output depends on them.
MB_FRAGMENT = "MGLSDGEWQLVLNVWGKVEADIPGHGQEVL"
HBB_FRAGMENT = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRL"


def main() -> None:
    # TODO 1: Create a PairwiseAligner in 'global' mode, load BLOSUM62, and
    #         set realistic affine gap scores (open=-10, extend=-1).
    #         The Biopython defaults are weak and version-dependent (0 through
    #         1.85, -1 in newer releases), so always set them.
    #         Steps: aligner = Align.PairwiseAligner(), then set
    #           .mode, .substitution_matrix, .open_gap_score, .extend_gap_score
    #         Check: print(aligner.substitution_matrix["W"]["W"])  -> 11.0
    aligner = ...

    # TODO 2: Compute alignments between MB_FRAGMENT and HBB_FRAGMENT,
    #         and grab the top-scoring one.
    #         Steps: alignments = aligner.align(MB_FRAGMENT, HBB_FRAGMENT)
    #                best = the first item of alignments
    #         Check: print(best.score)  -> 30.0
    best = ...

    # TODO 3: Compute identity. Walk the two aligned strings (best[0],
    #         best[1]) and count positions where they are equal AND
    #         neither side is a gap '-'. The denominator for the printed
    #         percentage is the number of non-gap columns (positions
    #         where neither side has '-').
    #         Tip: zip(best[0], best[1]) gives one (a, b) pair per column.
    #         Check on the toy rows "A-C" / "AGC" first: 2, 2, 3.
    #         Check: print(matches, non_gap_columns, aln_length)  -> 10 30 31
    matches = ...
    non_gap_columns = ...
    aln_length = ...

    # TODO 4: Print the required output. See problem.md for the exact
    # header lines, then print(best) for the alignment block, then the
    # Score / Identity / Alignment length lines.
    # Remove your "Check" prints before you Submit.

    print("Aligning MB_fragment vs HBB_fragment")
    print("Substitution matrix: BLOSUM62")
    print("Mode: global")
    print()
    print("Alignment:")
    # print(best, end="") here  (the block already ends with a newline)
    # then the numeric summary lines, e.g. print(f"Score: {best.score:.1f}")


if __name__ == "__main__":
    main()
