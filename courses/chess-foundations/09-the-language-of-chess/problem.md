# The Language of Chess: Notation

You already know the coordinates. Notation is just the grammar wrapped around them — and once it's fluent, something better than record-keeping unlocks: **you can replay chess in your head from text alone**. Every book, every video, every analysis of your own games speaks this language. So does the rest of this course.

The system is called **standard algebraic notation** (SAN). One move takes a few characters.

## The core: piece letter + destination

A move names *what moved* and *where it landed*:

| Piece | Letter |
|---|---|
| King | **K** |
| Queen | **Q** |
| Rook | **R** |
| Bishop | **B** |
| Knight | **N** (K was taken) |
| Pawn | *no letter at all* |

- **Nf3** — a knight moved to f3.
- **Be7** — a bishop to e7.
- **e4** — no letter, so *a pawn* to e4. Pawn moves are just the destination square, which is why chess scores are full of bare squares.

Where the piece *came from* is usually omitted — the position makes it obvious, and your job as a reader is to find the one piece that could have gone there. That "find it" step feels like work now; it is precisely the visualization exercise that makes notation training so valuable.

## Captures: x marks the kill

A capture inserts **x** before the destination:

- **Nxe5** — knight takes whatever stood on e5.
- **Bxf7** — bishop takes on f7.
- **exd5** — a *pawn* capture: pawns have no letter, so they're named by the **file they left**. The pawn from the e-file captured on d5. This is also how en passant is written (the destination is the skipped square), sometimes with an optional "e.p."

## Checks, mates, and results

- **+** after a move: check. **Qh5+**.
- **#** after a move: checkmate. **Qxf7#**.
- Game results: **1-0** (White wins), **0-1** (Black wins), **½-½** (draw).
- Annotators' seasoning you'll meet in books: **!** good move, **!!** brilliant, **?** mistake, **??** blunder, **!?** interesting, **?!** dubious. These are opinions, not moves.

## The special moves

- **O-O** — kingside castling. **O-O-O** — queenside. (Letters O, though you'll see zeros in the wild.)
- **e8=Q** — promotion: pawn to e8, becoming a queen. With a capture and check: **exd8=Q+**.

## Disambiguation: when two pieces could both go there

If two identical pieces can reach the same square, add the departing **file**; if they share a file, the departing **rank**; in the freak case where neither settles it (three queens...), the full square:

```chess
fen: 4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1
squares: d2
caption: Both knights can reach d2 — so "Nd2" is illegal to write. Name the file: Nbd2 or Nfd2.
```

- **Nbd2** — the knight *from the b-file* went to d2.
- **R1e2** — rooks doubled on the e-file; the one *from rank 1* moved.
- Pawn captures come pre-disambiguated — **exd5** vs **cxd5** already name the file.

Writing disambiguation correctly is a favorite of the notation drill, because getting it right forces you to notice *both* pieces — a two-for-one vision exercise.

## Reading a game score

A score is numbered move pairs — White's move, then Black's:

> **1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6**

When a comment interrupts and the text resumes with Black's move, an ellipsis holds White's place: **4... Nf6**. Read "4... Nf6" as "Black's fourth move was Nf6."

Here's that score, played out:

```chess
fen: r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4
caption: After 1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 — the Italian Game
```

Try the loop that turns reading into fluency (this is the *practice method*, so do it now, slowly):

1. Read one move, e.g. **2. Nf3**.
2. *Before looking anywhere*, answer: which piece could do that? (The g1-knight — b1's knight can't reach f3.)
3. Say the from-square out loud: "g1 to f3."
4. Only then advance and check.

Ten minutes of this per day builds the skill you said you wanted: **hearing "Nf3" and seeing the board change in your head.** The Notation Sprint drill and the Blindfold modules automate the reps.

## FEN: a whole position in one line

Notation records *moves*; **FEN** records a *position* — one line of text, six fields, and it's what powers every diagram in this course. The starting position:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

1. **Board**, rank 8 to rank 1, `/` between ranks. Letters = pieces (UPPERCASE White, lowercase black), digits = that many empty squares.
2. **Side to move**: `w` or `b`.
3. **Castling rights** still alive: `KQkq` (White O-O, White O-O-O, black o-o, black o-o-o), or `-` for none.
4. **En passant target**: the skipped square if a double-step just happened (e.g. `e6`), else `-`.
5. **Halfmove clock**: moves since the last pawn move or capture — the fifty-move rule's counter.
6. **Fullmove number**: starts at 1, ticks after each Black move.

Read this one — cover the diagram and decode the first field by hand, rank by rank, before peeking:

```chess
fen: 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 30
caption: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 30" — decode it, then check yourself
```

`6k1` = six empties, black king g8, one empty. `5ppp` = f7-g7-h7 black pawns. Four empty ranks. `5PPP` = White's f2-g2-h2. `3R2K1` = rook d1, king g1. White to move — and if you did last module's reading, your back-rank alarm should already be ringing.

**Why FEN matters to you specifically:** being able to *write* a position as FEN and *rebuild* a position from FEN is board visualization with a progress bar. It's the same mental act as blindfold play, but checkable. The blindfold modules ahead lean on it.

**Next:** the Notation Sprint drill, then a flashcard deck that makes squares, values, and symbols permanent.
