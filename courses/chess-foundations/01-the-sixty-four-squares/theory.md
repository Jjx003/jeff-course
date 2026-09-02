# The Grid — Deeper Structure

## Counting the board's geometry

A few counts worth knowing, both as trivia and as visualization scaffolding:

- **Files:** 8. **Ranks:** 8. **Squares:** 64 — 32 light, 32 dark, always.
- **Diagonals:** 26 in total (13 in each direction). They range in length from 2 squares (like a7–b8) to 8 squares (the two long diagonals).
- Every square sits on **exactly one file, one rank, and two diagonals** (one of each direction). A corner square's two diagonals are the long diagonal and a 1-square stub that doesn't exist — corners effectively sit on one real diagonal, which is part of why pieces are weak in corners.

## Distance on the board

Chess has its own geometry. The **king-move distance** (how many king steps between two squares) is the *maximum* of the file difference and the rank difference — not the sum:

$$d\big((f_1, r_1), (f_2, r_2)\big) = \max\big(|f_1 - f_2|,\; |r_1 - r_2|\big)$$

From a1 to h8 is $\max(7, 7) = 7$ king moves — the same as from a1 to a8, even though a1–h8 "looks" much farther. Diagonal travel is free for a king. This non-Euclidean fact decides real endgames (you'll meet it again in Part III as the *square of the pawn* rule).

## Why same-parity means dark

Color alternates every step along a rank or file. Start from a1 (dark, file 1 + rank 1 = 2, even sum). Each single step changes the sum file+rank by exactly 1, flipping it between odd and even — and flips the square color. So color is fully determined by the parity of file+rank:

- **file + rank even** (same parity, like a1: 1+1) → **dark**
- **file + rank odd** (different parity, like h1: 8+1) → **light**

This is the formal version of the parity trick, and it explains why diagonals are one color: a diagonal step changes both file and rank by 1, so the sum changes by 0 or 2 — parity never flips.

## FEN: how this course writes positions down

Every diagram in this course is generated from a **FEN string** (Forsyth–Edwards Notation), the standard one-line description of a chess position. You'll see them in the fences of the course source, and later modules teach you to read them. A quick preview of the first field:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

- The board is written **rank 8 down to rank 1**, ranks separated by `/`.
- Letters are pieces (`k`ing, `q`ueen, `r`ook, `b`ishop, `n`knight, `p`awn) — **UPPERCASE = White, lowercase = black**.
- Digits count consecutive empty squares. `8` = an empty rank.
- After the board: whose move (`w`/`b`), castling rights, en-passant square, and two move counters — all covered properly in the notation module.

You don't need FEN yet. It's here so the diagrams aren't magic: everything you see is a position you'll eventually be able to read and write yourself.

## Board vision as a measurable skill

Square-naming speed is one of the few chess skills you can measure directly, and it improves embarrassingly fast with focused reps. Typical progression on name-that-square style drills:

| Stage | Time per square | What it feels like |
|---|---|---|
| Untrained | 4–8s | Counting files from the a-file every time |
| A few sessions | 2–3s | Landmarks appear; counting only near the middle |
| Fluent | under 1.5s | The name is just *there*, both orientations |

The drills after this module track your average response time. Watch it fall — it's the most direct progress bar in chess.
