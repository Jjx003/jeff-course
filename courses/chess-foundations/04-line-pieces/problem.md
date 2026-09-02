# How the Pieces Move I: The Line Pieces

Three of your pieces — rook, bishop, queen — are **sliders**. They don't have a fixed set of destination squares; they own *lines*, and their power at any moment is exactly the set of squares those lines reach before hitting something. Learning to *see the lines* (rather than working out destinations one by one) is the first genuine piece-vision skill.

Three rules govern every slider, no exceptions:

1. It slides any distance along its lines — one square or seven.
2. It **stops at the first piece it meets**. It can never jump.
3. If that first piece is an enemy, the slider may **capture** it by landing on its square (and its line ends there). If it's a friend, the slider must stop *before* it.

Everything else is just which lines each piece owns.

## The rook: files and ranks

A rook slides along its **file** and its **rank** — the straight lines. On an empty board a rook attacks **14 squares from anywhere**: 7 remaining on its file + 7 remaining on its rank. Center or corner, always 14. That uniformity makes rooks the most "honest" piece: no clever squares, just open lines.

```chess
fen: 8/8/8/3R4/8/8/8/8 w - - 0 1
arrows: d5-d8, d5-d1, d5-a5, d5-h5
caption: A rook on d5 owns the d-file and the 5th rank — 14 squares
```

Now add traffic. The rook's reach shrinks to whatever its lines touch first:

```chess
fen: 8/3n4/8/1P1R2p1/8/8/8/8 w - - 0 1
squares: d7, g5
caption: White rook on d5 — it can capture the knight on d7 and the pawn on g5, but its own b5 pawn blocks the rank going left
```

Read the four directions from d5 like a compass sweep — this is the scanning habit to build:

- **Up the d-file:** d6, then the black knight on **d7** — enemy, so d7 is a capture, and the line stops.
- **Down the d-file:** d4, d3, d2, d1 — all reachable.
- **Left along rank 5:** c5, then White's own pawn on **b5** — friend, so the rook stops at c5. b5 is *not* available.
- **Right along rank 5:** e5, f5, then the black pawn on **g5** — capture available, line ends.

That four-direction sweep should become a reflex. The line-vision drill after this module trains exactly it.

## The bishop: diagonals, one color forever

A bishop slides along its two **diagonals**. And because diagonals never change color, a bishop is **stuck on one square color for its entire life**. Each side starts with one light-squared bishop and one dark-squared bishop — that's why losing one of them can leave a permanent hole on that color.

```chess
fen: 8/8/8/8/2B5/8/8/8 w - - 0 1
arrows: c4-g8, c4-a6, c4-a2, c4-h1
caption: A bishop on c4 runs two diagonals — a2–g8 and h1–a6. Every square it will ever touch is light.
```

Unlike the rook, a bishop's strength depends heavily on *where* it stands: from a center square it sees up to 13 squares, from a corner only 7. And its most famous line of work is aiming at a king: the c4-bishop's diagonal **c4–f7** points straight at the weakest square in Black's camp. When the reading on quick checkmates arrives, this bishop will be a recurring criminal.

Blocked diagonals work exactly like blocked files:

```chess
fen: 8/5p2/8/8/2B5/8/8/8 b - - 0 1
squares: f7
arrows: c4-f7
caption: The bishop's line runs d5, e6, f7 — the pawn on f7 is capturable, and the line ends there
```

**Quick self-check** (answer before reading on): can a bishop on c1 ever capture a piece standing on g6? — c→g is 4 files, 1→6 is 5 ranks. Not equal, so g6 isn't on any diagonal from c1... but wait, that's the *one-move* answer. Over several moves a bishop can reach any square **of its color**: c1 is dark (3+1 even), g6 is light (7+6 odd). So the true answer is *never in any number of moves*. Both layers of that check — the distance test and the color test — are drill material.

## The queen: both line sets at once

The queen is just rook + bishop welded together: files, ranks, and diagonals. From the center of an empty board she covers **27 squares** — more than a quarter of the board.

```chess
fen: 8/8/8/3Q4/8/8/8/8 w - - 0 1
arrows: d5-d8, d5-d1, d5-a5, d5-h5, d5-a8, d5-h1, d5-a2, d5-g8
caption: A queen on d5 — eight rays. On an empty board: 27 squares.
```

Two consequences of that power:

- **She's too valuable to trade or harass.** Worth about 9 pawns, she must retreat from attacks by cheaper pieces — which costs you time. Developing the queen early *feels* aggressive and usually just donates tempo to the opponent chasing her. (Part III's opening principles make this precise.)
- **She's the mating piece.** Most basic checkmates use the queen's unique ability to cover a whole rank *and* the diagonal escape squares at once.

## Seeing sliders: the skill, stated plainly

When you glance at a position, every slider on the board is *permanently* radiating its lines — attack and defense flow along them continuously, not just when it's that piece's turn. Beginner blunders are overwhelmingly "I didn't see that the bishop way over there covered this square." The fix is mechanical, not magical:

> For each enemy slider, trace its rays to the first blocker — every time the position changes.

That sounds slow. It *is* slow, for now. The drills compress it: line-vision reps until "does the bishop on b2 see g7?" answers itself. (b→g is 5 files, 2→7 is 5 ranks — yes, same diagonal, the long dark one. You'll do hundreds of these.)

**One more habit before the drill:** when a piece moves, two things change — the squares it *now* sees, and the lines it *un-blocks* behind it. Sliders make "discovered" effects possible: moving one piece can unmask an attack from another. That idea becomes a weapon in Part II (discovered attacks). For now, just notice it: every move opens and closes lines all over the board.

**Next:** the line-vision drill — then the jumping and stepping pieces.
