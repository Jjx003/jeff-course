# Line Pieces — Deeper Structure

## Mobility counts (empty board)

| Piece | From a corner | From the center | Range of possible counts |
|---|---|---|---|
| Rook | 14 | 14 | always exactly 14 |
| Bishop | 7 | 13 | 7–13 |
| Queen | 21 | 27 | 21–27 |

The rook's constancy and the bishop's center-dependence explain two classic pieces of advice: *rooks need open files, not central squares* and *bishops want long, unblocked diagonals*. The queen inherits both appetites.

## Why the bishop pair matters

One bishop covers half the board's squares — permanently. Two bishops cover both colors, and together they can sweep the whole board the way a queen does, at a fraction of the price. That's why "the bishop pair" is treated as a small standing advantage (worth roughly half a pawn in open positions): whoever keeps both bishops has no permanent color weakness.

The flip side: with only one bishop, every square of the *other* color is a place your opponent's pieces can sit without ever being challenged by it. Trades that leave you with a "bad" bishop (one hemmed in by its own pawns on its own color) are quietly losing trades.

## X-rays: seeing through the blocker

A slider's line doesn't spiritually end at the first piece — the squares *behind* the blocker are still "X-rayed." The blocker will not stand there forever, and when it moves, the ray snaps through instantly. Three tactical families (all in Part II) are just X-rays with different casts:

- **Pin** — enemy blocker, something valuable behind it → the blocker can't (or shouldn't) move.
- **Skewer** — valuable enemy in front, target behind → the valuable piece must move and expose it.
- **Discovered attack** — *your* piece is the blocker → moving it unmasks the ray as a weapon.

When you trace slider lines in the drills, get in the habit of noting the first blocker *and* glancing one piece beyond it. That one glance is where most intermediate tactics come from.

## Counting a slider's real mobility

A quick way to evaluate "is my bishop good?": count the squares it actually reaches before blockers, and note whether the blockers are permanent (your own pawns fixed on its color = bad) or temporary (pieces that will move = fine). A bishop reaching 2–3 squares behind its own pawn chain is functionally "a tall pawn" — a real positional problem you'll learn to avoid creating in Part III.

## The geometry beneath the drills

Two tests you can always run in your head, no board:

- **Same rook line?** Same file letter or same rank digit. (e2 and e7 — yes. b4 and g4 — yes. c3 and d5 — no.)
- **Same diagonal?** |file difference| = |rank difference|. (b2 and g7: 5 = 5, yes — the long dark diagonal. f1 and a6: 5 = 5, yes — light squares.)

And the color check on top: a bishop can *eventually* reach any square of its own color, and *never* the other 32. If a "can the bishop get there?" question shows opposite colors, the answer is no in any number of moves.
