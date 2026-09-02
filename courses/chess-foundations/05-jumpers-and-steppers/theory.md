# Jumpers and Steppers — Deeper Structure

## Knight distance is weird — the actual numbers

Minimum knight moves between squares on an empty board (a few instructive cases):

| From → To | Looks like | Knight moves |
|---|---|---|
| g1 → f3 | one hop | 1 |
| e4 → d5 | one diagonal step | 2 |
| e4 → e5 | one straight step | 3 |
| a1 → b2 | one diagonal step, in the corner | **4** |
| a1 → h8 | across the whole board | 6 |
| g1 → g8 | up one file | 5 |

Two rules of thumb hold everywhere:

- **Parity:** same-color start and end → an **even** number of moves; opposite colors → **odd**. (Each hop flips color.) This alone eliminates half the wrong answers in the Knight Gym.
- **Nothing on the board is more than 6 knight moves away** — and only a handful of square pairs need 6.

The a1→b2 = 4 case is worth internalizing: near corners, the knight's short-range clumsiness is at its worst, which is exactly where "just fork him!" plans go to die.

## Why 3 knights ≈ 1 queen is a bad trade anyway

The values table says 3+3+3 = 9, yet almost any strong player takes the queen. Piece values assume pieces reach average activity — three knights step on each other's squares, cover overlapping color-flipped rings, and take many moves to regroup. The deeper lesson: **values are a summary of typical mobility and coordination**, not a physical constant. You'll see the same effect with "two minor pieces (6) beat a rook and pawn (6)" in most middlegames — the pair coordinates, the rook waits for open files.

## The pawn's four defensive facts

1. A pawn **defends** the two diagonally-forward squares even when it can't legally move (blocked ahead). Attack maps care about the diagonals, never about the forward square.
2. A pawn **attacks nothing directly in front of it** — a piece can stand nose-to-nose with an enemy pawn in perfect safety (from that pawn).
3. A pawn chain (pawns defending each other diagonally) is strong at the front and weak at the **base** — the rearmost pawn that nothing defends. Attack chains at the base; Part III returns here.
4. **Passed pawns** (no enemy pawn can ever block or capture them on the way to promotion) grow in value every rank they advance — on the 7th they can be worth a piece. The threat of promotion bends whole endgames around a single pawn.

## King safety vs. king power: the switch

The king's value curve over the game is unique. While queens and rooks roam, a wandering king is a target — every check costs you a move at best. But total attacking material declines over the game, and there's a crossing point (usually when queens leave) after which the safest square for the king is *the middle of the board*. Endgame technique — opposition, key squares, escorting pawns — is built on using him as the ~4-point piece he becomes. Players who keep the king cowering in the corner into a pawn endgame lose won positions; it's one of the most fixable endgame leaks.

## Promotion corner cases worth knowing now

- Promotion is **mandatory** — a pawn cannot stay a pawn on the last rank, and it cannot "promote" to a king or stay frozen.
- The promoted piece acts immediately with all its powers (a new queen can be giving check the moment it appears).
- You may promote even with your original queen still on the board — two, three, up to nine queens are legal in theory.
- Underpromotion to a **knight** is the only choice that gives powers a queen doesn't have (the jump / the fork). Underpromotion to rook or bishop is essentially always about *avoiding stalemate* — the queen would freeze the enemy king, the weaker piece doesn't.
