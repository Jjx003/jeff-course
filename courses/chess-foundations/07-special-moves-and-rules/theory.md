# Rules — Edge Cases & Deeper Reasons

## Castling: the complete legality table

For White kingside (O-O), every row must be true:

| Condition | Checked squares |
|---|---|
| King never moved | e1 history |
| h-rook never moved | h1 history |
| Squares between empty | f1, g1 |
| King not in check now | e1 not attacked |
| King's path safe | f1, g1 not attacked |

Queenside (O-O-O) swaps in: a-rook history; **b1, c1, d1 empty**; **d1, c1 not attacked**. The asymmetry — b1 must be empty but may be attacked — exists because the king never touches b1; only the rook does, and rooks don't care about safety.

Frequently missed consequences:

- Losing castling rights is **permanent and per-rook**. Ra1–b1–a1 looks like nothing happened; queenside castling is nonetheless dead forever.
- You cannot castle *out of* check, *through* check, or *into* check — but you can castle **again into a future** where the previously-attacking piece has been dealt with. Rights survive checks; only movement kills rights.
- Castling is a **king move** for touch-move purposes: king first, always.

## En passant: why the details are what they are

The rule's shape falls directly out of its purpose (preserving the pre-double-step balance of pawn structures):

- Capturable **as if it had moved one square** — you take on the *skipped* square, not where the pawn landed.
- **One-move expiry** — otherwise the threat would haunt the position indefinitely, which the double-step's inventors never intended.
- Only **pawns** capture en passant. A rook watching the skipped square gets nothing.

A genuinely strange corner: en passant can be the **only legal move** in a position, and it can even be temporarily illegal because capturing would expose your own king on the 5th rank (the pin runs through both pawns). Engines and arbiters handle this correctly; humans get to enjoy it as a curiosity. (Our engine handles it — that scenario is in its test suite.)

## Check machinery: double check

A **discovered check** happens when moving one piece unmasks a slider's check. If the moving piece *also* gives check, that's **double check** — two attackers at once. Against double check, blocking and capturing are both useless (you can't answer two lines with one act): **the king must move**. This makes double check the most forcing move in chess, and it stars in several classic mating patterns you'll meet in Part II.

## Stalemate as a defensive weapon

Stalemate isn't only a blunder to avoid — down hopeless material, it's a resource to *aim for*. Classic tricks:

- **The mad rook**: a lone rook checks the enemy king forever; capturing it stalemates the owner. Draw.
- **Wrong-colored bishop**: K + B + rook-pawn vs K is a DRAW if the bishop doesn't control the promotion corner — the defender parks in the corner and any pawn advance stalemates.
- Sacrificing your last mobile piece so that *nothing you have can move*.

The habit from the main article, restated as a rule of technique: **in won positions, prefer moves that give check or leave the enemy king at least two legal replies.**

## Threefold and fifty-move: precision points

- "Same position" for repetition means same piece placement, **same side to move**, same castling rights, and same en-passant availability. The positions don't need to be consecutive.
- The fifty-move counter resets on **any** pawn move or **any** capture by either side. (This course's engine tracks it as the "halfmove clock" — the fifth field of every FEN you've been seeing.)
- Both rules are **claims**, not automatic, over the board — though online sites usually auto-apply them. (Arbiters also have 75-move/fivefold auto-draw rules; not worth memorizing.)

## Why the king is never captured

Checkmate ends the game *before* the capture could happen, and every rule about check exists to keep the king's capture impossible rather than merely punished. This isn't pedantry — it's why "leaving your king in check" is an illegal move rather than a losing one, and why stalemate is a draw: the defender has no legal move, but nothing has actually happened to his king. The entire rulebook is consistent on this one principle.
