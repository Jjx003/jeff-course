# King & Pawn Endgames — The Exact Layer

## Key squares, the complete table

For a White pawn (Black mirrors), the squares whose occupation by the attacking king wins by force:

| Pawn on | Key squares |
|---|---|
| 2nd–4th rank | The three squares **two ranks ahead** (pawn d4 → c6, d6, e6) |
| 5th rank | The three **directly in front** (d5 → c6, d6, e6) — and the two-ahead ones still work |
| 6th rank | c7, d7, e7 — reaching any, the win is trivial |
| a/h-file | **No key squares if the defender reaches the corner** — the exception rules |

Two lemmas that resolve most practical cases without memorizing more:

- **King on the 6th in front of its pawn = always winning** (any file but rook), regardless of opposition. This is the position to AIM for; opposition is merely the tool that gets you there.
- **Defender directly in front of the pawn with the opposition = draw.** The drawing dance: step straight back only when forced, retake the opposition every time the attacker's king advances.

## Opposition, extended

- **Distant opposition**: kings on the same line an ODD number of squares apart (3 or 5) — the same "whoever moves concedes" logic at range; the player with it converts to close opposition as the kings approach.
- **Diagonal opposition**: same parity trick on a diagonal; used to sidestep into direct opposition.
- The unifying computation (worth knowing exists, not memorizing): color the square-pairs — if the kings stand on squares of the same color with an even gap... in practice, count: **odd gap on a line = the non-mover has it.** When confused at the board, just play one waiting-ish king move and recount.
- **Triangulation**: the king walks a three-square triangle to return to the same spot with the OTHER side to move — the pawn-endgame version of the rook's waiting move (kings can lose a tempo only via the triangle; a lone defender king often can't). This is zugzwang engineering without a tempo bank, and it wins many K+P positions the naive approach draws.

## Tempo arithmetic: counting a race exactly

When both sides push passers ("who queens first?"), count in this order:

1. Moves for each pawn to promote (including double-step options).
2. Add one if the opponent queens first WITH CHECK (the check costs you a tempo).
3. Check whether either new queen immediately wins the other (a queen on the 8th controlling the opposite promotion square — especially skewers along the diagonal).
4. Remember the freakish saves: a new queen vs a pawn on the 7th supported by its king is usually winning — EXCEPT bishop- and rook-pawns on the 7th, which draw by stalemate tricks. (Deep water; know the flags exist.)

Most club "pawn races" are decided by items 2 and 3, not raw speed — the checks and the first-queen's control matter more than one tempo of pace.

## Why "king first" is so hard to play (and how to make it automatic)

Pushing the pawn is visible progress; walking the king is deferred gratification — a textbook case of chess's action bias. The cure is mechanical: in any pawn-up endgame, before touching the pawn ask, **"is my king on its best square yet?"** Best = a key square, or shouldering the enemy king away from your pawn's path (staying diagonal-adjacent to block his approach — "shouldering" is literally walking your king so his king can't pass, the body-check of chess). Only when the king can't improve does the pawn move. Grandmaster pawn endings often show ten king moves before a single push — now you know they weren't dawdling.

## The 100-year-old classroom examples

Pawn-endgame theory is old enough that its classics have names: the **Réti maneuver** (1921 — the same Réti from the Vienna combination) shows a king catching an "uncatchable" pawn by walking a diagonal that chases two goals at once (approach his pawn AND support yours — the max-metric geometry means the dual-purpose route costs nothing). It's the single most beautiful demonstration that king-distance in chess isn't Euclidean — and it's built entirely from Part I's distance rule. Look it up after this module; you now have every tool it uses.
