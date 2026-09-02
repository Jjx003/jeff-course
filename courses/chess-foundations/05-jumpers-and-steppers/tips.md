# Jumpers and Steppers — Hints & Habits

## Incremental hints

### Hint 1 — Can't see the knight's eight squares?
Stop tracing L-shapes one by one. See the pattern instead: the knight's landings form a **ring** at distance "2+1" — visually, the 8 squares of a circle radius ~2.24 around it. With practice you perceive the whole ring at once, minus whatever falls off the board. The drill explanations always list the full ring; read them until the ring pops.

### Hint 2 — Knight color check, made automatic
Before *any* "can the knight reach X in one move" question: compare square colors. Same color → no, instantly. Opposite colors → now check the ring. This halves your work forever.

### Hint 3 — Pawn moves keep going wrong?
Say the two verbs separately: pawns **walk** straight, pawns **kill** diagonally. Every pawn error is one verb borrowing the other's geometry. "Can my e4 pawn take his e5 pawn?" — that's walking geometry with a killing intent: no.

### Hint 4 — King steps feel trivial but king rules trip you?
The rules are all *negative space*: it's not where the king can go, it's where he's forbidden. When the drill or a game asks about a king move, scan enemy attacks on the *destination*, not the king's current square. Stepping into a covered square is the #1 illegal-move attempt at every beginner tournament.

## Habits worth stealing

- When an enemy knight lands anywhere near your big pieces, trace its **next** ring immediately — fork prevention is cheaper than fork cure.
- Count knight distance backwards from the target (mark the ring around the target, see if the knight stands on it — that's "1"; ring-of-ring is "2").
- In your own games, before pushing any pawn, remember it can never come back. Pawn moves are the only truly irreversible quiet moves in chess.
