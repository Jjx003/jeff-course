# Notation — Hints & Practice Ladder

## Incremental hints

### Hint 1 — "Which piece went there?" takes forever
Narrow before you search: the piece letter tells you what to look for, and there are at most two or three of them. For **Nf3**, don't scan the board — recall where the knights *are* and test each against the ring. Notation reading is piece-location memory plus one reach-check, nothing more.

### Hint 2 — Pawn captures confuse you (exd5?)
Read the file letter as the pawn's home street: "the e-pawn took on d5." Pawns only ever capture one file left or right, so `exd5` fully determines everything: pawn stood on e4, victim stood on d5. (Or e6→d5 as Black — whose move it is settles that.)

### Hint 3 — You keep writing Nd2 when it's Nbd2
Before writing any piece move, glance for its **twin**: the other knight, the other rook. If the twin could also make the move, add the file. The habit of one twin-glance per move is cheap and, incidentally, is also how you stop missing your opponent's *other* piece in games.

### Hint 4 — FEN feels like tax paperwork
Decode it in two passes. Pass one, just the kings and pawn skeletons (`k`, `K`, `p`, `P`) — that's the position's shape. Pass two, place the pieces. Writing FEN goes the same way: pawns first, then pieces, then the four little fields.

## The practice ladder (from "reads haltingly" to "sees the game")

1. **Follow with a board** — play through a printed game moving pieces (or use free play against Percy and keep score yourself).
2. **Predict-then-check** — the loop from the reading: say the from-square before verifying. This is where the Notation Sprint drill lives.
3. **Two-move buffer** — read two moves, update your head twice, then check both at once.
4. **Diagram hopping** — chess books print diagrams every few moves; read the moves between diagrams blind and use each diagram as your answer key. This is the classic self-taught blindfold ramp.
5. **Full blindfold replay** — the target. The Blindfold Basics module gives you the scaffolding.

## Going deeper

- Keep score of one full free-play game per session by hand (paper or notes app). Writing SAN in real time cements it faster than any amount of reading.
- Famous test line for yourself: **1. e4 e5 2. Nf3 Nc6 3. Bb5 a6** — if you can see *why* "3... a6" attacks the bishop without a diagram, notation is doing its job. (That's the Ruy Lopez, and Part III will tell you its 500-year story.)
