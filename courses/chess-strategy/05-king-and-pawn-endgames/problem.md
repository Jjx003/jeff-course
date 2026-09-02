# King & Pawn Endgames

Every simplification funnels here: king and pawns is chess's ground state, and it's the *most exact* phase of the game — positions are literally won, drawn, or lost with mathematical certainty, and the knowledge fits in one module. A player who owns these facts converts every won endgame and saves half the lost ones. A player who doesn't donates half-points forever. There is no better rating-per-fact deal in chess.

Two big ideas run everything: **the race** (can the king catch the pawn?) and **the shoulder fight** (whose king takes the good squares?).

## Idea 1: the square of the pawn

When a passed pawn runs and the defending king chases, you can settle the race **without counting moves**. Draw a square: one corner on the pawn, the far corner on its promotion square, extended sideways toward the king:

```chess
fen: 8/8/8/6k1/1P6/8/8/K7 b - - 0 1
squares: b8, f8, f4
caption: The square of the b4-pawn spans b4–b8–f8–f4. Black to move: the king steps into the square (Kf5) — and catches the runner by one tempo.
```

The rule: **if the defending king can stand inside the square (or step in, when it's his move), he catches the pawn. Outside, he never does.** Move the king one file farther away — h5 instead of g5 — and no path enters the shrinking square in time; the pawn queens untouched. Two footnotes: a pawn still on its start square effectively counts as one rank advanced (the double-step), and the chasing king must have a clean diagonal path — his own pawns in the way break the rule.

This is Part I's "distance = max(files, ranks)" geometry paying its biggest dividend: diagonal king runs cost nothing extra, which is why the *square* works and why king routes in endgames zigzag profitably.

## Idea 2: opposition — the shoulder fight

Kings can't touch (Part I law), so when two kings face off with one square between them, the one who must move **gives ground**:

```chess
fen: 8/8/4k3/8/4K3/8/8/8 w - - 0 1
caption: Kings in opposition. Whoever must move steps aside — and the other king walks through the gap. To HAVE the opposition = it's the other player's turn.
```

You met this with a rook doing the fencing. In pure pawn endgames, opposition *is* the fencing: it decides whether the attacking king can bulldoze his way to the squares that win, or the defending king holds the wall.

## The one position that decides them all: K+P vs K

All single-pawn endings reduce to one question: **can the attacking king seize a key square?** For a pawn not yet past the middle, the **key squares** are the three squares *two ranks ahead of the pawn*; from the 5th rank on, the three *directly in front*. Take any of them with your king and the pawn promotes by force — no matter whose move:

```chess
fen: 4k3/8/4K3/4P3/8/8/8/8 w - - 0 1
squares: d6, e6, f6
caption: White's king stands on a key square (e6, in front of the e5-pawn). This is winning regardless of the move — the king simply shoulders sideways and escorts.
```

From the diagram: 1. Kd6 Kd8 2. e6 Ke8 3. e7 Kf7 4. Kd7 — and the pawn queens. The escort pattern is always the same: **the king leads, the pawn follows.** Which produces the module's most important habit, stated as a slogan:

> **King first, pawn second.** Pushing the pawn feels like progress and squanders the win; walking the king feels slow and IS the win. The pawn is the luggage, not the passenger.

The defender's mirror knowledge: stand **directly in front of the pawn** and hold the opposition. If the attacking king can never get in front of its own pawn, the game is drawn — the classic drawing mechanism being: retreat straight back, and when the pawn finally advances to your king's old square with its king behind it, take the opposition and shuffle. One tempo of opposition is the entire difference between win and draw in these positions, which is why the word gets a whole module's reverence.

## The rook-pawn exception

Everything above has an asterisk on the a- and h-files. The board's edge removes the shouldering room, and the defense only needs to reach the corner:

```chess
fen: k7/P7/K7/8/8/8/8/8 b - - 0 1
caption: Black to move: not in check, and a7, b7, b8 are all covered — stalemate. The a-pawn's tragedy: with the defending king in the corner, there is no win. There never was.
```

**K + rook-pawn vs K is a draw whenever the defending king reaches the corner** (or even just the promotion square's area — b8/b7 for an a-pawn... more precisely: gets in front). No technique fixes it; the win never existed. Consequences you'll actually use: as the attacker, *check the file before trading into a pawn endgame* — an extra a-pawn is often worthless; as the defender, *run to the corner and dare them to stalemate you*. (The related "wrong-colored bishop" draw from Part II's theory tab is this same corner curse wearing a cassock.)

## Trading into pawn endgames: the one-way door

The practical meta-skill above all technique: **pawn endgames are the most calculable and least forgiving phase — enter them only on purpose.** Every piece trade that could leave K+P vs K deserves ten seconds of exact counting *before* you allow it: square rule for the races, key squares for the escorts, corner check for rook pawns. A won queen endgame traded "simplifyingly" into a drawn pawn endgame is one of club chess's most common heartbreaks — and one of its most preventable: the counting tools are all in this module, and they're exact.

**Next:** the Square-of-the-Pawn drill (generated races, engine-verified), then the Endgame Lab — key positions plus free play against Vera from exactly these endings.
