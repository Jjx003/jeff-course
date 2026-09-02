# Pieces on Good Squares

The last module mapped the terrain. This one garrisons it. The unifying idea — the closest thing chess strategy has to a single law — is **activity**: a piece's real value is what it's doing, not what the table says it's worth. A 5-point rook staring at its own pawns is outbid by a 3-point knight on a great square, and whole games are won by nothing more than accumulating small activity edges until they add up to a tactic. (Tactics flow from superior positions — that's why Part II's motifs kept "appearing" for one side.)

Each piece has a known happiness function. Learn them and "improve your position" stops being a vague sentence.

## Knights: outposts or bust

Knight quality is almost purely square quality (the Part I mobility table made it numeric: 8 center, 2 corner). The dream square is the **outpost** you learned to spot — central, pawn-proof, ideally protected by your own pawn:

```chess
fen: 8/pp3ppp/8/3N4/4P3/8/PP3PPP/8 w - - 0 1
squares: d5
caption: A knight on a true outpost — no black pawn can ever attack d5, and the e4-pawn holds the fort. This piece now outworks a rook.
```

A knight established like this is often worth the exchange (sacrificing rook-for-knight to *remove* such a beast is standard grandmaster practice — that's how good the square is). The maneuvering habit: knights reach outposts by ugly-looking two-step routes (Nb1–d2–c4–e5-style). Plot the destination first, then walk backwards; knight tours that improve the square are never wasted moves.

## Rooks: files, then the seventh

Rooks are blocked by every pawn — their happiness is measured in **open files** (no pawns) and **half-open files** (only enemy pawns, which become targets). The habit: the *moment* a file opens (any pawn trade!), ask whose rook gets there first. Doubling rooks on the file multiplies the pressure; the ultimate destination is the **seventh rank** (second, as Black), where the enemy pawns still sit on their starting squares, edible from the side, and the enemy king is cut off:

```chess
fen: 6k1/R4ppp/8/8/8/8/5PPP/6K1 w - - 0 1
caption: The rook on the seventh: every black pawn is a lateral target and the king is fenced on the back rank. Two rooks on the seventh ("blind pigs") usually force at least perpetual check.
```

**Rook placement is proactive**: put them on files *before* they open ("the rook belongs behind the lever"). And the endgame law you'll use forever: **rooks belong behind passed pawns** — yours or theirs. Behind your passer, the rook pushes it and gains scope as it runs; in front, it's a traffic cone that loses scope with every step.

## Bishops: diagonals and the good/bad audit

Bishop quality = length of its diagonals minus its own pawns' interference. The audit from the chain module, now with a face:

```chess
fen: 8/3b1p2/4p3/3pP3/3P4/8/2B5/8 w - - 0 1
caption: White's c2-bishop rakes the empty b1–h7 diagonal; Black's d7-bishop stares into the back of its own pawn chain. Same piece, same price tag, different jobs — one is a sniper, one is a fence post.
```

The management rules: **keep pawns off your bishop's color** where possible; **open the position when you have the bishop pair** (bishops love long empty lines; the pair covers both colors); trade a bad bishop with enthusiasm — swapping your fence post for their working piece is winning the trade regardless of the price tags. And the French-defense tragedy to avoid in your own games: locking your central pawns on your bishop's color *before* deciding how that bishop gets out.

## Queens and kings, briefly

The **queen** follows everyone else — she's so valuable that occupation-style "good squares" barely exist for her (anything cheap evicts her). Her happiness is *flexibility*: central-ish, behind friendly lines, uncommitted until the position picks a wing. The **king** you already know: castle-early liability until the queens leave, then a ~4-point fighting piece whose activity decides endgames. The transition move — walking the king toward the center as the board empties — is one of the most-missed wins at club level, and Part III's endgame modules are its home.

## Trading: the ledger beyond the price tags

Every trade should pass one audit: **whose piece was doing more work?** Trading your fence post for their sniper = profit at even material. Beyond that, three trade laws carry most club games:

1. **Ahead in material → trade pieces, keep pawns.** Fewer pieces = fewer tactics = your extra material marches unopposed to an endgame it wins. (Down material: the mirror — keep pieces, seek chaos, trade pawns.)
2. **Cramped → trade; spacious → don't.** Extra space with fewer pieces is just emptiness; a cramped side breathes with every swap.
3. **Never trade a working attacker for a spectator** — the blockading knight, the seventh-rank rook, the good bishop are your income; don't sell revenue to buy furniture.

## The universal plan

All of it compresses into the fallback that never fails, stated once in the opening module and earned properly now:

> **Find your worst-placed piece. Improve it. Repeat.**

Run it every time no tactic and no lever demands attention, and your games acquire what coaches call "quiet strength" — twenty moves of small upgrades that mysteriously end in a winning tactic. It isn't mysterious. Tactics are the interest payments on activity, and this module is the savings plan.

**Next:** the Plan Lab — full positions where the right *plan* (not the right move) is the decision.
