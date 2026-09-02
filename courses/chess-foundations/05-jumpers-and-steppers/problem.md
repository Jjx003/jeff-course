# How the Pieces Move II: Jumpers and Steppers

The sliders were one rule with three costumes. The remaining pieces each have genuinely different movement — and between them they cause the majority of beginner blunders and illegal-move confusion. Time to make them precise.

## The knight: the only jumper

A knight moves in an **L**: two squares along a file or rank, then one square sideways. Eight possible landings from an open square — and crucially, the knight **jumps**. Pieces in between, friend or enemy, simply don't matter. It's the only piece in the game that ignores blockers.

```chess
fen: 8/8/8/8/3N4/8/8/8 w - - 0 1
squares: c6, e6, f5, f3, e2, c2, b3, b5
caption: A knight on d4 reaches eight squares. Nothing can block any of them.
```

Three facts turn knight confusion into knight fluency:

**1. Every knight move changes square color.** d4 is dark; all eight landing squares above are light. This is the fastest sanity check in chess — if someone asks "can the knight on f3 go to e4?", check colors first: f3 light, e4 light. Same color → *impossible*, no counting needed. (You verified: f=6, 3 → odd sum → light; e=5, 4 → odd sum → light.)

**2. The knight's range is short and center-loving.** From a center square: 8 moves. From an edge: 4. From a corner: **2**. Hence the proverb *"a knight on the rim is dim."*

```chess
fen: N7/8/8/8/8/8/8/8 w - - 0 1
squares: b6, c7
caption: A knight on a8 reaches only b6 and c7. Corners are knight prisons.
```

**3. Knights take multiple moves to go short straight distances.** A knight standing next to something can't reach it quickly: an adjacent square takes **3** moves; the square diagonally next door takes **2** (or 4 in a corner!). Meanwhile a square three files away might take just 1. Knight distance has nothing to do with visual distance — which is exactly why the Knight Gym drill exists.

Why tolerate such an awkward piece? Because the jump makes the knight the best piece in *closed* positions (walls of pawns don't slow it) and the fork machine of chess: one knight attacking two heavy pieces at once is the most common tactic at every level below master. Part II gives it a whole module.

## The king: one step, but every direction

The king moves **one square in any direction** — the queen's eight rays, cut to length one. He captures the same way he moves.

```chess
fen: 8/8/8/8/8/4K3/8/8 w - - 0 1
squares: d4, e4, f4, d3, f3, d2, e2, f2
caption: The king on e3 controls the eight squares around him
```

The king's real rules are about what he **can't** do:

- He may never move **onto a square attacked by an enemy piece** (he'd be stepping into check — illegal, not just bad).
- He may never be left **in check at the end of your move**. If your king is attacked, your next move *must* address it: move the king, block the line, or capture the attacker.
- The two kings may never stand on adjacent squares — each would be attacking the other. There is always at least one square of daylight between kings, a fact that quietly runs every king-and-pawn endgame.

One more thing beginners under-rate: the king is a **fighting piece worth about 4 pawns** — in the endgame. Early on he hides (you'll castle him to safety); once the queens come off, a centralized king becomes one of your strongest attackers. Part III's endgame modules are largely the story of activated kings.

## The pawn: four rules in a trench coat

The pawn is the only piece that moves one way and captures another, the only one that can't retreat, and the only one that transforms. Its full rulebook:

**1. It walks straight forward, one square** — onto an *empty* square only. A pawn can never capture straight ahead: a piece parked directly in front of a pawn stops it dead.

**2. From its starting square it may leap two** (both squares must be empty). White pawns start on rank 2, Black's on rank 7 — a pawn on its start square always has the double-step available, no matter how late in the game.

**3. It captures one square diagonally forward** — left or right. This forward/diagonal split is the deepest weirdness in chess. It means two pawns facing each other are *stuck*, and it means a pawn defends the two diagonal squares ahead of it while being unable to touch the square it's walking toward.

```chess
fen: 8/8/8/3r1b2/4P3/8/8/8 w - - 0 1
squares: d5, f5
arrows: e4-d5, e4-f5
caption: The e4-pawn attacks d5 and f5 — it can capture the rook or the bishop, but could never capture anything on e5
```

**4. On reaching the last rank it must promote** — immediately, as part of the same move — to a queen, rook, bishop, or knight of its own color. Almost always you'll choose the queen ("queening"). Note: promotion isn't limited by what's been captured; you can have two queens. The rarer, occasionally brilliant choice of a knight ("underpromotion") usually happens because a knight check saves the day — you'll meet a scenario about exactly this later in the course.

*(There's a fifth pawn rule — a strange special capture called en passant. It gets proper treatment in the Special Moves module, where it can't ambush you.)*

Pawns are also the game's **terrain**. Every other piece flows around the pawn structure the way water flows around rocks; where the pawns stand decides which pieces are good. Philidor, two and a half centuries ago: *"pawns are the soul of chess."* Part III takes that sentence seriously for a whole module.

## The piece values, now that you've met everyone

The standard exchange rates, in pawns:

| Piece | Value |
|---|---|
| Pawn | 1 |
| Knight | 3 |
| Bishop | 3 |
| Rook | 5 |
| Queen | 9 |
| King | — (can't be traded; in the endgame he fights like ~4) |

These numbers are the grammar of every capture decision you'll ever make: bishop takes knight is an even trade; rook for bishop loses "the exchange" (about 2 pawns of value); queen for rook-and-knight is roughly fair at 9 vs 8. They're averages, not laws — a knight forking your queen and rook is briefly worth more than either — but until Part II gives you reasons to override them, the table is the law.

**Next:** the Knight Gym drill (knight vision needs the most reps by far), then a quiz over all six pieces.
