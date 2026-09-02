# The Forced Mates Everyone Must Know

Here's an uncomfortable statistic from every beginner tournament ever held: a meaningful fraction of dead-won games end in draws because the winner couldn't *finish* — fifty-move rule, stalemate, or endless shuffling. Meanwhile, players who know these three techniques convert 100% of them, on autopilot, in under twenty moves. This module is that autopilot.

All three techniques share one philosophy: **you don't chase the king — you shrink his world.** Checks are only used when they shrink it further.

## Technique 1: the two-rook ladder (the lawnmower)

The easiest mate in chess, and the template for everything else. The two rooks take turns being *the fence* and *the pusher*:

1. One rook checks, driving the king one rank toward the edge.
2. The other rook slides to cut off the *next* rank behind him.
3. Alternate. The king walks backward down a ladder he can never climb.
4. If the king attacks a rook, just slide that rook far away **along the same rank** — its job doesn't change.

```chess
fen: 1R2k3/R7/8/8/8/8/8/6K1 b - - 0 1
caption: The ladder's last rung: the a7-rook fences rank 7, Rb8 delivers on rank 8. The king never had a choice.
```

No stalemate risk, no calculation, no king help needed. If you have two heavy pieces and his bare king, you should never take more than about ten moves — count them in free play.

## Technique 2: king and queen

The queen can't mate alone (a protected support mate needs a protector), so the technique has two phases:

**Phase 1 — shrink the box.** The queen alone herds the king to an edge using the **knight's-move shadow**: park the queen a knight's move away from the enemy king and copy his every step, keeping that distance.

```chess
fen: 8/8/8/4k3/8/3Q4/8/6K1 b - - 0 1
caption: The shadow: the queen stands a knight's move from the king. Wherever he steps, she mirrors — and his box shrinks toward the edge.
```

Why the knight's distance? From there the queen covers the maximal cage around him *without ever giving check* — no checks means no escape squares opening, and the box only shrinks. He ends up trapped on the edge, shuffling between two or three squares.

**Phase 2 — walk your king over.** With the enemy king stuck on the edge, the queen holds him there (park her on the *second* rank/file from the edge — sixth rank if he's on the eighth... more precisely: one full rank away, still no checks) and your king strolls across the board. When your king stands two squares from his, deliver either mate:

```chess
fen: 4k3/4Q3/4K3/8/8/8/8/8 b - - 0 1
caption: The face-to-face finish: Qe7# — supported by the king, covering everything.
```

**The one danger — and its one rule.** The shadow technique can shrink the box to *zero* while your king is still mid-stroll: king in the corner, queen a knight's move away = **stalemate** (you built this exact position in the gym). The rule: **once his king reaches the edge, stop shrinking. Freeze the queen, count his squares after every move of your walk — he must always have two.**

## Technique 3: king and rook

The rook can't shadow (kings attack rooks diagonally), so this one is a true team effort — slower, more instructive, and the ancestor of all endgame technique:

1. **The rook is the fence**: it cuts the board with one rank (or file) and *stays there*, keeping the king behind it.
2. **Your king does the fighting**: walk him up until he stands directly opposite the enemy king — two squares apart, the position called **opposition**.
3. With the kings in opposition, the enemy king must step aside... but stepping *along* the fence just delays. Whenever he faces your king directly, **check with the rook** — he's forced back one rank. Move the fence up. Repeat.
4. If he attacks the rook: slide it to the far side of the board, same rank. Nothing changes.
5. On the last rank, the final opposition + rook check is mate:

```chess
fen: R3k3/8/4K3/8/8/8/8/8 b - - 0 1
caption: Ra8# — the kings in opposition seal every seventh-rank square; the rook owns the eighth.
```

The keystone concept here — **opposition**, kings facing off with one square between them, where whoever must move loses ground — returns as the star of Part III's pawn endgames. You're learning it early, with a rook to make it forgiving.

**Waiting moves.** Sometimes in phase 3, the enemy king refuses to face yours (he shuffles at the fence's far end). The fix: a **rook waiting move** — slide the rook one square along its rank ("losing" a move on purpose). Now *he* must commit, and the opposition falls to you. Deliberately wasting a tempo to pass the obligation is called **zugzwang engineering**; it's the most grown-up idea in this module and it wins Part III's endgames too.

## Speed targets (the fifty-move rule is watching)

From the worst starting positions, perfect play needs: two rooks ≈ 7 moves, K+Q ≈ 10, K+R ≈ 16. You're not aiming for perfect — you're aiming for *done before move 50 with zero stalemates*:

| Mate | Your target | Panic threshold |
|---|---|---|
| Two rooks | under 12 | If it takes 20+, you're checking too much |
| K + Q | under 15 | Watch the corner-stalemate rule |
| K + R | under 25 | Patience; the fence does the work |

**Next:** the Endgame Mate Lab — key decision points from each technique, then free play seeded with these exact endings against the bots. Play each until it's boring. Boring is the goal — it means the win is yours forever.
