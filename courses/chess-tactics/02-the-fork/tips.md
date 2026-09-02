# Forks — Hints & Habits

## Incremental hints

### Hint 1 — You see forks a move after they were possible
That's normal and fixable: the lag is in the *scan*, not your eyes. Add one question to your checks-captures-threats pass: **"which enemy piece is loose right now, and what attacks-two-things move touches it?"** Loose piece first, fork second — searching all fork-shaped moves directly is the slow way around.

### Hint 2 — Knight fork candidates are hard to enumerate
Don't enumerate the knight's moves — enumerate the *targets*. Mark your opponent's two biggest/loosest pieces, find the squares that attack both (for a knight: the intersection of their two rings), and check whether the knight can reach one safely. Two rings intersect in at most a few squares; that's a human-sized search.

### Hint 3 — Your own pieces keep getting forked
Audit after every one: the fork always needed a pre-condition *you* supplied — two heavies on one ring, or a loose piece. Post-game, name the move where the pre-condition appeared. After a handful of these autopsies your queen starts avoiding the king's knight-ring on her own.

### Hint 4 — Pawn forks sneak up on you
The tell is two of your pieces on the **same rank, two files apart**, anywhere a pawn can reach one diagonal-step behind them. When you park pieces symmetric-looking like that (knights on c6 and e6, say), you've built the fork for him. Stagger your pieces' geometry.

## Habits worth stealing

- Every time either queen moves, one glance: *does any knight jump now check or double-attack?* Queens die to knights more than to any other piece.
- In the Fork Lab's practice mode, say the full sentence before clicking: "forker safe, targets X and Y, Y is loose, profit = Y." The sentence IS the checklist; clicking without it trains guessing.
- In free play, hunt one deliberate fork per game against Nadia — manufactured, not stumbled upon: spot the loose piece, then find the check or threat that sets the table.
