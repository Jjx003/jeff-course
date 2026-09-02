# Forced Mates — The Fine Print

## Exact worst-case distances (tablebase truth)

Computer tablebases have solved these endings perfectly. Longest forced mates from the worst legal positions:

| Ending | Optimal worst case |
|---|---|
| K + 2R vs K | 7 moves |
| K + Q vs K | 10 moves |
| K + R vs K | 16 moves |
| K + 2B vs K | 19 moves |
| K + B + N vs K | 33 moves |

The last two aren't in this course's required kit: two bishops is rare and semi-intuitive; bishop-and-knight is famously brutal (many masters have fumbled it on camera) and occurs about once in several thousand games. Learn it someday for pride, not for rating.

## Why the knight's-move shadow works (K+Q phase 1)

Place the queen a knight's move from the enemy king and check what he sees: every one of his up-to-8 squares is either attacked by the queen or moves him toward the edge/your king. The shadow is the unique distance where the queen covers the king's escape ring maximally **without check** — and checklessness is the point: checks let the king choose his direction; silent domination leaves him only bad choices. The box shrinks monotonically, which is why the technique needs zero calculation... until the box hits size two. Then the standing order flips from "shrink" to "freeze and count," because the next shrink is stalemate.

## Opposition, precisely (K+R phase 2, and Part III's key)

Kings two squares apart on a line are "in opposition"; the player **not** obliged to move "has the opposition." With rook on the board, opposition is a luxury — the rook's waiting moves manufacture it at will (that's what makes K+R forgiving). In pure pawn endgames there are no waiting moves to spare, and opposition becomes the entire game. The transfer to remember: **a tempo you can burn at will converts any "whoever moves loses ground" standoff into a win.** Rooks, and later spare pawn moves, are tempo banks.

## The defender's side (worth knowing for both seats)

Best defense in these endings, when you're the bare king:

- **Stay central** as long as possible — every technique starts by driving you edge-ward, so make each step cost a move.
- **Head for the attacker's stalemate traps**: in K+Q, run to the corner and hope for the shadow-one-step-too-far; against low-rated opposition this saves real half-points.
- **Attack the rook constantly** in K+R — each attack forces the long-side slide, and imprecise attackers burn ten moves relearning the fence.
- **Count toward fifty out loud** (mentally). Defenders who know the rule exists play these positions out; attackers who feel the clock rush and stalemate.

Knowing the defense makes your technique honest: practice against Vera, who defends this way.

## The deeper pattern: fences beat chases

All three techniques — and most of Part III — reduce to one principle: **restriction before aggression.** The rook that never checks (the fence), the queen that shadows silently, the ladder's alternating cut-offs: material advantages convert by taking squares away, not by giving checks. A check is a question the defender gets to answer; a fence is a fact. When you notice yourself checking aimlessly in won positions (everyone does it at first), the fix is always the same question: *which of his squares can I remove permanently this move?*
