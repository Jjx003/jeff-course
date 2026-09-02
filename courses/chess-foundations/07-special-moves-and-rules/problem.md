# Special Moves & the Rules That Decide Games

Three special moves (castling, en passant, promotion — you've met the last one) and the machinery of check, checkmate, and draws. This is the module that separates "knows how the pieces move" from "actually knows the rules." At your level, whole games swing on these — especially stalemate.

## Castling: the only double move

Once per game, each side may **castle**: the king slides **two squares** toward a rook, and that rook hops over to the square the king just crossed. It's the only move where two pieces move at once, and it does two jobs in one turn: tucks the king behind a wall of pawns and brings a rook toward the center.

**Kingside castling (short, written O-O):** king e1→g1, rook h1→f1. Black mirrors: e8→g8, h8→f8.

**Queenside castling (long, written O-O-O):** king e1→c1, rook a1→d1. Black: e8→c8, a8→d8.

```chess
fen: r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1
arrows: e1-g1, e1-c1
caption: With the space cleared, White may castle either side — king two steps, rook wraps around
```

The conditions — all of them must hold:

1. **Neither the king nor that rook has ever moved.** (Moving a piece back to its home square doesn't reset this — the right is gone forever. Each rook carries its own right, so moving the h-rook only kills kingside castling.)
2. **The squares between them are empty.**
3. **The king is not in check right now.**
4. **The king does not pass through or land on an attacked square.** For O-O that means e1, f1, g1 must all be safe; for O-O-O: e1, d1, c1.

Two subtleties beginners get wrong:

- The rook's squares don't matter for attacks — for O-O-O, the **b1 square must merely be empty**; it may be attacked all it likes. Only the king's path is safety-checked.
- Being *previously* checked doesn't forbid castling — only being in check *at this moment*, or crossing a covered square, does.

Advice you'll get again in Part III but deserves early: **castle early, usually kingside, usually before move 10.** An uncastled king in the center is the root cause of most sub-1000 losses.

## En passant: the ambush rule

The double-step (rule 2 of the pawn) created a loophole when it was introduced centuries ago: a pawn could sprint two squares and *slip past* an enemy pawn that was waiting to capture it on the skipped square. **En passant** ("in passing") closes the loophole:

> If an enemy pawn advances **two squares** and lands **directly beside** your pawn, you may capture it *as if it had moved only one square* — your pawn moves diagonally onto the skipped square, and the enemy pawn comes off the board.
>
> This right lasts for **exactly one move**. Decline it, and it's gone.

```chess
fen: 8/8/8/3Pp3/8/8/8/8 w - e6 0 1
squares: e5, e6
arrows: d5-e6
caption: Black's e-pawn just leapt e7–e5, landing beside White's d5-pawn. This turn only, White may play dxe6 — capturing the e5-pawn "in passing"
```

Checklist for a legal en passant capture: your pawn stands on its **5th rank** (rank 5 as White, rank 4 as Black); the enemy pawn *just* made its double-step landing right next to yours; you capture immediately, landing on the square it skipped. All three, or no deal.

It looks like a rules glitch. It isn't — without it, passed-pawn races and pawn-chain play would break. It's rare (a few times per hundred games), but "wait, is that legal?!" at the board is worth avoiding once and for all. One of the practice-board scenarios ahead deals it to you.

## Check: the interrupt

Your king is **in check** when an enemy piece attacks his square. Check is an interrupt — whatever your plans were, your move *must* end with your king out of check. Exactly three ways exist:

1. **Move** the king to a safe square.
2. **Block** the attack by putting a piece on the line (impossible against knight checks — nothing blocks a jump — and against adjacent attackers).
3. **Capture** the checking piece.

Memorize the trio as a scan order: *can I take it? can I block it? where can he run?* If none of the three works…

## Checkmate: the end

**Checkmate** = in check, and no legal move escapes it. The game ends immediately — the king is never actually captured. Every checkmate, from Scholar's Mate to a grandmaster brilliancy, is just the three escapes all failing at once:

```chess
fen: 6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1
squares: g8
arrows: e1-e8
caption: The back-rank mate. White plays Re8# — check along the 8th rank. The king can't run (his own pawns seal f7/g7/h7), nothing blocks, nothing captures.
```

That diagram is the **back-rank mate** — the most common mating pattern in all of amateur chess, and your first entry in the pattern library Part II will build out properly. Castled king, unmoved pawn roof, undefended back rank: rook slides in, game over. Check your own back rank every game; everyone below ~1400 loses to this eventually.

## Stalemate and the other draws

**Stalemate** = the side to move is **not in check** but has **no legal move**. It is not a win for anyone. It is a **draw** — instantly, no matter who has more material.

```chess
fen: 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1
squares: h8
caption: Black to move. The queen covers g8, g7, and h7 — but Black isn't IN check. No legal move exists: stalemate. White, up a whole queen, just threw away the win.
```

At your level stalemate is not trivia — it's the single most common way a completely won endgame becomes half a point. The pattern: you're up a queen, you chase the bare king with checks, and in your enthusiasm you seal every square he has *without* checking him. The fix is one habit: **when the enemy king is nearly cornered, before you move, count his legal moves.** If your intended move leaves him zero and no check, don't play it.

The full list of draws:

| Draw | What it means |
|---|---|
| **Stalemate** | No legal moves, not in check |
| **Insufficient material** | Neither side can possibly mate (K vs K, K+B vs K, K+N vs K) |
| **Threefold repetition** | The same position (same side to move, same rights) occurs three times — either player may claim |
| **Fifty-move rule** | 50 consecutive moves by each side with no pawn move and no capture — either may claim |
| **Agreement** | Both players shake on it |

The free-play bots enforce all of these, so you'll meet them live rather than as trivia.

## Touch-move, and table manners worth knowing

In over-the-board chess: **touch a piece, move it** (if legal); touch an enemy piece, capture it (if legal); to adjust a piece without committing, say *"j'adoube"* / "I adjust" first. Castling must be started **king first** — grabbing the rook first can be ruled a rook move. Online these don't apply, but the discipline behind them — *decide, then touch* — is worth practicing anyway: it forces the calculation to finish in your head, which is precisely the visualization habit this course is building.

**Next:** a quiz on all of this, then the module that teaches you to *write and read* chess — notation is where board vision goes verbal.
