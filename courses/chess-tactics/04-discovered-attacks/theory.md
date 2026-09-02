# Discoveries & Demolition — Deeper Structure

## The discovery battery, classified

A discovery needs a **battery-in-waiting**: slider behind, your mobile piece in front, target beyond. The quality ladder:

| Unmasked attack | Moving piece's freedom | Verdict |
|---|---|---|
| Check | Total — any square, any capture | The "free move." Often decisive |
| On the queen | Near-total — queen must react | Excellent |
| On a rook / loose piece | Partial — opponent may counter | Good if the mover's threat is real |
| On a defended minor | None — it's just a move | Not a tactic, just geometry |

Building one deliberately: park a rook or bishop on a line through enemy royalty *even with your own knight in the way*. The knight's next move is pre-paid. Openings do this constantly — an early Re1 "through" your own e-pawn and knight isn't passive; it's a loan against every future discovery.

**The windmill** — the battery's compound-interest form: discovered check, king steps back, checker returns with another check, repeat — harvesting a piece per cycle. Rare, devastating, and worth knowing by name (Torre vs Lasker, Moscow 1925, is the canonical rampage: a rook on g7 shuttling with bishop support ate most of Black's army).

## Double check fine print

- Notation marks it like any check (+); some books write ++ or dbl.ch. The rules don't care — the *king must move* either way.
- A double check where every king square is covered is mate **regardless of how much material could otherwise interpose or capture** — this is why queen sacrifices into double check are sound so often: the material never gets a vote.
- Only a discovery can create double check (one move, two checkers ⇒ one of them was unmasked). So the search recipe: no double checks exist unless a battery-in-waiting exists. Check your batteries first.

## The defense map: drawing it fast

Removing-the-guard tactics are found on the **defense map**, not the board: for each enemy piece, list what it defends. Practical shortcuts:

- Only map pieces that defend something **attacked or attackable** — usually 2–4 arrows, not a full graph.
- Flag any piece with **two or more arrows**: overloaded-candidate.
- Flag any *sole* defender whose own square you attack: capture-the-guard candidate.
- Re-draw lazily: one enemy move changes at most a few arrows.

The queen is the most commonly overloaded piece in amateur chess — she "defends everything" and therefore defends nothing reliably. When your opponent's queen is the answer to two different threats, the position is telling you to make both threats real.

## Zwischenzug: the tactic that interrupts tactics

The in-between move deserves its formal introduction here because discoveries and deflections create most of them: in the middle of an "obvious" capture sequence, one side inserts a **check or bigger threat** before recapturing. The rule for your own calculation: **a forced sequence is only forced if every reply you assumed was the opponent's best.** Before trusting any 3-move line, ask at each of his turns: *instead of recapturing, does he have a check? a capture? a mate threat?* This single question upgrades more club-level calculation than any amount of extra depth.

## Réti–Tartakower, the full score (for blind replay)

Vienna 1910, Caro-Kann: **1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Qd3 e5 6.dxe5 Qa5+ 7.Bd2 Qxe5 8.O-O-O Nxe4 9.Qd8+ Kxd8 10.Bg5+ Kc7 11.Bd8#** (10...Ke8 11.Rd8#). Nine moves of theory, one decoy, one double check, two mates. Replay it eyes-closed as a Part I graduation exercise — the whole game fits in working memory once the diff method is habit.
