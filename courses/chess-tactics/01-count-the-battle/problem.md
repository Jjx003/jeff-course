# Counting the Battle

Welcome to Part II. Here's its one-sentence thesis: **almost every game below 1200 is decided by a piece that was taken for free — and "for free" is always a counting error.** Before forks and pins and brilliancies, tactics is arithmetic. This module is the arithmetic.

## The battle for one square

Any square with a capturable target on it is a little battlefield. The question "can I take that?" is never answered by looking — it's answered by **counting both armies**:

1. Count **attackers** — your pieces that hit the square.
2. Count **defenders** — enemy pieces that hit it.
3. Simulate the capture sequence, *cheapest attacker first*, and add up who paid what.

```chess
fen: 3r2k1/1pp2ppp/8/3p4/8/2N2B2/PPP2PPP/3R2K1 w - - 0 15
squares: d5
caption: The d5-pawn: White attacks it twice (knight, bishop), Black defends it twice (rook, c-pawn... check that count yourself before reading on)
```

Count with me. White attackers of d5: the c3-knight ✓, the f3-bishop (f3–e4–d5) ✓, and the d1-rook down the d-file ✓ — **three**, not two; the caption lowballed it, and if you caught that, the module is working. Black defenders: the d8-rook ✓ and the c-pawn? No — c7 defends *d6*, not d5. Black's real defender count: **one** (plus the pawn on d5 is itself just standing there).

Three attackers, one defender: `Nxd5` wins a pawn, and if the rook recaptures, `Bxd5` (or `Rxd5`) wins the rook for a minor piece on top? Simulate honestly: **Nxd5 Rxd5 Bxd5** — White paid a knight (3), gained pawn + rook (6), and the bishop now on d5 is attacked by nothing. Net **+3**. Counting turned "a pawn looks weak" into a full extra piece.

## The rules of the count

**Rule 1 — more attackers than defenders usually wins the target.** With attackers = defenders, capturing usually *loses* material (you run out of ammunition one capture too early). The precise version: to win an exchange war you generally need **one more attacker than there are defenders**.

**Rule 2 — capture with the cheapest piece first.** Sequence matters: leading with your queen into a defended square gets her traded for the recapturing pawn. Cheap pieces are ammunition; expensive pieces are the ones you spend last, if at all.

**Rule 3 — the count can be vetoed by value.** Two attackers vs one defender means nothing if your attackers are a queen and your target is a pawn defended by a pawn: Qxpawn, pawn-takes-queen is a catastrophe regardless of the count. Run the *sequence*, not just the headcount.

**Rule 4 — pins and overloads cook the books** (next modules). A "defender" that's pinned to its king isn't really defending; a defender guarding two things at once can be made to choose. Today's counts assume honest defenders; tactics are the art of dishonest ones.

## Loose pieces: the standing invitation

A piece with **zero defenders** is called *loose* (or "hanging" once it's actually attacked). The community's favorite acronym — **LPDO: Loose Pieces Drop Off** — earns its fame: nearly every fork, skewer, and double attack you'll meet in the coming modules only *wins material* because some piece at the end of it was loose.

Strong players keep a running mental register of every loose piece on the board — theirs and the opponent's. You'll build that register the honest way, in the counting drill: *"is that knight defended?"* asked and answered a few hundred times until it's automatic.

```chess
fen: r5k1/ppp2ppp/8/3q4/8/8/PPP1BPPP/R2Q2K1 b - - 0 14
squares: a1, e2
caption: Black to move. Both the a1-rook and the e2-bishop are loose — and the black queen on d5 sees them both. LPDO in its natural habitat.
```

The queen on d5 attacks a1 through the long light diagonal? Check: d5–c4–b3–**a2** — pawn in the way; the diagonal to a1 doesn't even exist for her (a1 is dark). Re-count: she attacks the *loose e2-bishop* along... d5–e4–f3–**e2**? Also no — that's not one line. The honest answer: **Qxa2** hits the loose b2? — no again: a2 is *defended* by the a1-rook.

Stop. This paragraph has been sabotaging itself on purpose. That flailing — "she attacks... wait, no" — is what *glancing* sounds like. Now count properly, with lines, the way the drills taught you: the black queen on d5 stands on light squares; her straight lines run the d-file and the 5th rank; her diagonals run a2–g8 and h1–a8. Along d5–d1: the white **queen on d1**, defended by the a1-rook? (a1–d1 along rank 1: b1, c1 empty — yes, defended.) Along d5–a2: the a2-pawn, defended (a1). Along d5–h1: g2 blocks the far end at... f3? d5–e4–f3–g2: the g2-pawn, defended by the king. **Nothing is actually free here** — the diagram's caption lied to you, twice, and only line-by-line counting caught it.

That experience — *the caption said loose, the count said defended* — is the entire module. Trust counts, never captions, and never vibes.

## The scan that finds everything: checks, captures, threats

Part I introduced it; Part II runs on it. Every move, both directions (what can *I* do, what can *he* do next):

1. **Checks** — every check, even silly-looking ones. Checks are forcing: the reply menu shrinks to escape-check moves, which makes calculation easy.
2. **Captures** — every capture, graded by the count above.
3. **Threats** — what does the last move attack? What's loose? What's one move from disaster (back rank, f7, your queen)?

The scan takes ten seconds once drilled and it is, without exaggeration, the difference between 600 and 1100. Every tactic in the modules ahead — fork, pin, skewer, discovery — will be *found* by this scan and *cashed* by the count.

**Next:** the counting drill — attackers, defenders, loose pieces, and material tallies on generated positions until the arithmetic runs itself. Then we start winning things with forks.
