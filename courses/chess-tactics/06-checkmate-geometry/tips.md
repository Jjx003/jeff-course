# Checkmate Geometry — Hints & Habits

## Incremental hints

### Hint 1 — Your check list keeps missing checks
Enumerate by piece, not by inspiration: for each of your pieces in a fixed order (Q, R, R, B, B, N, N, pawns), ask "what checks can THIS piece give?" Queens first because they give the most. Missing checks is a scanning bug, and scanning bugs are fixed with scanning order — same medicine as the attacker count.

### Hint 2 — The audit feels slow
It's three yes/no questions and most fail instantly: knight checks skip "block?", protected checkers skip "capture?", corner kings have at most three "run?" squares. A full audit on a real candidate takes under ten seconds once the questions are habitual. The gym's timer will prove it to you.

### Hint 3 — You see the mate one move after declining it
That's the pattern library not yet firing under time pressure — normal, and exactly what spaced repetition fixes. When the gym shows you a mate you missed, don't just nod: name the pattern out loud ("that was a support mate; the knight was the protector"). Naming is what moves shapes from "seen once" to "recognized."

### Hint 4 — Back-rank paranoia, calibrated
Your own back rank: the danger is real only when (a) an open file exists or can open, AND (b) all three pawn-shield pawns stand home, AND (c) your heavy pieces are far from the back rank. All three true → spend a move on luft *now*, while nothing is happening. Fewer than three → play on; paranoia is also a leak.

## Habits worth stealing

- In every winning free-play game, hunt the support mate deliberately: escort your queen to a protected square beside the bot's king. Make the pattern muscle-memory before Part II's forced-mates module systematizes it.
- When ahead massively, practice announcing (to yourself) mate-in-one BEFORE playing it, with the three-question audit spoken. Rushed mates that aren't mates turn into stalemates and hung queens.
- Study one famous short mate per week by playing it blind from notation (this module gave you Scholar's and Réti's; the history modules in Part III supply more). Beautiful games are the pattern library's best packaging.
