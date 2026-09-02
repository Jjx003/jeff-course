# Blindfold — What the Research Says

## Chunking: the actual mechanism

The classic studies (de Groot in the 1940s; Chase & Simon's 1973 "Perception in Chess") found that masters shown a real position for five seconds reconstruct it almost perfectly, while novices manage a handful of pieces. The twist: shown *random* piece arrangements, masters barely beat novices. Their advantage isn't raw memory — it's a library of **chunks**: castled-king formations, pawn chains, standard piece configurations, each stored as one unit. A master "sees" perhaps 5–8 chunks, comfortably inside ordinary working-memory limits; a novice sees 25 unrelated objects.

Consequences for your training:

- Learning standard structures (fianchetto, castled positions, common opening setups) *is* visualization training — every pattern learned converts several pieces into one memory item.
- Random-position memory drills are mostly a party trick; **real-position** work (openings, game replay) builds the library that transfers.

## Why blindfold players say they don't "see"

Studies of blindfold masters (including Binet's 1890s surveys — one of psychology's first expertise studies — and modern interviews) consistently report **abstract-spatial**, not pictorial, representation: relations ("bishop pins the knight") rather than pixels. This should be liberating if your mind's eye feels dim: the skill you're building is *relational bookkeeping*, and aphantasic players have reached master strength. The drills train exactly the bookkeeping — no inner cinema required.

## Working memory budget, and why the diff method wins

Re-rendering 32 pieces per move exceeds anyone's working memory. The diff method (position = anchor state + running changes) costs ~2 items per move, and periodic sector narration consolidates the diffs back into the anchor state — analogous to a database checkpointing its write-ahead log. When blindfold players "replay from move one" to recover, they're rebuilding from the last good checkpoint. Same architecture, human hardware.

## The historical ladder of records

| Year | Player | Boards | Note |
|---|---|---|---|
| 1783 | Philidor | 3 | Parisian newspapers demanded witnesses sign affidavits |
| 1858 | Morphy | 8 | At the Café de la Régence, against strong opposition |
| 1902 | Pillsbury | 20+ | Mixed exhibitions with checkers and whist simultaneously |
| 1947 | Najdorf | 45 | +39 =4 −2; he called it "three days without sleep" |
| 2016 | Gareyev | 48 | +35 =7 −6, on an exercise bike |

(For decades the Soviet Union discouraged mass blindfold displays as a health hazard — probably chess's only officially banned training method.)

## Transfer: what blindfold work actually improves

You don't need to *play* blindfold for the training to pay. The measurable game benefits of visualization work at club level:

- **Deeper, cleaner calculation** — variations stop dissolving after 2 moves because each node is held as a diff, not a re-render.
- **Fewer "ghost" blunders** — pieces you *thought* were still defended after a trade actually are; your inner board updates captures correctly.
- **Reading without a board** — books, annotations, and post-game engine lines become consumable anywhere, multiplying study time.

The honest caveat: progress is measured in weeks of daily minutes, not sessions. The Tracker drill's stats page is your objective progress bar; trust it over your feelings on any given day.
