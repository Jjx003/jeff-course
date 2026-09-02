# Checkmate Geometry — The Extended Pattern Library

## The corner-mate catalogue

Beyond the big four, these recur enough at club level to earn names. You don't need to memorize them today — recognize them when the gym deals their shapes:

| Pattern | Cast | Shape |
|---|---|---|
| **Anastasia's mate** | Rook + knight | Knight on e7 covers g8 and... traces: e7's ring holds c8, c6, d5, f5, g6, g8 — it seals g8 while the rook mates down the h-file against a king on h7/h8 |
| **Boden's mate** | Two bishops | Criss-crossing diagonals against a queenside-castled king (classically after ...Qxc3+!! bxc3 Ba3#-type demolitions) |
| **Ladder (lawnmower) mate** | Two heavies | Alternating rank checks walk the king to the edge — next module makes it your bread and butter |
| **Epaulette mate** | Queen | King flanked by his own rooks on both sides ("epaulettes"); queen mates from directly in front |
| **Dovetail mate** | Queen | Queen adjacent-diagonal to the king; the two escape squares are occupied by his own pieces |
| **Greek gift** | Bxh7+ sac | Not a mate but a mating *attack* pattern vs castled kings — Part III touches when it works |

The unifying idea across all of them: **the defender's own pieces answer "run?" for you.** Attackers rarely seal eight squares alone; they seal two or three and borrow the rest.

## Why patterns beat calculation (the numbers)

A mate-in-one search is small (list checks, audit each). But a mate-in-THREE search is enormous — unless the final shape is already in your library, in which case you calculate *backwards*: "if his rook were decoyed to g8, Nf7 would be smothered mate → can I force the rook there? Qg8+!" Pattern knowledge converts deep searches into short shopping trips. This is measurably how strong players calculate — recognition first, verification second — and it's why the gym drills *shapes* rather than "puzzles."

## Check-first search, formalized

The move-ordering that makes attack calculation tractable, at any depth:

1. Checks (forcing degree: reply set = escape moves only)
2. Captures (reply set = usually recaptures)
3. Mate threats and big threats (reply set = defenses)
4. Everything else (reply set = the whole legal move list — avoid calculating here)

A line that stays inside levels 1–3 for both sides can be calculated exactly, even blind — the branching factor is tiny. The moment a line requires a *quiet* move mid-sequence, distrust it or spend real time. This single ordering principle is most of what "calculates well" means below master level.

## Stalemate: the mate-hunter's tax

Every mate pattern has an evil twin one tempo away — the same net with the king NOT in check. The support mate is the classic offender: queen lands NEAR the king instead of adjacent-with-check, sealing everything, checkless. The audit's three questions must always be preceded by question zero: **is this actually check?** The gym includes near-mate stalemate traps for exactly this reason; treat any "mate" you find with a bare king nearby as guilty until audited.

## A tiny bit of history

The Arabian mate's manuscript sources (al-Adli, 9th century) predate the modern queen and bishop — rook and knight were the strongest pieces in shatranj, so its mating patterns were the game's crown jewels, passed around as *mansubat* (composed positions): the world's first chess puzzles. When you drill the gym, you are — literally — doing the oldest known form of chess training.
