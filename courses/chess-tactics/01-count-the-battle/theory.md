# Counting — The Fine Print

## The exchange-war ledger, formalized

For a target square with attackers $a_1 \le a_2 \le \dots$ and defenders $d_1 \le d_2 \le \dots$ (sorted by value, cheapest first), the naive simulation is:

1. Cheapest attacker captures the target.
2. Cheapest defender recaptures.
3. Alternate, always cheapest available, until one side declines because continuing loses value.

Either side may **stop the sequence at any point** — and that's the subtlety the simple "one more attacker" rule hides. The sequence's value must be computed from the end backwards (chess engines call the full version *Static Exchange Evaluation*, SEE). For humans, three ledger habits cover 95% of cases:

- Write the sequence out mentally as *"I take (+x), he takes (−y), I take (+z)…"* and stop where either side would sensibly quit.
- If your **first** capture already nets positive when he recaptures and you stop, the rest is optional profit.
- If the sequence only turns profitable at capture #3, re-check whether he's *forced* to keep recapturing. He isn't.

## Batteries and the order-of-capture trap

Attackers stacked on one line (queen behind rook = a **battery**) capture in *stacking order*, not value order — the front piece must take first. This regularly breaks the cheapest-first rule: a queen in front of her rook attacking a defended pawn contributes an attacker to the count but can't profitably lead the charge. When counting, note not just how many attackers, but **which one is legally first on each line**.

## Defenders that don't count

The next three modules weaponize each of these, but the counting habit should flag them now:

| Fake defender | Why it fails |
|---|---|
| **Pinned** piece | Capturing/recapturing would expose its king (illegal) or its queen (losing) |
| **Overloaded** piece | Defends two targets; capturing one deflects it from the other |
| **More-expensive** defender | A queen "defending" a knight attacked by a bishop: recapture loses her to the next-cheapest attacker |
| **Blocked-after-first-capture** | A rook stacked behind the piece that must recapture first — its defense arrives a move late |

When a count looks even, audit each defender against this table before believing it.

## Why counting is *the* club-level skill

Statistical dives into large amateur game databases consistently find the same thing: below ~1200 online rating, more than half of decisive material swings are simple one-move drops — a piece moved to an attacked square, or a defended capture miscounted. Not missed brilliancies; failed arithmetic. The rating ladder from 600 to 1100 is, to a first approximation, the counting ladder:

1. Notice your piece is attacked at all (the scan).
2. Count honestly before capturing (this module).
3. Notice *his* loose pieces the move they appear (LPDO register).
4. Spot fake defenders (Parts of modules 3–5).

Each rung is drillable, and the drills after this module hit rungs 1–3 directly.
