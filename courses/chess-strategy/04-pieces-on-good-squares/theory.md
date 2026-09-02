# Piece Placement — Deeper Structure

## Activity, made countable

"Activity" resists precision, but three proxies cover most of it and are all countable at the board:

1. **Mobility** — legal squares the piece influences (the Part I tables were this).
2. **Targets** — enemy weaknesses (pawns, squares, the king) on the piece's lines or rings.
3. **Redundancy penalty** — pieces duplicating each other's jobs (two rooks on a closed file share one job's pay).

Engines evaluate close to this: material + mobility + king safety + pawn structure + a bag of piece-square bonuses (you saw those exact tables inside this course's own bots — `src/lib/chess/bots.ts` scores knights on the rim at −40 centipawns for precisely Part I's reasons). When a bot of the Rook tier beats you, this arithmetic is what beat you.

## The exchange sacrifice (rook for outpost knight)

The module's claim that a great knight can outbid a rook has a formal name: the **positional exchange sacrifice**. The classical showcase is any Sicilian ...Rxc3 (Black gives rook for the c3-knight to wreck White's pawns and own the dark squares). The audit for attempting one yourself: the minor piece you win must be *irreplaceable* (the outpost's only natural challenger), and the rook you give must have *no open file in its future*. At club level you'll decline more than you accept — but recognizing when your OPPONENT'S knight justifies it recalibrates how seriously you take outposts.

## Rook technicalities worth owning early

- **Behind the passer, always** (Tarrasch's rule): behind your own passer the rook gains squares as the pawn runs; behind theirs, it shepherds from where the pawn must walk toward it. In front of any passer it degrades every advance.
- **Rook lifts**: when files are closed, rooks reach the action via rank 3 (Re1–e3–g3-style) — the standard way "bad rook" becomes kingside attacker.
- **The seventh's real cash**: pawns AND the fenced king. One rook on the seventh wins material; two ("blind pigs") generate perpetual check at minimum and mating nets at best — a drawing resource to remember when down material.
- **Trade audits for rooks**: the side with the ONLY open-file rook should avoid trading it off (it's the sniper); the side without should offer trades on that file constantly.

## Bishop technicalities

- **Bishop pair premium** (~half a pawn, rising as pawns leave the board): two bishops cover both colors and out-range everything in open positions. With the pair: open the game, keep pawns fluid. Against it: keep the position closed, trade one bishop off.
- **"Good" is positional, not moral**: a bad bishop *defending its own chain's base* can be the position's most important piece (the famous "bad bishop, good piece"). The audit is always jobs, not geometry alone.
- **Opposite-colored bishops**: each side's bishop lives on squares the other can't touch. In endgames this is drawish (blockade on your color and nothing evicts you — even two pawns down often draws); in middlegames it's ATTACK fuel (your bishop attacks squares the defender's bishop can never defend). Same imbalance, opposite verdicts, decided by whether queens/rooks remain.

## Prophylaxis: the other half of planning

Every plan-generation rule so far asks "what do I want?" The complement — **prophylaxis**, Nimzowitsch's word — asks *"what does the opponent want, and which quiet move makes it impossible?"* A knight heading for an outpost is stopped by one pawn move played early; a rook lift is prevented by a timely trade. One prophylactic question per move ("if I pass, what's his dream?") is the cheapest strength upgrade above bare tactics — and it's the literal implementation of "restriction before aggression" from the forced-mates module, applied to whole armies.
