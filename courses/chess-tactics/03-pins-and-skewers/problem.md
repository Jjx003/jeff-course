# Pins & Skewers

Forks multiply attacks across squares. **Pins and skewers multiply along a single line** — they're what sliders (bishops, rooks, queens) do instead of forking. Both tactics have the same skeleton: three pieces on one line — your slider, an enemy piece in front, an enemy piece behind. The only difference is which enemy piece is more valuable.

## The pin: frozen in place

A **pin** puts the *cheaper* enemy piece in front and something precious behind it. The front piece is stuck — moving it exposes the treasure.

Two grades, worth keeping crisply separate:

**Absolute pin** — the piece behind is the **king**. Moving the pinned piece would expose the king to check, which is *illegal*. The pinned piece is not restricted — it is **paralyzed by law**.

```chess
fen: r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3
arrows: b5-c6, b5-e8
caption: The Ruy Lopez pin: Bb5 pins the c6-knight against the king. Until something changes, that knight legally cannot move.
```

**Relative pin** — the piece behind is merely valuable (usually the queen or a rook). The front piece *can* move; it just usually shouldn't:

```chess
fen: rnbqkb1r/ppp2ppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR b KQkq - 3 4
arrows: g5-f6, g5-d8
caption: Bg5 pins the f6-knight to the queen — a relative pin. The knight may move, but the queen would fall.
```

Relative pins leak: if the pinned piece can move **with a big enough threat** (a check, a capture of something huge), the "pin" evaporates and the pinner looks silly. Absolute pins never leak. When you calculate against a relative pin, always ask: *what if the pinned piece just... leaves, with tempo?*

## Why pins win material: the fake defender

The deep value of a pin isn't the frozen piece itself — it's that **a pinned piece is lying about everything it defends**. It still *looks* like a defender in your opponent's counting, but it can't legally (or sanely) recapture. Every count from module one gets re-audited through this lens:

- A pawn "defended" by an absolutely pinned knight is actually **loose**.
- A square "covered" by a pinned piece is actually **available** — you can park pieces there, even the queen, right inside its phantom gaze.

This is the #1 practical use of pins at every level: not winning the pinned piece, but *cashing the things it pretended to defend*.

## Winning the pinned piece itself: pile up

A frozen target invites a mob. The recipe: **attack the pinned piece more times than it's defended — cheapest attackers first, pawns ideally,** because the victim can't run:

```chess
fen: r1bqkbnr/pppp1ppp/2n5/1B2p3/3PP3/5N2/PPP2PPP/RNBQK2R w KQkq - 0 4
arrows: d4-d5, b5-c6
caption: The c6-knight is absolutely pinned — and d5 attacks it with a pawn. It cannot run; b7/d7 can recapture, but pawn-takes-knight still nets +2.
```

Count it honestly (always): d5 hits the paralyzed knight; ...it can't move; dxc6 wins knight (3) and Black recaptures the pawn (1). Net +2 with one pawn push. Pinned pieces don't need brilliancies — they need arithmetic and patience.

## Breaking a pin (you'll be on the receiving end constantly)

Four exits, roughly in order of preference:

1. **Break the line** — put something between the pinner and the treasure (…Bd7 against the Ruy pin), or move the treasure off the line (castle! …Qe7-then-somewhere; kings step off diagonals).
2. **Question the pinner** — attack it with pawns (…a6 and …b5 vs Bb5; …h6 and …g5 vs Bg5). Careful: pawn storms in front of your own king buy the unpin at a structural price.
3. **Trade it off** — offer your own bishop swap on the line.
4. **Tolerate it** — genuinely fine when the pinned piece isn't attacked further and isn't needed elsewhere. Panicking against a harmless pin wastes more games than the pins themselves.

The emergency to never miss: a pinned piece **attacked by one more thing than defends it** must be unpinned or reinforced *this move*.

## The skewer: the pin, reversed

Swap the two enemy pieces: now the **valuable one stands in front** and the cheaper one behind. Attack the front piece; it must move (especially if it's the king — that's a check); collect what's behind. Where a pin freezes, a **skewer** shoos:

```chess
fen: 4r3/8/8/4k3/8/8/8/4R1K1 b - - 0 1
arrows: e1-e5, e1-e8
caption: The rook checks the king — which must step off the e-file, abandoning the rook behind it. A skewer is a pin that pays immediately.
```

Skewers love endgames: kings finally wander into the open, queens and rooks stand on long empty lines, and every check is a potential skewer. The classic drill-pattern: enemy king and queen (or rook) on the same rank, file, or diagonal → look for the check *from the far side*.

## One habit to rule the line tactics

Every time three-or-more pieces stand on one line — any line, any colors — spend two seconds: *slider at one end? What order are the values in?* That's the entire detection algorithm:

- Cheap enemy in front, treasure behind → **pin** (freeze it, pile on it, cash its fake defenses).
- Treasure in front, cheap behind → **skewer** (hit the front, collect the back).
- Your pieces lined up with his slider at the end → **you're the victim** — fix it before it matures.

The X-ray vision you built in Part I's line drills was for exactly this. Lines aren't where pieces stand; they're where pieces are *aligned*.

**Next:** the Pin Lab — freeze, pile, cash, escape.
