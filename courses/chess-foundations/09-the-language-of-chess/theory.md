# Notation — Reference & Fine Print

## The complete SAN grammar (one table)

```text
move      = castling | piece-move | pawn-move
castling  = "O-O" | "O-O-O"
piece-move= LETTER [disambig] ["x"] SQUARE
pawn-move = [file-of-departure "x"] SQUARE ["=" PROMOPIECE]
suffix    = "+" (check) | "#" (mate)          — appended to any of the above
LETTER    = K | Q | R | B | N
disambig  = file | rank | file+rank            — smallest that uniquely identifies
```

Disambiguation precedence trips people: **file first**, rank only when the pieces share a file, both only when neither alone works. So knights on b1 and f3 both reaching d2 → `Nbd2` (files differ). Rooks on e1 and e5 both reaching e3 → `R1e3` (same file, ranks differ). Queens on a1, a5, e1 all reaching... that's `Qa1c3`-territory — you may go your whole life without writing one.

A subtle rule: disambiguation is only added when *legally* necessary. If the second knight is pinned to your king and can't actually move to d2, plain `Nd2` is correct. (Our engine and drills apply this properly — one more reason the notation drill's wrong answers are instructive.)

## Other notations you'll meet in the wild

- **Long algebraic**: `Ng1-f3`, `e2-e4` — from-square spelled out, hyphens for moves, `x` for captures. Some beginner books and many chess engines' logs use it. Read it fine; write SAN.
- **UCI / engine format**: `g1f3`, `e7e8q` — pure coordinates, promotion letter appended. What software speaks internally (this app's free-play bots included).
- **Descriptive notation** — `P-K4`, `N-KB3` — the pre-1980 English system. You only need to know it exists so old books ("P-K4!") don't look like cursed runes. Each square had *two* names (one per side!). Humanity moved on for good reasons.
- **Figurine algebraic** — piece letters replaced with symbols (♞f3) in print. Same grammar exactly.

## PGN: how games are stored

Downloadable games come as **PGN** (Portable Game Notation): a header of `[Tag "Value"]` pairs (Event, players, result, date, often the opening) followed by the SAN move text, possibly with `{comments}` and `(variations)`. When you export a game from any chess site, that's the format — and being fluent in SAN means a PGN file reads like prose.

## FEN edge details worth knowing

- The en-passant field records the *skipped* square (e.g. `e6` after e7–e5) — many tools write it whether or not a capture is actually possible. It's part of what makes positions "the same" for repetition purposes.
- Castling rights in FEN say which rights *survive*, not whether castling is currently legal — `KQkq` with a bishop still on f1 just means the history allows it eventually.
- Two positions with identical piece placement but different move counters are the same position for repetition claims (fields 1–4 decide identity; fields 5–6 are bookkeeping).

## Notation as a training instrument (why we're this thorough)

Reading a move forces three mental acts: locate the destination square (coordinates), find the piece that could go there (piece vision), and update your inner board (working memory). That's the entire blindfold-chess skill stack, exercised one move at a time with instant verification. Strong players didn't learn notation because they were strong; drilling the read-visualize-verify loop is part of *how* they got strong. Treat every printed game you ever read as a free visualization workout.
