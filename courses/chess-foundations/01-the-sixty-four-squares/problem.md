# The Sixty-Four Squares

Ask a strong player where their knight is and they won't look at the board. They'll say "f3" the way you'd say your own street address. That's the skill this whole course is secretly about: **the board lives in their head**, so their eyes and attention are free for ideas.

Right now, the board probably lives *on the table* for you — you look, you re-find your pieces, you lose track of what's defended, and pieces seem to appear out of nowhere to take your queen. That's not a talent gap. It's a training gap, and it closes with exactly the kind of drilling this course is built around.

## How this course trains you

Every section runs the same loop, because *knowing* chess and *seeing* chess are different skills:

1. **Read** the ideas — always with real positions on real boards, never just words.
2. **Quiz** yourself right after, while it's fresh.
3. **Drill.** Speed drills generate endless fresh board-vision exercises — square colors, coordinates, piece paths, notation — and track your accuracy and speed so you can watch yourself get faster.
4. **Sit at the board.** *Practice board* modules deal you real decision points: a guided mode that reasons through positions with you, a spaced-repetition practice mode that brings back the ones you fumble, and an AI coach that grades your written thinking. When you're ready, free play puts you in full games against bots from harmless to nasty.

If you only read, you'll know *about* chess. The drills are where the board moves into your head.

---

## The board is a coordinate grid

Chess is played on an 8×8 grid of 64 squares. Every square has exactly one name, built from two coordinates:

- **Files** are the vertical columns, lettered **a through h** — always from White's left to White's right.
- **Ranks** are the horizontal rows, numbered **1 through 8** — always starting from White's side.

A square's name is its file letter followed by its rank number: the file first, then the rank. Always lowercase.

```chess
fen: 8/8/8/8/8/8/8/8 w - - 0 1
squares: a1, h1, a8, h8, e4
caption: The four corners — a1, h1, a8, h8 — and e4, the most famous square in chess
```

Two anchor facts worth memorizing right now, because everything else hangs off them:

- **a1 is White's left corner**, and it is a **dark** square.
- **h1 is White's right corner**, and it is a **light** square. ("Light on the right" — from either side of the board, the corner square on your right is light.)

The board never changes orientation with the players. When you play Black, the a-file is on *your right* and rank 8 is *closest to you* — but a1 is still a1. This is why beginners who learned squares only from White's view get lost playing Black. Our drills will flip the board on you regularly, on purpose.

## The starting position, by address

Here is the starting position. Don't just look at it — read it as coordinates:

```chess
fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
caption: White pieces on ranks 1–2, Black pieces on ranks 7–8
```

- White's pieces stand on **rank 1**, pawns on **rank 2**. Black mirrors on **ranks 8 and 7**.
- Rooks in the corners: **a1, h1** (White), **a8, h8** (Black).
- Knights next to them: **b1, g1** and **b8, g8**.
- Bishops next: **c1, f1** and **c8, f8**.
- **Queens on their own color**: White's queen on **d1**, Black's on **d8**. (Which color *is* d1? Hold that thought — the next section gives you a trick that answers it for every square on the board.)
- Kings on **e1** and **e8**.

## The parity trick: any square's color, no board needed

You could memorize 64 colors. Or you could compute any of them in one second:

> Turn the file letter into a number (a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8). Look at whether the file number and the rank number are **odd or even**.
>
> - **Both odd or both even** (same parity) → **dark** square.
> - **One odd, one even** (different parity) → **light** square.

Test it on the anchors:

- **a1** → 1 and 1, both odd → **dark** ✓ (White's left corner)
- **h1** → 8 and 1, even + odd → **light** ✓ ("light on the right")
- **d1** → 4 and 1, even + odd → **light**. So White's queen starts on a light square — and she's the "light" (white) queen. *Queen on her own color.*
- **d8** → 4 and 8, both even → **dark**. Black's queen on a dark square. Same rule, both sides.
- **e4** → 5 and 4, odd + even → **light**.

```chess
fen: 3q4/8/8/8/8/8/8/3Q4 w - - 0 1
squares: d1, d8
caption: Queens start on their own color — d1 is light, d8 is dark
```

Why care? Square color turns out to be *strategic* information: bishops live on one color forever, some endgames are won or lost by the color of a corner square, and knowing colors cold is the first layer of playing blindfold. It's also the easiest possible visualization exercise, which is why it's your first drill.

## Diagonals: where the letters and numbers move together

Files go up-down, ranks go left-right, and **diagonals** are the lines where the file and rank change *together*. Every square on one diagonal is the same color — a diagonal can't change color, ever.

The two **long diagonals** run corner to corner:

```chess
fen: 8/8/8/8/8/8/8/8 w - - 0 1
arrows: a1-h8, h1-a8
caption: The a1–h8 diagonal is all dark squares; h1–a8 is all light
```

- **a1–h8**: a1, b2, c3, d4, e5, f6, g7, h8 — file and rank climbing in step. All dark.
- **h1–a8**: h1, g2, f3, e4, d5, c6, b7, a8 — file falling while rank climbs. All light.

A useful check you'll use constantly once bishops enter the picture: *"Are these two squares on the same diagonal?"* Same diagonal means the file distance equals the rank distance. From c1 to g5: files c→g is 4 steps, ranks 1→5 is 4 steps. Equal → same diagonal. From c1 to g6: 4 files but 5 ranks → not a diagonal, no bishop will ever connect them in one move.

## Landmark squares: your mental furniture

You don't hold 64 squares in your head as a list. You hold a handful of **landmarks** and locate everything else relative to them:

| Landmark | Why it matters |
|---|---|
| **e4, d4, e5, d5** | The center — the four most contested squares in chess |
| **f2 / f7** | The weakest squares at the start: defended *only* by the king. Most quick checkmates target them |
| **f3 / c3** (and f6/c6) | Where knights most naturally develop |
| **g1 / c1** corners-ish | Where the kings usually end up after castling (g1/g8 kingside, c1/c8 queenside) |
| **a1, h1, a8, h8** | The corners — your orientation anchors |

```chess
fen: 8/5k2/8/3pp3/3PP3/8/5K2/8 w - - 0 1
squares: d4, e4, d5, e5
caption: The center squares — when someone says "fight for the center," they mean these four
```

When a drill asks you to find b6, don't scan the board square by square. Think: *b-file is one in from the left edge; rank 6 is two down from Black's back rank; b6 is near Black's queenside corner.* Landmarks first, then one or two steps.

## Why this is the real foundation

Everything you'll learn later — tactics, checkmate patterns, endgames, openings — is stored in your memory *as squares*. "Knight on f5 is monstrous." "Back rank weak, rook to e8." "The f7 sacrifice." Players who skip coordinate fluency have to translate every idea through the physical board, which is slow and error-prone. Players who have it can read a game score on the bus, replay it in their head, and *see* it.

You're rated around the level where games are decided by *seeing things one move earlier than your opponent*. This module and its drills are the cheapest rating points you will ever buy.

**Next:** a quick quiz to lock in the grid — then the drills start.
