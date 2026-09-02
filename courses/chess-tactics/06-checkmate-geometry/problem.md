# The Geometry of Checkmate

Every tactic so far wins *material*. Checkmate wins the *argument*. And here's the useful secret: mates aren't found by inspiration — they're found by **pattern recognition plus the checks-first scan**. Strong players know a few dozen mating shapes the way you know faces; at your level, four patterns plus one search habit will find more mates in your games than any amount of raw effort.

## What mate requires, mechanically

Checkmate = check where all three escapes fail. So *auditing* a candidate mate is always the same three questions, in the same order you learned for escaping:

1. **Capture?** Can anything take the checking piece? (Is your checker protected or out of reach?)
2. **Block?** Any interposing square on the check line? (Knight and adjacent checks skip this question.)
3. **Run?** Does the king have a square that's neither occupied by his own piece nor attacked?

Three noes = game over. Every pattern below is just a pre-fabricated way of making all three answers "no" at once — usually by borrowing the enemy's own pieces as prison walls.

## Pattern 1: the back-rank mate

You met it in Part I; it anchors the family. The castled king's own pawn-shield becomes his tomb when a heavy piece lands on the sealed back rank:

```chess
fen: 6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1
arrows: e1-e8
caption: Re8#. The pawns answer "run?" with no; the empty rank answers "block?" and "capture?" with no.
```

The audit in fast-forward: capture — nothing reaches e8; block — nothing black can reach the e-file's top; run — f7, g7, h7 are Black's own pawns. The three defensive resources were all pre-cancelled by geography. That's what a *pattern* is: an argument you've already finished before the game began.

## Pattern 2: the support mate (the queen's kiss)

A queen standing **adjacent** to the enemy king covers every escape square by herself — the only flaw is that the king can capture her. Fix that one flaw with any defender and it's mate:

```chess
fen: 6k1/5p2/5Q2/8/8/8/1B6/6K1 w - - 0 1
arrows: f6-g7, b2-g7
caption: Qg7# — the queen covers everything from point-blank range, and the b2-bishop (whose diagonal opens the moment she steps off f6) makes her untouchable.
```

This is the workhorse mate of queen endings and the finisher of most beginner attacks: **walk the queen to a protected square touching the king.** The protector can be a king, pawn, knight, anything. When you're attacking, the question "can my queen land next to his king, protected?" is worth asking every single move.

## Pattern 3: the smothered mate

The knight's jump means *its* checks can never be blocked — so a king completely walled in by his own pieces loses to a lone knight:

```chess
fen: 6rk/5Npp/8/8/8/8/8/6K1 b - - 0 1
caption: Nf7# — the king's own rook and pawns answer "run?" for him. Nothing captures a knight on f7 here; nothing ever blocks a knight.
```

The full classic (Philidor's legacy) arrives via a queen sacrifice: Qg8+!! Rxg8, Nf7# — the rook is *decoyed* onto g8 to complete its own king's prison. You now know every ingredient in that sentence: decoy, knight geometry, escape audit. File the trigger: **enemy king in the corner, his rook next to him, your knight within reach of f7/f2 — start calculating.**

## Pattern 4: the Arabian mate

The oldest recorded mating pattern — it appears in medieval shatranj manuscripts, centuries before the queen even had her modern powers. Rook and knight, corner king:

```chess
fen: 7k/7R/5N2/8/8/8/8/6K1 b - - 0 1
caption: The Arabian mate — the rook checks on h7; the f6-knight covers both g8 (the escape) and h7 (the capture).
```

The knight's double duty is the beauty: one piece answers both "run?" and "capture?". Rook-and-knight cooperation like this decides real endgames — the pattern generalizes to any corner.

## The f7 chapter, closed properly

Part I flagged f7/f2 as the board's soft spots. The famous cheap shot aimed there is **Scholar's Mate**: 1. e4 e5 2. Bc4 Nc6 3. Qh5 — threatening Qxf7#, the support mate (bishop protects the queen on f7). If Black sleepwalks with 3... Nf6??, then **4. Qxf7#**.

Two things to take from it, since opponents at your level will try it *constantly*:

- **The defense is calm development**: 3... Qe7 (or 3... g6 4. Qf3 Nf6) guards f7 and gets on with life. The queen that sprinted out on move three now gets chased around by developing moves — Black ends up *ahead* in development. Punishing early queen raids is a profit center, not a survival skill.
- **Never play for it yourself.** It loses by force against anyone awake, and it trains exactly the wrong habits. The proper use of the f7 knowledge is the slow version: aim real pieces there with real support — like the Fried Liver ideas the Italian game generates, or the Nf7 fork you played in the Fork Lab.

## Hunting mate-in-one like a professional

The gym next door will deal you fresh positions and ask for the mate. The search discipline that always finds it:

1. **List every check.** All of them — captures-with-check, quiet checks, ugly checks. In most positions that's 2–6 moves; the list is small *because* checks are rare.
2. For each check, run the three-question audit: capture? block? run?
3. The mate is the check where all three fail. If no check passes, the position has no mate-in-one — knowing that *for sure* is equally valuable (it stops you lunging).

Notice what this isn't: staring at the king hoping. Enumerate, audit, done. It's the same forcing-move scan you've run all course, pointed at the ultimate target — and after enough gym reps, the four patterns above will short-circuit the search entirely: you'll see the shape before you see the move.

**Next:** the Mate-in-One Gym. Then the forced mates — delivering checkmate with K+Q and K+R from any position, the skill that converts every won game.
