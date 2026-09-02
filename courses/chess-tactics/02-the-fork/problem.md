# The Fork

A **fork** (or double attack) is one piece attacking two targets with a single move. The logic is brutal and simple: your opponent gets one move to answer two problems. One target gets saved; the other gets taken. Forks are the most common material-winning tactic in all of chess — at your level, by a landslide — and they're built entirely out of two skills you now have: **piece vision** (what does this piece attack from that square?) and the **loose-piece register** (which targets can't survive being attacked?).

## Anatomy of a fork

For a fork to actually win material, three things must line up:

1. One move puts a piece where it attacks **two things at once**.
2. The forker itself is **safe** on that square (the count! — an attacked forker on a defended square is just a blunder with ambition).
3. The two targets **can't both be saved** — because at least one is loose, or worth more than the forker, or is the king (a check *must* be answered, making the second target dead meat).

That third point explains the ideal fork targets: **king + anything** (the check forces the reply), **queen + anything cheaper**, and **two loose pieces**.

## The knight fork: chess's signature crime

Knights are the fork machine, for three compounding reasons: they attack up to **eight squares at once**; their attacks **can't be blocked**; and — the subtle one — a knight attacks pieces that almost never attack it back, because queens, rooks, and bishops standing on the knight's ring can't reach the knight's square (their lines don't bend). The victims can only run.

```chess
fen: r3k3/1pN5/8/8/8/8/8/4K3 b - - 0 1
arrows: c7-e8, c7-a8
caption: The royal family fork: Nc7+ hits king and rook. Black must answer the check; the rook is already lost.
```

That c7 square — forking e8 and a8 — is such a famous motif it has a name: the **family fork** on c7/f7/c2/f2. It's why experienced players feel physical discomfort leaving a rook on a8 with a knight splashing around on b5 or d5.

The most valuable habit this module can give you: **when any knight (yours or theirs) sits within two moves of your king or queen, trace its ring.** A knight two squares from your queen is a loaded gun; the drill you did in Part I (knight paths) is the trigger-awareness training.

## The pawn fork: maximum insult, minimum price

A pawn attacks two diagonal squares — put enemy pieces on both and the cheapest unit in the game wins a piece outright. Nothing worth 3+ can profitably capture a defended pawn, so pawn forks barely even need the safety count:

```chess
fen: 4k3/8/2n1b3/3P4/8/8/8/4K3 b - - 0 1
arrows: d5-c6, d5-e6
caption: The d-pawn advances to d5 and forks knight and bishop. One of them is coming home with White.
```

Pawn forks usually arrive by an **advance with tempo** — watch for enemy pieces standing on the same rank two files apart, one diagonal-step ahead of a pawn. The center pawns (d- and e-) are serial offenders, which is one more quiet reason the center matters.

## The queen fork: check plus loose piece

The queen's eight rays make her the easiest piece to fork with — usually as **check on one line, loot on another**:

```chess
fen: 6k1/6pp/8/r2Q4/8/8/5PPP/6K1 b - - 0 1
arrows: d5-g8, d5-a5
caption: Qd5+ — check along the diagonal, and the loose rook on a5 sits on the queen's rank. King moves, Qxa5.
```

Note what made it work: the rook on a5 was **loose**. Against a defended rook, Qd5+ followed by Qxa5 just trades queen for rook after the recapture — the count vetoes the tactic. Queen forks are less about clever geometry and more about your LPDO register: every loose enemy piece is half a queen fork already; the other half is finding the check.

Kings and bishops fork too (a king in the endgame forking two loose pawns is bread-and-butter technique; a bishop skewering... no, that's next module — a bishop *forking* two rooks on one diagonal happens plenty). Any piece that attacks two squares can fork.

## Seeing forks before they happen

Forks look like lightning but are built like plumbing. The pre-conditions are visible a move or two ahead:

- **Two of your pieces on one knight-ring.** The killer configuration: king and queen a knight's-move-pattern apart with an enemy knight in range. When your queen moves, glance at where the enemy knights could check.
- **Loose pieces** (always, forever). A fork on two *defended* pieces wins nothing.
- **Forcing setup moves.** Strong players *manufacture* forks: a check that herds your king onto the forking ring, a capture that drags your queen onto it. When you're forced to move a big piece, pick the square that shares no ring, rank, or diagonal with its expensive siblings.

And offensively, reverse it: after every enemy move, run the scan and ask — *did he just leave two things on one of my pieces' attack-patterns?* The fork lab next door will make you ask it about forty times.

**Next:** the Fork Lab — real positions, forks to find and forks to decline (the count still rules), guided first, then cold.
