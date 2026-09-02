# Discovered Attacks & Removing the Guard

The last piece of the X-ray family: what happens when the piece standing on a slider's line is **yours**. Move it, and the slider's attack switches on mid-move — while your moving piece is free to make a threat of its own somewhere else. Two attacks from one move, like a fork, but split across two pieces. These are the tactics that make chess look like sorcery; they're still just lines and counts.

## The discovered attack

Your slider, your blocker, an enemy target down the line. The blocker moves — anywhere — and the slider's attack *appears*. The blocker's move is essentially **free**: whatever it does (capture, attack, threaten), the opponent must usually deal with the unmasked attack first.

The strongest version: the unmasked attack is a **check**. Then the moving piece can do outrageous things with total impunity — the opponent is legally busy:

```chess
fen: r4rk1/6pp/8/3N4/8/1B6/8/6K1 w - - 0 30
arrows: b3-g8, d5-c7
caption: The b3-bishop aims at g8 through the knight. Nc7! — discovered check from the bishop, while the knight attacks the a8-rook. Black must answer the check; Nxa8 follows.
```

Read the mechanics closely: the knight didn't give the check — the *bishop* did, the moment the knight vacated d5. And because Black's move is consumed escaping check, the knight's own threat (the a8-rook) is unanswerable. **A discovered check is a free move for the piece that steps aside.** Strong players describe winning positions as "he has a discovered check" the way you'd say "he has a gun."

The quieter cousin — discovery without check, where the unmasked attack hits a queen or rook — works the same way: the opponent gets one move for two problems. All the fork logic (someone must be loose or outvalued) applies verbatim.

## Double check: the rule-breaker

If the moving piece *also* gives check, both checks land simultaneously — **double check**. Recall the rules module: blocking answers one check, capturing answers one check; nothing answers two. **The king must move.** Full stop.

That makes double check the most forcing move in chess, and it fuels some of the game's most famous finishes. Here's one you can replay from your notation training — Vienna, 1910, Richard Réti playing White against Savielly Tartakower, one of the era's great players:

> **1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Nf6 5. Qd3 e5?! 6. dxe5 Qa5+ 7. Bd2 Qxe5 8. O-O-O!**

White castles queenside *into* the open d-file — leaving his e4-knight hanging on purpose. Tartakower took the bait: **8... Nxe4??**

> **9. Qd8+!! Kxd8 10. Bg5+** — double check: the bishop from g5 *and* the rook from d1, unmasked in the same instant.

```chess
fen: rnbk1b1r/pp3ppp/2p5/4q1B1/4n3/8/PPP2PPP/2KR1BNR b - - 1 10
arrows: g5-d8, d1-d8
caption: After 10. Bg5+ — double check. Neither checker can be blocked or captured in one move; the king must step, and both his squares lose.
```

The king has exactly two squares, and both end in mate: **10... Kc7 11. Bd8#** or **10... Ke8 11. Rd8#**. A queen sacrificed for a two-move forced mate — powered entirely by the double check making every defensive resource illegal. Réti's finish is 115 years old and still the standard demonstration that **against double check, material means nothing; only the king's feet matter.**

(Both lines verify on this course's engine — as does every diagram you've seen. Replay the game blind from the score above; it's nine moves and worth it.)

## Removing the guard: tactics against defenders

The X-ray tactics attack *pieces*. The demolition tactics attack *relationships* — specifically, the defender that makes your target "safe." Three flavors, one idea:

**Capture the defender.** The bluntest: the thing guarding your target is itself capturable. Trade it off, then take the target. You met this in the Pin Lab (Bxf6 before Qxd5); it needed no cleverness, only *noticing what defends what*.

**Deflection (overloading).** A defender guarding **two** things can't keep both promises. Capture one — when it recaptures, it has abandoned the other:

```chess
fen: 4r1k1/1b1q1ppp/p7/8/8/1Q6/P4PPP/4R1K1 w - - 0 25
arrows: d7-e8, d7-b7
squares: e8, b7
caption: Black's queen guards both the e8-rook and the b7-bishop. Rxe8+ Qxe8 — the guard is deflected — Qxb7. One defender, two jobs, one paycheck.
```

The detection skill is drawing the **defense map**: for each enemy piece, what is it actually guarding? Any defender with two jobs is a target — not of attack, but of *accounting*. (And notice this is the pin's "fake defender" idea generalized: pins fake defenders by law, overloads fake them by scheduling.)

**Luring (decoy).** Force an enemy piece *onto* a bad square — usually with a sacrifice — where a follow-up tactic collects it. Réti's 9. Qd8+!! was exactly this: the king was lured to d8, where the double check was waiting. Decoys are the tactic that most rewards calculating **checks first**: nearly every decoy is a check or a capture, which is why the scan keeps finding "crazy" moves that work.

## The combination: tactics in sequence

A **combination** is a forced sequence stitching these together — often with sacrifices — where every link is a check, capture, or unanswerable threat. Réti's game is the template: *decoy* (Qd8+) → *double check* (Bg5+) → *mate pattern* (Bd8#/Rd8#). You don't find such sequences by staring harder; you find them by running the forcing-move scan at every node: **checks, then captures, then threats — his replies, then yours again.** When each of your moves forces and each of his replies is unique, you can calculate five moves as reliably as one.

That skill — walking a forced line without the board's help — is precisely the visualization you've been drilling since Part I. Combinations are where it pays out.

**Next:** the Discovery Lab. Then the whole tactical toolkit faces the quiz — and after that, we point it at the enemy king.
