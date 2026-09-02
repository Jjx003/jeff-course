# Line Vision

A slider stands on the board; one square is marked. **Does the piece attack it?** Sometimes a blocking pawn is in the way — the answer changes, and that's the trap being trained.

Your toolkit:

- **Rook:** same file letter or same rank number. Then walk the ray for blockers.
- **Bishop:** file distance = rank distance, and the colors must match (a light-squared bishop can never touch a dark square — the fastest "No" available).
- **Queen:** run the rook test, then the bishop test.
- **Blockers:** the ray stops at the *first* piece. A blocked yes is a no.

Mixed in: the occasional square-color question, because color *is* the bishop shortcut.

Pass at 85%, then chase speed. When "does the bishop on b2 see g7?" feels like being asked what 2+2 is, you're done — and Part II's tactics will land on prepared ground.
