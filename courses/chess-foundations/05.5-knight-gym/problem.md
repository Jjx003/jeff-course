# Knight Gym

Two exercises, mixed:

1. **One-move reach** — a knight and a marked square: can it jump there in one move? Run the color check first (same color = instant no), then the 2+1 ring.
2. **Minimum hops** — how many moves does the knight need to reach the marked square? Answers run 1–4. Work *backwards* from the target: picture the ring around it (those are the "1 away" squares), then ask if the knight stands on any of them.

Remember the parity shortcut: same-color squares are always an **even** number of hops apart, opposite colors **odd**. If you're torn between 2 and 3, the colors have already decided.

Corners are the trap zone — a knight one diagonal step from its target *in the corner* (a1→b2) needs **four** moves. The drill will serve you these; savor them.

Pass at 85%. Knight vision is the slowest of the piece-vision skills to build and the most valuable at your level — nearly every double attack you'll suffer or deliver in Part II rides on it.
