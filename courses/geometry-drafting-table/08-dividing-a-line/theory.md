# Fractions, roots, and what the compass can reach

## The general division

To cut $AB$ into $n$ equal parts:

1. Draw any ray from $A$.
2. Step $n$ equal lengths along it, arriving at $F$.
3. Join $F$ to $B$.
4. Draw parallels to $FB$ through each of the intermediate step points.

Each parallel cuts $AB$ at the corresponding fraction, by VI.2. It costs one parallel per division, so $n$ parts is roughly $3n$ steps on the drafting table — but on paper, with a set square slid along a straightedge, all $n-1$ parallels are one continuous motion. This is why a draughtsman's set square exists.

## Why your eye is bad at thirds

Ask someone to bisect a line by eye and they are accurate to within a percent or two. Ask for a third and the mark lands systematically *too far along* — typically nearer 0.37 than 0.333 — and the two-thirds mark lands correspondingly short.

Two things are going on, and they point the same way.

The first is general and well established: estimates of a proportion **regress toward the middle of the response range**. Small fractions come out too big, large ones too small, and the crossing point is the middle. This is the central tendency that psychophysics has measured in proportion judgement for a century — Hollands and Dyre's cyclical power model is the standard modern account — and it is not specific to drawing.

The second is specific to halves: bisection has a perceptual cue and trisection does not. You can see when two halves *balance*. Nothing balances at a third, so there is nothing to correct the drift with.

The exact number depends on the observer, the length and how the question is asked, so treat 0.37 as the size of the effect rather than a constant. The *direction* is the reliable part, and the direction is all you need: your thirds are too close to the middle.

The practical consequence is that any composition relying on thirds needs constructing or counting, never eyeballing — and that the drill module coming next is worth the four minutes, because measured feedback is the only thing that recalibrates a bias you cannot feel.

## Constructible numbers, precisely

> **Theorem (Wantzel, 1837):** starting from a segment of length 1, the lengths you can construct with straightedge and compass are exactly those obtainable by finitely many additions, subtractions, multiplications, divisions and square roots.

Equivalently: a constructible number lies in a field extension of $\mathbb{Q}$ of degree $2^k$. Each new circle-line or circle-circle intersection solves at worst a quadratic, so each step at most doubles the degree, and a tower of doublings can only ever produce a power of two.

What that buys you:

| Want | Reachable? | Why |
|---|---|---|
| any rational fraction of a length | yes | division |
| $\sqrt{2}$, $\sqrt{3}$, $\sqrt{5}$ | yes | square roots; geometric mean construction |
| $\varphi = (1+\sqrt5)/2$ | yes | one square root |
| $\sqrt[3]{2}$ | **no** | degree 3 |
| $\cos 20°$ (i.e. trisecting $60°$) | **no** | degree 3 |
| $\pi$, $\sqrt{\pi}$ | **no** | transcendental (Lindemann, 1882) |

## The golden rectangle, and its one honest property

A rectangle with sides in ratio $\varphi : 1$ has a property nothing else has: **cut a square off one end and what remains is a rectangle of the same proportions.** That follows directly from $1/\varphi = \varphi - 1$.

```geom
size 540 300
point A 10 14
point B 91 14
point C 91 64
point D 10 64
seg A B
seg B C
seg C D
seg D A
point E 60 14
point F 60 64
seg E F
accent seg_EF
label E below
label F above
note 26 34 square
note 68 34 phi : 1 again
caption Remove a square from a golden rectangle and the remainder is another golden rectangle. This is the only proportion for which that is true.
```

Repeat the cut forever and the squares spiral inward toward a point. Drawing a quarter-circle in each square gives the figure usually labelled "the golden spiral" — which is worth knowing is **not** a logarithmic spiral. It is a piecewise-circular approximation to one, with a visible curvature jump at every join. Track III draws the real thing beside it.

## An aside on the rule of thirds

The compositional guideline has nothing to do with the golden ratio, despite a persistent claim that it is an approximation to it ($0.333$ against $0.382$ is not close). It appears in print in John Thomas Smith's *Remarks on Rural Scenery* (1797), as a rule about balancing light and dark masses, and it survives because it is easy to apply and reliably avoids the dead-centre placement that flattens a picture.

If you want the golden cut instead, the previous module's construction gives it exactly, and $5:8$ puts the mark within 0.7% of the line's length. Both are defensible; neither is magic.
