# The reach of two tools

## Euclid's postulates, in his order

The *Elements* opens with definitions, then five postulates — the things you are allowed to assume you can do. In modern phrasing:

1. A straight line may be drawn from any point to any other point.
2. A finite straight line may be extended indefinitely.
3. A circle may be drawn with any centre and any radius.
4. All right angles are equal to one another.
5. *The parallel postulate.* If a line crossing two others makes the interior angles on one side sum to less than two right angles, those two lines meet on that side.

The first three are the two tools. The fourth is a uniformity claim — space does not have different flavours of right angle in different places. The fifth is the famous one: it is longer and clumsier than the others, and for two thousand years mathematicians tried to prove it from the first four. They failed, and in the nineteenth century Gauss, Bolyai and Lobachevsky worked out why: you can deny it consistently, and you get a perfectly coherent non-Euclidean geometry. Drop it and the geometry of the sphere and the hyperbolic plane open up.

For a course about drawing on flat paper, the fifth postulate is true and we will use it without ceremony. But it is worth knowing it was a choice, because it is the first hint that geometry describes a *possible* space rather than the only one.

## The collapsible compass, and why it does not matter

Euclid's compass forgets its setting when lifted. This sounds crippling: it seems to mean you cannot take a length from one part of the drawing and carry it to another.

Proposition I.2 shows it is not crippling at all. With a collapsible compass you can construct, at any point you like, a segment equal to any segment elsewhere. The construction is fiddly (you will build it in module 2), but once you have it, *every* later construction may behave as though the compass were rigid. This is the first time you will meet a move that recurs throughout mathematics: prove that a restricted tool can simulate a stronger one, then stop worrying about the restriction.

In this course the drafting table gives you both. The plain **Compass** tool is Euclid's — centre plus a rim point. The **Rigid compass** tool takes a centre plus two points whose distance sets the radius, and it is unlocked from module 4 onward — that is, once you have built I.2 yourself in module 2.

## What the two tools cannot do

Three problems came down from antiquity, and every one of them is impossible with straightedge and compass alone. The proofs took until the nineteenth century.

> **Theorem (Wantzel, 1837):** a length is constructible from a unit length exactly when it can be written using $+$, $-$, $\times$, $\div$ and square roots. Equivalently, the number must lie in a field obtained from the rationals by a tower of degree-2 extensions, so its degree over $\mathbb{Q}$ is a power of two.

That single theorem kills all three classical problems:

- **Trisecting an arbitrary angle.** Trisecting $60°$ requires solving $8x^3 - 6x - 1 = 0$, a cubic with no rational root; its solutions have degree 3 over $\mathbb{Q}$, and 3 is not a power of two.
- **Doubling the cube.** You need $\sqrt[3]{2}$, of degree 3. Same wall.
- **Squaring the circle.** You need $\sqrt{\pi}$, and Lindemann proved in 1882 that $\pi$ is transcendental — not the root of *any* polynomial with rational coefficients, let alone one of degree a power of two.

Note what is and is not being claimed. You can trisect *some* angles easily — a right angle, for instance. You can trisect any angle to any accuracy you like by other means. What you cannot do is trisect an arbitrary angle *exactly* with these two tools. Anyone who tells you they have is mistaken, and this has been provably true since 1837.

## Which polygons you can build

The same theory answers a question a pattern designer actually cares about.

> **Theorem (Gauss–Wantzel):** a regular $n$-gon is constructible with straightedge and compass exactly when $n = 2^k p_1 p_2 \cdots p_m$, where the $p_i$ are *distinct* Fermat primes — primes of the form $2^{2^t} + 1$. The only known Fermat primes are 3, 5, 17, 257 and 65537.

![A grid of the numbers 3 to 60, each shaded green if a regular polygon with that many sides is constructible with straightedge and compass, grey otherwise. 3, 4, 5, 6, 8, 10, 12, 15, 16, 17, 20, 24, 30, 32, 34, 40, 48, 51, 60 and others are green; 7, 9, 11, 13, 14, 18, 19, 21, 22, 23, 25 and others are grey.](/courses/geometry-drafting-table/01-constructible-polygons.svg)

So: triangle yes, square yes, pentagon yes, hexagon yes, **heptagon no**, octagon yes, **nine-gon no**, decagon yes. The seventeen-gon — which sounds absurd — is constructible, and Gauss found the construction in March 1796, a month before his nineteenth birthday. His biographer Dunnington reports that he asked for a seventeen-gon on his tombstone; he did not get one, and the mason is said to have objected that at that many sides it would look like a circle. (There is a seventeen-pointed star on the Gauss monument in Brunswick, which is where the story usually gets attached.)

The practical upshot for a designer: if your pattern wants seven-fold or nine-fold symmetry, no amount of compass cleverness will lay it out exactly. You will need to divide a circle by approximation, by a marked ruler, or by a different construction method entirely — and knowing that in advance saves an afternoon.

## Dürer's *Underweysung der Messung*

Published in Nuremberg in 1525, in German rather than Latin, deliberately: Dürer wanted craftsmen to read it. Its four books run roughly as follows.

**Book I** — lines and curves, including spirals and conic sections, which Dürer generates by the honest method of slicing a cone and plotting the section point by point. **Book II** — plane figures, polygons and tilings; this is where his famous *approximate* pentagon construction appears. **Book III** — applications to architecture, lettering and engineering, including the construction of Roman capitals on a grid. **Book IV** — solids, nets for folding them, and perspective, ending with the drawing machines.

Two things are worth knowing about it. First, Dürer was not a professional mathematician and his book contains constructions that are approximate while reading as exact — his pentagon among them. Later mathematicians pointed this out, sometimes unkindly. Second, it did not matter much: the book worked, because it put geometry into the hands of people who had never had it, in their own language, with pictures.

This course is not above Dürer's approximations, either. A construction that is right to within a hair is often the practical answer at the easel. But you should know which kind you are using, and the drafting table will always tell you.

## Further reading

- Euclid, *Elements* — the standard English reference is Thomas Heath's translation with commentary (1908, revised 1926); David Joyce's annotated online edition at Clark University is free and complete.
- Albrecht Dürer, *Underweysung der Messung* (Nuremberg, 1525); an English translation by Walter Strauss was published as *The Painter's Manual* (1977). Several libraries have digitised the original — worth looking at the woodcuts even if the Early New High German is out of reach.
- For the impossibility results: any undergraduate abstract algebra text covering field extensions; the argument is short once you have the machinery.
