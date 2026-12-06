## Dies per wafer

A rough industry approximation for rectangular dies on a circular wafer is:

$$
\text{DPW} \approx
\frac{\pi d^2}{4A}
- \frac{\pi d}{\sqrt{2A}}
$$

where:

- $d$ is wafer diameter in millimeters.
- $A$ is die area in square millimeters.

The first term divides wafer area by die area. The second term estimates edge
losses because rectangular dies near the circular boundary are incomplete.

Why is the edge term the wafer's circumference over $\sqrt{2A}$? Reason it out
from a square die before opening the box.

> **Derivation (the edge-loss term):** The wafer's edge is a circle of length
> $\pi d$. A square die of area $A$ has side $\sqrt{A}$ and diagonal
> $\sqrt{2A}$. Walking around the rim, roughly one partial die is cut off for
> every die-diagonal of rim you pass, so about $\pi d / \sqrt{2A}$ sites are
> lost. Check it against the lab: a 120 mm$^2$ die on a 300 mm wafer gives
> $\pi \cdot 300^2 / 480 = 589.0$ whole-area sites minus
> $\pi \cdot 300 / \sqrt{240} = 60.8$ edge sites, which floors to 528.

This is still an approximation. Real die-per-wafer depends on scribe lanes,
edge exclusion, reticle layout, die shape, and whether partially usable edge
locations exist. For early reasoning, the approximation is good enough.

## Poisson yield

Convert die area from square millimeters to square centimeters:

$$
A_{\text{cm}^2} = \frac{A_{\text{mm}^2}}{100}
$$

If fatal defects are randomly distributed with density $D$ defects per
cm$^2$, then the expected number of fatal defects on one die is:

$$
\lambda = A_{\text{cm}^2}D
$$

The probability of zero fatal defects under a Poisson distribution is:

$$
Y = e^{-\lambda}
$$

Module 2's theory tab derives this exponential from independent defects.

**Key idea:** Doubling die area doubles $\lambda$, which *squares* the
probability of a perfect die, since $e^{-2\lambda} = (e^{-\lambda})^2$. A die
that yields 80% at one size yields 64% at twice the size.

Real defects cluster: a particle shower or a bad region of the wafer kills
several neighbouring dies at once, which wastes defects on dies that were
already dead. A common clustered alternative is Murphy's model (B. T. Murphy,
*Proceedings of the IEEE*, 1964), which you will not need for the lab:

$$
Y_\text{Murphy} = \left(\frac{1 - e^{-\lambda}}{\lambda}\right)^2
$$

![Yield against die area from 0 to 900 square millimetres for defect densities 0.05, 0.1 and 0.2 per square centimetre, Poisson as solid lines and Murphy as dashed lines; all curves fall with area, Murphy sits above Poisson for large dies, and the lab's 120 and 820 square millimetre scenarios are marked at yields 0.908 and 0.664](/courses/semiconductor-pipeline/03-yield-vs-die-area.svg)

The two models agree for small dies and part company for big ones. At
$D = 0.2$ and 800 mm$^2$ ($\lambda = 1.6$), Poisson predicts 20% yield and
Murphy 25%. That gap is why yield numbers quoted without a model and a defect
density are hard to compare.

## Good dies per month

The basic monthly output model is:

$$
\text{good dies/month} =
\text{wafers/month} \times \text{dies/wafer} \times \text{yield}
$$

This ignores binning, cycle time, package yield, and demand mix. Those omissions
are useful for now because the model shows the core levers clearly.

Fewer sites per wafer and a lower yield per site compound. Divide a wafer's
cost by the good silicon it produces and the price of each good square
millimetre climbs with die size:

![Two panels against die area on a 300 millimetre wafer. Left, on a log scale, candidate dies per wafer fall from thousands to about 60 at the reticle limit, and good dies fall further, to about 25 at defect density 0.1 and about 10 at 0.2. Right, the cost per good square millimetre for an illustrative 20,000 dollar wafer rises from the 0.283 dollar floor to 0.93 dollars at defect density 0.1 and 2.20 dollars at 0.2](/courses/semiconductor-pipeline/03-cost-per-good-die.svg)

**Pitfall:** Do not price a big die as "die area times cost per mm$^2$ of
wafer." In the figure, a reticle-sized die at $D = 0.1$ costs about 3.3 times
the naive figure per square millimetre, and at $D = 0.2$ about 7.8 times.

## Bottleneck capacity

For a line with several required process families, where $C_i$ is the monthly
wafer capacity of family $i$, the bottleneck is the minimum capacity:

$$
\text{capacity} = \min_i C_i
$$

Adding more of a non-bottleneck tool does not increase total output until the
current bottleneck is relieved.
