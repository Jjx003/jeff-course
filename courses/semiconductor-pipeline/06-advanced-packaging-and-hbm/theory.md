## The memory-distance problem

Moving data costs energy and time. The farther a bit travels, the more
capacitance it charges, the more repeaters it touches, and the more scheduling
complexity it creates. AI accelerators are built around this fact.

HBM improves the tradeoff by putting DRAM stacks close to the compute die and
using a very wide interface:

$$
\text{Bandwidth} = \text{transfers per second} \times \text{bits per transfer}
$$

Instead of pushing a narrow interface to extreme clock rates, HBM makes the
interface wide and nearby. The package is what makes that possible.

For one HBM stack, "bits per transfer" is the bus width and "transfers per
second" is the per-pin data rate. Work out an HBM3 stack (1,024 bits at the
JEDEC rate of 6.4 Gb/s per pin) before opening the box.

> **Derivation (per-stack bandwidth):** $1{,}024 \text{ pins} \times 6.4 \text{ Gb/s} = 6{,}553.6$ Gb/s. Divide by 8 bits per byte: 819 GB/s per stack. An HBM4 stack at the JEDEC baseline doubles the bus: $2{,}048 \times 8 / 8 = 2{,}048$ GB/s, about 2 TB/s. Eight stacks multiply each figure by eight, which is why stack count, and the package area to place the stacks, is a product decision.

Run the same arithmetic across every generation and the history has a shape:
ten years of faster pins on a fixed 1,024-bit bus, then a wider bus.

![Bar chart of peak bandwidth per HBM stack by generation: HBM 0.13 TB/s, HBM2 0.26, HBM2E 0.41, HBM3 0.82 and vendor HBM3E 1.18 on a 1,024-bit bus, then HBM4 at the JEDEC baseline 2.05 TB/s and 2026 vendor HBM4 parts about 2.82 TB/s on a 2,048-bit bus](/courses/semiconductor-pipeline/06-hbm-bandwidth-by-generation.svg)

The JEDEC rates are from the standards (HBM3 JESD238, 2022; HBM4 JESD270-4,
April 2025). The hatched bars are vendor parts that run faster than the
baseline: HBM3E at 9.2 Gb/s per pin (Micron quotes "greater than 9.2Gbps" for its HBM3E), and the
HBM4 parts Samsung and Micron began shipping in February 2026, which both
describe as running above 11 Gb/s (The Register, February 13, 2026).

## Why yield is harder than it looks

Advanced packages combine several expensive components. If any critical piece
fails, the whole assembly may be lost or downgraded. A simple independent-yield
model shows the sensitivity:

$$
Y_\text{package} \approx Y_\text{logic} \times \prod_i Y_{\text{HBM}, i}
\times Y_\text{assembly}
$$

Here $Y_\text{logic}$ is the probability the compute die works,
$Y_{\text{HBM}, i}$ the probability stack $i$ works, and $Y_\text{assembly}$ the
probability the attach and bonding steps succeed; multiplying them assumes the
failures are independent. With $n$ identical stacks the product is
$Y_{\text{HBM}}^{\,n}$, so per-stack yield is raised to a power:

![Package yield against the number of HBM stacks, 0 to 12, for per-stack yields of 99.5, 98 and 95 percent with logic and assembly yields of 98 percent each; at 8 stacks the package yields 92.3, 81.7 and 63.7 percent](/courses/semiconductor-pipeline/06-package-yield.svg)

This formula is too simple for real manufacturing, but the intuition is right:
more components and more attach points create more opportunities for failure.

**Key idea:** A failed package scraps every good part bonded into it. That is
why known-good-die testing *before* attach, and repair strategies after it, are
worth so much: at 8 stacks, three points of per-stack yield (98% to 95%) cost
18 points of package yield.

## Why substrates matter

The substrate is less glamorous than EUV or HBM, but it can still throttle
shipments. Large AI packages need substrates with:

- Many routing layers.
- Fine line/space capability.
- Low warpage despite large package size.
- Strong power delivery and signal integrity.
- Thermal and mechanical compatibility with the attached die.

**Pitfall:** Substrate vendors must qualify materials, build capacity, and tune
yields. That capacity does not appear instantly when GPU demand spikes, so a
forecast that skips substrates can be right about every glamorous input and
still wrong about shipments.

## Packaging as a margin lever

Advanced packaging changes who captures value. If customers urgently need HBM
integration and only a few suppliers can provide qualified capacity, the
packaging provider has pricing power. If capacity catches up and the process
becomes standardized, margins can normalize.

This is the same economic pattern as wafer fabrication: scarce qualified
capacity plus high switching costs creates leverage.
