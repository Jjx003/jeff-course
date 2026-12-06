## Resolution intuition

A simplified lithography resolution relationship is:

$$
\text{minimum feature} \approx k_1 \frac{\lambda}{NA}
$$

where $\lambda$ is wavelength, $NA$ is numerical aperture, and $k_1$ represents
process and imaging tricks. Smaller wavelength, higher numerical aperture, and
better process control can print smaller features.

This formula is not a complete manufacturing model, but it explains why EUV's
13.5 nm wavelength matters and why high-NA EUV matters. Most production EUV
layers run on TWINSCAN NXE scanners with a numerical aperture of 0.33. High-NA
EUV (the EXE series) raises $NA$ to 0.55; ASML shipped the first EXE system to Intel at the end of
2023 and sold 4 EXE systems in 2025 (ASML 2025 annual report); as of late 2026
the tools are moving from pilot use toward production. A higher $NA$ shrinks the achievable feature size for the
same wavelength and $k_1$, at the cost of a smaller printable field (half the
height of a standard field), which is one reason high-NA tools change reticle
and stitching strategy as well as resolution.

How much does each step buy? Hold $k_1$ fixed and compare $\lambda / NA$ for
193 nm immersion DUV ($NA = 1.35$), 0.33-NA EUV, and 0.55-NA EUV.

> **Derivation (resolution ratios):** Immersion DUV: $193 / 1.35 = 143$ nm.
> Standard EUV: $13.5 / 0.33 = 40.9$ nm, about 3.5 times finer in a single
> exposure. High-NA EUV: $13.5 / 0.55 = 24.5$ nm, a further factor of
> $0.55 / 0.33 = 1.67$, so features about 40% smaller. DUV closes part of the
> 3.5x gap by splitting one layer across several exposures (multi-patterning),
> which is exactly the cost, cycle time, and overlay risk the problem tab
> describes.

## Throughput and critical layers

Not every layer needs the most advanced scanner. A chip may use EUV for the
most critical dense layers and DUV for many others. Capacity analysis therefore
needs a layer mix:

$$
\text{scanner demand} =
\sum_{\text{layers}} \text{wafers} \times \text{exposures per wafer per layer}
$$

Multi-patterning increases exposures per wafer. EUV can reduce exposure count
on some layers, but EUV tools are expensive and have their own throughput and
availability constraints.

## Reticle limits and chiplets

A lithography scanner exposes a maximum field size. Very large monolithic dies
run into this reticle limit and are also harder to yield because area is large.
Chiplets split a system across multiple smaller dies, then reconnect them in an
advanced package.

**Pitfall:** Chiplets do not remove complexity. They move some complexity from
wafer fabrication into packaging, interconnect, testing, and software-visible system
architecture.

## Node labels as product generations

Treat node names as foundry product generations. A node bundles:

- Transistor architecture and device improvements.
- Metal stack and design rules.
- Density, power, and performance targets.
- Mask requirements and process assumptions.
- Yield learning and customer enablement.

The label may be marketing-ish, but the generation is real.
