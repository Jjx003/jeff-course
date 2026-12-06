## Rates, barriers, and pathways

Kinetics describes the rates of chemical change. It depends on barriers,
pathways, and molecular encounters.

For a simple reaction:

$$
R \rightarrow P
$$

there are two different energy differences:

$$
\Delta G = G_P - G_R
$$

and

$$
\Delta G^\ddagger = G^\ddagger - G_R
$$

The first describes product favorability. The second describes the activation barrier.

## Why catalysts do not change equilibrium

For a reversible reaction:

$$
R \rightleftharpoons P
$$

the equilibrium constant depends on the free-energy difference between $R$ and $P$:

$$
K = e^{-\Delta G^\circ/RT}
$$

A catalyst provides a lower-barrier route between the same endpoints. Since the endpoints are unchanged, $\Delta G^\circ$ and $K$ are unchanged. The system simply approaches equilibrium faster. You can see this directly from the rates.

> **Derivation (a catalyst cancels out of $K$):** At equilibrium the forward and reverse rates balance, $k_f[R] = k_r[P]$, so $K = [P]/[R] = k_f/k_r$. Each rate constant has the same prefactor times its own barrier factor: the forward reaction climbs $G^\ddagger - G_R$, the reverse climbs $G^\ddagger - G_P$. Divide:
>
> $$
> K = \frac{A\,e^{-(G^\ddagger - G_R)/RT}}{A\,e^{-(G^\ddagger - G_P)/RT}} = e^{-(G_P - G_R)/RT}.
> $$
>
> The transition-state energy $G^\ddagger$ cancels. A catalyst that lowers $G^\ddagger$ by 12 kJ/mol speeds both directions by the same factor (about 100 at 310 K) and leaves $K$ exactly where it was.

## Enzyme active sites

Enzyme active sites are not just sticky pockets. A pocket that binds the substrate too tightly can slow the reaction by stabilizing the ground state.

**Key idea:** powerful catalysts stabilize the transition state more than the substrate. What matters is the barrier measured from where the bound substrate actually sits, so binding energy spent on the ground state is wasted, and binding energy spent on the transition state is rate.

This is why transition-state analogs can be potent inhibitors: they resemble the shape or charge pattern the enzyme is optimized to bind.

## Protein folding as a landscape

Protein folding is often described as a funnel. The native state sits near the bottom, but the sides are rough:

```mermaid
flowchart TD
  U["Unfolded ensemble"] --> I1["Partly folded intermediate"]
  U --> I2["Misfolded trap"]
  I1 --> N["Native state"]
  I2 --> N
```

The roughness represents kinetic barriers. A mutation can:

- lower the native state's free energy
- raise or lower an intermediate's free energy
- change a barrier between states
- create a new trap

This is why protein engineering cannot be only a stability calculation. A design also has to fold on a usable timescale.
