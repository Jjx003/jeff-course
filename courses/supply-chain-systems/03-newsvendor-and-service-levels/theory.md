# The Critical Fractile, in Depth

The main article derived the critical ratio by a marginal argument. This page fills in the closed forms behind the figures, the version for discrete demand, the conversion from a fill-rate target to a safety factor, and the square-root law that governs pooled inventory.

The problem is old. Its logic is usually traced to Francis Edgeworth's 1888 paper on how much cash a bank should hold in reserve against uncertain withdrawals, and its modern inventory form to Arrow, Harris, and Marschak in 1951. The name "newsvendor" (or "newsboy") comes from the classroom version: how many papers to buy before you know how many will sell.

## Expected cost for normal demand

Let $D \sim \mathcal{N}(\mu, \sigma^2)$ and write the order as $Q = \mu + z\sigma$, so $z$ measures how many standard deviations above the mean you order. Two expectations do all the work.

> **Derivation (newsvendor cost in closed form):** Write $D = \mu + \sigma Z$ with $Z$ standard normal. Then $(D - Q)^+ = \sigma (Z - z)^+$, so the expected shortage is $E[(D-Q)^+] = \sigma L(z)$, where $L(z) = E[(Z - z)^+] = \varphi(z) - z(1 - \Phi(z))$. For leftovers, use $(Q - D)^+ = (Q - D) + (D - Q)^+$, so $E[(Q-D)^+] = (Q - \mu) + \sigma L(z) = \sigma(z + L(z))$. The expected cost is therefore
>
> $$G(Q) = C_o\,\sigma\,(z + L(z)) + C_u\,\sigma L(z) = \sigma\,\big[C_o z + (C_o + C_u) L(z)\big].$$
>
> At the optimum, $1 - \Phi(z^*) = C_o/(C_u + C_o)$, and substituting gives the compact form $G(Q^*) = (C_u + C_o)\,\sigma\,\varphi(z^*)$.

Two consequences follow. First, the minimum cost is proportional to $\sigma$: halving demand uncertainty halves the cost of uncertainty, whatever the cost ratio. Second, with the main article's numbers, $G(Q^*) = 40 \times 200 \times 0.3178 \approx \text{\textdollar}2{,}542$, matching the minimum of the cost curve.

The value of the loss function at a few useful points:

| Service target | $z$ | $\varphi(z)$ | $L(z)$ |
|---|---|---|---|
| 50% | 0.000 | 0.399 | 0.399 |
| 75% | 0.674 | 0.318 | 0.149 |
| 90% | 1.282 | 0.175 | 0.047 |
| 95% | 1.645 | 0.103 | 0.021 |
| 99% | 2.326 | 0.027 | 0.0034 |

## Discrete demand

For a slow mover, demand is a small integer and the normal approximation is poor. The marginal argument still works; only the last step changes. Raising the order from $Q$ to $Q+1$ helps if $C_u\,P(D > Q) > C_o\,P(D \le Q)$, so the optimal order is the smallest $Q$ with

$$
F(Q) = P(D \le Q) \ge \frac{C_u}{C_u + C_o}.
$$

For example, a spare part with Poisson demand of mean 2 over the lead time has $P(D \le 2) \approx 0.677$ and $P(D \le 3) \approx 0.857$. With a critical ratio of 0.80, the answer is 3 units.

## From a fill-rate target to a safety factor

In a reorder-point system with order quantity $Q$, the expected shortage per cycle is $\sigma_{LTD}\,L(z)$ and the cycle delivers $Q$ units, so

$$
\text{fill rate} \approx 1 - \frac{\sigma_{LTD}\,L(z)}{Q}.
$$

To hit a target fill rate $\beta$, solve for the loss function and then look up $z$:

$$
L(z) = \frac{(1 - \beta)\,Q}{\sigma_{LTD}}.
$$

With $Q = 500$, $\sigma_{LTD} = 90$, and $\beta = 0.98$: $L(z) = 0.02 \times 500 / 90 \approx 0.111$, which corresponds to $z \approx 0.84$, about an 80% CSL. Compare that with $z = 1.645$ for a 95% CSL. Targeting the metric customers actually experience can cut the safety stock nearly in half. The approximation ignores backorders carried between cycles, which matters only when $Q$ is small relative to $\sigma_{LTD}$.

## The square-root law for pooled inventory

Suppose $n$ warehouses each hold safety stock $z\sigma$ against independent local demand. Consolidating them into one location serving the same total demand needs only $z\sigma\sqrt{n}$, because independent standard deviations add in quadrature. Total safety stock falls by a factor of $\sqrt{n}$: four warehouses to one halves it. This is the same pooling argument as the forecasting module's, and it is the quantitative case for central distribution centres, inventory sharing between stores, and postponement. The price is longer distances to customers, so transport cost and delivery time rise; module 08 prices that side.

## Managerial interpretation

The model does not remove judgment; it forces judgment into explicit costs. If a team cannot say what a shortage and a leftover cost, its service-level target is folklore. Conversely, once the costs are written down, the target follows, and arguments move to the place they belong: what a lost sale or an obsolete unit is really worth.
