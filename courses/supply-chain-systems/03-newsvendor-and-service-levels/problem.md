# Newsvendor and Service Levels

You buy a seasonal product at \$20, sell it at \$50, and anything left after the season goes to an outlet for \$10. Demand is uncertain: your best estimate is about 1,000 units, give or take 200. You get one order, placed before the season starts. How many do you order?

Most people say 1,000, "the forecast". This module shows why that is wrong for this product, derives the right answer (about 1,135), and then carries the same logic into the replenishment setting, where it becomes the safety-stock formula used in nearly every inventory system. Along the way you will meet the two service metrics that are constantly confused, and learn why an unreliable lead time can cost more safety stock than uncertain demand.

## Two costs of being wrong

The order is a bet against an uncertain demand $D$, and you can lose it in two directions.

> **Definition:** The **underage cost** $C_u$ is what each unit of unmet demand costs you: here the lost margin, $50 - 20 = \text{\textdollar}30$. The **overage cost** $C_o$ is what each leftover unit costs you: here the purchase cost minus salvage value, $20 - 10 = \text{\textdollar}10$. In other settings $C_u$ can include expediting, penalties, or lost goodwill, and $C_o$ can include holding cost, obsolescence, or disposal.

Here a shortage costs three times as much as a leftover, so you should be willing to risk some leftovers to avoid shortages. The question is exactly how many.

## The critical ratio, derived

Think about the very last unit you might add to the order. It earns its keep only if demand reaches it.

> **Derivation (the newsvendor critical ratio):** Let $F(Q) = P(D \le Q)$ be the probability that demand is at most $Q$. Consider raising the order from $Q$ to $Q+1$.
>
> - With probability $F(Q)$, demand does not reach the extra unit, so it is left over and you lose $C_o$.
> - With probability $1 - F(Q)$, demand does reach it, so it avoids a shortage and you save $C_u$.
>
> The expected change in cost is $C_o F(Q) - C_u\,(1 - F(Q))$. While this is negative, adding units helps; once it turns positive, it hurts. The best order is where it crosses zero:
>
> $$C_o F(Q^*) = C_u\,(1 - F(Q^*)) \quad\Longrightarrow\quad F(Q^*) = \frac{C_u}{C_u + C_o}.$$
>
> The same condition comes from setting the derivative of the expected cost $G(Q) = C_o E[(Q-D)^+] + C_u E[(D-Q)^+]$ to zero, since $\frac{d}{dQ}E[(Q-D)^+] = F(Q)$ and $\frac{d}{dQ}E[(D-Q)^+] = -(1-F(Q))$.

So you order up to the quantile of the demand distribution given by the **critical ratio** $C_u/(C_u + C_o)$. Here that is $30/(30 + 10) = 0.75$: order the 75th percentile of demand, not the mean.

If demand is normal with mean $\mu = 1{,}000$ and standard deviation $\sigma = 200$, the 75th percentile is $\mu + z\sigma$ where $z = 0.674$ is the 75th percentile of the standard normal. So $Q^* = 1{,}000 + 0.674 \times 200 \approx 1{,}135$.

![Expected newsvendor cost as a function of order quantity, with expected overage and underage cost curves crossing. The total cost curve has its minimum at Q equals 1,135 with expected cost 2,542 dollars, compared with 3,192 dollars when ordering the mean of 1,000.](/courses/supply-chain-systems/03-newsvendor-cost.svg)

The figure plots the expected cost. Ordering the mean costs about \$3,192 in expected shortages and leftovers; ordering 1,135 costs about \$2,542. The \$650 difference is what the critical ratio is worth on this one product. Notice also that the bottom of the curve is fairly flat: being 50 units off the optimum costs little, but anchoring on the mean when the costs are this asymmetric costs a lot.

> **Key idea:** The order quantity is a quantile of demand chosen by the cost ratio, not a point forecast. High margin and cheap leftovers push it up; low margin and expensive leftovers (perishables, fashion, fast-obsoleting electronics) push it down, sometimes below the mean.

## What the optimal order delivers

At $Q^* = 1{,}135$, how much demand do you actually miss? That needs the expected shortfall, which for normal demand uses the **standard normal loss function** $L(z) = E[(Z - z)^+]$, the expected amount by which a standard normal variable exceeds $z$. It has the closed form $L(z) = \varphi(z) - z\,(1 - \Phi(z))$, where $\varphi$ and $\Phi$ are the standard normal density and cumulative distribution.

- Expected units short: $\sigma L(0.674) = 200 \times 0.149 \approx 30$ units.
- Expected leftovers: $Q^* - \mu + 30 \approx 165$ units.
- Check: $10 \times 165 + 30 \times 30 \approx \text{\textdollar}2{,}540$, the minimum in the figure.

So the order runs out in 25% of seasons, yet on average it fills $1 - 30/1{,}000 = 97\%$ of demand. These are two different service measures, and confusing them is one of the most common errors in inventory planning.

> **Definition:** The **cycle service level** (CSL) is the probability of no stockout in a replenishment cycle (or season). The **fill rate** is the fraction of demand served immediately from stock. Here CSL is 75% and fill rate is 97%.

Which one matters depends on the business. A retailer whose customers simply buy elsewhere when a shelf is empty cares about fill rate. A hospital that cannot run out of a drug even once cares about CSL. Before setting a target, ask which one is meant: "95% service" means very different stock levels depending on the answer.

## From one season to continuous replenishment

Most inventory is not a one-shot bet; it is replenished repeatedly. The same logic applies to each replenishment. When stock falls to a **reorder point**, you order, and the order arrives one lead time $L$ later. The only uncertain quantity is demand during that lead time. If you set the reorder point at the mean lead-time demand, you stock out in about half of cycles. The extra stock above the mean is the **safety stock**:

$$
SS = z\,\sigma_{LTD}, \qquad ROP = \mu_{LTD} + SS,
$$

where $\mu_{LTD}$ and $\sigma_{LTD}$ are the mean and standard deviation of lead-time demand and $z$ is the standard normal quantile of the target CSL. For a 95% CSL, $z = 1.645$.

If daily demand has mean $d$ and standard deviation $\sigma_d$, independent across days, and the lead time is a fixed $L$ days, then $\mu_{LTD} = dL$ and $\sigma_{LTD} = \sigma_d\sqrt{L}$. With $d = 100$, $\sigma_d = 30$, and $L = 9$: $\sigma_{LTD} = 90$, $SS = 1.645 \times 90 \approx 148$, and $ROP = 900 + 148 = 1{,}048$.

![The safety factor z plotted against cycle service level from 50 to 99.9 percent. It rises slowly at first, then steeply: z is 0.67 at 75 percent, 1.28 at 90, 1.64 at 95, 2.33 at 99, and 3.09 at 99.9 percent.](/courses/supply-chain-systems/03-safety-stock-service.svg)

The curve above is why service targets deserve scrutiny. Each step toward 100% costs more than the last: from 90% to 95% adds 0.36 standard deviations of safety stock, from 95% to 99% adds 0.68, and from 99% to 99.9% adds another 0.76. "Let's just go to 99%" is not a small change.

> **Pitfall:** A 95% CSL often delivers a fill rate far above 95%, so teams that target CSL while customers experience fill rate overstock. In the example, with an order quantity of 500 units, the expected shortage per cycle is $\sigma_{LTD} L(1.645) = 90 \times 0.0209 \approx 1.9$ units, so the fill rate is $1 - 1.9/500 \approx 99.6\%$. If the business really needs a 98% fill rate, it can hold less safety stock than the 95% CSL implies.

## When the lead time itself is uncertain

So far the lead time was fixed. Real lead times vary: ships wait at ports, suppliers miss dates. Suppose the lead time has mean $\bar L$ and standard deviation $\sigma_L$, independent of demand. Then lead-time demand is a sum of a random number of random daily demands, and its variance has two parts.

> **Derivation (safety stock with lead-time variance):** Use the law of total variance, conditioning on the lead time $L$: $\operatorname{Var}(X) = E[\operatorname{Var}(X \mid L)] + \operatorname{Var}(E[X \mid L])$. Given $L$, the lead-time demand $X$ has mean $dL$ and variance $L\sigma_d^2$. So
>
> $$\sigma_{LTD}^2 = E[L\sigma_d^2] + \operatorname{Var}(dL) = \bar L\,\sigma_d^2 + d^2\sigma_L^2.$$
>
> The first term is demand uncertainty; the second is the uncertainty in *how many days* of average demand you must cover.

Take the same item and let the 9-day lead time have a standard deviation of 2 days. Then $\sigma_{LTD} = \sqrt{9 \times 30^2 + 100^2 \times 2^2} = \sqrt{8{,}100 + 40{,}000} \approx 219$, and the 95% safety stock becomes $1.645 \times 219 \approx 361$ units, nearly two and a half times the 148 units needed with a reliable lead time. Here 40,000 of the 48,100 units of variance come from the lead time, not from demand.

> **Key idea:** Lead-time variability enters multiplied by the square of the demand rate, so for fast-moving items an unreliable supplier or lane can dominate the safety stock. Paying for a more reliable lead time is often cheaper than paying for a better forecast.

## Self-test

1. A product costs \$8, sells for \$12, and leftovers are worth \$2. What is the critical ratio? *($C_u = 4$, $C_o = 6$, so 4/10 = 0.40: order below the median.)*
2. Demand is normal with mean 500 and standard deviation 100, and the critical ratio is 0.90. What should you order? *(500 + 1.2816 x 100 ≈ 628.)*
3. Daily demand has mean 40 and standard deviation 10, and the lead time is exactly 16 days. What is the safety stock for a 99% CSL? *($\sigma_{LTD} = 10 \times 4 = 40$; $2.326 \times 40 \approx 93$.)*
4. Same item, but the lead time now has a standard deviation of 3 days. What is $\sigma_{LTD}$? *($\sqrt{16 \times 100 + 1{,}600 \times 9} = \sqrt{16{,}000} \approx 126.5$.)*
