# Bullwhip and Coordination Quiz

Logistics executives at Procter & Gamble once looked at the order history for Pampers diapers. Babies use diapers at a remarkably steady rate, and retail sales were indeed fairly flat. Yet the orders P&G received from distributors swung much more than retail sales did, and P&G's own orders to its material suppliers swung more still. Hau Lee, V. Padmanabhan, and Seungjin Whang opened their 1997 paper on the phenomenon with this example and gave it the name P&G's managers used: the **bullwhip effect**.

This page explains where the amplification comes from, derives how large it is for the simplest ordering rule, shows it compounding across four stages, and lists the remedies. The quiz that follows checks whether you can diagnose it and compute it.

> **Definition:** The **bullwhip effect** is the amplification of order variability as you move upstream in a supply chain: the variance of the orders a stage places is larger than the variance of the demand it faces. It is measured by the ratio $\operatorname{Var}(\text{orders}) / \operatorname{Var}(\text{demand})$, which equals 1 when a stage simply passes demand through.

## Four causes

Lee, Padmanabhan, and Whang identified four mechanisms, each of which can operate even when every manager acts rationally.

1. **Demand signal processing (forecast updating).** Each stage forecasts from the orders it receives and adjusts its target stock when the forecast changes. A small uptick in demand raises the forecast *and* the target stock for the whole lead time, so the order rises by more than the uptick. The next stage sees that bigger swing and does the same.
2. **Order batching.** Ordering costs and full-truckload discounts make stages order in large, infrequent batches. Steady consumption becomes lumpy orders: one big order, then nothing for weeks.
3. **Price fluctuations.** Promotions and trade deals encourage forward buying: customers stock up while the price is low and then order nothing. Orders swing with the promotion calendar, not with consumption.
4. **Rationing and shortage gaming.** When supply is short and allocated in proportion to orders, buyers inflate their orders to secure a bigger share, then cancel when supply recovers. The supplier sees phantom demand.

## How big is the amplification?

Mechanism 1 can be computed exactly for the simplest common policy. Chen, Drezner, Ryan, and Simchi-Levi (2000) did so, and the derivation is short enough to follow in full.

Suppose customer demand $D_t$ is independent from period to period, with variance $\sigma^2$. The retailer forecasts with a moving average of the last $p$ periods, $m_t = \frac{1}{p}\sum_{i=1}^{p} D_{t-i}$, and uses an **order-up-to** policy: each period it orders enough to bring its inventory position up to a target $y_t = L\,m_t + \text{(safety stock)}$. Here $L$ is the number of periods of demand the target must cover; in Chen et al.'s model that is the lead time plus one review period. Assume the safety-stock term is constant for now.

> **Derivation (the single-stage bullwhip ratio):** The order replaces last period's demand and adjusts for the change in the target: $q_t = D_{t-1} + (y_t - y_{t-1})$. The moving average changes by one entry in, one out: $m_t - m_{t-1} = (D_{t-1} - D_{t-1-p})/p$. So
>
> $$q_t = D_{t-1} + \frac{L}{p}\big(D_{t-1} - D_{t-1-p}\big) = \Big(1 + \frac{L}{p}\Big)D_{t-1} - \frac{L}{p}\,D_{t-1-p}.$$
>
> The two demands are independent, so their variances add with squared coefficients:
>
> $$\frac{\operatorname{Var}(q)}{\sigma^2} = \Big(1 + \frac{L}{p}\Big)^2 + \Big(\frac{L}{p}\Big)^2 = 1 + \frac{2L}{p} + \frac{2L^2}{p^2}.$$
>
> If the retailer also re-estimates the standard deviation each period, the safety-stock term varies too and adds variance, which is why Chen et al. state this as a **lower bound**.

Two levers fall straight out of the formula. A longer lead time $L$ increases amplification quadratically. A longer forecasting window $p$ decreases it, because the forecast reacts less to each new observation. With $L = 2$ and $p = 5$ the ratio is $1 + 0.8 + 0.32 = 2.12$: the retailer's orders are more than twice as variable as its customers' demand, from forecasting alone, with no batching, promotions, or gaming at all.

## Four stages compound

Now give the retailer a wholesaler, the wholesaler a distributor, and the distributor a factory, each applying the same rule to the orders it receives. The figure below simulates exactly that with a fixed random seed.

![Five stacked panels sharing a vertical scale: customer demand, then retailer, wholesaler, distributor, and factory orders over 80 weeks. Demand barely moves around 100; each upstream panel swings more, and factory orders range from below zero to about 250. Measured variance ratios are 2.1, 5.1, 13.5, and 37.8.](/courses/supply-chain-systems/07-bullwhip-simulation.svg)

The retailer's measured ratio is 2.12, matching the formula. Each further stage amplifies again, and by more than 2.12, because the orders it receives are no longer independent. By the factory, order variance is about 38 times customer demand variance. The factory's capacity, staffing, and raw-material orders are planned against that noise, not against the steady consumption at the shelf. Negative orders in the simulation stand for returns; real chains truncate at zero and the picture is similar.

> **Key idea:** Bullwhip is a property of information and delay, not of irrational managers. A reasonable rule, applied at each stage to the orders it sees, amplifies variance; stacked stages compound it.

Chen et al. also showed what sharing information buys. If every stage forecasts from actual customer demand rather than from the orders it receives, amplification still occurs, but it depends only on the *total* lead time through the chain, not on how that lead time is split between stages, and it is much smaller than in the decentralised case. Centralising demand information reduces the bullwhip effect; it does not eliminate it, because the forecasting and lead time remain.

## Remedies

Each cause has a matching countermeasure.

| Cause | Countermeasure |
|---|---|
| Forecast updating on orders | Share point-of-sale data; vendor-managed inventory; forecast from consumption, not orders; longer smoothing windows |
| Long lead times | Shorten them: amplification grows with $L^2$ |
| Order batching | Smaller, more frequent orders; mixed-SKU trucks; lower fixed ordering costs (electronic ordering) |
| Price fluctuations | Everyday low pricing; promotions tied to sell-through, not sell-in |
| Shortage gaming | Allocate scarce supply on past sales rather than current orders; restrict cancellations |

> **Pitfall:** Treating information sharing as a data project. Sending point-of-sale data upstream reduces bullwhip only if the upstream stage *changes its decisions* to use it. A supplier that receives the retailer's sales data and keeps forecasting from the retailer's orders has gained nothing.

The MIT Beer Distribution Game, developed at MIT's Sloan School in the 1960s and still played in operations classes, reproduces the effect with four teams and a single step change in customer demand. Teams that cannot communicate almost always generate large, oscillating swings, and when asked afterwards, players commonly attribute the swings to erratic customer demand, which in fact changed only once (John Sterman documented this in a 1989 study of the game).

## About the quiz

The quiz has eleven questions: diagnosis of causes and remedies, the single-stage bound with randomly drawn lead times and windows, and a reorder-point calculation. Feedback is immediate; a passing attempt marks the module complete.
