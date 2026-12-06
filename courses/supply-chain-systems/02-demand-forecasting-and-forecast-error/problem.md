# Demand Forecasting and Forecast Error

Every supply-chain decision that commits resources before demand is known runs on a forecast: how much to order, how much capacity to book, how many people to schedule. The forecast will be wrong. The useful questions are *how* wrong, in which direction, over what horizon, and what the error costs. This module gives you the measurements that answer those questions, and shows why the most popular one, MAPE, breaks in exactly the situations where supply chains need it most.

![Forecast error funnel widening over the planning horizon](/courses/supply-chain-systems/forecast-error-funnel.svg)

## The horizon is set by the decision

Before measuring anything, fix the horizon. A forecast is judged against the decision it supports, and the relevant horizon is the time between committing a resource and that resource becoming usable.

- A daily warehouse labour plan commits overtime a day or two ahead, so its forecast should be judged one or two days out.
- A replenishment order with a 6-week lead time and a weekly review commits stock that must cover the next 7 weeks.
- A capacity contract signed a year ahead must be judged on year-ahead accuracy.

The funnel above is the general shape: error widens with horizon, because more unforeseen events can happen in a longer window. A dashboard that reports one-week-ahead accuracy for a product with a 12-week supplier lead time is measuring a number nobody acts on.

> **Pitfall:** Measuring forecast accuracy at the wrong horizon or the wrong level of aggregation. Accuracy for a product family a week ahead will always look better than accuracy for a SKU at one location twelve weeks ahead, and only the second one drives the purchase order.

## Error, bias, and the basic metrics

Let $A_t$ be actual demand in period $t$ and $F_t$ the forecast made for it at the relevant horizon.

> **Definition:** The **forecast error** is $e_t = A_t - F_t$. Positive error means demand beat the forecast (risk of stockout); negative error means the forecast was too high (risk of excess). Over $n$ periods:
>
> - **Mean error** (bias): $\text{ME} = \frac{1}{n}\sum_t e_t$.
> - **Mean absolute error**: $\text{MAE} = \frac{1}{n}\sum_t |e_t|$, in units of demand.
> - **Root mean squared error**: $\text{RMSE} = \sqrt{\frac{1}{n}\sum_t e_t^2}$, which weights large misses more.
> - **Mean absolute percentage error**: $\text{MAPE} = \frac{100\%}{n}\sum_t \left|\frac{e_t}{A_t}\right|$.

Mean error and MAE answer different questions. MAE tells you how big misses are; mean error tells you whether they lean one way. A forecast can have zero bias and terrible MAE (wildly noisy but centred) or small MAE and persistent bias (always a little high). The two failures need different fixes: noise is handled with safety stock, bias with fixing the forecast.

## A worked example

Here are five weeks of a SKU's demand and the forecast made for each week.

| Week | Actual $A_t$ | Forecast $F_t$ | Error $e_t$ | $\lvert e_t\rvert$ | $\lvert e_t\rvert / A_t$ |
|---|---|---|---|---|---|
| 1 | 100 | 90 | +10 | 10 | 10.0% |
| 2 | 80 | 90 | −10 | 10 | 12.5% |
| 3 | 120 | 110 | +10 | 10 | 8.3% |
| 4 | 2 | 10 | −8 | 8 | 400.0% |
| 5 | 98 | 100 | −2 | 2 | 2.0% |

Work through the metrics.

- Mean error: $(10 - 10 + 10 - 8 - 2)/5 = 0$. No bias.
- MAE: $(10 + 10 + 10 + 8 + 2)/5 = 8$ units.
- RMSE: $\sqrt{(100 + 100 + 100 + 64 + 4)/5} = \sqrt{73.6} \approx 8.6$ units.
- MAPE: $(10.0 + 12.5 + 8.3 + 400.0 + 2.0)/5 \approx 86.6\%$.

The MAPE says this forecast is off by 87% on average. Every other metric says it is off by about 8 units on a SKU that usually sells about 100. Drop week 4 and MAPE falls to 8.2%. One week of near-zero demand, where the forecast missed by 8 units, the same size as every other miss, has multiplied the headline metric by ten.

## Why MAPE breaks

MAPE divides each miss by that period's actual. When the actual is small, the same absolute miss becomes an enormous percentage; when it is zero, the term is undefined. The left panel below plots one week's contribution for a fixed 8-unit miss.

![Two panels. Left: the percentage error of a fixed 8-unit miss plotted against actual demand on a log scale, falling from 400 percent at an actual of 2 to 8 percent at 100. Right: cumulative forecast error over 52 weeks for an unbiased forecast, which wanders around zero, and a forecast 6 units too high, which drifts steadily down to about minus 315.](/courses/supply-chain-systems/02-forecast-error.svg)

That makes MAPE a poor metric for exactly the items supply chains worry about: spare parts, slow movers, new products, and anything with intermittent demand. It has two more defects.

1. **It is asymmetric in an awkward way.** An over-forecast can produce a percentage error far above 100% (forecast 10, actual 2), while an under-forecast can never exceed 100% (forecast 0, actual anything). A forecaster rewarded on MAPE learns to forecast low.
2. **Averaging percentages weights SKUs equally.** A 50% miss on a SKU that sells 3 a week counts as much as a 50% miss on one that sells 3,000.

> **Key idea:** Use an error metric whose denominator cannot be near zero. **WAPE** (weighted absolute percentage error, also called MAD/mean ratio) divides total absolute error by total demand: $\sum_t |e_t| / \sum_t A_t$. In the example that is $40/400 = 10\%$, which matches the intuition "off by about 8 units on about 80 average". For comparing methods across series, Hyndman and Koehler (2006) proposed the **MASE**, which divides MAE by the in-sample MAE of the naive "same as last period" forecast: a MASE below 1 means you beat the naive forecast.

## Bias shows up as drift

Noise and bias can produce the same MAE, so MAE alone cannot detect bias. The right panel above makes the point with a fixed-seed simulation: 52 weeks of demand drawn from a normal distribution with mean 100 and standard deviation 15, forecast two ways. The unbiased forecast always says 100; the biased one always says 106. Over this sample both have an MAE of exactly 12.75 units. But their cumulative errors behave completely differently: the unbiased one wanders around zero, and the biased one drifts steadily downward, reaching −315 units by week 52.

> **Definition:** The **tracking signal** is the cumulative error divided by the MAE: $\text{TS} = \sum_t e_t \,/\, \text{MAE}$. An unbiased forecast keeps it near zero; a biased one drives it steadily away. A common rule of thumb flags a forecast for review when $|\text{TS}|$ exceeds about 4. For the biased forecast above, $\text{TS} = -315 / 12.75 \approx -24.7$, far past any threshold.

Bias is more dangerous than noise for a simple reason. Safety stock (module 03) is sized to absorb noise around the forecast. A forecast that runs 6% high quietly builds 6 units of excess every week; one that runs 6% low burns through the safety stock until stockouts start. Neither shows up in a noise metric until the damage is done.

## Aggregate forecasts are more accurate

Forecasting a product family is usually easier than forecasting each SKU in it. The reason is statistical pooling.

> **Derivation (pooling reduces relative error):** Suppose a family has $n$ SKUs with independent demand, each with mean $\mu$ and standard deviation $\sigma$. The family's demand has mean $n\mu$ and, because independent variances add, standard deviation $\sigma\sqrt{n}$. Its **coefficient of variation** (standard deviation divided by mean) is
>
> $$\frac{\sigma\sqrt{n}}{n\mu} = \frac{1}{\sqrt{n}}\cdot\frac{\sigma}{\mu}.$$
>
> With 25 SKUs, each with mean 40 and standard deviation 20 (a coefficient of variation of 0.5), the family has mean 1,000 and standard deviation $20 \times 5 = 100$: a coefficient of variation of 0.1, five times smaller.

This creates a planning tension. The forecasts that are most accurate (families, regions, months) are not the ones operations executes (SKU, location, week). Hierarchical forecasting reconciles the levels so that SKU forecasts add up to the family forecast, and it is often better to forecast the family and split it by a stable mix than to forecast every SKU independently. Pooling also explains why centralising inventory, or postponing the point where a generic product becomes a specific SKU, reduces the safety stock needed: you hold stock against the pooled error instead of the sum of individual errors. Positive correlation between SKUs (for example, all of them responding to the same promotion) reduces the benefit.

## Intermittent demand

Spare parts, specialty chemicals, and many industrial items have demand in only a few periods, with zeros in between. Point forecasts and MAPE are close to meaningless here. What the planner needs is the probability distribution of total demand over the lead time, because the decision is "how many to hold so that the chance of being unable to fill a request is acceptable". Methods built for this (Croston's method, which forecasts the size of non-zero demands and the interval between them separately, and bootstrapping lead-time demand from history) aim at that distribution rather than at a per-period number.

## Forecast error is an economic variable

A forecast error distribution only becomes a decision when you attach costs to it. If under-forecasting loses a \$30 margin and over-forecasting costs a \$10 markdown, the best order is deliberately above the median forecast. Module 03 derives exactly how far above. This is also why "improving the forecast" is not always the best investment: shortening the lead time narrows the funnel for every item at once, while a better model improves one item at a time.

## Self-test

1. Actuals are 50, 60, 40 and forecasts 55, 55, 55. Compute ME, MAE, and WAPE. *(Errors −5, +5, −15: ME −5, MAE 25/3 ≈ 8.3, WAPE 25/150 ≈ 16.7%.)*
2. A forecaster's MAE is 20 and their cumulative error over the last 12 weeks is +130. What is the tracking signal, and what does it suggest? *(6.5: the forecast is systematically low.)*
3. Why can a forecast that minimises MAPE be systematically biased low? *(Over-forecasts can be penalised by more than 100% but under-forecasts cannot, so shading the forecast down lowers MAPE.)*
4. Sixteen independent SKUs each have coefficient of variation 0.8. What is the family's coefficient of variation? *(0.8 / 4 = 0.2.)*
