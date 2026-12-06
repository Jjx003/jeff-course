# Forecasts Serve Decisions

A forecast should be judged against the decision it supports. A daily warehouse labor plan needs a different horizon and granularity than a six-month raw-material commitment.

## Error measures

Let actual demand be $A_t$ and forecast demand be $F_t$.

The error is:

$$
e_t = A_t - F_t
$$

Positive error means demand exceeded the forecast. Negative error means the forecast was too high.

Common metrics:

| Metric | Formula | Use |
|---|---|---|
| Mean error | average of $e_t$ | detects bias |
| MAE | average of $|e_t|$ | interpretable absolute error |
| RMSE | square root of average $e_t^2$ | penalizes large misses |
| MAPE | average of $|e_t/A_t|$ | percentage error, unstable near zero |

Bias is especially dangerous. A noisy but unbiased forecast can be buffered. A consistently biased forecast quietly shifts the whole operating system.

## Horizon matters

Forecast error usually grows with horizon. The relevant horizon is the time between committing resources and receiving usable output. If supplier lead time is 12 weeks, a one-week forecast accuracy dashboard may be comforting but insufficient.

## Aggregate forecasts are easier

Forecasting a product family is usually easier than forecasting a single SKU-location. This creates a planning tension: aggregate forecasts are more accurate, but operations need SKU-level decisions.

Hierarchical forecasting tries to reconcile these levels:

- total category demand
- product family demand
- SKU demand
- SKU-location demand

## Intermittent demand

Spare parts, specialty chemicals, and low-volume industrial items often have many zero-demand periods. Ordinary percentage error can become meaningless. In these cases, planners care about probability of demand during lead time and the cost of not having the item.

## Simple exponential smoothing

Most operational forecasting systems start from some form of exponential smoothing, so it is worth knowing exactly what it does. The forecast for next period is updated from this period's forecast and actual:

$$
F_{t+1} = \alpha A_t + (1-\alpha) F_t, \qquad 0 < \alpha \le 1.
$$

Here $\alpha$ is the smoothing constant: large $\alpha$ reacts quickly, small $\alpha$ averages over a long history.

> **Derivation (exponential smoothing is a weighted average of the past):** Substitute the same rule for $F_t$, then for $F_{t-1}$, and so on:
>
> $$F_{t+1} = \alpha A_t + \alpha(1-\alpha)A_{t-1} + \alpha(1-\alpha)^2 A_{t-2} + \cdots$$
>
> The weights $\alpha(1-\alpha)^k$ sum to 1 (a geometric series), so this is a weighted average whose weights decay geometrically with age. The average age of the data it uses is $\sum_k k\,\alpha(1-\alpha)^k = (1-\alpha)/\alpha$ periods. With $\alpha = 0.2$ that is 4 periods, about the same as a 9-period moving average, whose average age is $(9-1)/2 = 4$.

The update can also be written $F_{t+1} = F_t + \alpha e_t$: move the forecast a fraction $\alpha$ of the way toward the last error. That makes its weakness obvious. If demand has a trend, the errors are persistently of one sign and the forecast lags permanently behind; that is bias, and the tracking signal in the main article will find it. Holt's method adds a smoothed trend term, and Holt-Winters adds seasonal indices, but the logic is the same.

## From one-period error to lead-time error

Safety stock needs the standard deviation of demand over the lead time, $\sigma_{LTD}$, not the one-period forecast error. It is tempting to multiply the one-period RMSE by $\sqrt{L}$. That is right only if forecast errors in successive periods are independent, and they usually are not: a forecast that is high this week is probably high next week too, because the same stale information drives both. With positively correlated errors, $\sigma_{LTD}$ grows faster than $\sqrt{L}$ and the $\sqrt{L}$ shortcut understates the safety stock.

The robust approach is to measure what you need. Record, for each replenishment, the forecast of total demand over the lead time when the order was placed and the demand that actually occurred over that window, and compute the standard deviation of those lead-time errors directly.

## Forecast value added

A forecasting process has several steps: a statistical baseline, then adjustments from sales, marketing, and planners. **Forecast value added** compares the error after each step with the error before it, and with a naive benchmark. Steps that make the forecast worse are common, especially optimistic sales overrides, and the measurement is what makes it possible to remove them. MASE is the natural metric here, because a MASE above 1 means the process is losing to "same as last period".

## Forecast error is an economic variable

An error distribution becomes operational when paired with decisions. If underforecasting costs lost sales and overforecasting costs markdowns, the best decision may intentionally target a service level above or below the median forecast.
