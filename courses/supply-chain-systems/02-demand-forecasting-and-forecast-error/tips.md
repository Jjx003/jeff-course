# Tips

- Pair every forecast metric with a horizon and a level. "MAE 8 units, SKU-location, 7 weeks ahead" is a fact; "accuracy 92%" is not.
- Report bias and size separately: mean error (or the tracking signal) for direction, MAE or RMSE for magnitude. A metric that blends them hides the one you need to fix.
- Before trusting MAPE, look for small or zero actuals. If they exist, use WAPE ($\sum|e|/\sum A$) for reporting and MASE for comparing methods.
- Plot cumulative error. Drift is visible at a glance long before it is visible in any averaged metric.
- Forecast at the level where error is smallest (family, region) and split down by a stable mix, unless the SKU-level signal is genuinely informative.
- For intermittent demand, reason about the distribution of demand over the lead time, not about a per-period point forecast.
- Measure lead-time error directly instead of scaling one-period error by $\sqrt{L}$; correlated errors make the shortcut optimistic.
- Ask whether shortening the lead time would beat improving the model. A shorter horizon narrows the error funnel for every item at once.
