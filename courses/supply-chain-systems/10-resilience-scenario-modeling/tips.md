# Tips

- Keep units explicit: annual probability (a fraction, not a percentage), dollars per event, days, and annual mitigation cost.
- `residual_loss` must return the unchanged expected loss when the mitigation does not apply to the scenario. The harness only pairs each mitigation with its own scenario, so a missing `else` branch will not show in the printed output; test the function on a mismatched pair yourself.
- Net value is reduction minus cost: $r \times E[L] - C$. A negative net value means expected-value logic alone does not justify the mitigation, not that it is worthless.
- Compare residual risk after mitigation, not only baseline risk.
- Pair every expected-loss number with a time view: does TTS outlast TTR? The exposed window $\max(0, \text{TTR} - \text{TTS})$ is often more persuasive, and more robust, than a probability nobody trusts.
- Treat enterprise-threatening scenarios differently from routine variability. For the first, look at the tail and at survival; for the second, expected value is fine.
- Watch for correlated scenarios. One regional event can trigger several "independent" scenarios at once.
