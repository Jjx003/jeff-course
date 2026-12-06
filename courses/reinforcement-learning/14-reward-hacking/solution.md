# Solution Walkthrough

## `sequence_logprob`

```python
ctx = 0
total = 0.0
for a in seq:
    p = softmax(logits[ctx])
    total += float(np.log(p[a]))
    ctx = a + 1
return total
```

The chain rule for sequence probability as a for-loop. In a transformer this is one forward pass with `gather` on the token log-probs; the table version makes the decomposition impossible to miss.

## `kl_shaped_reward`

```python
drift = sequence_logprob(logits, seq) - sequence_logprob(REF_LOGITS, seq)
return proxy_reward(seq) - beta * drift / LENGTH
```

Two lines that carry the RLHF pipeline's load-bearing wall. Reading them against the closed form $\pi^* \propto \pi_{\text{ref}}\, e^{r/\beta}$: the subtraction prices drift, `/LENGTH` puts β on the per-letter scale where the proxy also lives, and — because the training loop passes the *current* `logits` — the penalty tracks the policy as it moves. It is the sum over the sequence of the per-token KL terms PPO-RLHF adds to its reward (divided by $L$), and the two agree here because every letter shares the sequence's advantage. $\beta$ times the drift expression is DPO's implicit reward; you have now implemented the core quantity of both families.

## The reference numbers, and what each certifies

| | proxy | true quality | distinct / 64 |
|---|---|---|---|
| reference (pretrained) | 0.463 | 0.458 | 64 |
| phase A (no KL) | 0.965 | 0.206 | **1** |
| phase B (β = 0.2) | 0.772 | 0.474 | 63 |

Phase A is Goodhart complete: one letter short of the proxy's argmax (`teeeeeee`, proxy 0.965, against 1.000 for `eeeeeeee`), quality more than halved, distribution collapsed to a point. The `t` survives for a reason worth seeing. BOS→`t` isn't the reference's strongest opener (`s`, `w` and `t` get 13%, 10% and 10%), but BOS→`e` gets only 2%, so strings that *start* with `e` are rarely sampled and the BOS row gets little gradient toward `e`. Meanwhile `t` has the second-highest letter value, so `t…` strings tend to beat their batch, and after training `t` holds 99% of the BOS row while `e` holds 0.1%. REINFORCE can only reinforce what it samples. Phase B is the punchline row: *more* proxy than the reference by 0.31, quality actually a hair *above* reference, diversity intact. The leash didn't merely prevent damage — it let the optimizer spend exactly the drift the proxy could legitimately buy.

## Why quality can exceed the reference in phase B

Not a fluke. The proxy is genuinely correlated with English-ness on-distribution, and β confines optimization to on-distribution moves — so the surviving pressure pushes toward strings that are both `e`-rich *and* well-formed (the deduplicated quality metric mildly rewards variety, and common letters do sit in common bigrams). This is the good-regime of the overoptimization curve: proxies help *before* they betray, which is the entire reason anyone uses them.

## The β sweep, resolved

- **β = 0.01**: phase B ends almost exactly where phase A did — proxy 0.96, quality 0.21, 4 distinct samples — and the quality check fails. The leash exists but the price of drift is negligible.
- **β = 0.2**: the shipped setting; the table above.
- **β = 5**: proxy 0.48, quality 0.45, 64 distinct — within noise of the reference, and the "proxy still improved" check fails. All novelty priced out; you paid for RL and received pretraining.

Three runs, one inverted-U, and the alignment-team tuning problem experienced personally: β has no free lunch setting, only a chosen point on the exploit-vs-freeze curve — chosen per reward model, per task, re-chosen when either changes.

## Where the course leaves you

Bandit exploration, Bellman backups, TD control, policy gradients, and now the proxy-reward failure and its leash — that ladder is, without exaggeration, the conceptual core of how frontier models are aligned today. What remains between here and a production pipeline is scale plumbing: transformers for the policy, learned reward models for the proxy, PPO/GRPO machinery for throughput. The *ideas* are the ones whose curves you watched move.
