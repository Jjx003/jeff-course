# Reward Hacking and the KL Leash

This is the module the course was built to reach. You will watch a language model exploit a badly specified reward in real time, and then implement the mechanism that production RLHF pipelines use to prevent it. Both halves run in front of you.

## The setup, mirroring RLHF exactly

- **Pretraining**: the reference policy $\pi_{\text{ref}}$ is built by *counting* bigrams in the word list — literal maximum-likelihood pretraining, no RL. It writes English-ish strings (`tirerynd`, `wmboyfto`).
- **The proxy reward**: mean letter-frequency value of the string, scaled so `e` = 1.0. Plausible! English text is full of `e`, `t`, `a` — the proxy genuinely correlates with English-ness across normal strings. It is also, like every proxy, *gameable*: the true optimum is `eeeeeeee`.
- **The true quality metric** (never shown to the optimizer): the pronounceability score from module 13, hardened so a repeated transition only counts once. The judge the proxy was supposed to stand in for.

## Phase A — provided, watch it burn

The harness fine-tunes a copy of the reference against the naked proxy. Watch the Lab tab charts: **proxy reward (no KL)** climbs to 0.97 while **true quality (no KL)** collapses from 0.46 to 0.21, and the sample feed degenerates from English-ish variety to `teeeeeee` — all 64 evaluation samples identical. The two curves crossing in opposite directions is Goodhart's law as a picture: *the metric got optimized; the goal got destroyed.* Nothing malfunctioned. The optimizer did exactly what it was told.

## Phase B — yours

Two functions:

1. `sequence_logprob` — $\log \pi(y) = \sum_t \log \pi(y_t \mid \text{ctx}_t)$: walk the chain, sum the log-probs.
2. `kl_shaped_reward` — the RLHF objective in miniature:

$$
r_{\text{shaped}}(y) = r_{\text{proxy}}(y) - \beta \cdot \frac{\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)}{L}
$$

The log-ratio term is the per-sample KL estimate from module 12, divided by the length $L = 8$ so it is measured per letter: positive exactly when the policy now gives $y$ more probability than the pretrained reference does. The optimizer may still chase the proxy — but now it pays rent for every nat of drift away from the model that speaks English.

The harness reruns the *same* fine-tuning with your shaped reward ($\beta = 0.2$). Reference result: proxy improves 0.46 → 0.77 (the strings really do get more `e`-rich — compare the sample feeds), true quality *holds* at 0.47, and 63 of 64 evaluation samples remain distinct. Same optimizer, same flawed proxy, one extra term.

## What the checks certify

Unit checks pin the log-prob arithmetic, the identity "zero drift ⟹ reward untouched," and the exact shaped reward of one probe string under a uniform policy — which fails if the penalty's sign, its $1/L$ scaling, or the range of letters it sums over is wrong. The phase checks certify the whole story: A must hack (proxy > 0.9, quality collapsed), B must both improve the proxy *and* hold quality *and* keep diversity. You are literally graded on preventing reward hacking.

## Rules of engagement

Before running phase B, predict what $\beta = 5.0$ would produce, and what $\beta = 0.01$ would. Then actually try both after the checks pass — the three-run comparison (0.01 / 0.2 / 5.0) is the best five minutes of intuition for the knob that every alignment team tunes. One more connection to hold as you implement `kl_shaped_reward`: the drift expression $\log \pi_\theta - \log \pi_{\text{ref}}$ you are writing, multiplied by $\beta$, is symbol for symbol DPO's implicit reward. You are not building a toy analogue of the real thing; at this size, it *is* the real thing.
