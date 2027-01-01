# Rapid-Fire Answers

**"What is the Chinchilla result?"**
> At fixed training compute, parameters and tokens should grow at about the same rate, roughly 20 tokens per parameter. Chinchilla, at 70B on 1.4T tokens, beat Gopher, at 280B on 300B, for similar compute. Kaplan had recommended growing the model much faster. Hoffmann et al. blamed a learning-rate schedule not matched to run length; later work adds parameter counting and small-scale tuning.

**"You have $10^{23}$ FLOPs. What do you train?"**
> If I only care about loss per training FLOP: $C = 6ND$ and $D = 20N$ give $N = \sqrt{C/120} \approx 29$B on 580B tokens. If I will serve it heavily, I would use the same budget on something like 8B with 2T tokens. Predicted loss is only slightly worse, and each served token is about 3.6x cheaper.

**"Why is there an irreducible loss term?"**
> Text is not fully predictable: several next words can be reasonable. Even a perfect model pays that entropy. The Chinchilla fit puts it near 1.69 nats per token, but that is an extrapolated estimate for one dataset and tokenizer.

**"How would you decide whether a new architecture is worth training at scale?"**
> Train a ladder of small models with and without it, tune every rung, fit a curve to each set and compare the curves. That shows whether the benefit survives scale, which one small A/B test cannot. I would treat anything more than an order of magnitude past the largest rung as speculative.

**"Are we running out of data?"**
> High-quality public text is limited. Repetition holds up for about 4 epochs, then loses value fast. The main responses are better filtering, synthetic data, multimodal data, and spending compute on RL or inference instead.

# Traps

- **Quoting "20 tokens per parameter" as a deployment rule.** It minimizes training compute. Say which cost you are minimizing.
- **Claiming serving always dominates.** It depends on volume. For a 70B model, a trillion served tokens costs *less* than compute-optimal training.
- **Saying Kaplan was simply "wrong".** The power laws held up. The recommended split between parameters and data did not.
- **Treating scaling laws as capability predictions.** They predict loss, and benchmark scores follow it unevenly.
- **Forgetting that data quality moves the curve.** Token count alone is not enough.
- **Mixing up FLOPs and FLOP/s.** $10^{23}$ FLOPs is an amount of work. Divide by achieved FLOP/s to get seconds.

# Further Reading

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., 2022. The Chinchilla paper; look at the isoFLOP figures directly.
- [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) — a later investigation of why the two papers disagree.
- [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) — adds inference cost to the optimization.
- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) — the source of the 4-epoch finding.
