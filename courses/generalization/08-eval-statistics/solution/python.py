"""Error bars for model evaluations.

Five measurements, all of them about the same question: when you report a
number from an eval, how much of it is real?

Deterministic; graded output goes to stdout.
"""

import numpy as np

N = 800
P_A, P_B = 0.884, 0.871
DELTA = P_A - P_B

# Normal quantiles, hard-coded so the lab needs nothing but numpy.
Z95 = 1.959964   # two-sided 95%
Z80 = 0.841621   # one-sided 80%, for power

SEEDS = 20_000
BASE_SEED = 7
M_BENCH = 200
PERMS = 2000


def se_unpaired(p_a: float, p_b: float, n: int) -> float:
    """Standard error of the gap when the two scores are treated separately."""
    return float(np.sqrt(p_a * (1 - p_a) / n + p_b * (1 - p_b) / n))


def se_paired(p_a: float, p_b: float, disagree: float, n: int) -> float:
    """Standard error of the gap from the per-question differences.

    d_i = a_i - b_i lives in {-1, 0, +1}. Its mean is the gap and its second
    moment is the disagreement rate, so Var(d) = disagree - gap^2 exactly.
    """
    return float(np.sqrt(disagree - (p_a - p_b) ** 2) / np.sqrt(n))


def n_for_power(variance: float, gap: float) -> float:
    """Questions needed for 80% power against a two-sided 5% test."""
    return (Z95 + Z80) ** 2 * variance / gap**2


def attenuated(p_true: float, eps: float) -> float:
    """A judge that flips its verdict with probability eps, independently."""
    return p_true * (1 - 2 * eps) + eps


def seq_logprob(order, trans, first, bonus, canon_adj):
    """Log-probability of the benchmark read in a given order.

    A stand-in for a language model scoring the concatenated examples: each
    example is scored conditional on the one before it, and a contaminated
    model gets a bonus on any adjacency it saw during training.
    """
    lp = first[order[0]] + trans[order[:-1], order[1:]].sum()
    if bonus:
        pairs = set(zip(order[:-1].tolist(), order[1:].tolist()))
        lp += bonus * len(pairs & canon_adj)
    return float(lp)


def contamination_pvalue(bonus: float, seed: int, perms: int = PERMS) -> float:
    """Exchangeability test: how unusual is the canonical ordering?"""
    rng = np.random.default_rng(seed)
    trans = rng.standard_normal((M_BENCH, M_BENCH))
    first = rng.standard_normal(M_BENCH)
    canonical = np.arange(M_BENCH)
    canon_adj = set(zip(canonical[:-1].tolist(), canonical[1:].tolist()))
    target = seq_logprob(canonical, trans, first, bonus, canon_adj)
    ge = sum(1 for _ in range(perms)
             if seq_logprob(rng.permutation(M_BENCH), trans, first, bonus,
                            canon_adj) >= target)
    return (1 + ge) / (1 + perms)


def main() -> None:
    print("== Part 1: one comparison, scored two ways ==")
    su = se_unpaired(P_A, P_B, N)
    print(f"n={N}  A {P_A:.1%}  B {P_B:.1%}  observed gap {DELTA*100:.2f} points")
    print(f"unpaired 95% interval on the gap: +/-{Z95*su*100:.2f} points")
    print()
    print(f"{'disagree':>9} {'only B':>7} {'only A':>7} {'paired +/-':>11} "
          f"{'tighter':>8} {'real?':>6}")
    for dis in (0.013, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20):
        sp = se_paired(P_A, P_B, dis, N)
        only_a = round((dis + DELTA) / 2 * N)
        only_b = round((dis - DELTA) / 2 * N)
        real = "yes" if Z95 * sp < DELTA else "no"
        print(f"{dis:>8.1%} {only_b:>7d} {only_a:>7d} {Z95*sp*100:>10.2f}p "
              f"{su/sp:>7.2f}x {real:>6}")
    break_even = (DELTA * np.sqrt(N) / Z95) ** 2 + DELTA**2
    print(f"break-even disagreement rate: {break_even:.2%} "
          f"({break_even*N:.0f} of {N} questions)")

    print()
    print("== Part 2: power, measured rather than assumed ==")
    dis = 0.05
    only_a, only_b = (dis + DELTA) / 2, (dis - DELTA) / 2
    both = P_B - only_b
    cells = np.array([both, only_a, only_b, 1 - both - only_a - only_b])
    rng = np.random.default_rng(BASE_SEED)
    drawn = rng.choice(4, size=(SEEDS, N), p=cells)
    A = np.isin(drawn, [0, 1])
    B = np.isin(drawn, [0, 2])
    d = A.astype(float) - B.astype(float)
    emp = float(d.mean(axis=1).std(ddof=1))
    print(f"simulated {SEEDS} evals at a {dis:.0%} disagreement rate")
    print(f"mean accuracy A {A.mean():.4f}  B {B.mean():.4f}")
    print(f"SE of the gap: simulated {emp:.6f}  closed form "
          f"{se_paired(P_A, P_B, dis, N):.6f}")
    p_a, p_b = A.mean(axis=1), B.mean(axis=1)
    se_u = np.sqrt(p_a * (1 - p_a) / N + p_b * (1 - p_b) / N)
    se_p = d.std(axis=1, ddof=1) / np.sqrt(N)
    pow_u = float((np.abs(p_a - p_b) - Z95 * se_u > 0).mean())
    pow_p = float((np.abs(d.mean(axis=1)) - Z95 * se_p > 0).mean())
    print(f"power to call the gap: unpaired {pow_u:.3f}   paired {pow_p:.3f}")
    print()
    var_un = P_A * (1 - P_A) + P_B * (1 - P_B)
    print(f"questions needed for 80% power, unpaired: "
          f"{n_for_power(var_un, DELTA):,.0f}")
    for dis in (0.02, 0.05, 0.10, 0.20):
        n_pa = n_for_power(dis - DELTA**2, DELTA)
        print(f"  paired at {dis:>4.0%} disagreement: {n_pa:>7,.0f} "
              f"({n_for_power(var_un, DELTA)/n_pa:.1f}x fewer)")

    print()
    print("== Part 3: what an imperfect judge does to your effect ==")
    p_true = 0.60
    rng = np.random.default_rng(BASE_SEED + 1)
    truth = rng.random(2_000_000) < p_true
    print(f"true win rate {p_true:.0%}")
    for eps in (0.0, 0.05, 0.10, 0.20):
        obs = np.where(rng.random(truth.size) < eps, ~truth, truth)
        print(f"  judge error {eps:>4.0%}: predicted {attenuated(p_true, eps):.4f}  "
              f"measured {obs.mean():.4f}   questions needed x"
              f"{1/(1-2*eps)**2:.2f}")

    print()
    print("== Part 4: the best of k variants that are all the same ==")
    p_sel = 0.88
    rng = np.random.default_rng(BASE_SEED + 2)
    inflation = {}
    for k in (1, 5, 20, 100):
        acc = rng.binomial(N, p_sel, size=(SEEDS, k)) / N
        best = float(acc.max(axis=1).mean())
        inflation[k] = (best - p_sel) * 100
        rule = np.sqrt(2 * np.log(k)) * np.sqrt(p_sel * (1 - p_sel) / N) * 100
        print(f"  k={k:<4} reported {best:.4f}   inflation "
              f"+{inflation[k]:.2f} points   sqrt(2 log k) rule +{rule:.2f}")

    print()
    print("== Part 5: was the benchmark in the training data? ==")
    print("bonus = extra nats the model scores on each adjacency it memorized")
    print(f"{'bonus':>7} {'median p':>10} {'detected':>10}")
    rates = {}
    for bonus in (0.0, 0.05, 0.10, 0.15, 0.25):
        ps = np.array([contamination_pvalue(bonus, 3000 + 100 * int(bonus * 100) + i,
                                            perms=200) for i in range(120)])
        rates[bonus] = float((ps < 0.05).mean())
        print(f"{bonus:>7.2f} {np.median(ps):>10.3f} {rates[bonus]:>9.1%}")
    null = np.array([contamination_pvalue(0.0, 2000 + i, perms=200)
                     for i in range(300)])
    print(f"null calibration over 300 clean models: mean p {null.mean():.3f}, "
          f"P(p<0.05) = {(null < 0.05).mean():.3f}")

    print()
    print("== Part 6: the verdict ==")
    sp5 = se_paired(P_A, P_B, 0.05, N)
    print(f"pairing never hurts and usually helps: "
          f"{se_paired(P_A, P_B, 0.20, N) <= su * 1.001}")
    print(f"a 5% disagreement rate halves the interval: "
          f"{1.9 < su / sp5 < 2.3}")
    print(f"paired power beats unpaired by more than 10x: {pow_p > 10 * pow_u}")
    print(f"a 20% judge error rate more than doubles the data needed: "
          f"{1/(1-2*0.20)**2 > 2}")
    print(f"trying 20 variants inflates the winner by over a point: "
          f"{inflation[20] > 1.0}")
    print(f"the contamination test is calibrated under the null: "
          f"{(null < 0.05).mean() < 0.10}")
    print(f"it catches heavy memorization but not a single exposure: "
          f"{rates[0.25] > 0.9 and rates[0.05] < 0.5}")


if __name__ == "__main__":
    main()
