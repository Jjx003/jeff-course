"""Error bars for model evaluations.

Five measurements, all of them about the same question: when you report a
number from an eval, how much of it is real?

Fill in the functions marked TODO. Keep the constants and the seeds exactly
as given -- the grader compares your stdout against a reference run.
"""

import numpy as np

N = 800
P_A, P_B = 0.884, 0.871
DELTA = P_A - P_B

# Normal quantiles, hard-coded so this lab needs nothing but numpy.
Z95 = 1.959964   # two-sided 95%
Z80 = 0.841621   # one-sided 80%, for power

SEEDS = 20_000
BASE_SEED = 7
M_BENCH = 200
PERMS = 2000


def se_unpaired(p_a: float, p_b: float, n: int) -> float:
    """Standard error of the gap when the two scores are treated separately.

    TODO: sqrt of (the variance of A plus the variance of B), each divided
    by n. This is the formula that pretends the two models were run on
    different questions.
    """
    raise NotImplementedError


def se_paired(p_a: float, p_b: float, disagree: float, n: int) -> float:
    """Standard error of the gap from the per-question differences.

    TODO: d_i = a_i - b_i lives in {-1, 0, +1}. Its mean is the gap and its
    second moment is the disagreement rate, so Var(d) = disagree - gap^2
    exactly. Divide by n and take the root.
    """
    raise NotImplementedError


def n_for_power(variance: float, gap: float) -> float:
    """Questions needed for 80% power against a two-sided 5% test.

    TODO: (Z95 + Z80)^2 * variance / gap^2.
    """
    raise NotImplementedError


def attenuated(p_true: float, eps: float) -> float:
    """A judge that flips its verdict with probability eps, independently.

    TODO: with probability 1 - eps you see the truth, with probability eps
    you see its opposite. Write that out and simplify.
    """
    raise NotImplementedError


def seq_logprob(order, trans, first, bonus, canon_adj):
    """Log-probability of the benchmark read in a given order.

    A stand-in for a language model scoring the concatenated examples: each
    example is scored conditional on the one before it, and a contaminated
    model gets a bonus on every adjacency it saw during training.

    TODO: first[order[0]] plus the sum of trans[u, v] over consecutive pairs
    (u, v) in `order`, plus `bonus` times the number of those pairs that are
    in `canon_adj`. `trans[order[:-1], order[1:]]` gets all the pairs at once.
    """
    raise NotImplementedError


def contamination_pvalue(bonus: float, seed: int, perms: int = PERMS) -> float:
    """Exchangeability test: how unusual is the canonical ordering?

    TODO: draw `trans` and `first` from the given rng, score the canonical
    order 0, 1, ..., M_BENCH-1, then score `perms` random permutations. The
    p-value is (1 + #{permutations scoring at least as high}) / (1 + perms).

    The +1 in both places is not a fudge: it counts the canonical ordering
    itself as one of the draws, which is what makes the p-value exact rather
    than merely approximate.
    """
    rng = np.random.default_rng(seed)
    trans = rng.standard_normal((M_BENCH, M_BENCH))
    first = rng.standard_normal(M_BENCH)
    raise NotImplementedError


def main() -> None:
    print("== Part 1: one comparison, scored two ways ==")
    su = se_unpaired(P_A, P_B, N)
    print(f"n={N}  A {P_A:.1%}  B {P_B:.1%}  observed gap {DELTA*100:.2f} points")
    print(f"unpaired 95% interval on the gap: +/-{Z95*su*100:.2f} points")
    print()
    print(f"{'disagree':>9} {'only B':>7} {'only A':>7} {'paired +/-':>11} "
          f"{'tighter':>8} {'real?':>6}")
    for dis in (0.013, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20):
        # TODO: one row per disagreement rate. `only_a` and `only_b` are the
        # counts of questions where exactly one model was right: solve
        #   only_a + only_b = disagree,  only_a - only_b = gap.
        # "real?" is yes when the paired margin is smaller than the gap.
        raise NotImplementedError
    # TODO: break-even disagreement rate -- invert Z95 * se_paired == DELTA.
    raise NotImplementedError

    print()
    print("== Part 2: power, measured rather than assumed ==")
    # TODO: build the 2x2 joint distribution over (A right?, B right?) at a 5%
    # disagreement rate, draw SEEDS evals of N questions from it with
    # np.random.default_rng(BASE_SEED), and compare the simulated SE of the
    # gap against your closed form. Then measure, for each method, how often
    # the 95% interval excludes zero.
    #
    # Cell order matters for reproducibility: [both, only A, only B, neither].
    raise NotImplementedError

    print()
    print("== Part 3: what an imperfect judge does to your effect ==")
    # TODO: rng = np.random.default_rng(BASE_SEED + 1); draw 2,000,000 true
    # verdicts at a 60% win rate, flip each with probability eps, and check
    # the measured rate against `attenuated`. Report 1/(1-2 eps)^2.
    raise NotImplementedError

    print()
    print("== Part 4: the best of k variants that are all the same ==")
    # TODO: rng = np.random.default_rng(BASE_SEED + 2). For each k, draw
    # SEEDS x k accuracies with rng.binomial(N, 0.88) / N and average the
    # row-wise maximum. Compare with sqrt(2 log k) * sqrt(p(1-p)/N).
    raise NotImplementedError

    print()
    print("== Part 5: was the benchmark in the training data? ==")
    # TODO: for each memorization bonus, run 120 independent models with
    # seeds 3000 + 100 * int(bonus * 100) + i and 200 permutations each;
    # report the median p-value and the fraction below 0.05. Then run 300
    # clean models with seeds 2000 + i to check calibration.
    raise NotImplementedError

    print()
    print("== Part 6: the verdict ==")
    # TODO: six boolean checks -- see problem.md.
    raise NotImplementedError


if __name__ == "__main__":
    main()
