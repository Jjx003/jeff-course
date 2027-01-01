"""Cold coding screen. Standard library only. See the Problem tab."""

import contextlib
import math
import sys


def log_probs(logits):
    raise NotImplementedError


def mean_nll(logits, targets, lengths):
    raise NotImplementedError


def my_tests():
    """Your own assert checks. These run, but are not graded."""
    pass


# ---------------------------------------------------------------------------
# Test harness. Read it if you like, but do not edit below this line.
# PASS/FAIL lines go to stdout. Details and your prints go to stderr.
# ---------------------------------------------------------------------------

NAN = float("nan")
RESULTS = []


def close(got, want):
    if isinstance(want, list):
        return (
            isinstance(got, list)
            and len(got) == len(want)
            and all(close(g, w) for g, w in zip(got, want))
        )
    return isinstance(got, (int, float)) and math.isclose(
        got, want, rel_tol=1e-9, abs_tol=1e-9
    )


def check(name, call, want):
    """Run call() and compare its result with a fixed expected value."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            got = call()
        passed = close(got, want)
        detail = f"got {got!r}, expected {want!r}"
    except Exception as error:
        passed = False
        detail = f"raised {type(error).__name__}: {error}"
    RESULTS.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not passed:
        print(f"  {name}: {detail}", file=sys.stderr)


def example():
    """The worked example, with exact scores and awkward padding."""
    logits = [
        [[0.0, 0.0], [NAN, NAN]],
        [[0.0, math.log(3)], [0.0, math.log(3)]],
    ]
    return logits, [[0, -1], [1, 0]], [1, 2]


def with_empty_sequence():
    logits, targets, lengths = example()
    # Padding need not have a sentinel value. Only lengths mark the boundary.
    logits[0][1], targets[0][1] = [0.0, 8.0], 0
    return logits + [[[NAN, NAN], [NAN, NAN]]], targets + [[-1, -1]], lengths + [0]


def inputs_unchanged():
    scores = [3.0, 1.0, 2.0]
    log_probs(scores)
    batch = example()
    before = repr(batch)
    mean_nll(*batch)
    return float(scores == [3.0, 1.0, 2.0] and repr(batch) == before)


def rejects_unknown_weighting():
    try:
        mean_nll(*example(), weighting="document")
    except ValueError:
        return 1.0
    return 0.0


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            my_tests()
        print("my_tests(): finished without an error", file=sys.stderr)
    except Exception as error:
        print(f"my_tests(): {type(error).__name__}: {error}", file=sys.stderr)

    ln2, ln3, ln4 = math.log(2), math.log(3), math.log(4)
    tail = 0.31326168751822286  # log(1 + exp(-1))
    empty = ([[[NAN, NAN]], [[NAN, NAN]]], [[-1], [-1]], [0, 0])
    far = ([[[10000.0, -10000.0], [-10000.0, -10000.0]]], [[1, 0]], [2])

    print("Part A: log_probs")
    check("known probabilities", lambda: log_probs([0.0, ln3]), [-ln4, ln3 - ln4])
    check("one entry", lambda: log_probs([7.0]), [0.0])
    check("large scores", lambda: log_probs([10000.0, 9999.0]), [-tail, -1 - tail])
    check("very negative scores", lambda: log_probs([-10000.0] * 2), [-ln2, -ln2])
    check("widely spaced scores", lambda: log_probs([0.0, -10000.0]), [0.0, -10000.0])

    print("Part A: mean_nll")
    check("worked example", lambda: mean_nll(*example()), (ln2 + ln4 - ln3 + ln4) / 3)
    check("extreme scores", lambda: mean_nll(*far), (20000.0 + ln2) / 2)
    check(
        "one empty sequence",
        lambda: mean_nll(*with_empty_sequence()),
        (ln2 + ln4 - ln3 + ln4) / 3,
    )
    check("no real tokens", lambda: mean_nll(*empty), 0.0)
    check("no sequences", lambda: mean_nll([], [], []), 0.0)
    check("inputs unchanged", inputs_unchanged, 1.0)

    by_sequence = (ln2 + (ln4 - ln3 + ln4) / 2) / 2
    print("Part B: changed requirement")
    check(
        "token option matches Part A",
        lambda: mean_nll(*example(), weighting="token"),
        (ln2 + ln4 - ln3 + ln4) / 3,
    )
    check(
        "by sequence: worked example",
        lambda: mean_nll(*example(), weighting="sequence"),
        by_sequence,
    )
    check(
        "by sequence: one empty sequence",
        lambda: mean_nll(*with_empty_sequence(), weighting="sequence"),
        by_sequence,
    )
    check(
        "by sequence: no real tokens",
        lambda: mean_nll(*empty, weighting="sequence"),
        0.0,
    )
    check("unknown option", rejects_unknown_weighting, 1.0)

    print(f"ALL CHECKS PASS: {all(RESULTS)}")


if __name__ == "__main__":
    main()
