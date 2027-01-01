# Hints

Open one at a time. Try for a few minutes before opening the next.

<details>
<summary>Hint 1: I do not know where to start</summary>

Solve one position first. Take its scores and its target, and find one negative log-probability. Then decide which positions to visit and what to divide by.

</details>

<details>
<summary>Hint 2: large scores cause an overflow or a log of zero</summary>

Adding the same number to every score does not change softmax. Which shift makes the largest exponential equal to 1?

Also expand the log of the fraction before coding it. You never need to take the log of a tiny probability.

</details>

<details>
<summary>Hint 3: the formula for stable log-probabilities</summary>

Let $m$ be the largest score:

$$\log p_i = (x_i - m) - \log \sum_j e^{x_j - m}$$

The sum is at least 1, so its log is safe.

</details>

<details>
<summary>Hint 4: padding changes my answer</summary>

Do not calculate padding and then multiply it by zero: `0 * nan` is still `nan`. Visit only the first `lengths[b]` positions. Remember that a target of `-1` is a valid Python index, so it will not raise an error.

</details>

<details>
<summary>Hint 5: the changed requirement (Part B)</summary>

Keep a total and a count for each sequence. Both kinds of average can be built from those pairs. Check what each one divides by when a sequence is empty.

</details>

## Reading the results

Details of each failure, output from `my_tests()`, and any `print` calls inside your functions go to the error output (`stderr`). They do not affect grading.
