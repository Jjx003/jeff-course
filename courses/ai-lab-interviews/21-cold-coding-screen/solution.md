# One Solution

**Stable scores.** Subtract the largest score $m$ before taking exponentials:

$$\log p_i = (x_i - m) - \log \sum_j e^{x_j - m}$$

Every exponential is now at most 1, and one equals 1. The sum cannot overflow, and its log cannot be $\log 0$. A tiny probability may underflow inside the sum, but its own score is still kept in $(x_i-m)$.

**Padding.** The loop visits only the first `lengths[b]` positions. Padding is never read, so its contents cannot matter.

**Two averages.** Keep a sum $S_b$ and a count $L_b$ for each non-empty sequence:

$$\text{token} = \frac{\sum_b S_b}{\sum_b L_b}, \qquad \text{sequence} = \frac{1}{N}\sum_b \frac{S_b}{L_b}$$

Here $N$ is the number of non-empty sequences. Token weighting measures the average token, so long sequences count more. Sequence weighting counts every non-empty sequence equally, so a one-token sequence can move the result a lot.

**Cost.** For $B$ sequences, at most $T$ positions and $V$ vocabulary entries, time is $O(BTV)$. Extra memory is $O(V+B)$.

**Combining machines.** For token weighting, send the sum and token count. For sequence weighting, send the sum of sequence averages and the number of non-empty sequences. Averaging the machines' averages is wrong when their counts differ.

**Empty batches.** `0.0` looks like a perfect score. In a dashboard, also report the count or show "no data".

The sample `my_tests()` includes a hand calculation, an edge case, a likely bug and a comparison of the two averages. Your tests can be different.
