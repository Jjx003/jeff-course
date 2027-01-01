# Stable Softmax Operations

Implement five short functions. Each gives the same mathematical answer as a simpler formula, but avoids a number the computer cannot store.

## What to implement

`n` is the number of scores and `D` is the length of each value vector.

| Function | Input | Return |
|---|---|---|
| `stable_softmax(x)` | `(..., n)` | `(..., n)` probabilities |
| `logsumexp(x)` | `(..., n)` | `(...)`: last dimension removed |
| `log_softmax(x)` | `(..., n)` | `(..., n)` log-probabilities |
| `online_softmax_denominator(x)` | `(n,)` | two scalar tensors: maximum `m`, relative sum `d` |
| `online_weighted_sum(scores, values)` | `(n,)` and `(n, D)` | `(D,)` weighted average |

Apply softmax over the last dimension. The two online functions must use one pass, updating their totals as each score arrives.

## Values to check by hand

- `stable_softmax([1000, 1001])` is about `[0.269, 0.731]`.
- `log_softmax([0, -200])` is about `[0, -200]`, with no `-inf`.
- `online_softmax_denominator([1, 3, 2])` is `m = 3`, `d ≈ 1.503`.
- With those scores and values `[[10], [20], [30]]`, the weighted average is about `[21.55]`.

## What the script measures

- It tries naive softmax on random scores scaled by 1, 10, 50, 90 and 200. Among these tested scales, results stop being finite at 50.
- It compares `log(softmax(x))` with `x - logsumexp(x)`. The first contains `-inf`; the second does not.
- It gives the online version steadily increasing scores, so the maximum changes at every step.
- It adds 8192 numbers with bf16 and fp32 running totals. For the squared values, the bf16 total is about 72% too low. For 8192 ones, it stops at 256. This function is provided for you.

## Be able to derive

$$m_{k+1} = \max(m_k, x_{k+1}), \qquad d_{k+1} = d_k\,e^{m_k - m_{k+1}} + e^{x_{k+1}-m_{k+1}}$$

Here $x_{k+1}$ is the next score, $m_k$ is the old maximum and $d_k$ is the old sum relative to $m_k$. Then explain how the weighted sum uses the same factor.
