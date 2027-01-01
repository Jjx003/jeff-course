# The Derivations

## Max-subtracted softmax

For $x=[1000,1001]$, direct exponentials overflow fp32. Subtract 1001 from both scores:

$$[-1,0]\ \rightarrow\ [e^{-1},e^0]=[0.368,1]\ \rightarrow\ \frac{[0.368,1]}{1.368}=[0.269,0.731]$$

The answer is unchanged because any shared shift $c$ cancels:

$$\frac{e^{x_i-c}}{\sum_j e^{x_j-c}} = \frac{e^{x_i}e^{-c}}{e^{-c}\sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

With $c=x_{\max}$, every exponent is at most 0. No exponential exceeds 1, and the denominator is between 1 and the number of scores.

In code, use the maximum of each row, not of the whole tensor:

```python
m = x.amax(dim=-1, keepdim=True)   # shape (..., 1)
e = torch.exp(x - m)               # shape (..., n)
```

`keepdim=True` leaves a dimension of size 1 so each row's maximum is subtracted from all its entries.

## log-sum-exp

Write $m=x_{\max}$. Each term is $e^{x_i}=e^m e^{x_i-m}$, so $e^m$ can come out of the sum:

$$\log\sum_i e^{x_i} = \log\left(e^{m}\sum_i e^{x_i - m}\right) = m + \log\sum_i e^{x_i-m}$$

The last step uses $\log(ab)=\log a+\log b$. The sum contains a term equal to 1, so its log is never $\log(0)$.

For $x=[1000,1001]$, the result is $1001+\log(1.368)=1001.313$. Calculating $e^{1000}$ was unnecessary.

The function returns shape `(...)`. If you used `keepdim=True`, remove the last dimension at the end.

## Why `x - logsumexp(x)` beats `log(softmax(x))`

Since $p_i=e^{x_i}/\sum_je^{x_j}$, taking logs gives

$$\log p_i=x_i-\log\sum_j e^{x_j}$$

Compare both calculations for $x=[0,-200]$:

| Method | Second probability | Its log |
|---|---|---|
| `log(softmax(x))` | $e^{-200}$ becomes 0 in fp32 | `-inf` |
| `x - logsumexp(x)` | never calculated | $-200-0=-200$ |

**Pitfall:** Subtracting the maximum inside softmax prevents overflow, but it does not prevent this underflow. A stable softmax followed by `log` can still give `-inf`.

In code, `logsumexp(x)` has one fewer dimension than `x`. Add it back with `.unsqueeze(-1)` before subtracting.

## The online recurrence

Now process one score at a time. Keep:

- $m$: the largest score so far;
- $d$: the sum of $e^{x_j-m}$ for the scores so far.

For $[1,3,2]$:

| Score | New $m$ | Factor for the old sum | New term | New $d$ |
|---|---|---|---|---|
| start | $-\infty$ | | | 0 |
| 1 | 1 | $e^{-\infty}=0$ | $e^0=1$ | 1 |
| 3 | 3 | $e^{1-3}=0.135$ | $e^0=1$ | 1.135 |
| 2 | 3 | $e^0=1$ | $e^{-1}=0.368$ | 1.503 |

Starting at $-\infty$ needs no special case. The factor for the empty old sum is 0, and the first new term is 1.

To derive the update after $k$ scores, begin with the definition and separate the new term:

$$
\begin{aligned}
d_{k+1} &= \sum_{j=1}^{k+1}e^{x_j-m_{k+1}} \\
&= \sum_{j=1}^{k}e^{x_j-m_{k+1}} + e^{x_{k+1}-m_{k+1}} \\
&= \sum_{j=1}^{k}e^{x_j-m_k}\,e^{m_k-m_{k+1}} + e^{x_{k+1}-m_{k+1}} \\
&= d_k\,e^{m_k-m_{k+1}} + e^{x_{k+1}-m_{k+1}}
\end{aligned}
$$

The third line only adds and subtracts $m_k$ in the exponent. The extra factor does not depend on $j$, so it comes out of the sum.

**Key idea:** $d$ is always measured relative to the current maximum. When the maximum changes, convert the old sum before adding to it. The maximum never falls, so the factor is at most 1 and cannot overflow.

After the pass, $e^{x_i-m}/d$ is the softmax weight for score $i$.

## From online softmax to FlashAttention

Attention does not need the weights themselves. It needs their weighted average of value vectors $v_i$:

$$o = \sum_i \mathrm{softmax}(x)_i\,v_i = \frac{\sum_i e^{x_i-m}v_i}{\sum_i e^{x_i-m}}$$

Keep a second running sum, `acc`, for the numerator. It has shape `(D,)`, like one value vector. Both sums use the current maximum, so both need the same factor:

$$\mathrm{acc}_{k+1} = \mathrm{acc}_k\,e^{m_k-m_{k+1}} + e^{x_{k+1}-m_{k+1}}v_{k+1}$$

$$d_{k+1} = d_k\,e^{m_k-m_{k+1}} + e^{x_{k+1}-m_{k+1}}$$

With scores $[1,3,2]$ and one-number values $[10,20,30]$:

| Score, value | `acc` | `d` |
|---|---|---|
| 1, 10 | 10 | 1 |
| 3, 20 | $10(0.135)+20=21.353$ | 1.135 |
| 2, 30 | $21.353+0.368(30)=32.390$ | 1.503 |

The result is $32.390/1.503=21.55$. Ordinary softmax weights are $[0.090,0.665,0.245]$, and $0.090(10)+0.665(20)+0.245(30)$ gives the same answer.

**Key idea:** FlashAttention applies this update to blocks of queries, keys and values that fit in the GPU's small, fast on-chip memory (SRAM). It calculates a block of scores, uses it and discards it.

For one head, the full score table has $S^2$ entries. Avoiding it reduces *extra memory* from $O(S^2)$ to $O(S)$. Three distinctions are common follow-ups:

- **The work is still quadratic.** Every required query–key pair is scored. The backward pass recomputes scores, adding some FLOPs.
- **Main-memory traffic falls by a factor, but remains quadratic.** In the paper's analysis, the leading term falls from about $S^2$ to $S^2d_h^2/M$, where $d_h$ is head size and $M$ is how many numbers SRAM holds. The reduction is about $M/d_h^2$.
- **The result is exact mathematically.** It is not an approximate attention method. Floating-point rounding can still cause tiny differences.

## Why long sums need fp32

bf16 stores 7 mantissa bits plus an implicit leading 1, giving 8 significant bits. Between 256 and 512, its values are 2 apart. At a running total of 256:

$$256+1=257$$

257 is halfway between 256 and 258. The rounding rule chooses 256 here. Every later 1 is lost in the same way, so adding 8192 ones gives 256.

**Pitfall (the stalling accumulator):** A running total stops growing when each new term is less than about half the gap between neighbouring values. In bf16, this happens once the total is roughly 256–512 times the term. The problem is not many small random errors cancelling out; terms are lost completely, so positive sums come out too low.

In the script's sum of 8192 squared values, the reference is 132,246.5, the bf16 result is 37,376 and the fp32 result is 132,245.6.

The type of the *running total* matters more than the type of the inputs. `torch.sum` on a bf16 tensor does well in this test because it accumulates at higher precision internally and rounds the final answer. The explicit loop keeps a bf16 total. Check this when you write a GPU kernel, normalization or loss yourself: convert to fp32 before the sum, and convert back afterward only if needed.
