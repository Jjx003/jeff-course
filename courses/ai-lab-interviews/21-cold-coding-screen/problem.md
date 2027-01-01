# Cold Coding Screen

Treat this as a real screen: 45 minutes, plain Python, and no notes at first. Use only the standard library. Talk aloud as you work.

| Time | What to do |
|---|---|
| 5 min | Restate the task and work the example by hand |
| 20 min | Write and run Part A |
| 10 min | Open and handle the changed requirement |
| 10 min | Finish your own tests and explain your code |

If you get stuck for five minutes, open one hint in **Tips**.

## Part A: score a padded batch

A model reads several sequences at once. Shorter sequences are padded so that every row has the same number of positions. Measure how well the model predicted the real tokens, and ignore the padding.

**`log_probs(logits)`** takes a non-empty list of scores for one position. It returns a new list: the natural log of each softmax probability.

$$\text{log\_probs}(x)_i = \log \frac{e^{x_i}}{\sum_j e^{x_j}}$$

**`mean_nll(logits, targets, lengths)`** returns one float: the average negative log-probability of the correct token, over all real tokens in the batch.

| Input | Meaning |
|---|---|
| `logits[b][t]` | List of scores, one per vocabulary entry, for sequence `b` at position `t` |
| `targets[b][t]` | Index of the correct entry **for that same position**. Do not shift it. |
| `lengths[b]` | Number of real positions in sequence `b`. They come first; the rest is padding. |

### Worked example

The vocabulary has two entries. Here `1.0986` is approximately $\ln 3$, so scores `[0, 1.0986]` mean probabilities `[0.25, 0.75]`.

```python
logits  = [[[0, 0],      [9, 9]],        # second position is padding
           [[0, 1.0986], [0, 1.0986]]]
targets = [[0, -1],
           [1, 0]]
lengths = [1, 2]
```

| Real token | Probability of target | Negative log |
|---|---|---|
| sequence 0, position 0 | 0.50 | 0.6931 |
| sequence 1, position 0 | 0.75 | 0.2877 |
| sequence 1, position 1 | 0.25 | 1.3863 |

`mean_nll` returns `(0.6931 + 0.2877 + 1.3863) / 3`, which is about `0.7890`.

### Rules

- Real scores are finite and can be as large as `10000` or as small as `-10000`. Results must stay finite and accurate.
- Padding can hold anything, including `nan` scores and `-1` targets. It must not affect the result.
- A length can be `0`. If the batch has no real tokens, or no sequences, return `0.0`.
- Do not change the inputs.
- Shapes, lengths and real targets are always valid. You do not need to check them.

## Part B: the requirement changes

Finish Part A before opening this.

<details>
<summary>Open the changed requirement</summary>

A teammate says: "Long documents dominate our number. I want each sequence to count equally."

Add an optional argument: `mean_nll(logits, targets, lengths, weighting="token")`.

- `"token"` keeps the Part A behavior. Existing three-argument calls must still work.
- `"sequence"` averages the tokens within each sequence, then averages those results across sequences. Leave out sequences of length `0`. If none remain, return `0.0`.
- Any other value raises `ValueError`.

In the worked example, the sequence averages are `0.6931` and `0.8370`. The `"sequence"` result is about `0.7650`.

</details>

## What is graded

**Submit checks your code automatically.** It runs the two parts against fixed cases. It passes only when every check says `PASS`. Before Part B is written, its checks say `FAIL`; that is expected.

**You judge the rest.** The app cannot assess these:

- **Your tests.** Write at least three `assert` checks in `my_tests()`: one worked by hand, one edge case, and one that would catch a bug you nearly wrote. They run each time, but do not affect your grade.
- **Your explanation.** Spend two minutes explaining your choices to a person or a recorder. The **Theory** tab has questions and a checklist.

Passing the checks shows that the code works on these cases. It does not predict an interview result.
