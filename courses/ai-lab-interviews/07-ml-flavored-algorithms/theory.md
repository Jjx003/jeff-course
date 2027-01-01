# The Five Patterns

## Top-k with a heap

```python
heap = []                       # min-heap of (value, -index); assumes k > 0
for i, value in enumerate(logits):
    item = (value, -i)
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)
```

**Worked example:** take `logits = [5, 5, 9]` and `k = 2`. The exercise keeps the lower index when values tie, so the answer should be `[2, 0]`.

- After two values, the heap holds `(5, 0)` and `(5, -1)`. Its root is `(5, -1)`, which represents index 1.
- The value 9 arrives and replaces the root. Index 1 leaves and index 0 stays.
- Sort the survivors by descending value, then ascending index: `[2, 0]`.

With plain `(value, index)` entries, the root would be `(5, 0)`, so the wrong tied item would leave. Negating the index makes the *less preferred* item the smallest one. To practise, trace `[1, 9, 9]` with `k = 2` before writing the function, and handle `k = 0` separately.

$O(n\log k)$ time, $O(k)$ space, against $O(n\log n)$ and $O(n)$ for a full sort. On a 128k-token vocabulary at every decoding step, avoiding a full sort can save useful work. In production code, use a library operation such as `torch.topk`; the heap is for learning the method and for streams.

`heapreplace` rather than a pop followed by a push: one sift instead of two.

**Follow-ups to have ready:**

- *"What if you only need the set, not the order?"* Quickselect: $O(n)$ average.
- *"What if the stream does not fit in memory?"* The heap already handles it — it holds $O(k)$ regardless of $n$.
- *"Ties?"* Choose a rule and say it aloud. Here the lower index wins, which makes the output deterministic and testable.

## Interval merging

Sort by start, then sweep, extending the last interval when the next one overlaps.

**Proof sketch:** after sorting by start, any interval that overlaps an earlier one must overlap the *most recent* merged interval, because the merged interval's end is the maximum end seen so far. So you only ever need to compare against `merged[-1]`.

**Gotcha:** Note the half-open convention: `[0,5)` and `[5,9)` merge to `[0,9)` because position 5 is where one ends and the other begins. State your convention; interviewers accept either but not silence.

## Sequence packing

Bin packing is NP-hard, so the answer is a greedy heuristic, and saying that immediately is the right move.

**First-fit-decreasing** — sort by length descending, place each into the first bin with room — is within about 22% of optimal in the worst case and much better than that in practice. The reason for the descending sort: large items are the hard ones to place, so place them while bins are still empty.

The script reports the padding waste both ways. On the sample input, one sequence per bin wastes 67% of the token budget; packing brings it to 23%. That is compute you are otherwise spending on padding, and it is why every serious training pipeline packs.

## Binary search on the answer

If `check(x)` is monotone — true for all $x$ up to some boundary and false after — then you can binary search over $x$ even when $x$ is not an index into anything.

```python
while lo < hi:
    mid = (lo + hi + 1) // 2      # +1 so mid never equals lo when hi = lo+1
    if check(mid): lo = mid
    else: hi = mid - 1
```

**Pitfall:** The `+1` matters. Without it, `mid` equals `lo` when `hi == lo + 1`, `check` passes, `lo` does not move, and you loop forever. That specific infinite loop is one of the most common binary-search bugs in interviews.

**Where it applies here:** largest batch size that fits in memory, minimum GPUs to serve a load, largest context length within a latency budget, threshold achieving a target recall. All monotone, all expensive to check, all $O(\log R)$ checks.

## Sliding window

Maintain a `deque` of the window and a `Counter` of its contents. Add on the right, evict on the left when the window overflows, and delete zero-count keys so the counter's size *is* the distinct count.

**Pitfall:** Deleting zero entries is the detail. Without it, `len(counts)` counts tokens that have left the window, and the bug only shows on inputs where a token leaves and does not return — which random testing finds and hand-picked cases often do not.

Every element enters once and leaves once, so total work is $O(n)$ despite the nested structure. Being able to give that amortization argument is a standard follow-up.

# Testing by Fuzzing

The script's approach, and the one to bring into interviews:

1. Write the obvious slow version. For `rolling_distinct` that is `len(set(tokens[i:i+w]))` per position — $O(nw)$ and clearly correct.
2. Generate random inputs across the interesting range, including degenerate sizes.
3. Assert the fast and slow versions agree.
4. Add hand-picked edge cases for things random generation is unlikely to produce.

For problems with no easy reference — like packing, where the greedy answer is not unique — assert the **invariants** instead: every item placed exactly once, no bin over budget. That is the right generalization, and it is what the script does.

**Key idea:** Saying "let me fuzz this against a brute force" when asked how you would test is a strong answer, because it is what you would actually do.
