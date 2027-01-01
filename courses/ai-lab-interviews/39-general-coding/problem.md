# General Coding, ML Flavored

General coding rounds use ordinary algorithm problems, sometimes described in terms of tokens, batches, or documents. The aim here is steady competence: choose a suitable method, explain its cost, write it correctly, and check it on a small case.

Reading this module will help you recognize the patterns. Using them in an interview takes separate practice: solve problems from a blank file, with a timer, and redo the ones you missed a day or more later. A curated list such as Blind 75 or LeetCode 75 is a sensible starting point. The same patterns also appear inside ML coding exercises, so this practice helps in both places.

## Patterns to prioritize

The priorities below are a study guide, not measured interview statistics. Ask your recruiter about the format of your own loop.

| Pattern | Priority | Where it shows up in ML |
|---|---|---|
| Hash maps and sets | very high | vocabulary building, dedup, token counting |
| Two pointers, sliding window | high | context windows, sequence chunking, streaming |
| Heaps / top-k | high | **top-k sampling**, beam search, nearest neighbours |
| Sorting and custom comparators | high | batching by length, ranking outputs |
| Binary search | medium | on the answer, for capacity and threshold problems |
| Intervals | medium | attention spans, sequence packing, span merging |
| Graphs (BFS/DFS/topo sort) | medium | computation graphs, dependency ordering |
| Dynamic programming | medium | edit distance, viterbi, beam pruning |
| Tries | low | tokenizer lookup, prefix caching |
| Linked lists | low | mostly absent at ML labs |

If time is short, start with hash maps, sliding windows, and top-k.

## What "ML flavored" looks like

The same problem, wearing a costume:

- *"Merge overlapping token spans"* — interval merging.
- *"Find the k most likely next tokens without sorting the full vocabulary"* — heap, or `torch.topk`.
- *"Given a stream of tokens, maintain a rolling count over the last W"* — sliding window with a deque.
- *"Given per-sequence lengths, pack them into batches under a token budget"* — greedy bin packing.
- *"Deduplicate documents by shingle overlap"* — hash sets, and then MinHash if they push.
- *"Given a dependency graph of modules, produce a valid execution order"* — topological sort.

## Worked example: from wording to method

*"Message lengths are `[4, 3, 5, 2, 6]` tokens. What is the longest run of consecutive messages that fits in 10 tokens?"*

1. **Find the structure.** "Consecutive" means we want a contiguous range, not any subset.
2. **Start simple.** Try every start and extend it while keeping a running sum: $O(n^2)$.
3. **Look for repeated work.** Lengths are never negative, so adding a message cannot reduce the total. When a window is too large, moving its left edge is the only way to fix it. That gives a sliding window.
4. **Trace it.**

| Add | Drop from the left | Window | Total | Best length |
|---|---|---|---|---|
| 4 | none | `[4]` | 4 | 1 |
| 3 | none | `[4, 3]` | 7 | 2 |
| 5 | 4 | `[3, 5]` | 8 | 2 |
| 2 | none | `[3, 5, 2]` | 10 | 3 |
| 6 | 3, 5 | `[2, 6]` | 8 | 3 |

The answer is 3. Each message enters once and leaves at most once, so the scan is $O(n)$.

5. **Check the assumption.** If values could be negative, an oversized window might become valid by growing, and this method would no longer be safe.

Try the trace again with a budget of 7. You should get 2.
