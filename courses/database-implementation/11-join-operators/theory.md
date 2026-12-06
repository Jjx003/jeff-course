# Theory: Join Operators

## Join Algorithms

A join combines rows from two relations where a predicate holds. The three classical physical join algorithms are:

| Algorithm | Time | Space | Best for |
|-----------|------|-------|----------|
| Nested-loop join | $O(N \cdot M)$ | $O(1)$ | Tiny inputs, arbitrary predicates |
| Hash join | $O(N + M)$ | $O(N)$ for build | Equality joins on large tables |
| Sort-merge join | $O(N \log N + M \log M)$ | $O(N + M)$ (or $O(1)$ if pre-sorted) | Equality joins, already sorted, merge-sorted output |

---

## Nested-Loop Join (NLJ)

```
for each outer (left) tuple L:
    for each inner (right) tuple R:
        if join_pred(L, R): emit (L, R)
```

$O(N \cdot M)$ comparisons. For 1 million × 1 million tables: $10^{12}$ comparisons — catastrophic.

![Log-log plot of basic steps against rows per input, from 100 to 10 million, for three join costs with equal inputs. Nested loop N times M rises twice as steeply as the others and reaches 10 to the 12 at a million rows. Sort-merge, N log N plus M log M, and hash join, N plus M, stay far below; hash join is at 2 times 10 to the 6 at a million rows.](/courses/database-implementation/11-join-costs.svg)

**Block NLJ**: read the outer in chunks (blocks) of $B$ pages that fit in the buffer pool. The inner is scanned once per *block* instead of once per outer page, cutting the inner re-scans by a factor of $B$. Measuring I/O in pages, the cost drops from roughly $N + N \cdot M$ (page-at-a-time NLJ) to $N + \lceil N / B \rceil \cdot M$ page reads, where $N$ and $M$ are the page counts of the outer and inner relations.

> **Derivation (block NLJ on concrete sizes):** Take an outer of $N = 1000$ pages, an inner of $M = 500$ pages and room for $B = 100$ outer pages at once. Page-at-a-time NLJ reads the outer once and the inner once per outer page: $1000 + 1000 \cdot 500 = 501{,}000$ page reads. Block NLJ reads the inner once per block of 100 outer pages, so $\lceil 1000 / 100 \rceil = 10$ times: $1000 + 10 \cdot 500 = 6{,}000$ page reads, about 84 times fewer.

NLJ is appropriate when the inner table fits in the buffer pool (pin it and loop) or when the join condition is non-equality (hash join doesn't apply).

---

## Hash Join

**Build phase**: scan the **smaller** (left) relation; hash each row on the join key into an in-memory hash table.

**Probe phase**: scan the **larger** (right) relation; for each row, look up the join key in the hash table. Emit all matches.

Time: $O(N + M)$. Space: $O(N)$ for the hash table — must fit in memory for the simple case. When it doesn't (skewed data, large relations), use **Grace hash join**: partition both relations to disk by hash, then join each partition pair independently.

PostgreSQL's hash join is a **hybrid** hash join: it splits the build input into batches, keeps the first batch in memory, and writes the other batches (of both inputs) to temporary files only when the hash table would exceed `work_mem`. With enough memory it never touches disk.

**Key idea:** A hash join reads each input once, so its cost grows like $N + M$. The price is that it only works for equality conditions, because equal keys hash to the same bucket but "less than" has no hash.

---

## Build Side Selection

Always build on the **smaller** relation. The optimizer estimates cardinality (number of rows after filters) for each input and chooses accordingly (module 13). Building on the larger input makes the hash table as large as that input, which can push it past the memory budget and force it to spill to disk. In this lab the build side is fixed: the left input, employees.

---

## Output Schema

When two relations are joined, the output tuple has all columns from both. In this lab it is a **horizontal concatenation** of the two byte arrays, so reading it needs the boundary between them (see the task page). A real engine builds a fresh output tuple in the output schema's own layout, so that operators above the join need only one schema.

For index-nested-loop join (a variant), the inner relation is accessed via an index — the outer row's key is looked up in a B+ tree, and matching inner rows are retrieved directly. This reduces $O(N \cdot M)$ to $O(N \cdot \log M)$ — a huge win for selective joins.

---

## Pipelining vs. Materialisation

NLJ and hash join differ in when they materialise:

- **NLJ**: inner is re-scanned for every outer tuple. To avoid repeatedly hitting disk, the inner is pinned in the buffer pool (no materialisation needed if it fits).
- **Hash join**: build side is **fully materialised** into the hash table before the probe begins. This breaks the pipeline but enables O(1) probing.

In a fully pipelined query plan, hash join is a **pipeline breaker** on its build side: nothing comes out until the whole build input has been read. The probe side still streams, one row in and its matches out. This is why planners care which input is the build side, and why the first row of a hash-join query can take much longer than the rest.
