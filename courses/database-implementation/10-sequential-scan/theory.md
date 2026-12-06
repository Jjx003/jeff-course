# Theory: Sequential Scan Executor

## The Volcano (Iterator) Model

Named after Goetz Graefe's Volcano query engine (described in papers from 1990 and in IEEE TKDE in 1994), the **Volcano model** (also called the **iterator model** or **pull model**) organises query execution as a tree of operator iterators. Each operator implements three methods:

```
Init()  — open the operator, reset state
Next()  — produce the next output tuple (or nullptr)
Close() — release resources
```

The top-level operator (e.g., the query's output) calls `Next()` repeatedly until it gets `nullptr`. Each `Next()` call may recursively call `Next()` on children operators.

```
Output
  └─ Filter (id > 2)
       └─ SeqScan (employees)
```

When `Output` calls `Filter.Next()`, `Filter` calls `Scan.Next()` until it gets a tuple that passes `id > 2`, then returns that tuple. Here is the first output row of that plan over the lab's five rows:

![Three vertical lanes for Output, Filter (id > 2) and SeqScan. Output calls Next() on Filter. Filter calls Next() on SeqScan and gets id 1, which fails id > 2, calls again and gets id 2, which also fails, and calls a third time and gets id 3, which it returns to Output to print. One Next() at the top costs three Next() calls below it.](/courses/database-implementation/10-volcano-calls.svg)

How many calls does the whole query make?

> **Derivation (call count for a filter):** Say the scan has $N$ rows and $K$ of them pass. The Filter returns each of the $K$ rows once and then `nullptr` once, so Output calls `Filter.Next()` $K + 1$ times. To do that the Filter pulls every row and then sees `nullptr`, so it calls `Scan.Next()` $N + 1$ times. For the lab's table, $N = 5$ and $K = 3$: $4 + 6 = 10$ calls to produce 3 rows.

### Why pull-based?

- **Pipelining**: tuples flow one at a time from scan to filter to output — no full materialisation of intermediate results.
- **Composability**: every operator has the same interface; new operators can be added without changing existing ones.
- **Simplicity**: easy to reason about single-tuple semantics.

### Disadvantages

- **Function call overhead**: one indirect (virtual) call per tuple per operator, which the compiler cannot inline.
- **Poor cache behaviour**: control flow bounces between operators rather than staying in one tight loop.
- **No vectorisation**: SIMD requires processing multiple tuples at once.

Analytical engines amortise these costs in other ways. **Vectorised** engines such as DuckDB and Velox pass batches of values between operators instead of single rows, so each call does a loop's worth of work. **Compiling** engines such as HyPer turn the plan into machine code (see below). PostgreSQL and MySQL still execute plans tuple at a time through a pull interface, which suits OLTP queries that touch few rows.

**Pitfall:** In the iterator model the per-row overhead is per row *pulled*, not per row returned. A selective filter over a large table pays the call cost on every scanned row: by the derivation above, a filter that keeps 1 row in $10^6$ still makes about $10^6$ calls.

---

## TableHeap

A **heap file** is the simplest table storage format: an unordered collection of pages, each containing tuples in insertion order. No sorting, no clustering.

Heap files are the default storage structure in PostgreSQL (`pg_class` with `relkind='r'`). They are simple and fast for writes but require a full scan for queries without an index.

The scan starts at page 0, visits every slot on every page, and returns non-deleted tuples. With an index, the executor uses `IndexScan` instead — but `SeqScan` is the baseline.

---

## Predicate Evaluation

A predicate is a boolean function over a tuple. In the Volcano model, `SeqScanExecutor` applies the predicate to each candidate tuple and skips non-matching ones. This is called **selection** (σ in relational algebra):

$$\sigma_{\text{id} > 2}(\text{employees})$$

In an optimised executor, the predicate is inlined into the tight scan loop. In this lab it's a `std::function<bool(const Tuple&, const Schema&)>` passed at construction time — flexible, but each row costs an indirect call through the `std::function`.

---

## Comparison to Push Model

In a **push-based** model, the scan pushes tuples into the operators above it instead of waiting to be asked. HyPer (Neumann, VLDB 2011) goes further and compiles each pipeline, through LLVM, into a tight loop with no virtual calls:

```cpp
// Push-based scan pseudo-code (compiled)
for (auto& page : heap) {
    for (auto& tuple : page) {
        if (id > 2) {        // predicate inlined
            output(tuple);   // continuation inlined
        }
    }
}
```

The result: no function call overhead and no virtual dispatch, and the tuple can stay in registers from the scan to the output. DuckDB is push-based too, but it does not generate code: its operators are ordinary compiled functions that each process a vector of up to 2048 values per call, so the call overhead is spread over 2048 rows rather than removed. Both systems split a table into chunks ("morsels") and hand them to worker threads, the morsel-driven parallelism of Leis et al. (SIGMOD 2014).

**Key idea:** Pull versus push decides who drives the loop; tuple-at-a-time versus vectorised versus compiled decides how much work happens per call. The iterator model in this lab is pull and tuple-at-a-time, the simplest point in that space.
