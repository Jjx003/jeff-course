# Theory: Predicate Pushdown

## The Query Optimiser's Job

A SQL query specifies **what** to compute, not **how**. The optimiser's job is to choose the physical execution plan that computes the same result with minimum cost. It does this in two phases:

1. **Logical optimisation** (rule-based): rewrite the logical plan to an equivalent but cheaper form. Predicate pushdown is one of the most effective rules.
2. **Physical optimisation** (cost-based): choose physical operators (e.g., hash join vs. sort-merge join) based on estimated cardinality and I/O cost.

---

## Why Predicate Pushdown Reduces Cost

Suppose `employees` has $10^6$ rows with ids 1 to $10^6$, `departments` has $10^3$ rows, and the query keeps only `emp.id <= 1000`:

![Two plan trees. Before: Filter emp.id <= 1000 sits on top, keeping 10 to the 3 of 10 to the 6 rows, above a Join whose inputs are Scan employees with 10 to the 6 rows and Scan departments with 10 to the 3 rows. After pushdown: the Join is on top, its left input is the Filter over Scan employees, producing 10 to the 3 rows, and its right input is Scan departments with 10 to the 3 rows.](/courses/database-implementation/12-pushdown.svg)

Without pushdown the join's inputs are $10^6$ and $10^3$ rows. A nested-loop join would compare $10^6 \times 10^3 = 10^9$ pairs, and the filter afterwards discards 99.9% of the join's output. With pushdown the filter runs on the scan, $10^3$ employees reach the join, and a nested-loop join compares $10^3 \times 10^3 = 10^6$ pairs — 1000 times fewer. (A hash join gains less, since its cost is about the sum of its inputs, but it still builds or probes with 1000 rows instead of a million.) The filter is applied as close to the data source as possible, reducing the cardinality of every operator above it.

This is the **relational algebra equivalence**: $\sigma_{p}(A \bowtie_c B) = \sigma_{p}(A) \bowtie_c B$ when $p$ references only $A$. Here $\sigma_p$ keeps the rows that satisfy $p$, and $\bowtie_c$ pairs rows that satisfy the join condition $c$. Why does it hold?

> **Derivation (filtering before an inner join):** The left side contains the pairs $(a, b)$ with $a \in A$, $b \in B$, $c(a, b)$ true, and $p$ true of the pair. Since $p$ reads only columns of $A$, its value on $(a, b)$ is its value on $a$ alone. So the left side is exactly the pairs with $c(a, b)$ and $p(a)$. The right side first keeps the $a \in A$ with $p(a)$, then pairs them with every $b$ such that $c(a, b)$: the same set of pairs.

**Pitfall:** The derivation uses the fact that every output row comes from one real $a$ and one real $b$. That is true for an inner join and false for an outer join. In `A LEFT JOIN B`, an `a` with no partner appears padded with NULLs for B's columns, so pushing a filter on B below the join changes the result: rows of `A` that the filter should have removed come back NULL-padded. A filter on the preserved side (`A`) can still be pushed down.

---

## Rule-Based vs. Cost-Based Optimisation

**Rule-based** (always apply if the rule fires):
- Predicate pushdown
- Projection pushdown (eliminate unused columns early)
- Constant folding (`WHERE 1 = 1` → remove filter)
- Join reordering (for some simple cases)

**Cost-based** (apply only if estimated cost improves):
- Join reordering for multi-way joins (dynamic programming over join orders)
- Physical operator selection (hash join vs. NLJ vs. sort-merge)
- Index vs. table scan selection

PostgreSQL uses both, though not as a separate rule engine. While it plans a query it attaches each `WHERE` condition to the lowest level of the join tree that has all the tables the condition mentions, which is predicate pushdown. It then searches join orders by dynamic programming, and switches to a genetic search (GEQO) when a query has `geqo_threshold` or more relations to join, 12 by default.

---

## Plan Tree Representation

A logical plan is a tree of **relational algebra operators**:
- $\sigma$ (sigma): selection (filter)
- $\pi$ (pi): projection
- $\bowtie$ (bowtie): join
- Scan: base table access

Rewrites transform one tree into an equivalent tree. The equivalences come from the laws of relational algebra (commutativity, associativity, distributivity of selection over join).

---

## Cascading Rewrites

One rule application may enable another. After pushing a filter below a join, the filter may now be adjacent to another join it can pass through. Real optimisers apply rules in a fixed-point loop: keep applying until no rule fires. For this module, a single recursive pass is sufficient.

**Key idea:** Rewrite rules never need cost estimates, because each one preserves the result and (almost) never makes the plan worse. Choosing among plans that are all correct but differ in cost is the job of the cost model in module 13.
