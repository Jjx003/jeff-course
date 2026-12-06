# Theory: Statistics and Cost Estimation

## Why the Optimizer Needs Cardinality Estimates

A query optimizer's job is to pick the *cheapest* plan from an exponential space of
alternatives.  "Cheapest" means fewest tuples flowing through the tree — fewer tuples
means fewer I/Os and less CPU work.  Without numbers, the optimizer is guessing.
Cardinality estimation turns guessing into arithmetic.

The key insight: **we do not need exact counts, we need relative ordering**.  If filter A
produces 100 rows and filter B produces 10,000, it does not matter that both estimates are
off by 20 % — we still know to apply A first. Trouble starts when errors are large enough
to swap the order of two alternatives, which is what the end of this page is about.

## Equi-Width Histograms

The simplest per-column statistic is an **equi-width histogram**.  Split the column's
value range $[min, max]$ into $B$ equal-width buckets.  For each bucket $i$ covering
$[lo_i, hi_i)$, record a tuple count $c_i$.

Bucket width: $w = (max - min) / B$

Given a value $v$, its bucket index is $\lfloor (v - min) / w \rfloor$.  Lookup is $O(1)$.

For this module we use a degenerate histogram with a single bucket, which reduces to
knowing only $min$, $max$, and the number of distinct values $NDV$.

## Selectivity Formulas

**Equality** ($col = v$): assume values are uniformly distributed across $NDV$ distinct values.

$$sel_{EQ} = \frac{1}{NDV}$$

**Less-than** ($col < v$): fraction of the range below $v$.

$$sel_{LT} = \frac{v - min}{max - min + 1}$$

Where do the $+1$s come from?

> **Derivation (range selectivity for whole numbers):** A whole-number column from $min$ to $max$ can hold $max - min + 1$ different values: 1 to 1000 is 1000 values, not 999. If rows are spread evenly over them, the selectivity of a predicate is the number of values it accepts divided by $max - min + 1$. For $min \le v \le max$, the values below $v$ are $min, \ldots, v - 1$: that is $v - min$ of them. Including $v$ itself adds one, giving the $\leq$ formula. The values above $v$ are $v + 1, \ldots, max$: $max - v$ of them.

**Greater-than** ($col > v$): symmetric.

$$sel_{GT} = \frac{max - v}{max - min + 1}$$

**Inclusive variants** ($\leq$, $\geq$): shift by one unit.

$$sel_{LEQ} = \frac{v - min + 1}{max - min + 1}, \quad sel_{GEQ} = \frac{max - v + 1}{max - min + 1}$$

All results are clamped to $[0, 1]$.

## Cost Model

We use a simplified *cardinality-as-cost* model:

| Node  | Cost formula |
|-------|-------------|
| SCAN  | $num\_tuples$ |
| FILTER | $sel \times cost(child)$ |
| JOIN (nested-loop) | $cost(left) \times cost(right)$ |

The join formula models a naive nested-loop join where every left tuple is paired with
every right tuple.  Real optimizers add I/O cost terms and distinguish hash joins, but the
structure is the same.

**Pitfall:** $cost(left) \times cost(right)$ is the number of *pairs* the join examines, not
the number of rows it outputs. An equality join's output is usually estimated as
$|L| \cdot |R| / \max(NDV_L, NDV_R)$ on the join columns. Using the pair count as the output
cardinality of a join that feeds another join overestimates everything above it.

## Reality Check

The uniform-distribution assumption breaks the moment data is skewed.  A column storing US
state codes is anything but uniform: in a table with one row per US resident, California
(39.5 million people in the 2020 census) has about 68 times as many rows as Wyoming (0.58
million), yet $sel_{EQ} = \frac{1}{NDV}$ gives every state the same 1/50. Range predicates suffer the same way:

![Selectivity of col < v against v for a column holding 1 to 1000 with frequency proportional to 1 over the value. The true curve rises steeply, reaching 0.69 at v = 100. The min/max formula is a straight line from 0 to 1 and gives 0.10 at v = 100. A 10-bucket equi-width histogram follows the true curve closely except inside the first bucket.](/courses/database-implementation/13-selectivity-skew.svg)

Real systems address this with:

- **Denser histograms** (more buckets = better approximation)
- **Most-Common-Values (MCV) lists** — track the top-$k$ values exactly, use the histogram
  for the rest (this is what PostgreSQL does)
- **Multi-column statistics** — correlated columns (city, state) require joint histograms
- **Sampling** — compute the statistics from a random sample rather than the whole table.
  PostgreSQL's `ANALYZE` reads $300 \times$ `default_statistics_target` rows, 30,000 by
  default, however large the table is

Cost estimation is an active research area. Leis et al. ("How Good Are Query Optimizers,
Really?", PVLDB 2015) measured real systems on queries with many joins and found
cardinality estimates that were often wrong by orders of magnitude, with errors growing as
joins were stacked, and found these estimation errors mattered more for plan quality than
the cost model itself.

**Key idea:** Every estimate in this module is a product of independent-looking factors,
so errors multiply rather than add. That is why skew (one factor wrong) and correlation
(two factors wrongly treated as independent) do so much damage in plans with many joins.
