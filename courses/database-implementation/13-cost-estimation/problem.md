# Statistics and Cost Estimation

Module 12's rewrite rule was always safe to apply. Most optimiser decisions are not like that: whether to join A with B first or B with C, or which side of a hash join to build, depends on how many rows each step will produce, and the optimiser has to decide before running anything. It does so from **statistics**, a few numbers per table and column gathered ahead of time, and a **cost model** that turns those numbers into an estimate per plan. This module builds the simplest version of both.

**Definition:** The **selectivity** of a predicate is the fraction of a table's rows that satisfy it, a number between 0 and 1. The **cardinality** of a plan node is the number of rows it outputs; a filter's output cardinality is its selectivity times its input cardinality. **NDV** is the number of distinct values in a column.

## Your Task

Build a statistics layer and cost model that the optimizer uses to reason about query plans.

### 1. Column and Table Statistics

```cpp
struct ColumnStats {
    int64_t min_val;
    int64_t max_val;
    size_t  num_distinct;
};

struct TableStats {
    size_t num_tuples;
    std::unordered_map<std::string, ColumnStats> columns;
};
```

### 2. Predicate Operator Enum

```cpp
enum class Op { EQ, LT, GT, LEQ, GEQ };
```

### 3. `Selectivity`

```cpp
double Selectivity(const TableStats& stats, const std::string& col, Op op, int64_t val);
```

Return the estimated fraction of tuples satisfying the predicate.  Use these formulas
(all results clamped to `[0.0, 1.0]`):

| Op  | Formula |
|-----|---------|
| EQ  | `1.0 / num_distinct` |
| LT  | `(val - min_val) / (max_val - min_val + 1.0)` |
| GT  | `(max_val - val) / (max_val - min_val + 1.0)` |
| LEQ | `(val - min_val + 1.0) / (max_val - min_val + 1.0)` |
| GEQ | `(max_val - val + 1.0) / (max_val - min_val + 1.0)` |

These formulas assume the column holds whole numbers spread evenly over `min_val` to `max_val`; the theory page derives them.

Edge cases:
- If `num_distinct == 0` for EQ, return `0.0`.
- If the column is not found in `stats.columns`, return `1.0` (assume no filtering).

### 4. Plan Node

```cpp
enum class NodeType { SCAN, FILTER, JOIN };

struct PlanNode {
    NodeType    type;
    std::string table_name;   // SCAN only
    std::string filter_col;   // FILTER only
    Op          filter_op;    // FILTER only
    int64_t     filter_val;   // FILTER only
    std::vector<PlanNode*> children; // 1 child for FILTER, 2 for JOIN
};
```

### 5. `EstimateCost`

```cpp
double EstimateCost(const PlanNode* node,
                    const std::map<std::string, TableStats>& all_stats);
```

| Node type | Cost |
|-----------|------|
| SCAN      | `stats[table_name].num_tuples` |
| FILTER    | `Selectivity(...) * EstimateCost(child)` |
| JOIN      | `EstimateCost(left) * EstimateCost(right)` |

### 6. Demo `main()`

Build the following scenario and print:

```
Table 'orders': 10000 tuples
Selectivity(amount > 500): 0.50
Selectivity(status == 1): 0.10
Plan cost (scan orders): 10000.00
Plan cost (filter amount>500): 5000.00
Plan cost (join orders x customers): 500000.00
```

**Setup** (already written in the starter's `main`):
- Table `orders`: 10 000 tuples; column `amount` with min=1, max=1000, NDV=1000;
  column `status` with min=1, max=10, NDV=10.
- Table `customers`: 100 tuples (no per-column stats needed for the demo).

**Plans to cost:**
1. SCAN over `orders`
2. FILTER `amount > 500` over SCAN `orders`
3. JOIN of (FILTER `amount > 500` over SCAN `orders`) × (SCAN `customers`)

> **Derivation (the expected numbers):** `amount > 500` on 1 to 1000: $\frac{1000 - 500}{1000 - 1 + 1} = \frac{500}{1000} = 0.50$, and indeed the values 501 to 1000 are 500 of the 1000. `status == 1` with 10 distinct values: $\frac{1}{10} = 0.10$. The scan costs 10000. The filter costs $0.5 \times 10000 = 5000$. The join costs $5000 \times 100 = 500000$.

**Key idea:** The cost of a plan is computed bottom-up from the leaves, and every node's estimate inherits the errors of the estimates below it. A selectivity that is off by a factor of 2 makes every join above it off by at least a factor of 2 too.

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- Use only the C++ standard library.
- No memory leaks: clean up all `PlanNode*` after use.
