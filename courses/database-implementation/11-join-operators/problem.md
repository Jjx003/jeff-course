# Join Operators

Most useful queries combine tables: an employee's row holds a department id, and the department's name lives in another table. A **join** pairs rows from two inputs whenever a condition holds, here `employees.id == departments.emp_id`. The simplest way to compute it compares every left row with every right row. The way real databases usually compute an equality join is to put one input in a hash table and look the other input's rows up in it. You will build both as Volcano operators, so each one is just another `AbstractExecutor` whose children are the two scans from module 10.

## Your Task

Implement two join executors that both implement `AbstractExecutor`.

### `NestedLoopJoinExecutor`

```cpp
class NestedLoopJoinExecutor : public AbstractExecutor {
public:
    NestedLoopJoinExecutor(
        AbstractExecutor* left,
        AbstractExecutor* right,
        std::function<bool(const Tuple&, const Tuple&)> join_pred);
    void   Init()  override;
    Tuple* Next()  override;
    void   Close() override;
};
```

Algorithm:
1. On `Init()`: materialise the **left** side into a `std::vector<Tuple>`.
2. On each `Next()`:
   - Advance the right cursor; if exhausted, advance left cursor and reset right.
   - Call `join_pred(left_tuple, right_tuple)` on each pair.
   - Return the first matching pair as a **concatenated tuple** (left columns then right columns).
3. Return `nullptr` when all pairs exhausted.

### `HashJoinExecutor`

```cpp
class HashJoinExecutor : public AbstractExecutor {
public:
    HashJoinExecutor(
        AbstractExecutor* left,
        AbstractExecutor* right,
        std::function<int32_t(const Tuple&)> left_key_fn,
        std::function<int32_t(const Tuple&)> right_key_fn);
    void   Init()  override;
    Tuple* Next()  override;
    void   Close() override;
};
```

Algorithm:
1. On `Init()`: **build phase** — materialise left side; build `std::unordered_map<int32_t, std::vector<Tuple>>`.
2. On each `Next()`: **probe phase** — advance right side, look up `right_key_fn(right_tuple)` in the hash map. If hit, yield matches one at a time as concatenated tuples.
3. Return `nullptr` when probe exhausted.

### Concatenated tuple

For a join result, create a new `Tuple` whose `data_` is the left tuple's bytes followed by the right tuple's bytes.

To print a joined row, split it back into its two halves and read each half with its own schema. Do not build one combined `Schema` from both column lists: each half keeps its variable section right after its own fixed region, so the left tuple's strings sit *between* the two fixed regions.

![The joined row (1, Alice) + (1, Eng) as 26 bytes. The left tuple is 14 bytes: id at bytes 0 to 3, the name offset at 4 to 7, and Alice plus NUL at 8 to 13. The right tuple starts at byte 14: emp_id at 14 to 17, the dept offset at 18 to 21, and Eng plus NUL at 22 to 25. A combined schema would expect emp_id at byte 8, which holds the text Alic.](/courses/database-implementation/11-concat-tuple.svg)

The right half starts at `ls.TupleSize()` plus the bytes of the left variable section: for each VARCHAR column, its offset plus the string length plus 1 for the NUL, taking the largest. For `(1, Alice)` that is $8 + 5 + 1 = 14$.

**Pitfall:** Reading a joined tuple with a combined 4-column schema compiles and runs. It just reads the right `emp_id` from bytes 8 to 11, which hold the characters `Alic`, and prints 1667853377, the little-endian integer they spell, instead of 1.

## What to Print

Use two tables:
- **employees**: `id INT32, name VARCHAR` — rows: `(1, Alice), (2, Bob), (3, Carol)`
- **departments**: `emp_id INT32, dept VARCHAR` — rows: `(1, Eng), (2, Mkt), (2, Sales)`

Join condition: `employees.id == departments.emp_id`.

```
NestedLoopJoin (employees JOIN departments ON id=emp_id):
1 | Alice | 1 | Eng
2 | Bob | 2 | Mkt
2 | Bob | 2 | Sales

HashJoin (employees JOIN departments ON id=emp_id):
1 | Alice | 1 | Eng
2 | Bob | 2 | Mkt
2 | Bob | 2 | Sales
```

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- Include the full Tuple/Schema/Value/TableHeap/SeqScanExecutor stack from module 10.
- Hash join result rows may appear in a different order than NLJ — that is acceptable.

**Key idea:** Both operators produce the same set of rows; they differ in how many pairs they examine. The nested-loop join checks all $3 \times 3 = 9$ pairs. The hash join inserts the 3 employees into a table and then does one lookup per department, 6 operations in total. The gap grows with size: at a million rows per side it is $10^{12}$ against $2 \times 10^6$.
