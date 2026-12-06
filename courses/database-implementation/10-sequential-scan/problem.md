# Sequential Scan Executor

You now have typed tuples (module 9). The next question is how a query turns a table of them into an answer. A query plan is a tree of small operators: scan a table, filter rows, join two inputs, keep some columns. The **executor** is the code that runs that tree. This module builds the interface every operator shares and the simplest operator of all, a scan that returns every row of a table, optionally skipping rows that fail a condition.

**Definition:** In the **Volcano** or **iterator** model, every operator has the same three methods, `Init()`, `Next()` and `Close()`. Each call to `Next()` returns one row, or `nullptr` when the operator has no more. A parent operator gets its input by calling `Next()` on its children.

## Your Task

Implement the Volcano (iterator) execution model: `AbstractExecutor`, a `TableHeap` that holds the table's tuples, and `SeqScanExecutor`.

### `AbstractExecutor`

```cpp
class AbstractExecutor {
public:
    virtual ~AbstractExecutor() = default;
    virtual void   Init()  = 0;
    virtual Tuple* Next()  = 0;   // returns nullptr when exhausted
    virtual void   Close() = 0;
};
```

### `TableHeap`

A heap file: a linked list of pages, each formatted as a slotted page. Uses the buffer pool to access pages.

```cpp
class TableHeap {
public:
    TableHeap(BufferPoolManager* bpm, const Schema& schema);

    // Append a tuple to the last page (or allocate new page if full).
    // Returns {page_id, slot_id}.
    std::pair<page_id_t, int> InsertTuple(const Tuple& tuple);

    // Iterator over all non-deleted tuples.
    struct Iterator {
        bool operator!=(const Iterator& o) const;
        Iterator& operator++();
        Tuple operator*() const;
    };
    Iterator Begin() const;
    Iterator End()   const;
};
```

For this module, simplify `TableHeap` to keep all tuples in a `std::vector<Tuple>` (no actual page I/O for tuples — that integration is left as an extension). Focus the complexity on the executor model.

### `SeqScanExecutor`

```cpp
using Predicate = std::function<bool(const Tuple&, const Schema&)>;

class SeqScanExecutor : public AbstractExecutor {
public:
    SeqScanExecutor(TableHeap* table, const Schema& schema,
                    Predicate pred = nullptr);

    void   Init()  override;
    Tuple* Next()  override;
    void   Close() override;
};
```

`Init()` resets the iterator to the beginning. `Next()` advances past tuples that fail the predicate. Returns `nullptr` at end.

**Key idea:** `Next()` does just enough work to produce one row and then returns. Nothing is computed ahead of time and no intermediate table is built: for the `id > 2` scan, the first call quietly skips rows 1 and 2 and returns row 3, and the next call picks up at row 4.

## What to Print

```
All tuples:
1 | 10.000000 | Alice
2 | 20.000000 | Bob
3 | 30.000000 | Carol
4 | 40.000000 | Dave
5 | 50.000000 | Eve

Tuples with id > 2:
3 | 30.000000 | Carol
4 | 40.000000 | Dave
5 | 50.000000 | Eve
```

Schema: `id INT32, score FLOAT64, name VARCHAR`. Insert 5 tuples as above.

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- Include the `Schema`, `Value`, `Tuple` implementations from module 09.
- The `TableHeap` in the solution may use `std::vector<Tuple>` internally for simplicity.
- The predicate receives the tuple and schema; access `id` via `t.GetValue(schema, 0).AsInt32()`.
