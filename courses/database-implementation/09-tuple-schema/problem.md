# Tuple and Schema

The storage layers you have built so far move bytes: a page is 4096 of them, a slot points at a run of them. A query needs typed values: `score > 3.0` must compare a `double`, not eight bytes. This module adds the layer in between. A **schema** lists a table's columns and their types, and from it you can compute where each column sits inside a row's bytes. A **tuple** is one row stored in that layout, and a **value** is one typed field pulled out of it.

## Your Task

Implement the type system and tuple representation used by every operator in the query executor.

### `TypeId`

```cpp
enum class TypeId { INT32, INT64, FLOAT64, VARCHAR };
```

### `Column`

```cpp
struct Column {
    std::string name;
    TypeId      type;
    size_t      offset;   // byte offset within the tuple's fixed-size region
    size_t      size;     // size in bytes in the fixed region: 4, 8, 8, or 4 for VARCHAR's offset
};
```

### `Schema`

```cpp
class Schema {
public:
    Schema(std::initializer_list<std::pair<std::string, TypeId>> cols);
    const Column& GetColumn(size_t idx) const;
    size_t        NumColumns() const;
    size_t        TupleSize() const;   // fixed-size region (excluding varchar data)
};
```

Column offsets are computed sequentially:
- `INT32`: 4 bytes
- `INT64`: 8 bytes
- `FLOAT64`: 8 bytes
- `VARCHAR`: 4 bytes for a `uint32_t` offset; the string itself is stored after the fixed region (see below), so it does not count towards `TupleSize()`

### `Value`

```cpp
class Value {
public:
    explicit Value(int32_t v);
    explicit Value(int64_t v);
    explicit Value(double v);
    explicit Value(std::string v);

    TypeId      Type() const;
    std::string ToString() const;

    // Typed accessors
    int32_t     AsInt32()   const;
    int64_t     AsInt64()   const;
    double      AsFloat64() const;
    std::string AsVarchar() const;
};
```

### `Tuple`

```cpp
class Tuple {
public:
    // Construct from a list of Values according to a Schema
    Tuple(const Schema& schema, std::initializer_list<Value> values);

    // Extract typed Value for column idx
    Value GetValue(const Schema& schema, size_t col_idx) const;

    const std::vector<std::byte>& Data() const;
};
```

For simplicity, store VARCHAR strings directly as a null-terminated sequence of bytes in a variable-length section appended after the fixed region. The fixed-region `uint32_t` for VARCHAR holds the offset into this variable-length section, counted from the start of that section.

> **Derivation (the 16 in the expected output):** The demo schema is `id INT32, score FLOAT64, name VARCHAR`, with fixed sizes 4, 8 and 4. Each column starts where the previous ones end: `id` at 0, `score` at $0 + 4 = 4$, `name` at $4 + 8 = 12$. The fixed region ends at $12 + 4 = 16$, so `TupleSize()` is 16. The row then appends `Alice` plus a NUL byte, 6 more bytes, for 22 in total.

Here are those 22 bytes:

![The 22 bytes of the tuple (42, 3.14, "Alice"). Bytes 0 to 3 hold the INT32 42 as 2a 00 00 00. Bytes 4 to 11 hold the FLOAT64 3.14 as 1f 85 eb 51 b8 1e 09 40. Bytes 12 to 15 hold the VARCHAR's offset, 0. That ends the 16-byte fixed region. Bytes 16 to 21 are the variable section: A, l, i, c, e and a NUL byte. An arrow from the offset field points at byte 16.](/courses/database-implementation/09-tuple-bytes.svg)

**Pitfall:** The `double` sits at byte 4, which is not a multiple of 8. Reading it with `*reinterpret_cast<const double*>(data + 4)` is undefined behaviour (misaligned, and a strict-aliasing violation). Copy it out with `std::memcpy(&x, data + 4, 8)`, which is always correct and compiles to a single load on x86-64.

## What to Print

```
Schema: id INT32, score FLOAT64, name VARCHAR
Tuple size (fixed): 16
id=42
score=3.140000
name=Alice
Row: 42 | 3.140000 | Alice
```

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- Use `std::variant<int32_t, int64_t, double, std::string>` for `Value`'s storage.
- `ToString()` on INT32/INT64 uses `std::to_string`; on FLOAT64 uses `std::to_string` (6 decimal places default); on VARCHAR returns the string directly.
