# Theory: Tuple and Schema

## Why a Typed Schema?

A database table stores heterogeneous data — integers, floats, strings — in a uniform byte sequence. The schema is the **blueprint** that tells the executor how to interpret those bytes. Without a schema, a sequence of bytes is meaningless. With a schema, the executor knows: "bytes 0–3 are a 4-byte little-endian int; bytes 4–11 are a double; bytes 12–15 are a 4-byte offset that says where the string starts in the variable section beginning at byte 16."

---

## Fixed-Size vs. Variable-Length Fields

**Fixed-size fields** (INT32, INT64, FLOAT64): stored at a known offset. `GetValue` for column $i$ is a single `memcpy` at `offset_i`. No scanning required.

**Variable-length fields** (VARCHAR): the fixed-size region stores a compact representation (length prefix + offset into a variable section, or an inline buffer). The actual string may be in:
- An inline buffer in the tuple (simple, but wastes space for short strings).
- Out of line, with only a pointer kept in the tuple. PostgreSQL's `TOAST` does this for large values (by default once a row would exceed about 2 KB): they are compressed and/or moved to a separate TOAST table.

For this module, VARCHAR is simplified: fixed region holds a `uint32_t` offset into a variable section appended to the tuple's byte array.

---

## `std::variant` for Union Types

`std::variant<T1, T2, ...>` is a type-safe tagged union. Unlike C `union`, it knows which alternative is active and calls the correct destructor:

```cpp
std::variant<int32_t, double, std::string> v = std::string("hello");
std::get<std::string>(v);          // "hello"
std::get_if<int32_t>(&v);          // nullptr — wrong type
std::holds_alternative<std::string>(v);  // true
```

`std::visit` applies a callable to the active alternative — useful for `ToString()`:

```cpp
std::string ToString() const {
    return std::visit([](auto&& val) -> std::string {
        using T = std::decay_t<decltype(val)>;
        if constexpr (std::is_same_v<T, std::string>) return val;
        else return std::to_string(val);
    }, data_);
}
```

---

## Offset-Based Layout

Given a schema with columns of sizes $s_0, s_1, \dots, s_{n-1}$, the offset of column $i$ is:

$$\text{offset}_i = \sum_{j=0}^{i-1} s_j$$

The total fixed-size region is $\sum_j s_j$. For the demo schema that is $4 + 8 + 4 = 16$.

This is **not** the layout a C++ compiler would give the equivalent `struct { int32_t id; double score; uint32_t name; }`. The compiler aligns `score` to 8 bytes, so it inserts 4 bytes of padding after `id`, puts `score` at 8 and `name` at 16, and pads the end to 24. The lab's layout is packed: no padding, smaller rows, but fields can be misaligned.

**Key idea:** Because offsets come from the schema at run time, the same `GetValue` code reads any table. The price is that the compiler cannot see the field types, so every read is a `memcpy` from a computed offset rather than a struct member access.

---

## Why Not Use `std::any`?

`std::any` can hold a value of any copyable type, and you only find out what is inside by asking for one specific type at run time with `std::any_cast`. `std::variant` is:
- Allocation-free: its storage lives inside the variant, sized for the largest alternative. `std::any` keeps only small values inline and may allocate on the heap for larger ones.
- Checked where it can be: `std::get<T>` with a `T` that is not one of the alternatives fails to compile; with the wrong *active* alternative it throws `std::bad_variant_access` at run time. A `std::visit` visitor must accept every alternative, or the code does not compile.
- Inspectable: `std::variant_size_v` and `std::variant_alternative_t` enable compile-time reflection.

For a system with a fixed, known set of SQL types, `std::variant` is the right tool.

---

## Database Context

The `Value` and `Tuple` classes you implement here are used by every operator:
- `SeqScanExecutor` calls `GetValue` on each tuple to evaluate a predicate.
- `HashJoinExecutor` calls `GetValue` to extract join keys.
- `ProjectExecutor` calls `GetValue` on selected columns and assembles a new tuple.

Getting the layout right now prevents subtle offset bugs in every downstream module.
