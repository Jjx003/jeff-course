# Theory: Move Semantics and Templates

## Value Categories

Every C++ expression has a value category. The ones you care about:

- **lvalue** — names an object that outlives the expression; you can take its address. After `Buffer<int> b(4);`, the expression `b` is an lvalue.
- **prvalue** ("pure rvalue") — a temporary being created. `Buffer<int>(4)` is a prvalue.
- **xvalue** ("expiring value") — an existing object you have marked as safe to steal from. `std::move(b)` is an xvalue.

**Definition:** An **rvalue** is either a prvalue or an xvalue. An rvalue reference parameter `Buffer&&` binds to rvalues only, which is how the compiler picks the move constructor for `Buffer<int>(std::move(b))` and the copy constructor for `Buffer<int>(b)`.

`std::move` is a cast to `T&&`; it does not move anything. The actual resource transfer happens in the **move constructor** or **move assignment operator** you write.

---

## The Move Constructor Pattern

```cpp
Buffer(Buffer&& other) noexcept
    : data_(other.data_), size_(other.size_), cap_(other.cap_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.cap_  = 0;
}
```

Two steps: **steal** the three fields, then **zero** the source. The standard only requires a moved-from object to be in a "valid but unspecified" state, meaning its destructor and assignment still work. This lab pins the state down further: `nullptr` and 0, so `~Buffer` calls `delete[] nullptr`, which does nothing.

The figure on the task page shows the result for the lab's `Buffer<int>(4)`.

`noexcept` matters when a container has a choice. During reallocation, `std::vector` moves its elements through `std::move_if_noexcept`, which picks the copy constructor if the move constructor might throw **and** a copy constructor exists, because a copy leaves the old elements intact if something throws halfway. A copyable type with a throwing move is therefore copied on every growth. `Buffer` has no copy constructor, so `vector<Buffer>` moves it either way; what `noexcept` buys a move-only type is the strong exception guarantee for `push_back`.

**Pitfall:** Writing `noexcept` is a promise, not a check. If a function marked `noexcept` throws, the program calls `std::terminate`. A move that only copies pointers and integers cannot throw, so the promise is safe here.

---

## `std::forward` and Perfect Forwarding

When writing a function template that forwards arguments to another function, use `std::forward<T>(arg)` to preserve the value category:

```cpp
template<typename T>
void emplace(T&& val) {
    new(slot_) T(std::forward<T>(val));  // move if rvalue, copy if lvalue
}
```

Without `std::forward`, `val` is always treated as an lvalue (it has a name), and you always copy — defeating the purpose.

---

## `if constexpr`

Introduced in C++17, `if constexpr` evaluates a constant expression at compile time and discards the untaken branch **entirely** — the discarded branch is not instantiated.

```cpp
template<typename T>
std::string describe(const T& val) {
    if constexpr (std::is_arithmetic_v<T>) {
        return std::to_string(val);   // only compiled for arithmetic T
    } else {
        return "<non-arithmetic>";
    }
}
```

This is cleaner than SFINAE (`std::enable_if`) or explicit template specialisation for straightforward compile-time branching. Use SFINAE when you need to participate in overload resolution; use `if constexpr` when you just need to branch on a type trait inside one function.

---

## Ring Buffers in Database Systems

A ring buffer (circular queue) is the standard data structure for:
- **WAL (Write-Ahead Log) buffers:** log records are appended at the tail; the flusher drains from the head.
- **Network send buffers:** pages serialized for wire transfer.
- **Producer–consumer queues between threads** in a parallel query executor.

`std::array<T, N>` stores its `N` elements inline in the object, with no heap allocation, so a `RingBuffer` declared as a local variable lives entirely on the stack. That needs `N` to be a compile-time constant (e.g., `LOG_BUFFER_PAGES = 256`). Indices modulo `N` give the circular wrap.

Why not track only a head index and a tail index? Try it:

> **Derivation (why two indices are not enough):** A ring of capacity $N$ can hold $0, 1, \ldots, N$ elements: that is $N + 1$ different fill levels. With only `head` and `tail`, the fill level must be computed as $(\texttt{tail} - \texttt{head}) \bmod N$, which takes only $N$ different values. Two fill levels must share a value, and they are 0 and $N$: an empty ring and a full ring both have `tail == head`.
>
> The usual fixes add one bit of information: keep a separate `count`, or waste one slot so the ring is "full" at $N - 1$ elements.

**Key idea:** Every compile-time parameter in this module (`N`, `T`, the `if constexpr` condition) is resolved before the program runs, so the generated code has no size checks or type tests left to perform at run time.

---

## Why Copy-Delete a Buffer?

Copying a large buffer (multiple 4 KB pages) is expensive and almost never what you want. Explicit `= delete` on copy members forces the caller to be intentional: either move (cheap) or explicitly clone via a named `clone()` method. This is the same philosophy as `std::unique_ptr`.
