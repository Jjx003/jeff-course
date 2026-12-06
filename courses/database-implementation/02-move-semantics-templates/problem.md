# Move Semantics and Templates

A database moves large buffers around constantly: a page image read from disk is handed to the buffer pool, a batch of tuples is handed from one operator to the next. Copying 4 KB every time would waste memory bandwidth, and copying a buffer that owns heap memory without care leads to two owners and a double free. C++11 move semantics let you hand over ownership of the heap block by copying three words instead of the whole block. This module also covers two compile-time tools you will use for fixed-size structures: class templates with a size parameter and `if constexpr`.

## Your Task

### 1. `Buffer<T>`

A heap-owning buffer — copy-deleted, move-only.

```cpp
template<typename T>
class Buffer {
public:
    Buffer(size_t size);               // allocate size * sizeof(T) bytes
    ~Buffer();                          // free allocation

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept;           // steal data_/size_/cap_; zero out source
    Buffer& operator=(Buffer&& other) noexcept;

    T*     Data() const { return data_; }
    size_t Size() const { return size_; }

private:
    T*     data_{nullptr};
    size_t size_{0};
    size_t cap_{0};
};
```

Here `data_` points at the heap block, `size_` is the number of elements in use and `cap_` is the number allocated.

Requirements:
- After a move, the source's `Data()` must return `nullptr` and `Size()` must return `0`.
- Print `"Buffer moved: source size=0"` at the end of each move constructor/assignment (after zeroing the source).

**Key idea:** A move copies the three words that describe the heap block, then resets the source so its destructor has nothing to free. The block itself never moves.

![Before and after the move constructor. Before, src holds a pointer to a heap block of 4 ints, size 4 and capacity 4. After, dst holds the same pointer, size and capacity, and src holds nullptr, 0 and 0. The heap block is the same one in both pictures.](/courses/database-implementation/02-move-steal.svg)

### 2. `RingBuffer<T, N>`

Fixed-capacity circular queue backed by a `std::array<T, N>`, where `N` is a template parameter, so the capacity is fixed at compile time.

```cpp
template<typename T, size_t N>
class RingBuffer {
public:
    bool push(const T& val);   // false if full
    bool pop(T& out);          // false if empty
    bool empty() const;
    bool full()  const;
    size_t size() const;
};
```

### 3. `to_string` via `if constexpr`

Add a free function template:

```cpp
template<typename T>
std::string to_string_if_arithmetic(const T& val);
```

- If `T` satisfies `std::is_arithmetic_v<T>`, return `std::to_string(val)`.
- Otherwise, return `"<non-arithmetic>"`.
- Use `if constexpr`, not SFINAE or specialisation.

## What to Print

```
Buffer<int> size=4
Buffer moved: source size=0
After move: src.Size()=0 dst.Size()=4

RingBuffer push: 10 20 30
RingBuffer pop: 10
RingBuffer size: 2

to_string(42): 42
to_string(3.14): 3.140000
to_string(string): <non-arithmetic>
```

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- `Buffer` must pass a move-safety check: verifying the moved-from object has `nullptr`/0.
