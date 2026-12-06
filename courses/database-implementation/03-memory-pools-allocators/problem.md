# Memory Pools and Allocators

A storage engine allocates the same few object sizes over and over: page frames, index nodes, small per-tuple records. The general-purpose allocator behind `new` and `malloc` has to handle every size and every thread, so it keeps size-class tables and locks or per-thread caches. When you know every object has the same size, you can do much less work: carve one big block into equal slots once, and hand slots out and take them back with a couple of pointer writes. This module builds that **slab allocator** and then plugs it into a standard container through C++17's `std::pmr` interface.

## Your Task

### 1. `SlabAllocator<T, PoolSize>`

Pre-allocates a pool of exactly `PoolSize` objects of type `T` and manages them via a free-list. No calls to `new`/`delete` after construction.

```cpp
template<typename T, size_t PoolSize>
class SlabAllocator {
public:
    SlabAllocator();         // pre-allocate pool, build free list
    ~SlabAllocator();        // free the pool

    T* allocate();           // pop from free list; return nullptr if exhausted
    void deallocate(T* ptr); // push back onto free list

    size_t available() const; // slots remaining
};
```

Implementation requirements:
- Use `operator new` (or `std::aligned_alloc`) to allocate `PoolSize * sizeof(T)` bytes with alignment `alignof(T)`.
- Use a **free-list of `void*`**: store the next-pointer inside the free slot itself (the slot is large enough because `sizeof(T) >= sizeof(void*)` — you can static_assert this).
- `allocate()` must use **placement new** (`new(ptr) T()`) to construct the object.
- `deallocate(ptr)` must call `ptr->~T()` explicitly, then return the slot to the free list.
- Print `"Allocated @ 0x<hex>"` and `"Deallocated @ 0x<hex>"` for each call.

### 2. `PoolResource` — `std::pmr::memory_resource` wrapper

```cpp
class PoolResource : public std::pmr::memory_resource {
protected:
    void* do_allocate(size_t bytes, size_t alignment) override;
    void  do_deallocate(void* ptr, size_t bytes, size_t alignment) override;
    bool  do_is_equal(const std::pmr::memory_resource& other) const noexcept override;
};
```

Back `PoolResource` with a slab of **64-byte blocks**. A slab of `std::byte` would not work: its slots are 1 byte, too small to hold a free-list pointer, let alone a vector's elements. Define the block type and the pool like this:

```cpp
struct alignas(64) Block64 { char data[64]; };
SlabAllocator<Block64, 16> slab_;
```

`do_allocate(bytes, alignment)` hands out one whole block per call, so it can only serve requests of at most 64 bytes. `bytes` is a run-time argument, so check it with `assert(bytes <= sizeof(Block64))`; a `static_assert` cannot see it. If the slab is empty, throw `std::bad_alloc`: a `memory_resource` must never return `nullptr`. `do_deallocate` returns the block to the slab.

Then use `PoolResource` with a `std::pmr::vector<int>`:

```cpp
PoolResource pool;
std::pmr::vector<int> v{&pool};
v.push_back(1); v.push_back(2); v.push_back(3);
```

## What to Print

The starter's `main` allocates four `int64_t` slots from a `SlabAllocator<int64_t, 8>`, frees slots 1 and 2, allocates two more, frees everything, and then runs the `pmr::vector` demo. With the `Allocated`/`Deallocated` prints inside the allocator, the reference solution prints:

```
Allocated @ 0x<addr0>
Allocated @ 0x<addr1>
Allocated @ 0x<addr2>
Allocated @ 0x<addr3>
Deallocated @ 0x<addr1>
Deallocated @ 0x<addr2>
Allocated @ 0x<addr2>
Allocated @ 0x<addr1>
Addresses reused: yes
Deallocated @ 0x<addr0>
Deallocated @ 0x<addr2>
Deallocated @ 0x<addr1>
Deallocated @ 0x<addr3>
Allocated @ 0x<blockA>
Allocated @ 0x<blockB>
Deallocated @ 0x<blockA>
Allocated @ 0x<blockA>
Deallocated @ 0x<blockB>
pmr::vector values: 1 2 3
Deallocated @ 0x<blockA>
```

The free list is LIFO, so the most recently freed slot (`addr2`) is handed
back first, then `addr1`. The `int64_t` addresses are 8 bytes apart, because the slots are adjacent in one block.

The last six lines come from the 64-byte slab inside `PoolResource`. The vector grows as you push: with libstdc++ its capacity goes 1, 2, 4, so it asks for 4, then 8, then 16 bytes, and frees the old storage after copying the elements across. Each request takes one 64-byte block, which is why the addresses there are 64 (0x40) apart. The final line is the vector's destructor. Another standard library may grow by a different factor and print a different pattern.

Because the printed hex addresses depend on where the OS places the pool, the
output is **not deterministic** and is not auto-graded against a fixed
reference. The key requirement is that the two re-allocated addresses match two
of the first four — demonstrating free-list reuse.

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- No calls to `malloc`/`free`/`new`/`delete` after `SlabAllocator` construction.
- `static_assert(sizeof(T) >= sizeof(void*))` inside `SlabAllocator`.
