# Theory: Memory Pools and Allocators

## Why Custom Allocators in a Database

The system allocator (`malloc`) is general-purpose: it handles any size, any alignment, any threading pattern. That generality costs work on every call (finding a size class, managing per-thread caches or locks) and can scatter related objects across memory. A database storage engine has a very different allocation profile:

- **Buffer pool frames** are all the same size (4 KB).
- **B+ tree nodes** are all the same size (one page).
- **Tuple descriptors** are small, short-lived, and allocated/freed in bursts during query execution.

**Definition:** A **slab allocator** (also called a pool allocator) reserves one block of memory, divides it into `PoolSize` slots of one fixed size, and hands out and takes back whole slots. Allocation and freeing are O(1), and there is no external fragmentation: any free slot fits any request, so memory is never free but unusable.

---

## Placement New and Explicit Destructors

Normal `new T(args)` allocates memory **and** constructs. Placement new separates the two:

```cpp
void* slot = pool.get_slot();
T* obj = new(slot) T(args);   // construct in-place, no allocation
```

Because you bypassed `new`, you must also bypass `delete`. Call the destructor explicitly before returning the slot to the pool:

```cpp
obj->~T();                     // destruct, no deallocation
pool.return_slot(slot);
```

Placement new is the main situation where you call a destructor by name. Do not also `delete` the object: that would run the destructor a second time and hand pool memory to the general allocator, which never allocated it. Both are undefined behaviour.

---

## Free-List Implementation

Store the next-free pointer **inside** the free slot itself. Since the slot is at least `sizeof(void*)` bytes (enforced by `static_assert`), you can safely reinterpret:

```cpp
// On deallocate:
*reinterpret_cast<void**>(ptr) = free_list_;
free_list_ = ptr;

// On allocate:
void* slot = free_list_;
free_list_ = *reinterpret_cast<void**>(slot);
```

This gives O(1) push and pop with zero extra memory. Here is the lab's pool of eight `int64_t` slots after it allocates slots 0 to 3 and then frees slot 1 and slot 2:

![Eight slots in a row. Slots 0 and 3 hold live objects. The free_list_ pointer leads to slot 2, whose stored next-pointer leads to slot 1, then to slot 4, 5, 6 and 7, and slot 7 stores null.](/courses/database-implementation/03-free-list.svg)

**Key idea:** The free list is a stack threaded through the free slots. Freeing pushes, allocating pops, so the slot freed last is the next one handed out, and it is probably still in cache.

---

## `std::pmr` — Polymorphic Memory Resources

C++17's `<memory_resource>` provides a runtime-polymorphic allocator interface:

```
std::pmr::memory_resource (abstract)
  ├─ std::pmr::monotonic_buffer_resource   (bump allocator, no free)
  ├─ std::pmr::synchronized_pool_resource  (thread-safe pool)
  ├─ std::pmr::unsynchronized_pool_resource
  └─ your PoolResource
```

Any `std::pmr::` container (`vector`, `map`, `string`, …) takes a `memory_resource*` and forwards all allocations through it. This lets you swap allocators at runtime without changing container code — exactly the interface a database query executor needs to route allocations to the right pool per-query.

---

## Alignment

`alignof(T)` is the alignment requirement of type `T`: every object of type `T` must start at an address that is a multiple of it (8 for `double` on x86-64). What happens on a misaligned access depends on the CPU: some architectures trap, while x86-64 and 64-bit ARM handle ordinary misaligned loads in hardware, possibly more slowly, but still require alignment for some atomic and vector instructions. In C++ a misaligned `T*` is undefined behaviour on every platform. `std::aligned_alloc(alignment, size)` and `operator new(size, std::align_val_t{alignment})` guarantee alignment.

For a slab of same-type objects, aligning only the start of the slab is enough. Why?

> **Derivation (every slot is aligned):** Let the slab start at address $b$, a multiple of $a = $ `alignof(T)`, and let $s = $ `sizeof(T)`. Slot $i$ starts at $b + i \cdot s$. C++ requires $s$ to be a multiple of $a$ (otherwise the second element of a `T[2]` array would be misaligned), so $s = k a$ for some whole number $k$. Then $b + i s = b + i k a$ is a sum of multiples of $a$, so it is a multiple of $a$.

**Pitfall:** The free-list pointer is stored at the start of each free slot, so the slot must also be aligned for `void*`. With `int64_t` (alignment 8) and `Block64` (alignment 64) that holds on x86-64. A type with a smaller alignment than a pointer would need the pool aligned to `alignof(void*)` as well.

---

## Database Context

| Allocator type | DB use case |
|----------------|-------------|
| Slab / pool | B+ tree nodes, buffer frames, fixed-size log records |
| Monotonic (arena) | Query execution context: allocate freely, free all at once when the query finishes |
| pmr container | Executor-local `vector<Tuple>` backed by a per-query arena |

PostgreSQL's memory contexts work like arenas: memory allocated while executing a query lives in a context that is reset or deleted in one step when the query (or a smaller unit of work) finishes, so the executor rarely has to free individual objects.
