# Theory: Smart Pointers and RAII

## Why Ownership Matters in a Database

A database process juggles thousands of live objects — open file descriptors, pinned buffer frames, active transactions, index nodes — and must release every one of them exactly once, even when a query aborts mid-execution. Ownership bugs (double-free, leak, use-after-free) corrupt the on-disk format or crash the server under load. C++ gives you a zero-overhead way to make ownership explicit and automatic: **RAII**.

---

## RAII (Resource Acquisition Is Initialisation)

The invariant: a resource is acquired in a constructor and released in the corresponding destructor. Because C++ runs the destructors of local objects on scope exit, including when an exception unwinds the stack, the release cannot be forgotten on any path out of the block.

```cpp
FileHandle fh("/tmp/test.db");   // fd opened
{
    doWork(fh);
    // ... exception thrown here ...
}
// fh destructor runs regardless → fd closed
```

**Pitfall:** One exception: if an exception is never caught, the program calls `std::terminate`, and whether the stack is unwound first is implementation-defined. RAII guarantees release on every path your program survives, not on a crash.

**Definition:** The **Rule of Five** says that a class managing a resource should explicitly define or delete all five special members: destructor, copy constructor, copy assignment, move constructor and move assignment. If you write only the destructor, the compiler still generates a copy constructor that copies the handle (an `int fd_`, say) without duplicating the resource, so two objects will each close the same descriptor.

---

## `unique_ptr` with Custom Deleters

`std::unique_ptr<T, D>` accepts a second template parameter `D` for the deleter. This is how a `PageGuard` can "unpin" a page instead of `delete`-ing it:

```cpp
struct PageDeleter {
    void operator()(Page* p) const {
        p->is_pinned = false;
        // notify buffer pool, etc.
    }
};
using PageGuard = std::unique_ptr<Page, PageDeleter>;
```

The deleter is stored inside the `unique_ptr` itself, and a stateless struct takes no extra space (libstdc++ and libc++ use the empty-base optimisation), so the guard is the size of one raw pointer and needs no heap allocation.

CMU's BusTub teaching database has the same idea in its page guards (`ReadPageGuard`, `WritePageGuard`), but writes them as hand-made move-only classes rather than as a `unique_ptr` alias: the guard's destructor and its `Drop()` method unpin the page and release its latch. Either way the unpin runs at a closing brace.

---

## `shared_ptr` and Reference Counting

`std::shared_ptr<T>` maintains an atomic reference count in a control block allocated on the heap. Every copy increments the count; every destruction decrements it. When the count reaches zero the deleter fires.

- **Overhead:** two words per `shared_ptr` (object pointer + control-block pointer), a heap-allocated control block, and an atomic increment or decrement on every copy and destruction. `make_shared` puts the object and its control block in one allocation; a `shared_ptr` built from an existing pointer with a custom deleter, like `Frame`'s, allocates the control block separately.
- **Use in DBs:** buffer frames that are shared across multiple operators in the same query. The frame stays pinned as long as any executor holds a `shared_ptr` to it.
- **Cycle hazard:** `shared_ptr` cycles leak. Break cycles with `std::weak_ptr` — a non-owning observer that can be promoted to `shared_ptr` if the object is still alive.

---

## Database Context

| Resource | Typical wrapper | Why not raw pointer |
|----------|----------------|---------------------|
| File descriptor | `FileHandle` (RAII) | `close` must always run |
| Buffer frame | `PageGuard` (`unique_ptr` + deleter) | Unpin must run on scope exit |
| Shared frame | `Frame` (`shared_ptr`) | Multiple operators read same frame |
| Transaction | `Transaction` (RAII) | Abort must run on exception |

Every layer of the storage engine you build in this course will rely on one of these three patterns. Getting them right here means you won't debug lifetime bugs later.

**Key idea:** Pick the wrapper by asking how many objects may hold the resource at once. Exactly one and never handed off: a non-movable RAII class (`FileHandle`). Exactly one but transferable: a move-only guard (`PageGuard`). Several at once: a reference count (`Frame`), paid for with a control block and atomic updates.
