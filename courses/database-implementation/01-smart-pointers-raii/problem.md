# Smart Pointers and RAII

A storage engine holds resources that must be given back exactly once: a file descriptor must be closed, a pinned buffer page must be unpinned, a shared frame must be released when its last user is done. Forget one and the server leaks until it falls over; release one twice and you corrupt state that another query is still using. This module builds the three C++ ownership patterns that the rest of the course leans on, so that every later module can release resources by letting objects go out of scope instead of by remembering to call `close` or `Unpin`.

**Definition:** **RAII** (Resource Acquisition Is Initialisation) means a resource is acquired in an object's constructor and released in its destructor. C++ runs the destructor of a local object when its scope ends, whether the block finishes normally, returns early or is left by an exception, so the release cannot be skipped.

## Your Task

Implement three classes that demonstrate the ownership and lifetime patterns used throughout a real database storage engine.

### 1. `FileHandle`

A RAII wrapper around a POSIX file descriptor.

- Constructor: open the file with `open(path, O_RDWR | O_CREAT, 0644)`. Print `"FileHandle opened fd=<n>"`.
- Destructor: close the fd. Print `"FileHandle closed fd=<n>"`.
- Non-copyable, non-movable: exactly one object owns each descriptor, so `close` can only run once.
- Expose `int Fd() const`.

### 2. `Page` and `PageGuard`

```cpp
struct Page {
    int page_id;
    bool is_pinned{true};
    std::array<std::byte, 64> data{};  // trimmed for demo
};
```

A `PageGuard` wraps a `std::unique_ptr<Page, PageDeleter>` where `PageDeleter` is a custom deleter struct. When the deleter fires it must:
1. Set `page->is_pinned = false`.
2. Print `"PageGuard released page <id>"`.

Provide:
- `PageGuard(Page* p)` — takes ownership.
- `Page* Get()` — raw pointer access.
- The guard must be movable but not copyable.

### 3. `Frame`

A reference-counted frame that wraps a `Page*` (non-owning pointer — the buffer pool owns the page array).

```cpp
class Frame {
public:
    explicit Frame(Page* p);
    Page* Get() const;
    long UseCount() const;   // delegates to shared_ptr use_count()
};
```

Print `"Frame destroyed for page <id>"` when the last `Frame` copy goes away. Do this with a custom deleter on the internal `shared_ptr`: the `shared_ptr` calls the deleter when its use count drops to 0, and the deleter receives the `Page*` but does **not** delete it; it just prints.

**Key idea:** `PageGuard` and `Frame` both hold a `Page*` they do not own, and both run code when they let go. The difference is how many holders there are. A `PageGuard` is the only holder, so its release runs when that one object dies. A `Frame` can be copied, so its release waits until the count of copies reaches zero.

## What to Print

The `main` in the starter does this, in order: open the file, make `Frame f1`, copy it into `f2` inside an inner block, let that block end, let `f1`'s block end, then make a `PageGuard` in its own block. Every release in the output below happens at a closing brace:

![Timeline of the lab's main function. The FileHandle lives for the whole program. Frame f1 lives in the first block with use count 1, then 2 while the copy f2 exists, then 1, and its deleter prints when f1's block ends. The PageGuard lives in a second block and unpins at its closing brace. The FileHandle closes last.](/courses/database-implementation/01-raii-lifetimes.svg)

```
FileHandle opened fd=3
Frame ref count: 1
Frame ref count: 2
Frame ref count: 1
Frame destroyed for page 0
PageGuard released page 0
FileHandle closed fd=3
```

(The exact fd number depends on the OS; `3` is typical when no other fds are open. Your output must match structurally — the fd value is acceptable to vary.)

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- No memory leaks (valgrind-clean).
- Use `/tmp/db_raii_test.db` as the file path in `main`.
