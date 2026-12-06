# Theory: Buffer Pool Manager

## Architecture

The buffer pool sits between the disk manager and every other component:

```
Query Executor
      │ FetchPage / UnpinPage
      ▼
BufferPoolManager
  ┌─────────────────────────┐
  │  Frame 0: page 7, pin=2 │
  │  Frame 1: page 3, pin=0 │
  │  Frame 2: page 12, pin=1│
  └─────────────────────────┘
      │ ReadPage / WritePage
      ▼
  DiskManager  →  file.db
```

The buffer pool's job: keep hot pages in memory, evict cold pages when the pool is full, ensure dirty pages are written back before their frame is reused.

---

## Pin Count

A **pin count** tracks how many threads or operators are currently using a frame. A frame with `pin_count > 0` cannot be evicted — it would corrupt any ongoing read or write.

Protocol:
1. `FetchPage(id)` → increments `pin_count`. Returns a raw pointer to the frame. The caller **must** call `UnpinPage` when done.
2. `UnpinPage(id, dirty)` → decrements `pin_count`. If `dirty=true`, sets `is_dirty`. When `pin_count` drops to 0, the frame is eviction-eligible.

This is analogous to reference counting, but manual — the caller, not the runtime, decides when it is done with a page. Database engines prefer manual control because a single page can be pinned/unpinned multiple times within a query with predictable scoping.

---

## Dirty Bits

A page is **dirty** if its in-memory content differs from what is on disk. Before evicting a dirty frame, the buffer pool must `WritePage` it to disk. Evicting without flushing is data loss.

The `UnpinPage(id, dirty=true)` call is how a modifying operator signals that it changed the page — the buffer pool records the dirty flag and will flush when evicting.

---

## LRU Eviction

**Least Recently Used (LRU)**: evict the frame that was least recently accessed. Implementation:

- Maintain a doubly-linked list of **eviction-eligible** frames (pin_count == 0).
- When a frame's pin count drops to 0: push it on the front. When it is pinned again: remove it (O(1) with `std::list::erase` + an iterator map).
- On evict: take from back.

**Pitfall:** Plain LRU suffers from **sequential flooding**. A scan of a table larger than the pool touches every page exactly once, and each of those pages becomes the most recently used. With a pool of 1000 frames, a scan of 1000 pages pushes every hot page out, even though none of the scanned pages will be read again.

Real systems guard against this in different ways:

- **LRU-K** (O'Neil, O'Neil and Weikum, SIGMOD 1993) remembers the time of each page's last `K` accesses and evicts the page whose `K`-th most recent access is oldest. A page touched once by a scan has no second access, so it goes first. Plain LRU is the case `K = 1`.
- **PostgreSQL** uses a clock sweep: each buffer has a small usage count (capped at 5) that is incremented on access and decremented as the clock hand passes, and a buffer is evicted when the hand finds it unpinned at 0. Large sequential scans, `VACUUM` and bulk writes use a small private ring of buffers, so they cannot flood the shared pool.
- **MySQL InnoDB** uses LRU with midpoint insertion: a newly read page enters at the head of an "old" sublist (by default the last 37%, about 3/8, of the list) and moves to the "new" part only if it is accessed again.

For this exercise, plain LRU is sufficient.

---

## Page Table

The **page table** is a hash map from `page_id_t` to `frame_id_t`. It answers the question "is page X currently in memory, and if so which frame?" in O(1).

Not to be confused with the OS virtual memory page table — the database page table is entirely in user space.

---

## NewPage vs. FetchPage

`NewPage` allocates a new page on disk (via `DiskManager::AllocatePage`) and gives it a frame without reading anything: the frame is zero-filled, which is exactly what the freshly extended file contains, so in this lab it starts **clean** (`is_dirty = false`). Some engines mark a new page dirty instead so that it is written out at least once. `FetchPage` loads an **existing** page from disk into a frame.

**Pitfall:** Because a new page starts clean, a caller that writes into it must unpin it with `is_dirty = true`. Otherwise the frame can be evicted without a write, and the page silently reverts to zeros.

---

## Why Not Just Use `mmap`?

`mmap` lets the OS manage page eviction. This is simpler but gives up:
1. **Eviction control**: the OS chooses which pages to drop without knowing that one page is an index root and another was read once by a scan.
2. **Write ordering**: the OS may write a modified page back to the file at any moment, including before the log record describing the change is durable, which breaks write-ahead logging. The DB cannot stop it.
3. **Stalls and errors**: touching a page that is not in memory is a page fault. The thread blocks inside the kernel where the DB cannot schedule other work, and an I/O error arrives as a signal rather than an error code.

Crotty, Leis and Pavlo (CIDR 2022, "Are You Sure You Want to Use MMAP in Your Database Management System?") work through these problems and measure the throughput cost. SQLite can use memory-mapped I/O for reads if you enable it with `PRAGMA mmap_size`, which is off by default. PostgreSQL, MySQL InnoDB and RocksDB manage their own caches.

**Key idea:** A buffer pool is worth the code because the database knows things the OS does not: which pages are pinned, which ones a scan will never revisit, and which log records must reach disk before a page may.
