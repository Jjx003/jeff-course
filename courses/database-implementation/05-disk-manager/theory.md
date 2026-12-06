# Theory: Disk Manager

## The Storage Hierarchy and I/O Cost

Modern hardware has a storage hierarchy where each level differs by orders of magnitude in latency. The figures below are rough orders of magnitude for one random access and for sequential throughput; real devices vary by a factor of several either way:

| Level | Latency | Bandwidth |
|-------|---------|-----------|
| L1 cache | ~1 ns | — |
| DRAM | ~100 ns | tens of GB/s |
| NVMe SSD | ~10–100 µs | several GB/s |
| SATA SSD | ~100 µs | ~550 MB/s (SATA III limit) |
| HDD | ~10 ms (seek + rotation) | ~200 MB/s |

A single random HDD read is 10 million ns — 10 million times slower than an L1 cache hit. This asymmetry is why databases read and write in pages (4–16 KB), not bytes: the cost of initiating a disk I/O is amortised across the entire page.

---

## Page-Aligned I/O

Page `id` lives at byte offset $\text{id} \times \text{PAGE\_SIZE}$ in the file. Because `PAGE_SIZE` is a power of two and the OS block size is also a power of two (typically 4096 bytes), each page aligns exactly to a filesystem block, so writing one page never rewrites half of a neighbouring block. Aligned pages also make two other designs possible:

- **Direct I/O** (`O_DIRECT` on Linux): bypass the OS page cache and transfer straight between the device and your buffer. Databases that keep their own cache (the buffer pool of module 6) use it to avoid caching every page twice. It requires the file offset, the length and the memory buffer to be aligned to the device's logical block size, which page-sized, page-aligned I/O satisfies if the buffer is allocated aligned.
- **`mmap`** as an alternative: map the file into virtual memory and let the OS manage pages. It is simpler, but the database gives up control over when pages are evicted and written back. Crotty, Leis and Pavlo (CIDR 2022) measured these costs and argue that `mmap` is a poor substitute for a buffer pool.

**Pitfall:** `O_DIRECT` is not part of POSIX and the lab does not use it. If you try it, a buffer from `std::array` on the stack is generally not aligned to 4096 bytes, and the read or write fails with `EINVAL`.

---

## `pread` / `pwrite` vs `read` / `write`

`read(fd, buf, n)` reads `n` bytes starting at the **current file offset** and advances it. This is stateful: concurrent reads from multiple threads clobber each other's offset.

`pread(fd, buf, n, offset)` reads `n` bytes at the specified `offset` without modifying the file offset. It is atomic with respect to position — multiple threads can safely call `pread` on the same fd concurrently. This is the correct primitive for a multi-threaded buffer pool where several threads fetch pages simultaneously.

---

## Why Not `std::fstream`?

`std::fstream` puts its own buffer between your code and the operating system. For a page store that layer:
1. Adds an extra copy through the stream buffer.
2. Has no positional read or write: every access is a seek followed by a read or write on one shared stream position.
3. Gives no standard way to reach the underlying file descriptor, so you cannot open it with `O_DIRECT` or call `fsync` on it.

On POSIX systems, production storage engines such as PostgreSQL, RocksDB, LevelDB and WiredTiger call the operating system's file API directly instead.

---

## `fsync` and Durability

`pwrite` delivers data to the OS page cache, not necessarily to disk. A crash before the OS flushes the cache loses the write. `fsync(fd)` forces all dirty pages for `fd` to durable storage. In a crash-safe database:

- The WAL (Write-Ahead Log) calls `fsync` after each log flush.
- `fsync` on the data file is called during checkpoints.

For this module you do not need `fsync` — durability is not required. In a real engine, every data page written since the last checkpoint must have been `fsync`ed before the checkpoint counts as complete, because the log records older than the checkpoint are then thrown away.

**Key idea:** A successful `pwrite` means the operating system has the bytes, not that the disk does. Durability is a separate step (`fsync`), and a database decides when to pay for it.

---

## `ftruncate` for Pre-allocation

`ftruncate(fd, new_size)` extends or truncates a file to exactly `new_size` bytes. On Linux filesystems that support it (ext4 and XFS do), extending creates a "sparse file" — the new bytes read as zero without consuming disk blocks until written. This is how `AllocatePage` extends the file cheaply: no actual disk write until `WritePage` fills the page.
