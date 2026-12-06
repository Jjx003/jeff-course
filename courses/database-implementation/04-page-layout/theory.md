# Theory: Page Layout — Slotted Pages

## Why Pages?

The fundamental unit of I/O in a database is the **page** (typically 4–16 KB). Reading or writing anything smaller than a page is wasteful because the OS and disk hardware operate at block granularity anyway. Every table row, index key, and overflow chunk is stored in a page, identified by a `(file_id, page_id)` pair.

---

## Slotted-Page Layout

A slotted page stores variable-length tuples behind a fixed-size directory, so a tuple can be found by number and can later move within the page without changing its number. Here is the lab's page after three inserts and one delete:

![A 4096-byte page drawn as one strip. Bytes 0 to 3 are the header, bytes 4 to 15 are three slots, bytes 16 to 4082 are free space, and the tuples DB, World! and Hello sit at bytes 4083, 4085 and 4091 at the end of the page. Slot 0 holds (4091, 5) and points at Hello, slot 2 holds (4083, 2) and points at DB, and slot 1 holds (4085, 0), a tombstone whose World! bytes are still in place. The slot array grows toward higher offsets and the tuples grow toward lower offsets.](/courses/database-implementation/04-slotted-page.svg)

Key properties:
- Slots are fixed-size (4 bytes each), so slot `i` is at `offset 4 + 4*i`.
- Tuple data is packed backward from the **end of the page**, so `free_space_offset` decreases with each insert.
- The two regions grow toward each other; insertion fails when they would collide.

### Why grow from both ends?

Fixed-size slot entries at the front allow O(1) lookup by `slot_id` without scanning. Because both regions grow into one shared gap, the page never has to decide in advance how many slots it will need: a page of many tiny tuples and a page of a few large ones can both use every byte.

**Key idea:** The slot is a level of indirection. Everything outside the page refers to a tuple as (page, slot); only the slot knows the byte offset. That is what lets the page move tuples around (to compact it) without telling anyone.

---

## Internal vs. External Fragmentation

**Definition:** **Internal fragmentation** is wasted space inside allocated regions (e.g., padding). In this lab tuples are packed back to back, so there is none.

**Definition:** **External fragmentation** is free space scattered in pieces that are each too small to use. Slotted pages accumulate it as tuples are deleted: the bytes of a deleted tuple become a hole between live tuples, which `FreeSpace()` does not count. Reclaiming it requires **page compaction**: slide all live tuples to the end, rewrite their slot offsets, and reset `free_space_offset`. PostgreSQL compacts heap pages during `VACUUM` and when it prunes dead row versions from a page.

**Pitfall:** After the lab deletes `World!`, its 6 bytes at 4085 to 4090 are dead but unusable until compaction, and slot 1's 4 bytes are not reclaimed either. The output shows the same 4067 before and after the delete for exactly this reason.

---

## NSM vs. DSM

**NSM (N-ary Storage Model)** — row store. All columns of a row are stored together in one tuple on one page. Good for OLTP (fetch one full row per lookup).

**DSM (Decomposition Storage Model)** — column store. Each column is stored in its own page run. Good for OLAP (scan one column across millions of rows, maximise cache utilisation, enable SIMD compression).

**PAX** (Partition Attributes Across; Ailamaki et al., VLDB 2001) is a hybrid: a page holds all the columns of a group of rows, as NSM does, but stores them column by column inside the page. Analytical formats such as Apache Parquet and DuckDB's storage use the same idea at a larger scale: a table is split into row groups, and within each row group every column is stored separately.

This module implements NSM, the row layout used for table data by PostgreSQL's heap pages, MySQL's InnoDB and SQLite.

---

## Deletion and Tombstones

Setting `length = 0` marks a slot as a tombstone. The slot entry stays in the array so existing slot IDs don't change — this is critical for index correctness. In PostgreSQL, for example, an index entry points to a heap tuple as `(page_id, slot_id)`; if deletion shifted slot IDs, every index entry pointing past the deleted slot would now name the wrong tuple. Tombstones let the index safely ignore the slot on the next lookup.

Free space is **not** reclaimed by deletion alone — you still need compaction (or a new insert over the same slot, which requires additional "slot reuse" logic not required here).
