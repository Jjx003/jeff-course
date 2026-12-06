# Buffer Pool Manager

The disk manager from module 5 can read any page, but every read costs a trip to storage, which is thousands of times slower than memory. Real workloads touch the same pages again and again (the root of an index, a small lookup table), so the engine keeps recently used pages in a fixed set of in-memory **frames** and goes to disk only on a miss. When every frame is full and a new page is needed, some page has to leave. Choosing which one, and never choosing a page someone is still reading, is the buffer pool's whole job.

**Definition:** A frame is **pinned** while its `pin_count` is above 0, meaning at least one caller holds a pointer into it. A pinned frame must never be evicted, because the caller would be left reading memory that now holds a different page.

## Your Task

Implement `BufferPoolManager` — a fixed-size cache of disk pages in memory. All higher-level components (table heap, B+ tree, executor) go through the buffer pool to read and write pages.

### Data structures

```cpp
using frame_id_t = size_t;

struct Frame {
    std::array<std::byte, PAGE_SIZE> data{};
    page_id_t page_id{INVALID_PAGE_ID};
    int       pin_count{0};
    bool      is_dirty{false};
};
```

```cpp
class BufferPoolManager {
public:
    BufferPoolManager(size_t num_frames, DiskManager* dm);

    // Return pointer to the frame holding page id.
    // Load from disk if not in pool; evict LRU unpinned frame if pool is full.
    // Returns nullptr if all frames are pinned (eviction impossible).
    // Increments pin_count.
    Frame* FetchPage(page_id_t id);

    // Decrement pin_count. Mark dirty if is_dirty=true.
    // If pin_count reaches 0, the frame becomes eviction-eligible.
    void UnpinPage(page_id_t id, bool is_dirty);

    // Write frame to disk if dirty. Does not evict.
    bool FlushPage(page_id_t id);

    // Allocate a new page on disk, load into a frame, return it pinned.
    Frame* NewPage(page_id_t& page_id_out);

private:
    std::vector<Frame>                        frames_;
    std::unordered_map<page_id_t, frame_id_t> page_table_;
    std::list<frame_id_t>                     lru_list_;   // front = MRU, back = LRU
    std::unordered_map<frame_id_t, std::list<frame_id_t>::iterator> lru_map_;
    DiskManager*                              dm_;
};
```

You will also want a `std::queue<frame_id_t> free_list_` of frames that have never held a page, initialised to all frame ids. `FetchPage` and `NewPage` take a frame from it first and evict only when it is empty.

### LRU policy

Maintain a doubly-linked list (use `std::list`) that holds **only
eviction-eligible (unpinned) frames**, where:
- Front = most recently unpinned.
- Back = least recently used.

- On `UnpinPage` that drops `pin_count` to 0: the frame becomes
  eviction-eligible — add it to the front (if not already present).
- On `FetchPage`/`NewPage` that pins a frame (cache hit, load, or allocate):
  the frame is now in use — remove it from the list if present.

**Eviction:** because the list contains only unpinned frames, the victim is
simply the back of the list. If the list is empty, every frame is pinned and
`FetchPage`/`NewPage` returns `nullptr`. If the victim `is_dirty`, flush before
eviction. Then remove it from the page table and reuse the frame.

Use `std::list::splice`/`erase` plus a `frame_id → iterator` map so all of
these are O(1).

### Constants

```cpp
constexpr page_id_t INVALID_PAGE_ID = std::numeric_limits<page_id_t>::max();
```

## What to Print

```
NewPage: allocated page 0 in frame 0
NewPage: allocated page 1 in frame 1
FetchPage 0: hit frame 0
UnpinPage 0 dirty=false
UnpinPage 0 dirty=false
UnpinPage 1 dirty=false
FetchPage 2: miss, evicting page 0 from frame 0
Evicted page 0 (clean)
FetchPage 2: loaded page 2 into frame 0
FetchPage 1: hit frame 1
pool full test: nullptr (all pinned)
UnpinPage 2 dirty=false
FlushPage 2: dirty=false, no write needed
```

Page 0 is the eviction victim (not page 1): after page 0 is fetched and then
fully unpinned, both frames are eligible, but page 0 reached `pin_count == 0`
first via the two `UnpinPage 0` calls, so it sits at the back (LRU) of the
list. Page 1 stays resident, so the later `FetchPage 1` is a hit.

Here is the whole demo, one call per row, with the state of both frames and of the LRU list after each call:

![A table with one row per call of the demo. Columns show frame 0, frame 1 and the LRU list. Pinned frames are violet and are never on the list. After the two UnpinPage 0 calls frame 0 joins the list; after UnpinPage 1 the list is F1 then F0. FetchPage 2 evicts F0 from the back of the list and loads page 2 into frame 0. FetchPage 1 is a hit and empties the list, so FetchPage 3 returns nullptr. UnpinPage 2 puts F0 back on the list.](/courses/database-implementation/06-buffer-pool-trace.svg)

**Key idea:** Page 0 was pinned twice (by `NewPage`, then by `FetchPage`) and page 1 only once, yet page 0 is the one evicted. LRU only remembers *when* a frame became unpinned, not how often it was used. That is the weakness the theory page's LRU-K and clock policies address.

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- Pool size = 2 frames in the demo.
- Reuse the `DiskManager` from module 05 (copy its implementation into this file or `#include` it).
