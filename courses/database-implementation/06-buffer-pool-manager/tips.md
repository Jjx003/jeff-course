# Tips & Notes

## The LRU list and iterator map together

The key data structure: a `std::list<frame_id_t>` plus a `std::unordered_map<frame_id_t, list::iterator>`.

- Add (pin count just reached 0): `lru_list_.push_front(fid); lru_map_[fid] = lru_list_.begin();` — O(1). Skip it if `fid` is already in `lru_map_`.
- Remove (frame pinned again, or chosen as victim): `lru_list_.erase(lru_map_[fid]); lru_map_.erase(fid)` — O(1).
- Evict: the victim is simply `lru_list_.back()`; every frame on the list is unpinned, so there is nothing to search.

Only **unpinned** frames (pin_count == 0) should be in the LRU list. A pinned frame is not eviction-eligible and should not be on the list.

## FetchPage flow

```
if page_id in page_table:
    frame = frames_[page_table_[page_id]]
    frame.pin_count++
    remove frame from LRU list (if present)   // pinned frames are not evictable
    return &frame

// miss: need a free or evictable frame
if free_list_ not empty: frame = pop free_list_
else if LRU list empty: return nullptr       // every frame is pinned
else:
    frame = back of LRU list
    if frame.is_dirty: write frame to disk
    page_table_.erase(frame.page_id)
    remove frame from LRU list

dm_->ReadPage(page_id, frame.data.data())
frame.page_id = page_id
frame.pin_count = 1
frame.is_dirty = false
page_table_[page_id] = frame_id
return &frame          // not on the LRU list until it is unpinned
```

The problem statement fixes one design: the list holds only unpinned frames. A frame enters it in `UnpinPage` when `pin_count` reaches 0 and leaves it when it is pinned again or evicted. The expected output depends on this, so do not put pinned frames on the list.

## NewPage flow

```
frame = get a frame exactly as FetchPage does on a miss
        // free list first; else the LRU back: write it if dirty,
        // erase its page_table_ entry, remove it from the list
if no frame: return nullptr

new_id = dm_->AllocatePage()
zero frame.data
reset frame: page_id = new_id, pin_count = 1, is_dirty = false
page_table_[new_id] = frame_id
page_id_out = new_id
return &frame
```

## Free frames at startup

All frames start free. Keep a `std::queue<frame_id_t> free_list_` initialised with `{0, 1, ..., num_frames-1}`. `FetchPage` and `NewPage` drain the free list before resorting to LRU eviction — free frames are always preferred over eviction. In the demo this is why the two `NewPage` calls print frames 0 and 1.

## Debugging tip

Print `pin_count` on every `FetchPage`/`UnpinPage` call during development. A common bug: forgetting to unpin a page in the calling code, exhausting all frames and causing every subsequent `FetchPage` to return `nullptr`.
