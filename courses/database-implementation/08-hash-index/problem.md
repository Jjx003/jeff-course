# Extendible Hash Index

A B+ tree answers `WHERE id = 42` in a few page reads, and it keeps keys in order so it can answer ranges too. If you only ever ask equality questions, a hash table can do better: compute where the key must be and look there. The difficulty on disk is growth. An ordinary hash table that fills up rehashes everything into a table twice the size, which for an index means rewriting every page at once. **Extendible hashing** grows one bucket at a time instead: when a bucket overflows, only that bucket splits, and a small directory of pointers absorbs the change.

**Definition:** The **global depth** $g$ is how many low-order bits of a key the directory uses, so the directory has $2^g$ entries. A bucket's **local depth** $l \le g$ is how many low-order bits all keys in that bucket are known to share. A bucket with $l < g$ is pointed to by $2^{g - l}$ directory entries.

## Your Task

Implement `ExtendibleHashIndex<int32_t, int32_t>` using extendible hashing.

### Data structures

```cpp
constexpr size_t BUCKET_CAPACITY = 4;

struct Bucket {
    int local_depth{1};
    std::vector<std::pair<int32_t, int32_t>> entries;  // (key, value)
};

class ExtendibleHashIndex {
public:
    ExtendibleHashIndex();   // global_depth = 1, two empty buckets

    void Insert(int32_t key, int32_t value);
    std::optional<int32_t> Lookup(int32_t key);

    int GlobalDepth() const;
    size_t NumBuckets() const;   // count distinct bucket objects (not dir size)
};
```

### Hash function

Use the low-order `global_depth` bits of the key as the bucket index:

```cpp
int hash(int32_t key) { return key & ((1 << global_depth_) - 1); }
```

### Insert algorithm

1. Compute `hash(key)`. Access `directory_[hash(key)]`.
2. If `entries.size() < BUCKET_CAPACITY`, insert directly.
3. Otherwise (bucket full):
   a. If `local_depth == global_depth`: **double the directory** (copy each pointer twice), and increment `global_depth`.
   b. Increment `local_depth` for the bucket.
   c. Create a new bucket with `local_depth` = same new value.
   d. Update the directory: of the entries that point to the old bucket, those whose low `local_depth` bits differ from the overflowing index in bit `local_depth - 1` now point to the new bucket.
   e. **Redistribute** all entries in the old bucket: each one goes to whichever bucket `directory_[hash(key)]` now names.
   f. Retry the insert (it may split again if every entry landed on the same side).

### Lookup

Compute `hash(key)`, find the bucket, linear-scan for key.

## What to Print

Insert the keys 1–10 in order. The figure shows the three moments that matter: the state after key 8, the split with doubling on key 9, and the split without doubling on key 10.

![Three panels. After keys 1 to 8 with global depth 1: directory entry 0 points to a full bucket 2 4 6 8 and entry 1 to a full bucket 1 3 5 7, both with local depth 1. Inserting 9 doubles the directory to entries 00, 01, 10 and 11: entries 00 and 10 still share bucket 2 4 6 8 with local depth 1, while the odd bucket has split into 1 5 9 for entry 01 and 3 7 for entry 11, both with local depth 2. Inserting 10 splits the even bucket without doubling: 00 points to 4 8 and 10 points to 2 6 10. The result is global depth 2 with four buckets.](/courses/database-implementation/08-extendible-hash.svg)

> **Derivation (why key 10 does not double the directory):** After key 9, the directory has $g = 2$. Key 10 is `1010` in binary, so its low two bits are `10`, and entry `10` points to the bucket 2 4 6 8, which is full. That bucket still has $l = 1$, because entries `00` and `10` share it. Since $l < g$, a second directory bit is already available: set $l = 2$, give the bucket a partner, point entry `00` at one and `10` at the other. Keys 4 and 8 end in `00`; keys 2, 6 and 10 end in `10`. Four buckets, $g$ still 2.

**Key idea:** The directory doubles only when the overflowing bucket already uses every directory bit ($l = g$). Otherwise the split just re-points some of the directory entries that were sharing the bucket.

```
Inserted 10 entries
Global depth after inserts: 2
Num distinct buckets: 4
Lookup(1): found 1
Lookup(2): found 2
Lookup(3): found 3
Lookup(4): found 4
Lookup(5): found 5
Lookup(6): found 6
Lookup(7): found 7
Lookup(8): found 8
Lookup(9): found 9
Lookup(10): found 10
Lookup(11): not found
```

## Constraints

- Compile with `g++ -std=c++17 -Wall -Wextra`.
- `BUCKET_CAPACITY = 4`.
- `directory_` is `std::vector<std::shared_ptr<Bucket>>`.
- No external hash table libraries.
