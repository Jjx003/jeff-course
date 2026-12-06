# Tips & Notes

## Concatenating two tuples

```cpp
Tuple ConcatTuples(const Tuple& left, const Tuple& right) {
    Tuple result;
    auto& ld = left.Data();
    auto& rd = right.Data();
    result.data_.insert(result.data_.end(), ld.begin(), ld.end());
    result.data_.insert(result.data_.end(), rd.begin(), rd.end());
    return result;
}
```

You'll need to make `data_` accessible (add a getter or make the function a friend).

## Splitting a joined tuple for printing

A combined schema cannot read the concatenated bytes (see the task page's figure). Instead, find where the left tuple ends and read each half with its own schema:

```cpp
// Bytes a tuple of schema s occupies starting at p.
size_t TupleBytes(const std::byte* p, const Schema& s) {
    size_t var_end = 0;
    for (size_t i = 0; i < s.NumColumns(); ++i) {
        const Column& col = s.GetColumn(i);
        if (col.type != TypeId::VARCHAR) continue;
        uint32_t voff;
        std::memcpy(&voff, p + col.offset, 4);
        const char* str = reinterpret_cast<const char*>(p + s.TupleSize() + voff);
        var_end = std::max(var_end, voff + std::strlen(str) + 1);
    }
    return s.TupleSize() + var_end;
}
```

Copy `[0, split)` into one `Tuple` and `[split, size)` into another, then call `GetValue(ls, i)` and `GetValue(rs, i)` as in module 10.

## NLJ state machine

```cpp
void Init() override {
    // Materialise left
    left_->Init();
    while (Tuple* t = left_->Next()) left_tuples_.push_back(*t);
    left_->Close();
    left_idx_  = 0;
    right_->Init();
    cur_right_ = right_->Next();
}

Tuple* Next() override {
    while (left_idx_ < left_tuples_.size()) {
        while (cur_right_ != nullptr) {
            Tuple* r = cur_right_;
            cur_right_ = right_->Next();
            if (join_pred_(left_tuples_[left_idx_], *r)) {
                current_ = concat(left_tuples_[left_idx_], *r);
                return &current_;
            }
        }
        ++left_idx_;
        right_->Init();
        cur_right_ = right_->Next();
    }
    return nullptr;
}
```

**This sketch has a bug.** `cur_right_` points at the child's internal `current_` buffer (module 10 returns a pointer to it). Calling `right_->Next()` to advance overwrites that buffer, so `*r` no longer holds the row you are about to test: it holds the *next* row, or stale data once the child is exhausted. With the lab's tables this version loses the `1 | Alice | 1 | Eng` row and prints `2 | Bob | 2 | Sales` twice. Copy the row before advancing, and keep a flag for "have a right row" instead of the pointer:

```cpp
Tuple r_copy = cur_right_tuple_;      // a Tuple member, not a pointer
AdvanceRight();                       // sets cur_right_tuple_ and has_right_
if (join_pred_(left_tuples_[left_idx_], r_copy)) { ... }
```

The reference solution's `AdvanceRight()` copies `*right_->Next()` into a member and records whether there was one.

## Hash join probe state

Track which bucket and which position within the bucket you're currently emitting from:

```cpp
std::vector<Tuple>* cur_bucket_{nullptr};
size_t              bucket_idx_{0};
Tuple               cur_right_tuple_;
```

## Probing

```cpp
Tuple* Next() override {
    while (true) {
        // emit remaining matches from current bucket
        if (cur_bucket_ && bucket_idx_ < cur_bucket_->size()) {
            current_ = concat((*cur_bucket_)[bucket_idx_++], cur_right_tuple_);
            return &current_;
        }
        // advance right side
        Tuple* r = right_->Next();
        if (!r) return nullptr;
        cur_right_tuple_ = *r;
        int32_t key = right_key_fn_(cur_right_tuple_);
        auto it = hash_table_.find(key);
        if (it != hash_table_.end()) {
            cur_bucket_  = &it->second;
            bucket_idx_  = 0;
        } else {
            cur_bucket_ = nullptr;
        }
    }
}
```
