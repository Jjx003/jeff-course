# Byte-Level BPE

"Implement BPE" is a real ML coding prompt. It needs no framework and no GPU. The algorithm is short, but the details show whether you understand it. It is also part of CS336's first assignment.

## What to implement

| Function | Input | Returns |
|---|---|---|
| `train_bpe(text, vocab_size)` | a string and a target size | `(merges, vocab)` |
| `merge_word(ids, pair, new_id)` | a tuple of ids, the pair to replace, its new id | a new tuple |
| `encode(text, merges)` | a string and the learned merges | a list of ids |
| `decode(ids, vocab)` | ids and the vocabulary | a string |

`merges` is a list of `((a, b), new_id)` in the order learned. `vocab` maps each id to its `bytes`. Ids 0–255 are the single bytes, so the first merge gets id 256. Use only the standard library; `pretokenize` is provided.

Three rules affect the expected output:

- **Stop early** if the best pair occurs fewer than 2 times, even if the vocabulary is below its target.
- **Break ties by first seen.** `max(pair_counts.items(), key=lambda kv: kv[1])` does this if you count words in corpus order.
- **Decode with `errors="replace"`**, because a cut-off sequence of ids may not be valid UTF-8.

## What the script checks

- Pre-tokenization keeps leading spaces attached and splits off contractions.
- Training starts from all 256 byte values and reaches the requested size.
- Encoding then decoding returns the original text, **including accented letters, an emoji and a made-up special token** that never appeared in training.
- Using only the first half of the merges never gives fewer tokens than using them all.
- A larger vocabulary compresses better, with diminishing returns.
- The sample words become fewer tokens than they have letters, so the model never sees the letters one by one.

## The detail people get wrong

In `encode`, apply the **earliest-learned** merge that fits, not the first one you meet from left to right.

Training applied its merges in a fixed order, and the model learned from text split that way. A left-to-right scan can split the same word differently. Nothing crashes; the model just receives token sequences it was not trained on, and quality drops.

## The bar

Aim for thirty minutes. If you finish early, expect to be asked how to make training faster; the tips tab covers that.
