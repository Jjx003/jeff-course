# The Algorithm

## Training

```
vocab = {0..255 -> single bytes}
while len(vocab) < target:
    count every adjacent pair across the corpus
    stop if no pair occurs at least twice
    merge the most frequent pair into a new id
    record the merge
```

Trace it on `"low low lower lowest"`. Pre-tokenization gives `low`, ` low`, ` lower` and ` lowest`, once each:

| New id | Pair merged | Count | New token | ` lower` is now |
|---|---|---|---|---|
| 256 | `l` + `o` | 4 | `lo` | `␣ lo w e r` |
| 257 | `lo` + `w` | 4 | `low` | `␣ low e r` |
| 258 | `␣` + `low` | 3 | `␣low` | `␣low e r` |
| 259 | `␣low` + `e` | 2 | `␣lowe` | `␣lowe r` |

(`␣` marks a space.) In round 1, `o w` also occurs 4 times; `l o` wins because it was seen first. Later merges build on earlier ones, so order matters. After id 259, no pair occurs twice and training stops.

**Key idea (count over unique words, weighted by frequency):** Most text repeats the same words. Store the corpus as `{word: count}` and visit each distinct word once:

```python
for word, ids in words.items():
    for pair in zip(ids, ids[1:]):          # neighbours: (1st, 2nd), (2nd, 3rd), ...
        pair_counts[pair] += word_freqs[word]
```

If ` the` appears a million times, you process it once and add a million. That makes the loop practical on a large corpus, so say it in the interview.

**Gotcha (ties):** Two pairs can have the same count. The rule for choosing must always give the same answer, or two runs produce different tokenizers. Python's `max` with `key=count` returns the first pair it saw, which is repeatable because dictionaries keep insertion order. Choosing the largest `(count, pair)` is equally valid in general. This exercise expects first-seen; the other rule swaps two early merges and changes the printed output.

## Replacing a pair

`merge_word` walks along the ids. On a match it writes the new id and skips **two** positions; otherwise it copies one id and moves one.

```
merge_word((7, 7, 7), pair=(7, 7), new_id=300)  ->  (300, 7)
```

The first two 7s merge, and the third has no partner. Skipping only one position would use the middle 7 twice.

## Encoding

Apply the recorded merges **in the order they were learned**. A merge's **rank** is its position in the list, so rank 0 was learned first.

```python
while len(ids) >= 2:
    candidates = [(rank[p], p) for p in zip(ids, ids[1:]) if p in rank]
    if not candidates:
        break
    _, pair = min(candidates)               # lowest rank = learned earliest
    ids = list(merge_word(tuple(ids), pair, new_id_of[pair]))
```

Each pass finds the pairs that have a merge, picks the lowest rank, and replaces every occurrence of it. The loop is needed because one merge can make another possible.

> **Worked example (why rank matters):** Suppose the merges are rank 0: `h`+`e` and rank 1: `t`+`h`. Encode `the`.
>
> - **By rank:** `h`+`e` goes first, giving `t he`.
> - **Left to right:** `t`+`h` is met first, giving `th e`.
>
> Training would have produced `t he`. The model never saw this word as `th e`.

**Pitfall:** Scanning left to right is the most common BPE bug. Round-trip tests do not catch it: `th`+`e` still decodes to `the`. Compare the ids, not just the decoded text.

## Pre-tokenization

Before BPE, a regular expression splits the text into words, numbers, punctuation and whitespace. Merges never cross the pieces. Without it, BPE would learn multi-word tokens such as `" the cat"` and fill the vocabulary with near-duplicates.

**Gotcha:** Most word tokens include their **leading** space: `" the"`, not `"the"`. So a prompt that ends in a space is split differently from one that does not, and the model's completions change.

Apply the same split in training and in encoding.

## Byte-level

Starting from the 256 byte values means **every text can be encoded**. No `<UNK>` token is needed.

```python
>>> list("é".encode("utf-8"))
[195, 169]
```

One character, two bytes, and both are already in the vocabulary. The script encodes a 32-byte string with accented letters, an emoji and `<|weird|>`, none of them in the training corpus, and gets the exact text back from 31 tokens.

The cost: scripts whose characters take three or four bytes start with three or four tokens per character. Only merges reduce that, and merges favour whatever the training corpus contains most.

**Gotcha:** One token may hold part of a character. Join all the bytes first and decode once. Decoding token by token breaks `é` into two invalid pieces.

# What This Explains

## Letter-level failures

With the script's small vocabulary, `strawberry` becomes 8 tokens:

```
s | t | ra | w | b | er | r | y
```

One `r` is inside `ra`, one is inside `er`, and one stands alone. Each token reaches the model as an integer, so the three `r`s look unrelated. With a real 100k vocabulary the word is only 2 or 3 tokens.

**Key idea:** "The input does not contain letters" is a better diagnosis than "the model cannot reason about letters". The information was removed before the first layer.

## Vocabulary size

The script trains at several sizes on the same 1,480 bytes:

| Vocabulary reached | Tokens | Bytes per token |
|---|---|---|
| 256 | 1,480 | 1.00 |
| 300 | 880 | 1.68 |
| 350 | 641 | 2.31 |
| 400 | 520 | 2.85 |
| 440 | 440 | 3.36 |

The first 44 merges remove 600 tokens; the next 50 remove 239. The last run asked for 500 and stopped at 440, because no pair occurred twice. (Ending with 440 tokens as well is a coincidence.) On a corpus this small, later merges mostly memorize words; on a real one the curve flattens more.

| Larger vocabulary | Smaller vocabulary |
|---|---|
| fewer tokens per document | more tokens per document |
| more text fits in a fixed context | less text fits |
| cheaper per character to train and serve | more expensive per character |
| more embedding parameters | fewer |
| larger, slower softmax | smaller, faster |
| some tokens are rare and poorly trained | each token is seen more often |

People often forget the last row. An embedding improves only when its token appears in training. Taken to the extreme, this produces glitch tokens: in the vocabulary, but almost never in the model's training data.
