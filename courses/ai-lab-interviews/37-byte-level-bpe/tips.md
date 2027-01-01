# Debugging Guide

**Round trip fails on accented letters or emoji.** You are merging characters instead of bytes, or decoding each token separately. Encode to UTF-8 first. When decoding, join all the bytes and then decode once.

**Round trip works but the token counts are wrong.** You probably applied merges left to right. Use `min` over rank. Decoding hides this bug, so compare ids.

**The first merges match, then two are swapped.** Your tie-breaking differs. This exercise keeps the first pair seen among equal counts.

**A repeated character merges wrongly.** After a match, `merge_word` must skip both elements.

**Training is very slow.** You are recounting pairs over the full text after each merge. Count over unique words, weighted by frequency.

**Two training runs give different vocabularies.** Something in the tie-breaking is not deterministic, such as iterating over a set. Fix a rule and state it.

**Some words have more tokens than expected.** Check that training and encoding use the same pre-tokenization. ` fox` with a leading space and `fox` without one are different inputs.

# If You Finish Early

The follow-up is usually speed. In order of value:

1. **Count over unique words.** The largest single gain.
2. **Recount only what changed.** After merging a pair, only words that contained it have new counts. Keep an index from each pair to its words.
3. **Use a priority queue** for pair counts instead of scanning them all each round. Entries go stale when counts change, so check each one as you pop it. This is called lazy deletion.
4. **Count in parallel.** Each worker counts one part of the corpus and you add the results. The merges themselves must stay in sequence.
5. **In production,** use a compiled library such as Hugging Face `tokenizers`, written in Rust.

# Rapid-Fire Answers

**"Explain BPE."**
> Start with the 256 byte values. Repeatedly count adjacent pairs, merge the most frequent into a new token and record the merge. Encoding replays the merges in learned order. Starting from bytes means nothing is out of vocabulary.

**"Why does encoding apply merges by rank rather than position?"**
> Training applied them in that order, so the model learned from text split that way. A left-to-right scan can split the same word differently. It still decodes correctly, so the error is silent.

**"Why pre-tokenize?"**
> Otherwise BPE learns merges across word boundaries, like `" the cat"`, which generalize badly and fill the vocabulary with near-duplicates. The usual pattern also attaches the leading space to each word.

**"How would you make training fast?"**
> Count over unique words weighted by frequency. Then recount only the words that contained the merged pair. A priority queue replaces the full scan for the maximum, and counting can run in parallel over shards.

# Further Reading

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — the paper that brought BPE to NLP.
- [minbpe](https://github.com/karpathy/minbpe) — a clear, small implementation. Read it after writing your own.
- [CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) — the same exercise at realistic scale.
- [Hugging Face tokenizers](https://github.com/huggingface/tokenizers) — a fast library used in production.
