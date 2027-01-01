# Byte-Pair Encoding

## Train one by hand

BPE starts with small pieces and repeatedly joins the pair that occurs most often. Take a corpus of five words with these counts:

`hug` ×10, `pug` ×5, `pun` ×12, `bun` ×4, `hugs` ×5

Count every adjacent pair, weighted by how often its word appears. For example, `u g` occurs in `hug`, `pug` and `hugs`: $10 + 5 + 5 = 20$.

| Round | Most frequent pair | Count | New token | The words now |
|---|---|---|---|---|
| 1 | `u` `g` | 20 | `ug` | `h ug`, `p ug`, `p u n`, `b u n`, `h ug s` |
| 2 | `u` `n` | 16 | `un` | `h ug`, `p ug`, `p un`, `b un`, `h ug s` |
| 3 | `h` `ug` | 15 | `hug` | `hug`, `p ug`, `p un`, `b un`, `hug s` |

**Training**, in general:

1. Start with a vocabulary of all 256 byte values.
2. Count every adjacent pair in the corpus.
3. Merge the most frequent pair into a new token and record the merge.
4. Repeat until the vocabulary reaches the target size.

**Encoding** replays the recorded merges on new text, in the order they were learned. The unseen word `bugs` starts as `b u g s`. Merge 1 applies and gives `b ug s`; merges 2 and 3 do not apply. Result: three tokens. The same merges in the same order always give the same result.

## Byte-level BPE

Computers store text as bytes, numbers from 0 to 255. In UTF-8, `a` is one byte, `é` is two, `日` is three and most emoji are four.

**Key idea:** GPT-2 and many later tokenizers start from bytes rather than characters. Every text is a sequence of bytes and all 256 are in the vocabulary, so *nothing can be out of vocabulary*. There is no need for an `<UNK>` ("unknown") token, even for emoji or corrupted text.

The cost falls on non-Latin scripts. They start at several tokens per character, and merges recover this only partly.

## Pre-tokenization

Before BPE runs, a regular expression splits the text into chunks, roughly words, numbers and punctuation. Merges never cross chunks:

```
"the quick brown fox's 42 tokens!"
-> ['the', ' quick', ' brown', ' fox', "'s", ' 42', ' tokens', '!']
```

Without this step, BPE would spend vocabulary on multi-word pieces such as `" the cat"`, with near-duplicates for `" the dog"` and so on. The space stays attached to the *following* word.

GPT-2's pattern separates contractions, letters, numbers, punctuation and whitespace. GPT-4's also limits digit runs to three, which changes how it sees long numbers.

## Problems that start in the tokenizer

**Character blindness.** "How many r's in strawberry?" is hard because the model receives two or three tokens, not ten letters. It can learn spellings from text that discusses them, but it cannot look at the word and count.

**Number splitting.** `1234` may be one token, or `12`+`34`, or `1`+`234`, depending on frequency in the tokenizer's corpus. The same digit then sits in different pieces in different numbers, and place value is harder to learn. Several models force one token per digit.

**Language inequity.** English averages about 4 characters per token. Many languages get 2 or fewer, so the same content needs 2–4x more tokens. It costs more and fills the context sooner.

**Glitch tokens.** `SolidGoldMagikarp`, a username, was common in the data used to build a tokenizer but almost absent from the data used to train the model. It had its own token whose embedding was barely trained, and prompting with it gave bizarre output. The cause is a tokenizer and a model trained on different corpora.

**Trailing whitespace.** After `"The capital is"`, the natural next token is `" Paris"`, space included. After `"The capital is "`, the space has been used up and the model must produce `"Paris"` without one, a less familiar sequence. Completions change measurably.

## Alternatives

- **SentencePiece** treats input as one raw stream and writes spaces as a visible marker, `▁`. It needs no whitespace-splitting step, and decoding restores the text. This suits languages written without spaces.
- **Unigram LM** works in the other direction: start with a large vocabulary and remove pieces, keeping those that make the corpus most likely. It can also sample different splits of the same text, which acts as regularization.
- **Tokenizer-free models** (ByT5, MegaByte, and newer entropy-based patching) read bytes directly. Sequences become several times longer, so the architecture must change to keep them affordable.

# Data Pipelines

| Stage | What happens |
|---|---|
| 1. Acquisition | gather Common Crawl, code, books, papers, curated sources |
| 2. Extraction | turn HTML into clean text; menus and adverts must go, and quality varies a lot |
| 3. Language ID | label each document's language, often with a fastText classifier |
| 4. Quality filtering | rules (line length, symbol ratio, stopwords), then a classifier trained to recognize text like a good reference set |
| 5. Deduplication | remove exact copies by hash, then near-copies with MinHash |
| 6. Decontamination | remove text that matches an evaluation set |
| 7. Mixing | sample each source at a chosen ratio |
| 8. Tokenize and pack | join documents into fixed-length sequences |

**Packing:** several documents share one sequence, so attention must not cross from one to another. Use a block-diagonal mask, or an attention kernel that accepts document lengths. Otherwise the model learns to continue a recipe from an unrelated news story.

## Deduplication

**Key idea:** If one stage has the most leverage, it is usually this one. Repeated text gets memorized, wastes compute, and can carry test questions into training. Removing near-duplicates improves models at the same token count, a result that has been reproduced many times.

Exact copies are easy: hash each document and compare. Near-copies, such as the same article with a different footer, need **MinHash**:

1. **Shingle.** List each document's overlapping word runs. With runs of three, "the cat sat on the mat" gives `the cat sat`, `cat sat on`, `sat on the`, `on the mat`.
2. **Compare sets.** "the cat sat on the rug" shares 3 of the 5 distinct shingles, a similarity of $3/5 = 0.6$.
3. **Sketch.** Comparing all pairs is too slow. Apply a hash function to every shingle and keep only the smallest value. Two documents have the same smallest value with probability equal to their similarity, 0.6 here. Repeat with, say, 100 hash functions to get a 100-number **signature**.
4. **Band.** Cut the signature into bands, such as 20 bands of 5 numbers. Documents that match on any whole band become candidates for a full comparison. At similarity 0.8 a pair is caught over 99.9% of the time; at 0.3, about 5%.

## Mixing and annealing

The choice of sources can matter as much as the architecture. Code and maths data tend to improve reasoning elsewhere too. Multilingual data costs a little English performance and gains a lot in other languages.

**Definition (annealing):** Move the mixture toward the best curated sources in the last part of training, while the learning rate decays. A warmup-stable-decay schedule makes this convenient, because its decay phase is a clear place to switch.

# Evaluation

## The formats

**Multiple choice** (MMLU, ARC, HellaSwag). The model need not write anything. Compute the log-probability it gives each option and pick the highest. This is cheap and repeatable, but how you handle length matters:

| Option | Tokens | Total log-prob | Per token |
|---|---|---|---|
| `Paris` | 1 | $-1.0$ | $-1.0$ |
| `the city of Lyon` | 4 | $-2.0$ | $-0.5$ |

The total picks Paris; the per-token average picks Lyon. Same model, different score. This choice can move a benchmark by several points.

**Generative** (GSM8K, HumanEval, MATH). The model writes an answer and a program checks it. This is closer to real use, but the checker matters: if the key is `72` and the model writes `$72.00`, a strict string match marks it wrong.

**Model-graded** (MT-Bench, AlpacaEval). A strong model judges the response. It scales to open-ended tasks, but the judge tends to prefer longer answers and its own style.

**Human preference** (Chatbot Arena). People compare two responses. It is the most direct measure of what users like, but slow, costly, and influenced by presentation.

## Contamination

A benchmark is contaminated when its questions were in the training data. The score then partly measures memory.

- **N-gram overlap.** Search the training data for long word runs, say 13 words, that also appear in the test set. Standard, and the weakest check: a paraphrased question passes.
- **Canaries.** Benchmark authors put a unique random string in their files. If the string is in your training data, or the model can complete it, the file got in.
- **Order tests.** The rows of a test file could be in any order, so a clean model should find the published order no more likely than a shuffled one. A model that memorized the file prefers the original. This concerns the order of *examples in the file*, not of answer options within a question; clean models are sensitive to option order too.
- **Temporal holdouts.** Test on questions written after the training cutoff. This is the cleanest signal.
- **Perplexity gaps.** Perplexity measures how surprised the model is by text. If it is much lower on the benchmark than on similar new text, be suspicious.

## How much do you believe an 85% score?

First, the noise. On $n$ independent questions, the standard error of accuracy $p$ is $\sqrt{p(1-p)/n}$. At 85% on 100 questions that is 3.6 points, so a 95% interval is roughly 78–92%. On 1,000 questions it is about 83–87%.

Then, what the number means:

**Example (a strong answer):** *It depends on whether the benchmark predates the training cutoff, whether the authors ran decontamination and published the method, whether the score agrees with a temporal holdout or private variant, and how much it moves with prompt format. I would want a freshly written variant before I treated it as a capability claim.*

## Other ways to fool yourself

- **Prompt format.** The choice and order of few-shot examples, or the wording, can move a score by 10 points. Report the format with the score.
- **Metric mismatch.** Exact match punishes correct answers that are phrased differently.
- **Overfitting through yourself.** If you try 50 variants and keep the best on the same test set, you have trained on it indirectly. Keep a private set that you rarely use.
- **Averages that hide regressions.** Suppose 90% of questions are general and 10% are safety. General rises from 80 to 84 and safety falls from 80 to 60. The average still rises, from 80 to 81.6. Look at the categories.
- **Perplexity across tokenizers.** Suppose two models give the same 12-byte text the same total log-probability, $-6$. One uses 3 tokens, so its perplexity is $e^{6/3} = 7.4$. The other uses 6, so its perplexity is $e^{6/6} = 2.7$. Neither is better. Compare per byte instead: both are 0.5 nats per byte.
