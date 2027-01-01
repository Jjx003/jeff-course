# Rapid-Fire Answers

**"Explain BPE."**
> Start with the 256 byte values. Repeatedly count adjacent pairs in the corpus, merge the most frequent into a new token and record the merge. Encoding replays the merges in the order they were learned. Because it starts from bytes, nothing is out of vocabulary.

**"Why can't models count letters in a word?"**
> They receive tokens, not letters. "strawberry" is two or three integers, and the spelling is not in them. It is a limit of the representation first, not of reasoning.

**"What does vocabulary size trade off?"**
> A larger vocabulary gives fewer tokens per document, so it is cheaper per character and fits more text in context. It costs embedding parameters, a slower softmax, and rare tokens that are poorly trained. Compression has diminishing returns, so most models sit between 32k and 256k.

**"Walk me through a pretraining data pipeline."**
> Acquire, extract text from HTML, identify language, filter for quality with rules and a classifier, deduplicate exactly and then with MinHash, decontaminate against eval sets, mix sources at chosen ratios, tokenize and pack. Deduplication usually has the most leverage.

**"How would you detect contamination?"**
> N-gram overlap first, knowing it misses paraphrases. Then questions written after the cutoff, which is the cleanest test. I would also check canary strings, whether the model prefers the file's original row order to a shuffled one, and whether perplexity is oddly low compared with similar new text.

**"Your model scores 85% on MMLU. How much do you believe it?"**
> I would ask whether the benchmark predates the cutoff, whether decontamination was run and its method published, whether a holdout or private variant agrees, and how much the number moves with prompt format. Without a fresh variant I would not treat it as a capability claim.

# Traps

- **Calling letter-counting failures a reasoning problem.** The letters are not in the input.
- **Saying a bigger vocabulary is free.** Going from 100k to 200k tokens adds about 1.6 billion parameters at $d = 8192$, roughly 2% of a 70B model. At $d = 768$ it adds about 154 million, over 20% of a 700M model. The softmax also grows at any size.
- **Forgetting pre-tokenization.** Without it, BPE learns merges that cross word boundaries.
- **Treating n-gram overlap as enough.** Paraphrases pass through it.
- **Quoting a score without its prompt format.** Format alone can move it by 10 points.
- **Comparing per-token perplexity across tokenizers.** Normalize per byte.

# Further Reading

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE for NLP.
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — byte-level BPE, section 2.2.
- [SolidGoldMagikarp](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation) — the discovery of glitch tokens.
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) — the evidence for deduplication.
- [The RefinedWeb Dataset](https://arxiv.org/abs/2306.01116) and [Dolma](https://arxiv.org/abs/2402.00159) — two well-documented pipelines.
- [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) — HELM, on evaluation methodology.
