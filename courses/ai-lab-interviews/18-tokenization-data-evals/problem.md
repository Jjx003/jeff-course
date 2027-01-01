# Tokenization, Data, and Evaluation

These three topics decide what the model sees, what it learns from, and whether you can trust its score. Many surprising model behaviours start here, and hands-on experience shows quickly.

## Tokenization

A model does not receive text. A **tokenizer** first cuts the text into pieces and replaces each piece with an integer:

```
"strawberry"  ->  "str" | "aw" | "berry"  ->  [id, id, id]
```

The split above is typical; the exact pieces depend on the tokenizer. The model gets three integers, and nothing in them says how the word is spelled.

That one step explains several behaviours that get blamed on reasoning:

- Letter-counting fails because the letters are not in the input.
- Arithmetic depends on how the digits were split.
- Some languages need 2–4x more tokens than English for the same content, which costs money and context.
- Tokens the model rarely saw in training can produce very strange output.

## Vocabulary size

![Two panels. Left: bytes per token against vocabulary size, rising with sharply diminishing returns. Right: embedding plus output-head parameters against vocabulary size for three model dimensions, on a log scale.](/courses/ai-lab-interviews/tokenizer-tradeoff.svg)

A larger vocabulary has longer pieces, so each document becomes **fewer tokens**. Training and inference cost less per character, and more text fits in the context window. In exchange, there are **more embedding parameters** and a larger softmax, because the model scores every vocabulary entry at each step.

With separate input and output matrices, the cost is $2Vd$ parameters for vocabulary $V$ and model dimension $d$. At $d = 4096$, going from 100k to 200k tokens takes it from 0.8 billion to 1.6 billion. Most models use between 32k and 256k, and the trend is upward because larger models absorb the cost more easily.

## What gets asked

- Explain BPE. Train one on a small corpus.
- Why can models not count the letters in a word?
- What does vocabulary size trade off? Why is a bigger one not free?
- Walk me through a pretraining data pipeline.
- How would you detect that your eval set is contaminated?
- Your model scores 85% on a benchmark. How much do you believe it?
