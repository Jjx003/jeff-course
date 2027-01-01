# Deck: Inference and Serving

Thirty-six cards on modules 25 through 27.

Most of the serving cards trace back to one fact: **decoding is usually limited by memory bandwidth**. Each step must read all the weights, so good systems either read fewer bytes or get more tokens from each read.

When you grade yourself, check that you gave the reason as well as the name:

- **A fact:** "Continuous batching improves throughput."
- **An answer:** "Static batching leaves slots empty while it waits for the longest request. Every step still reads all the weights, so an empty slot wastes that read. Continuous batching refills the slot on the next step."

Some cards have a different root cause. Prefill is limited by compute, paged attention is about wasted memory *capacity*, and sampling cards are about the shape of a probability distribution. Naming the right cause is part of the answer.

On the speculative-decoding cards, $\alpha$ is the chance each draft token is accepted and $\gamma$ is the number of draft tokens. In the cache cards, $L$ is layers, $G$ KV heads, $d_h$ head size, $S$ tokens and $b$ batch size.
