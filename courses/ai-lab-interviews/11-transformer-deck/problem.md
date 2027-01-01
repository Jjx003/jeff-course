# Deck: The Transformer

Fifty cards on the architecture. Try to say each answer aloud before you flip it.

Several cards ask for a **number** — parameters per layer, KV cache bytes per token, the SwiGLU hidden size. Practice deriving them rather than memorizing them. For the cache, multiply the shape:

2 (K and V) × 32 layers × 32 heads × 128 per head × 4,096 tokens × 2 bytes ≈ 2.1 GB per sequence.

With GQA and 8 KV heads, only the head count changes: 32 → 8, a **4x** reduction, so about 0.54 GB.

Two cards are easier with a tiny example in mind:

- **Shift:** for `[7, 2, 9]`, the training pairs are 7→2 and 2→9. Three tokens give two losses.
- **Logits:** `(B, S, V)` means $V$ raw scores at every position. With $V = 4$ equal scores, each probability is 1/4 and the loss is $\ln 4 \approx 1.39$.

Work through it once, then let the [Review](/review) queue handle it.
