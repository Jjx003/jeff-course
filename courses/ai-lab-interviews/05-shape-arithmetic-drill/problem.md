# Drill: Shapes and Gradient Arithmetic

Every prompt here is a short multiplication. The skill is knowing *which* numbers to multiply, so read each worked example once without the clock.

A round has 20 prompts in 150 seconds, and 85% accuracy clears it. Your first rounds are for learning the patterns; speed comes later.

## Three habits

**Name the axes.** A tensor of shape `(batch 2, seq 2048, d_model 1024)` holds 2 sequences, 2048 tokens each, 1024 numbers per token. Its element count is the product.

**Match the unit.** k means thousand, M million, and B billion. Bytes are decimal: 1 MB = $10^6$ bytes, 1 GB = $10^9$. Type a whole number only; the unit is shown for you.

**Estimate.** Most large-number prompts accept about 1% error or a small fixed margin, so $1024^2 \approx 1.05$ million is good enough. Broadcasting, `d_model` and Adam memory need exact answers.

## Shapes

| Prompt | Why | Example |
|---|---|---|
| Broadcasting two dimensions | Equal sizes match, and a size of 1 is repeated to fit. Anything else is incompatible: answer `-1`. | 1 and 6 → 6; 4 and 4 → 4; 3 and 6 → -1 |
| `d_model` from heads | Heads split the model width evenly, so multiply to rebuild it | 8 heads × 64 = 512 |
| Attention scores | In each head, every token scores every token: `(batch, heads, seq, seq)` | 2 × 16 × 2048 × 2048 ≈ 134M |
| Gradient of a weight | Same shape as the weight | (256, 512) → 131k |

The attention-score count contains `seq` twice. Double the sequence length and it grows four times.

## Parameter counts

Here $d$ is `d_model`, the width of each token's vector.

| Block | Why | Example |
|---|---|---|
| `nn.Linear(d_in, d_out)` | $d_{in}d_{out}$ weights, plus $d_{out}$ biases, one per output | (256, 512): 131,072 + 512 ≈ 132k |
| Attention, no biases | Query, key, value and output matrices, each $d\times d$: $4d^2$ | $d=1024$: 4M |
| Standard FFN | Up $d\to4d$ and down $4d\to d$: $4d^2+4d^2=8d^2$ | $d=1024$: 8M |
| SwiGLU FFN | Three matrices with hidden size $\tfrac{8}{3}d$: $3\cdot d\cdot\tfrac{8}{3}d=8d^2$ | $d=1024$: 8M |
| Transformer layer | Attention + FFN: $4d^2+8d^2=12d^2$ | $d=1024$: 13M |
| Embedding | One vector of length $d$ per vocabulary entry | 32k × 1024 ≈ 33M |
| Grouped-query K and V | Several query heads share each key/value head, so K and V are narrower: $2\cdot d\cdot(\text{KV heads}\times\text{head size})$ | below |

**Example:** Grouped-query attention with $d=4096$, 32 query heads and 8 KV heads. Head size is $4096/32=128$. K and V each map 4096 to $8\cdot128=1024$. Together they have $2\cdot4096\cdot1024\approx 8$M weights.

## Compute

**Matmul FLOPs: $2mkn$.** Multiplying $(m,k)$ by $(k,n)$ gives $m\cdot n$ outputs. Each one needs $k$ multiplies and about $k$ adds.

**Example:** $(256,512)$ by $(512,256)$ costs $2\cdot256\cdot512\cdot256\approx 67$ megaFLOPs (MFLOP, millions of operations).

Some people count a multiply-add as one operation, called a MAC, and quote $mkn$. If someone's number is half yours, that is probably why. Say which convention you are using.

## Memory

Multiply the number of elements by the bytes in each: **fp32 uses 4 bytes; bf16 uses 2**.

| Prompt | Why | Example |
|---|---|---|
| Activations in bf16 | batch × seq × $d$ × 2 bytes | 2 × 2048 × 1024 × 2 ≈ 8 MB |
| Logits in fp32 | One score per vocabulary entry at every position: batch × seq × vocab × 4 bytes | 1 × 1024 × 32,000 × 4 ≈ 131 MB |
| Training with Adam in fp32 | Weight, gradient and Adam's two running averages (moments): 4 numbers × 4 bytes = 16 bytes per parameter | 3B parameters: 48 GB |

## Connect it to the backprop lab

`W1` there has shape `(5, 7)`: 35 weights, and so 35 gradient entries. `b1` adds 7. The gradient `x.T @ dz1` multiplies `(5, 16)` by `(16, 7)`, costing about $2\cdot5\cdot16\cdot7=1120$ FLOPs. The drill uses the same calculations with larger numbers.

When you miss a prompt, name the axes before looking at the formula. Once you clear the round twice, come back in a week to check it stuck.
