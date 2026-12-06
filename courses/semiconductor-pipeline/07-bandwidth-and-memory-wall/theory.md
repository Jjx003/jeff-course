## The roofline picture

The roofline model separates two limits:

- **Compute roof:** the maximum math throughput of the chip.
- **Bandwidth roof:** the maximum rate at which operands can be supplied from
  memory.

For a workload with arithmetic intensity $I$, the bandwidth-limited throughput
is:

$$
P_\text{bandwidth} = B \times I
$$

The actual throughput is the lower of the compute roof and the bandwidth roof:

$$
P = \min(P_\text{peak}, B I)
$$

Here $B$ is memory bandwidth in bytes per second, $I$ is FLOPs per byte moved,
and $P_\text{peak}$ is the chip's peak FLOP/s. The two roofs cross at the
*ridge point*. Find it for the lab's toy chip (800 TFLOP/s, 3.35 TB/s) before
opening the box.

> **Derivation (the ridge point):** The roofs meet where $B I = P_\text{peak}$, so $I^* = P_\text{peak} / B = 800 / 3.35 \approx 239$ FLOP/byte (the "tera" prefixes cancel). Any kernel with $I < 239$ runs at $B I$ and is bandwidth-bound; any kernel above it runs at $P_\text{peak}$. `attention_scores` at $I = 16$ gets $3.35 \times 16 = 53.6$ TFLOP/s, under 7% of peak.

![Log-log roofline for the toy chip: attainable TFLOP/s rises along a bandwidth roof of 3.35 TB/s times intensity until the ridge point at 239 FLOP per byte, then stays flat at the 800 TFLOP/s compute roof; layer_norm at intensity 0.75 reaches 2.5 TFLOP/s and attention_scores at 16 reaches 53.6, both on the sloped roof, while dense_matmul at 280 reaches 800](/courses/semiconductor-pipeline/07-roofline.svg)

**Key idea:** Peak TFLOP/s is a misleading headline number. Left of the ridge,
only more bandwidth or more data reuse raises throughput; more matrix units do
nothing until a kernel crosses the ridge.

## Why HBM bandwidth creates value

HBM is expensive, physically constrained, and package-limited, but it gives AI
accelerators the short, wide memory interface they need. More bandwidth helps:

- Attention patterns that stream large matrices.
- Normalization and elementwise kernels.
- Inference decode workloads with small batch sizes.
- Mixture-of-experts routing and parameter movement.

More compute helps only when the workload has enough reuse to feed the units.

## Why HBM capacity creates value

Capacity determines what fits:

- Model weights.
- KV cache for long context.
- Activations for training.
- Optimizer states during training.
- Temporary buffers, communication workspaces, and fragmentation overhead.

For inference, KV cache often becomes the practical limit. It scales linearly
with layers, hidden size, context length, and bytes per stored value:

$$
\text{KV bytes} \approx L \times 2H \times S \times b
$$

where $L$ is layer count, $H$ is hidden size, $S$ is sequence length, and $b$ is
bytes per value. The 2 counts one key vector and one value vector per token per
layer.

Check the lab's last line by hand: 80 layers, hidden size 8,192, a 32,768-token
context, fp16 (2 bytes).

> **Derivation (KV cache for one stream):** $80 \times 2 \times 8{,}192 \times 32{,}768 \times 2 = 85{,}899{,}345{,}920$ bytes, or 85.9 GB in decimal units. That is half the 168 GB the 70B model's weights need, for a single user's context. Serving 8 such streams at once needs 687 GB of cache, which is why decode serving is often capacity-bound before it is compute-bound.

## Interpreting the exercise

The toy scenarios in this module are deliberately simplified. Real chips have
on-chip SRAM, caches, tensor cores with specific tile shapes, sparsity modes,
interconnect bottlenecks, and software scheduling constraints.

Even so, these formulas are useful because they force the right first question:
is this workload short on math, short on bandwidth, or short on memory capacity?
