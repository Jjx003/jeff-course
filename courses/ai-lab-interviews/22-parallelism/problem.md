# Parallelism and Distributed Training

"What is 5D parallelism?" is a real rapid-fire question, and a list is only half the answer. Say what each axis splits, what the devices must then send each other, and when you would reach for it.

You are unlikely to implement a parallelism strategy in an interview. You are quite likely to reason about one.

## Why split at all

Training a 7B model with Adam takes about 16 bytes per parameter:

| Per parameter | Bytes |
|---|---|
| bf16 weight | 2 |
| bf16 gradient | 2 |
| fp32 master copy of the weight | 4 |
| two fp32 Adam moments | 8 |

That is $7\times10^9 \times 16 = 112$ GB before storing any activations, more than an 80 GB GPU holds. Even when a model fits, one GPU may take years. Splitting solves both problems but creates a new one: the pieces must communicate.

## The five axes

A **collective** is a communication step that a whole group of devices performs together; the names are defined below. K and V are attention's keys and values.

| Axis | What is split | Communication | When to use it |
|---|---|---|---|
| **Data** | the batch | all-reduce of gradients, once per step | first |
| **Tensor** | matrices within a layer | two all-reduces per layer in forward, two in backward | when a layer or model will not fit; keep on fast links |
| **Pipeline** | layers across devices | activations sent to the next stage, gradients sent back | across nodes, when the model will not fit |
| **Context** | the sequence | every query must reach all earlier K and V | very long context |
| **Expert** | mixture-of-experts (MoE) experts | all-to-all token routing | MoE models |

## The prerequisite: collectives

Everything above is built from six operations: broadcast, reduce, all-reduce, all-gather, reduce-scatter and all-to-all. The three below matter most. Each row is one device; the left is what it starts with, the right what it ends with.

```mermaid
flowchart TB
  subgraph AR["all-reduce"]
    direction LR
    A1["a"] --> R1["a+b+c+d"]
    B1["b"] --> R2["a+b+c+d"]
    C1["c"] --> R3["a+b+c+d"]
    D1["d"] --> R4["a+b+c+d"]
  end
  subgraph AG["all-gather"]
    direction LR
    A2["a"] --> G1["abcd"]
    B2["b"] --> G2["abcd"]
    C2["c"] --> G3["abcd"]
    D2["d"] --> G4["abcd"]
  end
  subgraph RS["reduce-scatter"]
    direction LR
    A3["a1a2a3a4"] --> S1["sum of all _1"]
    B3["b1b2b3b4"] --> S2["sum of all _2"]
    C3["c1c2c3c4"] --> S3["sum of all _3"]
    D3["d1d2d3d4"] --> S4["sum of all _4"]
  end
```

The identity worth knowing is **all-reduce = reduce-scatter + all-gather**. With two devices holding gradients `[1, 2]` and `[10, 20]`:

1. Reduce-scatter leaves device 0 with `[11]` and device 1 with `[22]`. Each has one finished piece of the sum.
2. All-gather shares the pieces, so both hold `[11, 22]`. That is the all-reduce result.

Both halves move the same number of bytes. The theory section uses this to show why ZeRO stage 2 saves memory at no extra communication.

## What gets asked

- What is 5D parallelism? Which do you reach for first?
- Why does tensor parallelism have to stay inside a node?
- What is the pipeline bubble and how do you shrink it?
- Explain ZeRO stages 1, 2, 3.
- What is the difference between ZeRO-3 and FSDP?
- How do you shard a 70B model across 8 GPUs?
