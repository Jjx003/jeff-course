# Collective Operations

## Count the bytes

Every strategy in this module answers two questions: what gets split, and what must be sent as a result? The second usually decides whether the strategy is any good.

An H100 can do about $10^{15}$ FLOP/s, but its links to other GPUs carry at most about $10^{12}$ bytes/s. In the time it takes to send one byte, the GPU could have done roughly a thousand operations. So judge a scheme by the bytes on the wire as well as the FLOPs.

In the table, $N$ is the size in bytes of the **full** tensor and $P$ is the number of devices. (In the scaling-laws module $N$ meant parameters.)

![Four rows, one per collective, each showing what three GPUs hold before and after: broadcast, all-reduce, all-gather and reduce-scatter.](/courses/ai-lab-interviews/collectives.svg)

| Operation | Effect | Bytes sent per device |
|---|---|---|
| **broadcast** | copy one device's tensor to all | about $N$ |
| **reduce** | sum all devices' tensors onto one | about $N$ |
| **all-reduce** | sum, result on every device | $2N(P-1)/P$ |
| **all-gather** | join every shard, result on every device | $N(P-1)/P$ |
| **reduce-scatter** | sum, each device keeps one shard | $N(P-1)/P$ |
| **all-to-all** | every device sends a different piece to every other | $N(P-1)/P$ |

> **Worked example (where $2N(P-1)/P$ comes from):** Four GPUs all-reduce an 8 GB gradient. Arrange them in a ring and cut the tensor into $P = 4$ pieces of 2 GB.
>
> - **Reduce-scatter:** in each of $P-1 = 3$ steps, every GPU passes one 2 GB piece to its neighbour, which adds its own values. Each GPU sends $3 \times 2 = 6$ GB and ends with one fully summed piece.
> - **All-gather:** 3 more steps pass the finished pieces around. Another 6 GB.
>
> Total: 12 GB per GPU. The formula gives $2 \times 8 \times 3/4 = 12$.

For large $P$, $(P-1)/P$ approaches 1: think $2N$ for an all-reduce and $N$ for an all-gather. Per-device traffic barely grows with the group, which is why rings scale. Latency does grow, since there are more steps.

**Key idea (the identity to state out loud):** all-reduce = reduce-scatter + all-gather.

# Data Parallelism

Copy the whole model to every device, give each a different part of the batch, and all-reduce the gradients before the optimizer step. Averaging them (sum, then divide by $P$) makes every copy take the same step one large batch would.

Communication happens once per step and can overlap with the backward pass. The limit is memory: every device holds all 16 bytes per parameter.

## ZeRO

Those copies are redundant. ZeRO splits them across devices in three stages. Below, $\Psi$ is the number of parameters **in billions**, so bytes per parameter times $\Psi$ gives GB. The numbers are for 7B on $P = 8$ GPUs, before activations.

| | Sharded | GB per GPU | 7B, 8 GPUs |
|---|---|---|---|
| Plain data parallel | nothing | $16\Psi$ | 112 |
| **Stage 1** | optimizer state (12 bytes) | $4\Psi + 12\Psi/P$ | $28 + 10.5 = 38.5$ |
| **Stage 2** | + gradients (2 bytes) | $2\Psi + 14\Psi/P$ | $14 + 12.25 = 26.25$ |
| **Stage 3** | + weights (2 bytes) | $16\Psi/P$ | 14 |

**Stage 1.** Each device keeps the fp32 master weights and both Adam moments for $1/P$ of the parameters, updates only those, then all-gathers the new weights. This is the biggest saving: 12 of the 16 bytes.

**Stage 2.** A device only needs the gradients for the parameters it updates, so the gradient all-reduce becomes a reduce-scatter.

**Stage 3.** Weights are sharded too. Just before a layer runs, its weights are all-gathered; afterwards the copy is freed. This happens in the forward pass and again in the backward pass.

Now count the communication, using $G$ for the full size in bytes of the gradients, which equals the size of the bf16 weights:

| | Gradients | Weights | Total |
|---|---|---|---|
| Plain data parallel | all-reduce: $2G$ | none | $2G$ |
| Stages 1 and 2 | reduce-scatter: $G$ | all-gather updated: $G$ | $2G$ |
| Stage 3 | reduce-scatter: $G$ | all-gather, forward and backward: $2G$ | $3G$ |

**Key idea:** Stage 2 is free because the second half of the all-reduce is not simply dropped. The all-gather carries *updated weights* instead of gradients, and they are the same size. Stage 3 adds one more all-gather, so it costs $3G/2G = 1.5$x, about 50% more. (A stage-1 implementation that keeps the full gradient all-reduce pays $3G$ as well.)

**FSDP** (Fully Sharded Data Parallel) is PyTorch's native implementation of the stage-3 idea. It is organized around wrapping modules, where DeepSpeed's ZeRO-3 is organized around the optimizer. In full-shard mode they use the same basic algorithm.

# Tensor Parallelism

Split the weight matrices themselves, so several devices compute one layer together.

## The FFN, done right

Take $Y = \mathrm{GeLU}(XA)B$. $X$ has shape (tokens, $d$), $A$ expands $d$ to $d_{ff}$, and $B$ maps $d_{ff}$ back to $d$. With two devices:

- Split $A$ by **columns**: $A = [A_1, A_2]$, each $d \times d_{ff}/2$. Device $i$ computes $XA_i$, which is half of the hidden *features*, each one complete.
- Split $B$ by **rows** to match: $B_i$ has shape $d_{ff}/2 \times d$. Device $i$ computes $\mathrm{GeLU}(XA_i)B_i$, a full-size but partial result.
- One all-reduce adds them: $Y = \mathrm{GeLU}(XA_1)B_1 + \mathrm{GeLU}(XA_2)B_2$.

Why not split $A$ by rows? Then each device holds only part of the *sum* behind every hidden value, and a nonlinearity cannot be applied to parts. With ReLU for easy numbers, let the true value be $3 + (-2) = 1$:

- correct: $\mathrm{ReLU}(3 + (-2)) = 1$
- applied to the parts: $\mathrm{ReLU}(3) + \mathrm{ReLU}(-2) = 3 + 0 = 3$

You would have to communicate *before* the nonlinearity.

**Key idea:** Column-then-row needs one all-reduce per FFN in the forward pass, because every hidden value is complete on some device. SwiGLU works the same way: split both the gate and up projections by columns.

## Attention

Give each device some of the heads. $W_Q, W_K, W_V$ are split by columns, $W_O$ by rows, and one all-reduce combines the outputs.

## The constraint

That makes two all-reduces per layer in the forward pass and two in the backward: $80 \times 4 = 320$ per step for 80 layers. Computation usually has to wait for each one.

> **Worked example (why TP stays on fast links):** One 8,192-token sequence with $d = 8192$ in bf16 has activations of $8192 \times 8192 \times 2 \approx 134$ MB. An all-reduce over 8 GPUs sends $2 \times 134 \times 7/8 \approx 235$ MB per GPU.
>
> | Link | Each direction | One all-reduce | 320 per step |
> |---|---|---|---|
> | NVLink (H100) | 450 GB/s | 0.52 ms | 0.17 s |
> | InfiniBand, 400 Gb/s | 50 GB/s | 4.7 ms | 1.5 s |
>
> This is a best case that ignores latency. NVLink's advertised 900 GB/s counts both directions.

So **tensor parallelism stays inside the NVLink domain**, the group of GPUs joined by NVLink. On a standard server that is 8 GPUs, hence the common degree of 8. Rack-scale systems such as GB200 NVL72 join 72 GPUs, so the modern rule is "inside the NVLink domain" rather than "inside the node".

**Sequence parallelism** is the usual companion. Tensor parallelism leaves norms and dropout duplicated on every device, including their saved activations. Splitting those along the token axis removes the duplication. Each all-reduce becomes a reduce-scatter before the norm and an all-gather after it: same bytes, less memory.

# Pipeline Parallelism

Give consecutive layers to different devices. With 80 layers and 4 stages, stage 0 runs layers 0–19, stage 1 runs 20–39, and so on. Activations flow forward and gradients flow back.

Only the activations at a stage boundary are sent: one 134 MB tensor each way per boundary in the example above, not hundreds of all-reduces. That makes it a good axis for slower links between nodes.

## The bubble

A stage cannot start until the previous one produces something. So the batch is cut into $M$ **microbatches** that flow through $P$ stages. With $P = 4$ and $M = 4$, where digits are microbatches and dots are idle:

```
time slot   1 2 3 4 5 6 7
stage 0     1 2 3 4 . . .
stage 1     . 1 2 3 4 . .
stage 2     . . 1 2 3 4 .
stage 3     . . . 1 2 3 4
```

Each stage works for 4 of 7 slots and idles for 3. In general a pass takes $M + P - 1$ slots, of which $P - 1$ are idle:

$$\text{bubble} = \frac{P-1}{M+P-1}$$

Here that is $3/7 = 43\%$. With $M = 32$ it is $3/35 = 8.6\%$. The backward pass has the same shape in reverse.

**Ways to shrink it:**

- **More microbatches.** Simple, but each one's activations must be kept until its backward pass.
- **1F1B (one forward, one backward).** Start backward passes as soon as possible and alternate. The bubble formula is unchanged, but far fewer activations are held, so you can afford a larger $M$.
- **Interleaved stages.** Give each device several separate chunks of layers. With $v$ chunks per device the bubble time shrinks by about $v$, at the cost of $v$ times as many boundary transfers.
- **Zero-bubble schedules.** Split the backward pass in two. The gradient for a layer's *input* is needed by the previous stage at once; the gradient for its *weights* is not, so it can fill idle slots.

# Context and Expert Parallelism

**Context parallelism** splits one long sequence across devices: with 1M tokens on 8 devices, each holds 125k. Norms and FFNs treat tokens independently, so they need no communication. Attention does, because a query on device 7 may need keys and values from devices 0–7. Gathering all K and V works but costs memory. **Ring Attention** passes K and V blocks around a ring instead, computing on one block while the next arrives.

**Expert parallelism** puts different MoE experts on different devices. Each token goes to the devices holding its chosen experts and the results come back, so there is an all-to-all in each direction. Two things make this hard:

- Every device talks to every other. A ring uses only neighbour links, but all-to-all sends traffic across the whole network, including its slowest links. Its byte count per device is no higher than an all-gather's; the *pattern* is what strains the network.
- If one expert is popular, its device finishes late and everyone waits. Load balancing is therefore a speed issue as well as a quality one.

DeepSeek-V3 is a useful public example. It overlaps this communication with computation and limits how many nodes each token's experts can span.

# Putting It Together

A common large-run configuration:

```
tensor parallel   = 8      inside the NVLink domain
pipeline parallel = 4..16  across nodes
data parallel     = the rest, with ZeRO-1
sequence parallel = on, alongside TP
```

The degrees multiply: TP 8 × PP 4 × DP 16 uses 512 GPUs. Each model copy spans $8 \times 4 = 32$ of them.

The reasoning to state:

1. **Data parallel + ZeRO-1 first.** Cheapest, and it shards three quarters (12/16) of the training state.
2. **Tensor parallel next, capped at the NVLink domain.** It splits weights, gradients, optimizer state and the activations inside each layer.
3. **Pipeline parallel across nodes.** Few bytes, but you pay with the bubble and scheduling complexity.
4. **Context parallel only if the sequence demands it.**
5. **Expert parallel only if the model is an MoE.**

To check how well a setup works, look at **MFU** (model FLOPs utilization): useful model FLOP/s divided by the hardware's peak. Large runs often reach 30–50%. At 15%, look first for communication trouble, such as a TP group crossing nodes, then small batches and the pipeline bubble.

## Worked: 70B on 8x80 GB

> **Worked example:** Training state is $70 \times 16 = 1120$ GB. The node has $8 \times 80 = 640$ GB. It does not fit, and no sharding scheme changes that total.
>
> - **TP 8:** $1120/8 = 140$ GB per GPU. Over.
> - **ZeRO-3 over 8:** also 140 GB. Over.
> - **TP 8 + ZeRO-1:** no further help. ZeRO shards across *copies* of the model, and TP 8 on 8 GPUs leaves one copy.
> - **LoRA:** freeze the base and train small low-rank adapters. The base needs only its bf16 weights: $70 \times 2 = 140$ GB, or 17.5 GB per GPU split 8 ways. Adapter state is small, leaving room for activations. This is the usual single-node answer.
> - **Full fine-tuning on more nodes:** $1120/16 = 70$ GB per GPU on two nodes is too tight once activations are added. Four nodes give 35 GB. Use TP inside each node with pipeline, or ZeRO-3/FSDP, across them.

CPU offloading or a smaller optimizer state can change the answer, at a cost in speed or training behaviour.

For **inference**, 70B needs only the 140 GB of weights plus the KV cache (the stored keys and values of earlier tokens). Two 80 GB GPUs hold the weights with 20 GB to spare; four give the cache useful room.
