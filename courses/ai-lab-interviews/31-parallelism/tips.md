# Rapid-Fire Answers

**"What is 5D parallelism?"**
> Data, tensor, pipeline, context and expert. Data splits the batch and all-reduces gradients once per step. Tensor splits matrices inside a layer, with two all-reduces per layer in each direction, so it stays on fast links. Pipeline splits layers and sends only boundary activations, but has an idle bubble. Context splits the sequence, so attention must move K and V between devices. Expert splits MoE experts and needs all-to-all routing.

**"Why does tensor parallelism stay inside a node?"**
> Two all-reduces per layer, forward and backward: 320 per step at 80 layers, and computation waits for them. An H100's NVLink gives 450 GB/s each way; a 400 Gb/s InfiniBand link gives 50. The precise boundary is the NVLink domain, which can now be a whole rack.

**"Why column-then-row for the FFN split?"**
> Splitting the up projection by columns gives each device complete hidden values, so it can apply the nonlinearity locally. Splitting the down projection by rows matches, and one all-reduce adds the partial outputs. Splitting the first matrix by rows leaves partial sums, and $f(a) + f(b)$ is not $f(a+b)$, so you would need a collective before the nonlinearity too.

**"ZeRO stages?"**
> Stage 1 shards the optimizer state, 12 of 16 bytes per parameter. Stage 2 also shards gradients: reduce-scatter the gradients, then all-gather the updated weights, which together move the same bytes as the original all-reduce. Stage 3 also shards weights and gathers each layer's in both passes, so communication goes from $2G$ to $3G$, where $G$ is the gradient size. That is 50% more.

**"What is the pipeline bubble?"**
> The idle fraction while stages wait for work: $(P-1)/(M+P-1)$ for $P$ stages and $M$ microbatches. Four stages and four microbatches idle 3 of 7 slots, or 43%. More microbatches shrink it, and 1F1B makes those affordable in memory. Interleaving and zero-bubble schedules shrink it further.

**"How would you shard a 70B model for training on one 8-GPU node?"**
> For full fine-tuning in GPU memory, I can't: 1,120 GB of state against 640 GB. Any even split is 140 GB per GPU. On one node I would train LoRA adapters on a frozen bf16 base, 17.5 GB per GPU split 8 ways. Full fine-tuning needs about four nodes, with TP inside each and pipeline or ZeRO-3 across them.

# Traps

- **Listing the five axes without their communication costs.** The costs are the content.
- **Saying pipeline parallelism has no communication.** It has little, and it has a bubble.
- **Saying ZeRO-2 is free because it skips half the all-reduce.** It still does an all-gather, of updated weights. That is why the total is *unchanged* rather than halved.
- **Adding ZeRO to a single TP group.** ZeRO removes redundancy between data-parallel copies. With one copy there is nothing to remove.
- **Treating ZeRO-3 and FSDP as different ideas.** They come from different libraries and share the basic algorithm.
- **Forgetting that TP also splits activations inside each layer**, not only weights.
- **Ignoring load imbalance in MoE.** One overloaded expert makes every device wait.
- **Mixing units.** Network links are quoted in gigabits: 400 Gb/s is 50 GB/s.

# Further Reading

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) — an excellent full treatment, with the arithmetic worked through.
- [Megatron-LM](https://arxiv.org/abs/1909.08053) — the tensor-parallel FFN and attention splits.
- [ZeRO](https://arxiv.org/abs/1910.02054) — memory and communication for all three stages.
- [GPipe](https://arxiv.org/abs/1811.06965) and [PipeDream](https://arxiv.org/abs/1806.03377) — pipeline schedules and the bubble.
- [Ring Attention](https://arxiv.org/abs/2310.01889) — context parallelism.
- The **Model Optimization Systems** track has a coding module that builds a tensor-parallel block and verifies it against its unsharded twin.
