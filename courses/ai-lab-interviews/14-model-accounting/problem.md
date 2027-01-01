# Accounting: Parameters, FLOPs, and Memory

"Could you fine-tune a 70B model on one machine with eight 80 GB GPUs?"

You can answer with two multiplications. Full fine-tuning with Adam commonly needs 16 bytes for each parameter:

$$70\times10^9\ \text{parameters} \times 16\ \frac{\text{bytes}}{\text{parameter}} = 1120\ \text{GB}$$

The machine has $8\times80=640$ GB. The answer is no, unless you change the method. This module teaches you to produce answers like that, state the assumptions behind them, and know which assumption to question first.

## Symbols

| Symbol | Meaning | Example: Llama-2 70B |
|---|---|---|
| $N$ | number of parameters in the model | about $7\times10^{10}$ |
| $L$ | number of layers | 80 |
| $d$ | model width: numbers in each token's vector | 8192 |
| $V$ | vocabulary size | 32,000 |
| $H$ | query heads per layer | 64 |
| $G$ | key/value heads per layer ($G=H$ without grouping) | 8 |
| $d_h$ | numbers per head | 128 |
| $b$ | sequences in a batch | you choose |
| $S$ | tokens per sequence | you choose |
| $D$ | total tokens processed in training | about $2\times10^{12}$ |

A **FLOP** is one floating-point operation, such as one multiply or one add. **FLOPs** is an amount of work. **FLOP/s** is a speed.

## The formulas

Use this table as a reference after reading the theory, which builds each row from a small example.

| Quantity | Estimate | Where it comes from |
|---|---|---|
| Parameters | $N \approx 12Ld^2 + Vd$ | $4d^2$ attention and $8d^2$ feed-forward per layer, plus embeddings |
| Training FLOPs | $C \approx 6ND$ | 2 forward and 4 backward, per parameter per token |
| Inference FLOPs | $2N$ per token | forward only |
| Weight memory | $N \times$ bytes per parameter | 2 for bf16, 1 for int8, 0.5 for int4 |
| Adam training state | $16N$ bytes | parameter copies, gradient and two running averages |
| KV cache | $2LGd_h\,bS \times$ bytes per number | one key and one value per layer, head and token |
| Activation memory | $\approx s\,bSdL$ bytes | $s$ is roughly 10–30 bytes, depending on what is saved |
| Attention scores | $bHS^2$ numbers per layer | one score per pair of tokens per head |

## What gets asked

- How much memory does a 7B model need to train? To fine-tune? To serve?
- How many GPUs does a 70B model need at 128k context and batch 32?
- How long would a pretraining run take on 1024 H100s?
- Where does the memory go in a training step?
- You have 80 GB. What is the largest model you can fully fine-tune? LoRA fine-tune? Serve?

![Two panels. Left: stacked parameter counts for four models split into attention, FFN and embeddings. Right: embeddings as a percentage of parameters, 31% for GPT-2 small down to under 1% for Llama-2 70B.](/courses/ai-lab-interviews/params-breakdown.svg)

## How to give an estimate

1. Name the formula and your assumptions.
2. Carry the units: bytes per parameter × parameters = bytes.
3. Round, and say that you rounded.
4. Say what you left out and whether it could change the answer.

This course uses decimal units for memory: 1 GB is $10^9$ bytes. Context lengths such as 4k and 128k mean 4096 and 131,072 tokens. Vocabulary sizes such as 128k mean 128,000.
