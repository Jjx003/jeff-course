# Drill: Model Accounting

Practise the estimates from module 13 until you can choose the formula without hesitation.

## One prompt, step by step

*"A model has 32 layers, 8 KV heads and head size 128, in bf16. How many KB of KV cache per token?"*

1. Keys and values: 2.
2. Numbers per token: $2\times32\times8\times128=65{,}536$.
3. Two bytes each: $131{,}072$ bytes.
4. Divide by 1000: **131 KB**.

## Conventions

- 1 KB is $10^3$ bytes and 1 GB is $10^9$ bytes.
- Context "4k" means $4\times1024$ tokens. Vocabulary "128k" means 128,000 entries.
- Enter a whole number. The unit is already shown.

| Prompt asks for | Use |
|---|---|
| Parameters, without embeddings | $12Ld^2$ |
| Embedding plus untied output table | $2Vd$ |
| Training work | $6ND$ FLOPs |
| Inference work | $2N$ FLOPs per token |
| Training days | work ÷ (GPUs × $9.9\times10^{14}$ × 0.4) ÷ 86,400 |
| Weights | 2 bytes per parameter in bf16; 0.5 in int4 |
| Adam state with an fp32 master | 16 bytes per parameter |
| 8-bit Adam, bf16 weights and gradients, no master | $2+2+1+1=6$ bytes per parameter |
| KV cache, one sequence | $2LGd_hS\times$ bytes per number |
| Cache reduction from GQA | $H/G$ |
| Extra causal-attention work | $S/(12d)$, as a percentage of $6ND$ |
| Logits in fp32 | $bSV\times4$ bytes |
| LoRA on four $d\times d$ matrices per layer | $4L\times2rd$ parameters, where $r$ is the rank |
| Minimum GPUs | total GB ÷ (80 × 0.9), rounded up |

LoRA replaces a full matrix update with two thin matrices of shapes $(d,r)$ and $(r,d)$. Each pair has $2rd$ parameters, which is where that row comes from.

## Target

85% on 20 prompts in 150 seconds. On your first round, ignore the clock and write the units. Clear the target twice, then return a week later. If you miss a prompt, check whether the formula, the unit or the multiplication went wrong.
