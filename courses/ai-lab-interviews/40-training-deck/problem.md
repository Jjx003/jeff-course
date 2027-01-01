# Deck: Training, Accounting, and Precision

Fifty-one cards, mainly covering modules 14–16 and 26–28. A few introduce related training topics, such as dropout, sequence packing and data mixtures.

For a number card, do not stop at the formula. Say the calculation and its meaning:

> "Sixteen bytes times 7 billion parameters is 112 GB. That does not fit on one 80 GB GPU, even before activations."

For an explanation card, give the cause and one small example before you turn it over. If you can repeat the sentence but not explain it, mark it as difficult and return to the module.

## Conditions to remember

Short card answers leave out some assumptions:

- **16 bytes per parameter** is Adam state before activations. Mixed precision can still reduce activation memory.
- **The uncorrected first Adam step** is 3.2 times too large with betas 0.9 and 0.999. With 0.9 and 0.95 it is too small.
- **Warmup** limits the combined effect of many early, poorly estimated steps. One parameter's first corrected step is no larger than about the learning rate.
- **Global clipping** preserves the gradient's direction. Adam can still change the final update's direction.
- **Decode intensity equal to batch size** assumes bf16 weights and ignores KV-cache reads.
- **bf16 has nearly fp32's range**, so underflow and overflow are rare rather than impossible.
