# Study guide

## Argue the central question

Write the "scale replaces alignment" argument in three sentences and the rebuttal
in three sentences, then write the synthesis in two. The synthesis worth landing
on: a language model is a compressed, amortised alignment — same information,
stored in weights rather than computed per query, with coinciding failure modes.

If you can produce all eight sentences, you can hold your own in the most common
argument in this part of the field.

## Retrieval prompts

- Write the masked language modelling objective and name three things the model
  must learn to minimise it.
- Write the zero-shot variant effect score and explain, physically, why it
  correlates with fitness.
- What does ESMFold give up and what does it gain? Where does its speed advantage
  actually come from?
- Define grammaticality and semantic change, and explain why escape needs both.
- How are contacts read out of attention, and what does that experiment not show?
- Why is model likelihood unsuitable for comparing different proteins?

## Common traps

- **"The network is faster than AlphaFold2."** Most of AlphaFold2's wall-clock
  time is the database search. That is what ESMFold removes.
- **Expecting language models to close the gap at low MSA depth.** They degrade in
  the same regime for a related reason; the advantage is coverage and throughput.
- **Treating perplexity as a capability measure.** It is dominated by easy
  positions and by large families.
- **Reading probing results as proof of mechanism.** Linear decodability under
  supervision shows information is present, not how it is used.
- **Using raw likelihood across proteins.** It is biased by phylogenetic sampling.
- **Forgetting ESM-MSA-1b.** At comparable compute, using the alignment explicitly
  won — an inconvenient data point for the clean scaling story.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Masking rate | ~15% |
| ESM-1b / ESM-1v | 650 M parameters |
| ESM-2 largest | 15 B parameters |
| ESM Metagenomic Atlas | >600 M predicted structures |
| ESMFold vs AF2 | several TM-score points lower on average |
| Training corpus | UniRef, $10^7$–$10^8$ sequences |

## Productive extension

Take a protein with published deep mutational scanning data and compute zero-shot
scores for every single mutant with an available language model. Correlate against
the measured fitness, then break the correlation down by position: which positions
does the model get right, and which does it miss?

You will typically find it does well at buried and catalytic positions and poorly
at positions whose effect depends on a binding partner or a post-translational
modification — that is, wherever fitness depends on something outside the
sequence. That breakdown is a much better description of what a protein language
model knows than any aggregate correlation coefficient.
