## Going deeper

- **Lin et al, 2023** — *Evolutionary-scale prediction of atomic-level protein structure* — [https://www.science.org/doi/10.1126/science.ade2574](https://www.science.org/doi/10.1126/science.ade2574). The ESMFold paper. Section 3 has the head-to-head comparison with AlphaFold2 across MSA depth regimes.
- **Chris Hayduk, *Understanding Protein Language Models*** — [https://www.chrishayduk.com/p/understanding-protein-language-models-e1a](https://www.chrishayduk.com/p/understanding-protein-language-models-e1a). The series covers the ESMFold story and the implicit-MSA argument with extra narrative detail; modules 10 and 15 draw on it too.
- **Jumper et al, 2021** — [https://www.nature.com/articles/s41586-021-03819-2](https://www.nature.com/articles/s41586-021-03819-2). For the AlphaFold2 side of the comparison.
- **Abramson et al, 2024** — *Accurate structure prediction of biomolecular interactions with AlphaFold 3* — [https://www.nature.com/articles/s41586-024-07487-w](https://www.nature.com/articles/s41586-024-07487-w). For comparing to the latest from DeepMind.
- **ColabFold** — [https://github.com/sokrypton/ColabFold](https://github.com/sokrypton/ColabFold). The community-friendly AlphaFold2 alternative with MMseqs2-based MSA search. Worth running once even just to see what an MSA pipeline looks like in practice.
- **ESM Metagenomic Atlas** — [https://esmatlas.com/](https://esmatlas.com/). The original database of 600M+ ESMFold-predicted structures from metagenomic sources, built by Meta's FAIR protein team. A demonstration of the throughput advantage in action. Note the naming collision flagged in problem.md: the 2026 "ESM Atlas" released by Chan Zuckerberg Biohub alongside ESMFold2 is a different, larger artefact.

## Common confusions

### "ESMFold doesn't see *any* MSA, ever?"

Correct. At inference time, ESMFold consumes a single sequence.
During *training*, ESMFold's PLM (ESM-2) was trained on UniRef
sequences which collectively span MSA-like homology relationships,
but the model never saw an explicit MSA — only individual sequences
sampled in batches.

A subtle point: ESM-2 doesn't even use the *fact* that two sequences
are homologous. The training distribution makes homologous sequences
appear with similar contexts, but the model doesn't know which
sequence came from which family.

### "If ESM-2 has implicit co-evolution, why isn't it perfect?"

The information capacity of the weights is finite. ESMFold's ESM-2 3B backbone
is about 12 GB of parameters in FP32; the explicit alignments of the ~65 M
training sequences amount to far more raw data than that. Compression loses
information, and the surprise is how little of the useful part it loses.

The key empirical observation is *how much* is preserved: enough that
ESM-2's contact-prediction accuracy from attention maps is comparable
to MSA-based DCA. Enough, but not perfect. There's a regime where
the explicit MSA still helps (deep MSAs of well-studied families).

### "Could you bridge the two — give ESMFold an MSA at inference?"

Yes, and people have tried. The MSA Transformer (Rao et al, 2021) is
explicitly designed to consume MSAs. ESM-MSA (a variant) does
similarly. These hybrid systems sit between AlphaFold2 and ESMFold
in the speed/accuracy plot.

Empirically, providing an MSA to a large pretrained PLM helps a bit
on deep-MSA proteins and helps not at all on shallow-MSA proteins.
The diminishing returns of MSA augmentation are why the field has
mostly moved on from explicit MSA inputs except for the highest-
accuracy applications.

### "Doesn't a single forward pass mean less reasoning?"

The premise is wrong twice over. ESMFold is not a single pass: its **48-block
folding trunk recycles**, exactly as AlphaFold2's does. And the 36-layer ESM-2
3B backbone is itself doing a great deal of refinement before the trunk starts.

The depth comparison, done honestly:

- AlphaFold2: 48 Evoformer blocks × 4 trunk passes = 192 block evaluations,
  plus 8 IPA iterations.
- ESMFold: 36 PLM layers, then 48 trunk blocks with recycling, plus 8 IPA
  iterations.

These are the same order of magnitude. ESMFold is not a shallower system; it is
a system fed by a different kind of input.

### "How big is the structure module compared to the PLM?"

The PLM dominates, but not by as much as you may have read. ESMFold's folding
machinery — the 48-block trunk plus the structure module — is about **690 M
parameters** on top of the 3 B language model. That is roughly a fifth of the
total, not the $10^7$-scale "thin decoder" the summaries describe. Calling
ESMFold "ESM-2 with a head bolted on" understates the folding half by an order
of magnitude.

So "fold a protein with ESMFold" is *not* "run ESM-2 and decode". It is "run
ESM-2, then run a substantial AlphaFold2-shaped trunk on what comes out".

## Things to do before module 18

Module 18 actually loads ESMFold and runs it on a small peptide.
Things to confirm before you start:

1. You have ~16 GB of free disk space for the ESMFold + ESM-2
   weights.
2. You have a GPU with $\ge 8$ GB VRAM (16 GB strongly recommended).
   CPU inference is technically possible but very slow for ESMFold.
3. You're comfortable with PyTorch's `model.eval()` /
   `torch.no_grad()` idioms (we used them in modules 11-13).

The exercise will pre-arrange the input sequence and the chunk-size
flag for OOM protection. If your GPU has less than 16 GB, you can
still run the exercise on the recommended 30-residue peptide; longer
sequences may need to be skipped.
