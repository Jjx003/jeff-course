If a pretrained protein language model really has absorbed co-evolutionary
signal into its weights — module 10's central claim — then the MSA at inference
time is redundant. You could fold a protein from one sequence, in one forward
pass, with no database search at all.

That is the whole thesis of **ESMFold** (Lin et al., 2023), and it is worth
appreciating how aggressive it is. AlphaFold2's MSA is not a nice-to-have; it is
the input the entire architecture is organised around. ESMFold deletes it.

> **Claim:** Take **ESM-2 3B** — 36 layers, hidden size 2560, trained only on
> individual sequences. Feed its internal representations to a folding trunk in
> place of an MSA. Predict coordinates.

**Pitfall (the single most-repeated error about this model):** ESMFold's
backbone is the **3 B** ESM-2 checkpoint, not the 15 B. Lin et al. studied ESM-2
up to 15 B *as a language model* and found 3 B the best accuracy-per-FLOP for
folding. `facebook/esmfold_v1` on HuggingFace — the model module 19 runs — **is
the paper's model**, not a downgraded deployment variant. The ESM README's own
table settles it: `ESMFold | esmfold_v1 | 48 (+36) | 690M (+3B)` — a 690 M-parameter
folding trunk on top of a 3 B language model.

## Side by side

| Property | AlphaFold2 | ESMFold |
|---|---|---|
| Inputs | sequence + MSA (+ optional templates) | sequence only |
| MSA search | required, minutes to hours | none |
| Co-evolution signal | explicit, via the outer product mean | implicit, in the PLM weights |
| Trunk | 48 Evoformer blocks, ×4 passes | 36-layer ESM-2 3B → 48-block folding trunk, with recycling |
| Structure head | 8 iterations of invariant point attention | 8 IPA blocks |
| Forward pass | ~85 s for 384 residues on a V100 (one model, excluding MSA search) | 14.2 s for 384 residues on a V100 |
| Memory | $O(SL^2)$ attention plus triangle terms | $O(L^2)$ PLM attention plus the trunk |
| CASP14 mean lDDT | **0.85** | **0.68** |
| CAMEO mean lDDT | 0.88 | 0.83 |

**Key idea:** the accuracy gap on hard CASP14 targets is large — 0.85 against
0.68 — and on the easier CAMEO set it nearly closes, 0.88 against 0.83. The
right summary is not "ESMFold is slightly worse". It is **ESMFold is close on
ordinary proteins and well behind on hard ones**, and knowing which kind you
have is most of the decision.

### What those accuracy numbers measure, and what confidence is not

The table mixes three kinds of number. Keep them apart:

- **lDDT** (local Distance Difference Test) is *measured* after the fact,
  against an experimental structure. For each residue, it takes the
  distances to nearby atoms in the true structure and asks how many are
  reproduced in the prediction within small tolerances (0.5, 1, 2 and 4 Å,
  averaged). Simplified toy: a residue has four neighbour distances
  $[5.0, 6.0, 8.0, 9.0]$ Å in the true structure and $[5.2, 6.1, 10.5, 9.4]$
  Å in the prediction. The errors are 0.2, 0.1, 2.5 and 0.4 Å. At a 1 Å
  tolerance three of the four survive, so that residue scores 0.75. Because
  only distances are compared, no superposition is needed. The CASP14 and
  CAMEO figures above are mean lDDT on a 0–1 scale. **CASP** is the blind
  prediction competition held every two years on unreleased structures;
  **CAMEO** is a continuous weekly benchmark that is, on average, easier.
- **pLDDT** is the model's *own guess* of that lDDT, 0–100, made without
  seeing any true structure. It is a confidence, not a measured error. A
  residue can carry pLDDT 90 and still be wrong (overconfident), or carry 60
  and turn out to be right. On average, over many proteins, the two track each
  other, and that average agreement is what makes pLDDT useful.
- **Forward-pass time** is wall-clock seconds on a named GPU (the V100 is an
  NVIDIA data-centre card from 2017). It says nothing about accuracy.

![Ribbon view of myoglobin, the kind of single-chain globular protein both systems predict well](/courses/protein-folding/myoglobin-1mbn.png)

*Structure image from PDBe/RCSB PDB, PDB ID `1MBN`.*

## Where the speed-up actually comes from

The headline number is "up to 60× faster". The defensible one is smaller and
more interesting.

Lin et al. report **14.2 seconds for a 384-residue protein on a V100 — about 6×
faster than a single AlphaFold2 model forward pass**, rising to roughly 60× on
short sequences. Note what that comparison is: forward pass against forward
pass. It already excludes MSA search on both sides.

**Pitfall:** so "removing the MSA search is most of the speed-up" and "ESMFold
is 60× faster" cannot both be about the same number. They are two separate,
compatible facts: the *forward pass* is ~6× faster (and up to 60× on short
inputs) because it is a much simpler computation, and the *end-to-end* pipeline
is faster again by however long your alignment takes — often minutes, sometimes
hours. Quote whichever you mean, and say which.

## Architectural sketch

```mermaid
flowchart TB
    subgraph AlphaFold2
        af_in["Query<br/>sequence"] --> af_msa["MSA search<br/>(slow, database)"]
        af_msa --> af_evo["Evoformer<br/>48 blocks<br/>(MSA + pair)"]
        af_evo --> af_struc["Structure<br/>module, 8 IPA"]
        af_struc --> af_recycle["Recycling<br/>4 trunk passes"]
        af_recycle -.-> af_evo
        af_struc --> af_out["Coordinates"]
    end

    subgraph ESMFold
        esm_in["Query<br/>sequence"] --> esm_plm["ESM-2 3B<br/>36 layers<br/>(weights compress<br/>co-evolution)"]
        esm_plm --> esm_trunk["Folding trunk<br/>48 blocks<br/>+ recycling"]
        esm_trunk --> esm_struc["Structure module<br/>8 IPA"]
        esm_struc --> esm_out["Coordinates"]
    end
```

**Pitfall (the second most-repeated error):** ESMFold is often drawn as "language
model plus a thin decoder, one pass, no recycling". It has a **48-block folding
trunk** and it **does recycle** through it — HuggingFace exposes `num_recycles`
on the model, and recycling here means feeding the trunk's output back in as its
input, exactly as in AlphaFold2. The folding machinery is ~690 M parameters, not
the $10^7$ a "thin decoder" would imply.

What ESMFold actually removes is one thing: the MSA. That is the whole
architectural claim, and it is a better claim than the exaggerated version.

## Complexity, for a single $L$-residue protein

**AlphaFold2**

- MSA search: proportional to database size. Tens of gigabytes scanned, minutes
  of wall-clock.
- Evoformer per block: $O(SL^2 c_h)$ row attention, $O(LS^2 c_h)$ column
  attention, $O(SL^2 c'^2)$ outer product mean, $O(L^3 c_z)$ triangle updates.
- 48 blocks × 4 trunk passes = 192 block evaluations.
- Structure module: $O(L^2)$ per layer, 8 layers.

**ESMFold**

- ESM-2 3B: $O(L^2 d)$ attention per layer with $d = 2560$, 36 layers.
- Folding trunk: 48 blocks with recycling, no $S$ axis anywhere.
- Structure module: 8 IPA blocks.

For a 200-residue protein at $S = 512$: AlphaFold2 lands around $10^{12}$ FLOPs
plus the search; ESMFold around $10^{11}$ and no search. Both numbers are
arithmetic from the shapes, not measurements.

## Where each system wins

Lin et al.'s empirical picture, stated carefully:

**Deep MSAs (>1000 sequences).** AlphaFold2 wins, and by a wide margin on hard
targets. The explicit outer product mean extracts more from a real alignment
than ESM-2's weights hold.

**Shallow MSAs (<32 sequences).** Both degrade, but ESMFold degrades more
gracefully and the gap narrows substantially.

**Pitfall:** ESMFold does **not** overtake AlphaFold2 at low MSA depth. That
claim is repeated constantly — including in earlier versions of this course, and
in module 10 — and the paper contains no result supporting it. AlphaFold2 with a
thin but real alignment still generally leads.

**AlphaFold2 with no MSA at all.** *This* is where ESMFold wins, and it wins
decisively: CASP14 lDDT 0.68 against 0.37. That is the honest, apples-to-apples
version of the argument, and it is what matters practically, because for a
genuinely orphan sequence "run AlphaFold2 with a thin MSA" is not on the menu.

The regime matters more than it sounds. Engineered designs, freshly sequenced
metagenomic proteins, and early-lineage antibodies all have shallow or empty
alignments — and they are disproportionately the proteins people care about
predicting.

> **Try it:** the paper reports that the size of ESMFold's accuracy gap tracks
> one specific quantity. Which?
>
> **Answer:** **ESM-2's perplexity on the target sequence.** Perplexity is
> "average surprise" expressed as a number of choices:
> $\exp(\text{mean of } -\ln p(\text{true residue}))$. Toy: if the model gives
> the correct residue probability 0.5 at every position, perplexity is 2, as
> if it were torn between two letters. At 0.05 everywhere it is 20, close to
> guessing blindly among the 20 amino acids. Where the language
> model finds the sequence unsurprising, ESMFold approaches AlphaFold2; where
> perplexity is high, it falls behind. This is the compressed-database analogy
> paying out precisely: low perplexity means "this protein is well represented
> in what I compressed", and that is exactly when the implicit database can
> substitute for an explicit one. It also gives you a free, cheap confidence
> signal — you can compute perplexity without folding anything.

## The folding trunk, concretely

- Takes ESM-2's per-residue embeddings, $L \times 2560$, **and its attention
  maps** — the maps Rao et al. showed already encode contacts (module 11).
- Initialises single and pair representations from both.
- Runs a 48-block trunk containing a **Seq2Pair** operation, the
  single-sequence analogue of the outer product mean (module 17), and a
  **Pair2Seq** return path.
- Recycles through the trunk.
- Runs 8 blocks of invariant point attention, emits per-residue affine
  transforms, and decodes to atom coordinates.

Notice that this is not "AlphaFold2 with the MSA deleted and nothing put back".
The circuit shape survives; only the sequence axis is gone.

## How ESM-2 learns co-evolution without being shown any

Back to module 10:

1. ESM-2 trains on UniRef50 — about 65 M unique sequences seen, sampled from
   UniRef90 clusters. Many are evolutionary relatives of each other.
2. The MLM objective forces the model to predict each masked residue from
   context.
3. Where the answer depends on co-variation with another position, the only way
   to lower the loss is to develop attention that picks up the correlation.
4. Over billions of steps the attention layers and FFNs come to encode a
   compressed form of what an explicit MSA plus DCA would have computed.

Rao et al. (2021) verified step 4 directly: **ESM-1b's** attention maps recover
residue contacts at MSA-comparable precision, with no structural training
anywhere in the pipeline.

ESMFold is the obvious next move — read that signal out and turn it into
coordinates.

## Honest limitations

**Memory at length.** A 1000-residue protein needs real VRAM even in FP16.
Chunked attention (`model.trunk.set_chunk_size(...)` in the HuggingFace port)
helps and is not free.

**Top-end accuracy.** On deep-MSA targets AlphaFold2 still wins by enough that
for active-site geometry in drug design you would not substitute.

**One output, one modality.** Backbone and side-chain coordinates plus pLDDT.
No function, no complexes, no ensembles.

## Where this went

ESMFold v1 is the model this module dissects, and it is still the cleanest
example of the idea. It is no longer the current model.

In **May 2026** Biohub released **ESMFold2**, MIT-licensed, at
`biohub/ESMFold2`. It is built on **ESM C 6 B** representations, is
diffusion-based and all-atom — proteins plus nucleic acids, modified residues
and small-molecule ligands, so it is an AF3-class model rather than a
protein-only one — and it ships in two variants: ESMFold2, which can run
single-sequence *or* MSA-conditioned, and **ESMFold2-Fast**, single-sequence
only. Biohub claim it meets or exceeds AlphaFold3 on antibody–antigen and
protein–protein complexes. It arrived alongside a rebuilt **ESM Atlas** and a
sparse-autoencoder decomposition of ESM C's representations into interpretable
features. (Biohub do not publish a parameter count for it; figures you see
quoted are secondary.)

**Notation:** the new ESM Atlas is *not* the old ESM Metagenomic Atlas. Same
name, different artefact, and the links in older material point at the old one.

Note what did and did not carry forward. The argument you just learned — a
language model's internal representation standing in for an explicit alignment
— is the one ESMFold2 scales up, and its Fast variant is still single-sequence.
But ESMFold2 also *offers* MSA conditioning, which v1 pointedly did not: the
field's answer to "MSA or language model?" turned out to be "both, on a
switch". Module 29 covers the AF3-class landscape ESMFold2 now belongs to,
including why you should be careful about trusting it.

## Recap

- ESMFold replaces AlphaFold2's MSA search and Evoformer with **ESM-2 3B plus a
  48-block folding trunk** — it keeps recycling, it keeps a pair representation,
  it drops only the alignment.
- Co-evolutionary signal that AlphaFold2 extracts explicitly comes from the
  language model's weights and attention maps instead.
- Speed: **~6× faster per forward pass** at 384 residues, up to ~60× on short
  ones, and much more again end-to-end once you count the MSA search.
- Accuracy: **CASP14 lDDT 0.68 against AlphaFold2's 0.85**; CAMEO 0.83 against
  0.88. ESMFold degrades more gracefully as alignments thin but does not
  overtake — except against AlphaFold2 run with no MSA, where it wins 0.68 to
  0.37.
- The gap tracks **the language model's perplexity on the target**, which is
  both the cleanest statement of the theory and a free confidence signal.

Next: actually run it.
