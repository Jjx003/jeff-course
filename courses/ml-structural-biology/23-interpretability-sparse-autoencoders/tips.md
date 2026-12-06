# Study guide

## Build the evidence ladder

For a claimed interpretable feature, list the checks in increasing order of
strength:

1. It activates on inputs a human would group together.
2. It achieves high F1 against a curated annotation, with a held-out split.
3. It beats a random-direction baseline in the same activation space.
4. It reproduces across SAE training seeds.
5. Steering it changes model output in the direction the description predicts.
6. Ablating it degrades the corresponding capability.
7. An experimental test confirms the biology the feature implies.

Most papers reach 2 or 3, good ones reach 5, and 7 is rare. Knowing where a claim
sits on this ladder is the whole skill.

## Retrieval prompts

- State the superposition hypothesis and the geometric fact that makes it
  possible.
- Write the sparse autoencoder objective and say what each term prevents.
- What does the reconstruction–sparsity curve show, and why is it the comparable
  quantity across papers?
- What is feature splitting and why does it make feature counts ambiguous?
- Why is best-threshold F1 against annotations optimistic, and what baseline
  fixes it?
- Why is causal intervention necessary given a good correlational match?
- Why $\ell_1$ rather than $\ell_0$, and what artefact does that relaxation
  introduce?

## Common traps

- **Looking at neurons.** Superposition means features are directions, not
  neurons.
- **Comparing feature counts across expansion factors.** Not a comparison.
- **Reading "most features are unannotated" as discovery.** It is equally
  consistent with artefact; annotation coverage bounds what can be checked.
- **Accepting an F1 without a null baseline.** Searching thousands of features
  against hundreds of annotations will find matches by chance.
- **Treating an LLM-generated feature description as a finding.** It is a
  hypothesis with the reliability of the describing model.
- **Forgetting Swiss-Prot's own bias.** It over-represents well-studied organisms
  and proteins, in the same way the PDB does.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| ESM-2 hidden dimension | 320 for the 8 M model (InterPLM's main results), 1280 for the 650 M |
| SAE expansion factor | typically 8–32× |
| Active features per residue ($\ell_0$) | order of tens |
| Near-orthogonal directions in $\mathbb{R}^d$ | grows as $\exp(c\epsilon^2 d)$ |
| InterPLM, features vs neurons | up to 2,548 interpretable features per layer across 143 Swiss-Prot concepts, against at most 46 interpretable neurons across 15 |
| InterPLM training data | SAEs on layers 1–6 of ESM-2-8M, 5 M UniRef50 sequences |

## Productive extension

Take a small open protein language model and train a sparse autoencoder on one
layer's activations — the code is a few hundred lines and it runs on a single
GPU. Then do two things: match features against any annotation set you can get,
and train a second SAE with a different seed and check how many features are
shared.

The seed-stability number is the one that will surprise you, and it is the check
most often skipped in published work. Having measured it yourself gives you the
right prior when reading the next interpretability paper.
