## The reading list this track is built on

The seminar version of this course assigns two or three papers a week and asks
students to present them. This track compresses the same material into
self-contained modules, but the papers remain the spine. Reading them is not
optional if you want the seminar experience rather than the summary; the modules
are written to make each paper readable rather than to replace it.

| Module | Primary papers |
|---|---|
| 2 | Dill, Ozkan, Shell, Weikl, *The Protein Folding Problem*, Annu. Rev. Biophys. 2008 |
| 5 | Senior et al., *Improved protein structure prediction using potentials from deep learning*, Nature 2020; Ingraham et al., *Learning Protein Structure with a Differentiable Simulator*, ICLR 2019; Yang et al., trRosetta, PNAS 2020 |
| 6 | Jumper et al., *Highly accurate protein structure prediction with AlphaFold*, Nature 2021 |
| 7 | Abramson et al., *Accurate structure prediction of biomolecular interactions with AlphaFold 3*, Nature 2024 |
| 11–12 | Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020 |
| 13 | Jing, Berger, Jaakkola, *AlphaFold Meets Flow Matching for Generating Protein Ensembles*, ICML 2024 |
| 15 | Ingraham et al., *Generative models for graph-based protein design*, NeurIPS 2019; Hsu et al., *Learning inverse folding from millions of predicted structures* (ESM-IF1), ICML 2022; Dauparas et al., ProteinMPNN, Science 2022 |
| 16 | Pacesa et al., *One-shot design of functional protein binders with BindCraft*, Nature 2025; Didi et al., *Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute* (Proteina-Complexa), ICLR 2026 |
| 17 | Ingraham et al., *Illuminating protein space with a programmable generative model* (Chroma), Nature 2023 |
| 18–19 | Zhong et al., *Reconstructing continuous distributions of protein structure from cryo-EM images*, ICLR 2020; Zhong et al., *CryoDRGN*, Nature Methods 2021 |
| 20 | Levy et al., *CryoDRGN-AI*, Nature Methods 2025; Jamali et al., *Automated model building and protein identification in cryo-EM maps* (ModelAngelo), Nature 2024; Raghu et al., *Multiscale guidance of protein structure prediction with heterogeneous cryo-EM data* (CryoBoltz), NeurIPS 2025 |
| 22 | Rives et al., PNAS 2021; Lin et al., *Evolutionary-scale prediction of atomic-level protein structure with a language model* (ESM-2/ESMFold), Science 2023; Hie et al., *Learning the language of viral evolution and escape*, Science 2021 |
| 23 | Simon & Zou, *InterPLM*, Nature Methods 2025 |
| 24 | Brixi et al., *Genome modelling and design across all domains of life with Evo 2*, Nature 2026 |
| 25 | Lewis et al., *Scalable emulation of protein equilibrium ensembles with generative deep learning* (BioEmu), Science 2025; Noé et al., *Boltzmann generators*, Science 2019 |
| 27 | Mitchener et al., *Kosmos: An AI Scientist for Autonomous Discovery*, arXiv 2025 |

Useful secondary sources referenced throughout: Mohammed AlQuraishi's CASP13 and
CASP14 commentaries, Simon and Silberg's *The Illustrated AlphaFold*, and Singer
& Sigworth's review of computational methods for single-particle cryo-EM.

## The thousandfold gap, quantified

The claim that sequence data dwarfs structure data is worth pinning to numbers,
because it is the economic fact that drives the field's architecture choices.

| Resource | Approximate size (late 2026) | Growth |
|---|---|---|
| UniProtKB/TrEMBL (unreviewed sequences) | $\sim 1.5 \times 10^8$ entries | see the note below — this one is not monotonic |
| UniRef50 (clustered at 50% identity) | $\sim 4.1 \times 10^7$ clusters | includes selected UniParc records, so it need not move with TrEMBL |
| Metagenomic collections (BFD, MGnify) | $\sim 10^9$–$10^{10}$ sequences | growing fastest of all |
| Protein Data Bank (experimental structures) | $\sim 2.6 \times 10^5$ entries | $1.5$–$1.8\times10^4$/year, roughly linear |
| Distinct folds (CATH topologies, experimental) | $\sim 1.4 \times 10^3$ | close to flat since ~2010 |

Check these numbers before quoting them. (The sequence rows are from UniProt
release 2026_04, November 2026: TrEMBL $1.54\times10^8$, UniRef50
$4.12\times10^7$. The PDB passed 250,000 entries in March 2026.)

**Pitfall:** Reading a database size as a measurement of nature. TrEMBL passed
$2.5\times10^8$ accessions and then **shrank** — it still held about
$2.0\times10^8$ in January 2026 and $1.5\times10^8$ by November — as UniProt
restricted UniProtKB to reference-proteome proteins. A database size is a
curation policy as much as a measurement, and "sequences are growing
exponentially" is a claim about the metagenomic row, not this one.

Three consequences follow, and each one shows up as a design decision later:

1. **Supervised structure prediction is data-poor.** Only $\sim 10^5$ labelled
   examples exist, and they are highly redundant — cluster the PDB at 40%
   sequence identity and you get roughly $5\times10^4$ clusters. This is why
   AlphaFold2 needed self-distillation on 350,000 unlabelled sequences, and why
   ESM-IF1 needed 12 million *predicted* structures as training data.
2. **The fold count is nearly flat.** New structures mostly re-observe known
   topologies. This is good news for generalisation (the space to cover is
   smaller than the sequence space suggests) and bad news for evaluation (a new
   test protein is rarely topologically novel, so high accuracy may reflect
   retrieval more than physics).
3. **Unsupervised sequence modelling is data-rich.** A protein language model
   trained on UniRef sees three orders of magnitude more data than a structure
   predictor. Module 22 is the argument that this is enough to substitute for
   explicit evolutionary search.

## Equivariance, three ways

Since it recurs from module 5 onward, here is the vocabulary in one place.

Write $g \cdot x$ for a group element $g$ (here, a rigid motion) acting on an
input $x$.

**Definition (invariance and equivariance):** A function $f$ is **invariant**
under a group $G$ if $f(g \cdot x) = f(x)$ for all $g \in G$: rotate the input,
the output does not change — a predicted *distance matrix* is rotation-invariant.
It is **equivariant** if $f(g \cdot x) = g \cdot f(x)$: rotate the input and the
output rotates identically — predicted *coordinates* should be
rotation-equivariant.

The relevant group for molecules is SE(3) — rotations plus translations — or
E(3) if you also allow reflections, which you usually do not, because chirality
is chemically real and mirror-image proteins are wrong.

Three strategies appear in this track:

| Strategy | How | Example | Cost |
|---|---|---|---|
| **Invariant features** | Feed only distances, angles, dihedrals | trRosetta, contact prediction, ProteinMPNN's edge features | Cheap; can lose information about global arrangement |
| **Equivariant architecture** | Build layers that provably commute with rotation | SE(3)-Transformers, RFdiffusion, and AlphaFold2's structure module — whose invariant point attention is, as its name says, *invariant*: the attention logits do not change under a global rigid motion, and equivariance of the output comes from the frames the module carries | Correct by construction; more complex and often slower |
| **Augmentation** | Randomly rotate training examples and let the network learn it | AlphaFold3's diffusion module | Simplest; needs more data and compute, but scales |

The trajectory from AlphaFold2 to AlphaFold3 is one of the field's most
interesting data points: DeepMind moved from a hand-built equivariant structure
module to a non-equivariant diffusion decoder trained with augmentation, and
accuracy went *up*. The bitter-lesson reading is that inductive bias buys you
sample efficiency, which matters until it doesn't. The more careful reading is
that AF3 kept its strongest inductive bias — the pair representation and its
triangle updates — and only gave up the one in the decoder. Module 7 argues
this properly.

## What "resolution" is not

One term causes more confusion than any other when ML researchers enter this
field.

**Pitfall:** Reading resolution as pixel size or as positional accuracy. It is
neither. It is a statement about the highest spatial frequency at which the
experimental data still contains reliable signal, established by a
reproducibility criterion (Fourier shell correlation for cryo-EM, or
$I/\sigma(I)$ — mean intensity over its standard error — and the half-dataset
correlation $CC_{1/2}$, in resolution shells, for crystallography).

A rough guide to what becomes visible:

| Resolution | What you can see |
|---|---|
| 8–4 Å | Overall shape, secondary-structure elements as rods and sheets |
| 4–3 Å | The backbone trace, bulky side chains as blobs |
| 3–2.5 Å | Most side chains, some ordered waters |
| Better than 2 Å | Individual waters, alternate side-chain conformations, sometimes hydrogens |

This is why "a 3.5 Å structure" and "an atomic model with coordinates given to
three decimal places" coexist without contradiction: the coordinates are the
output of fitting a chemically sensible model into a blurry map, and their
uncertainty is far larger than their printed precision. Module 3 develops this,
module 20 shows what happens when you automate the fitting, and module 8
explains why it matters for how you read an accuracy number.
