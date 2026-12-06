## Geometric vector perceptrons

ESM-IF1's encoder uses GVP layers (Jing, Eismann et al., ICLR 2021), which are
worth understanding as a middle path between the two symmetry strategies from
module 1.

A GVP layer maintains **two kinds of feature per node**: scalar features
$\mathbf{s} \in \mathbb{R}^n$ and vector features
$\mathbf{V} \in \mathbb{R}^{\nu \times 3}$. The update rules are designed so that
scalars stay invariant under rotation and vectors transform equivariantly:

- Vectors are combined only by linear maps applied on the $\nu$ axis, never
  mixing the three spatial components — so a rotation applied to the input
  propagates unchanged.
- Scalars can be computed from vector norms, which are invariant.
- Vector outputs are gated by scalar-derived quantities, so nonlinearity is
  applied to magnitudes rather than directions.

The result is a layer that can represent directional information — "the
neighbouring residue's carbonyl points this way" — without either discarding it
(pure invariant features) or requiring the machinery of spherical harmonics
(full SE(3)-equivariant networks). It is cheap, simple to implement, and enough
for many geometric tasks.

For inverse folding specifically, direction matters: whether a side chain points
into the core or out to solvent is exactly a directional question, and a purely
distance-based featurization has to infer it.

## Why random decoding order is more than a trick

Consider what an autoregressive model factorises:

$$p(\mathbf{s}\mid X) = \prod_{i} p(s_{\pi(i)}\mid s_{\pi(<i)}, X)$$

for an ordering $\pi$. With $\pi$ fixed, the model learns exactly the conditionals
for that ordering. With $\pi$ sampled uniformly, the model is trained to
approximate $p(s_i \mid s_S, X)$ for *arbitrary* observed subsets $S$ — the same
idea as XLNet's permutation language modelling, and closely related to masked
language modelling.

Three practical capabilities follow:

1. **Fixed-position design.** Keep a catalytic triad, an epitope, or a set of
   experimentally required residues, and sample everything else conditioned on
   them. No retraining, no masking hacks.
2. **Multi-chain and symmetric design.** Decode a symmetric homo-oligomer by
   tying positions across chains: decode one copy, then condition the others on
   it. ProteinMPNN's symmetry support works this way.
3. **Iterative refinement.** Resample a subset of positions while holding the
   rest, which is how designers do local optimisation without restarting.

The cost is that the model has to represent many more conditionals with the same
capacity, so a random-order model is slightly worse at any single ordering than a
model trained for that ordering alone. Universally judged worth it.

**Key idea:** Randomising the factorisation order converts a generative model
into a *conditioning interface*. The capability that designers actually want —
"hold these positions, resample the rest" — is not a feature anyone added; it is
what you get for free once the model has been taught every ordering rather than
one. Look for this move elsewhere: it is the same reason masked language models
are useful for infilling and the same reason diffusion models accept
inpainting.

## Sequence recovery, decomposed

To see why recovery is a weak metric, decompose it by burial. A typical breakdown
for a modern inverse-folding model on native backbones:

| Position class | Fraction of residues | Typical recovery |
|---|---|---|
| Buried core | ~25% | 60–80% |
| Partially buried | ~35% | 40–55% |
| Surface | ~40% | 25–40% |

The overall number is a weighted average dominated by how much surface the
protein has, which depends on its size and shape rather than on the design
method. Comparing two methods' overall recovery on different test sets is
therefore close to meaningless, and even on the same test set a 2-point
difference could come entirely from one protein class.

Surface recovery being low is not a defect. Surface positions are genuinely
underdetermined by structure — many residues are compatible — and evolution
picked the native one for reasons (solubility, interaction partners,
post-translational modification sites, expression host) that the backbone does not
encode.

**Perplexity is the better distributional metric.** Perplexity per position on
held-out native sequences measures whether the model's *distribution* is
calibrated rather than whether its argmax matches.

> **Definition (perplexity):** $\mathrm{PPL} = \exp\bigl(-\frac{1}{L}\sum_i \log p(s_i^{\text{nat}} \mid \cdot)\bigr)$ — the exponentiated mean negative log-probability the model assigns to the native residues. Read it as an effective number of choices: perplexity 4 means the model is as uncertain as it would be choosing uniformly among four residues.

The two metrics are not independent, and working out how they relate is the
fastest way to see what a recovery number is actually reporting. Before reading
on, guess: if a *calibrated* model reports perplexity 4, what recovery should
you expect it to achieve?

> **Derivation (recovery from perplexity):** Perplexity is the exponential of the entropy $H$ of the model's per-position distribution, so perplexity 4 means $H = \ln 4 = 1.386$ nats. Recovery is the probability that the argmax residue is the native one, which for a calibrated model is the mass $m$ the model puts on its top choice. Entropy alone does not pin $m$ down, but the two extreme distributions with $H = \ln 4$ bracket it.
>
> *Flat case.* Uniform over exactly 4 of the 20 residues, zero on the rest: $H = \ln 4$ and the argmax is an arbitrary tie, so recovery is $1/4 = 25\%$.
>
> *Peaked case.* Mass $m$ on the top residue and the remaining $1-m$ spread uniformly over the other 19. Then
> $$H(m) = -m\ln m - (1-m)\ln\frac{1-m}{19}.$$
> Solving $H(m) = \ln 4$ numerically gives $m = 0.728$, so recovery $\approx 73\%$.
>
> So perplexity 4 is consistent with anything from 25% to 73% recovery. A reported 52% sits comfortably inside that window, which is the point: **the two numbers constrain each other only loosely, so neither is a restatement of the other and neither can be inferred from the other.** Quoting one and omitting the other hides where in that window the model lives — and a model at the flat end and a model at the peaked end behave completely differently in a design pipeline, the first giving you diversity at every position and the second giving you a near-deterministic answer.

So perplexity 4 is a more honest description of what inverse folding knows than
52%, but the honest reading is "report both".

## Temperature and diversity

At sampling time, the decoder's logits are divided by a temperature $T$:

$$p(s_i) \propto \exp\left(\text{logit}_i / T\right)$$

- $T \to 0$: argmax decoding. One sequence, maximally typical, lowest diversity.
- $T = 0.1$–$0.3$: the usual range for design. Slight diversity, still confident.
- $T \ge 1$: high diversity, noticeably lower quality.

The practical workflow generates many sequences at moderate temperature and
filters, which means the effective quality is the quality of the *filter*, not of
the model's mode. This is the design-side version of the sampling-and-ranking
pattern that AlphaFold3 showed for cofolding, and it recurs at much larger scale
in module 16's test-time compute results.

A subtlety worth noticing: because the filter is usually a structure predictor,
raising the temperature and filtering harder does not necessarily improve
experimental success. It improves agreement with the predictor. If the predictor
and the designer share blind spots, sampling more widely explores more of the
region where both are wrong.

## Self-consistency, and the circularity problem

The scTM protocol:

1. Generate a backbone $X$.
2. Design a sequence $\mathbf{s}$ for it with ProteinMPNN, usually 8 sequences.
3. Predict the structure of $\mathbf{s}$ with ESMFold or AlphaFold2, giving
   $\hat{X}$.
4. Compute TM-score$(X, \hat{X})$. Report the best over the 8, and call the design
   successful if it exceeds 0.5.

Step 4 is the loose version, and papers differ. TM $> 0.5$ is a fold-level check;
a design can clear it while sitting several Ångströms from the target backbone.
Stricter protocols — RFdiffusion's, for instance — replace it with
self-consistency **RMSD** below 2 Å plus a predicted-aligned-error threshold
(pAE $< 5$). When comparing designability rates across papers, check which
criterion produced each number, because the two differ by a wide margin on the
same designs.

This filter genuinely works — designs that fail it almost never work
experimentally. But its logic is worth stating precisely: it tests whether the
design is *self-consistent under the field's models*, not whether it folds.

Three specific failure modes it cannot catch:

- **Shared blind spots.** If ProteinMPNN and ESMFold both misjudge the same
  environment, the design passes.
- **Kinetic traps.** scTM says the target structure is predicted; it says nothing
  about whether the chain can reach it. Foldability is invisible.
- **Aggregation and solubility.** A perfectly foldable monomer that oligomerises
  in solution passes every structural filter and fails in the tube.

The last one is the most common practical failure in design campaigns, and it is
almost entirely unaddressed by current *in silico* metrics.

## Physics-based design, for contrast

Rosetta design, the pre-ML standard, optimises a physics-derived energy function
over rotamers with simulated annealing. It is worth knowing what learned methods
replaced.

Rosetta's advantages: it is interpretable (you can decompose the score into
hydrogen bonding, packing, solvation), it can be given arbitrary custom
constraints, and it does not require the design to resemble anything in the PDB.

Its disadvantages, which learned methods fixed: the energy function is
hand-tuned and imperfect, particularly for solvation and electrostatics;
optimisation is slow — the ProteinMPNN paper's own head-to-head figures are
1.2 s against 258.8 s for a 100-residue protein on a single CPU, a factor of
about 215, so a bit over two orders of magnitude is the honest number and
"milliseconds" is a common exaggeration; and
experimental success rates were low enough that campaigns tested hundreds of
designs to find a few.

The instructive point is *why* learned inverse folding beats a physics-based
energy function: it is not modelling physics better. It is modelling the
distribution of sequences that natural proteins put in given environments, which
implicitly encodes every constraint evolution applied — foldability, solubility,
expression, avoidance of aggregation — none of which the physics score contains.
The learned model wins by answering a different and easier question.
