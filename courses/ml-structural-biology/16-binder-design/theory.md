## The thermodynamics the objective is standing in for

Every *in silico* binder metric is a proxy for one number, the dissociation
constant $K_D$ — the concentration of free binder at which half the target is
occupied. It is tied to a free energy, and knowing which way round the relation
goes is the difference between reading an affinity table and guessing at it.

$$K_D = e^{\Delta G_{\text{bind}}/RT}, \qquad \Delta G_{\text{bind}} = G_{\text{complex}} - G_{\text{binder}} - G_{\text{target}}$$

Here $R = 8.314$ J mol⁻¹ K⁻¹ is the gas constant, $T$ the absolute temperature,
and $\Delta G_{\text{bind}}$ is negative for a binder that binds. Equivalently
$\Delta G_{\text{bind}} = RT \ln K_D$, with $K_D$ in molar units.

> **Derivation ($\Delta G = -RT \ln K_a$):** Binding is the equilibrium $B + T \rightleftharpoons BT$. At equilibrium the reaction free energy is zero, so the standard free-energy change is set by the mass-action ratio:
> $$\Delta G = \Delta G^{\circ} + RT \ln\frac{[BT]}{[B][T]} = 0 \;\;\Longrightarrow\;\; \Delta G^{\circ} = -RT\ln K_a,$$
> where $K_a = [BT]/([B][T])$ is the association constant. Since $K_D = 1/K_a$, flipping the sign of the logarithm gives $\Delta G^{\circ}_{\text{bind}} = +RT \ln K_D$ — negative exactly when $K_D < 1$ M, which every real affinity is.
>
> Two consequences worth having at your fingertips. The relation is logarithmic, so **orders of magnitude in affinity are linear in energy**: at 300 K, $RT = 8.314 \times 300 = 2494$ J/mol $= 2.49$ kJ/mol, and each tenfold improvement in $K_D$ costs $RT\ln 10 = 5.74$ kJ/mol (1.37 kcal/mol). And it runs the other way too: an energy *prediction* error of 1 kcal/mol — the figure the free-energy-calculation field quotes as its accuracy — is a factor of $e^{4.184/2.49} = 5.4$ in predicted $K_D$. Keep that number; module 26 leans on it.

At 300 K with $RT \approx 2.5$ kJ/mol, useful affinities correspond to:

| $K_D$ | $\Delta G_{\text{bind}}$ | Regime |
|---|---|---|
| 1 mM | $-17$ kJ/mol | Weak, detectable |
| 1 µM | $-34$ kJ/mol | Useful reagent |
| 1 nM | $-51$ kJ/mol | Therapeutic range |
| 1 pM | $-69$ kJ/mol | Exceptional |

Each factor of 1000 in $K_D$ is about $17$ kJ/mol — roughly seven $RT$, or the
contribution of a couple of well-formed hydrogen bonds plus some buried
hydrophobic surface.

Now note the scale problem. Module 2 established that a whole protein's folding
stability is $20$–$60$ kJ/mol, from a near-cancellation of terms each in the
hundreds. Binding free energy is the same kind of small difference between large
numbers, and the terms are:

- **Favourable:** buried hydrophobic surface, hydrogen bonds and salt bridges
  across the interface, van der Waals packing.
- **Unfavourable:** loss of translational and rotational entropy on association
  (roughly $+20$ to $+40$ kJ/mol, largely independent of the specific partners),
  loss of side-chain conformational entropy at the interface, desolvation of
  polar groups that do not find a partner.

A predicted ipTM score contains no explicit representation of any of these. It is
a learned correlate of "does this look like a real complex", trained on complexes
that exist — which are, by selection, ones with favourable $\Delta G$. That the
correlate works at all is a genuinely surprising empirical fact; that it is a
correlate and not a calculation is why a hydrophobicity constraint has to be
imposed by hand — in BindCraft's case not as a loss term at all, but as a
post-hoc filter on the designed binder's surface.

## Why negative design is hard to express

Specificity requires that the binder *not* bind other things. Written out, the
objective is something like

$$\mathcal{L} = -\log p(\text{bind target}) + \lambda \sum_{\text{off-targets}} \log p(\text{bind off-target})$$

and the sum runs over the whole proteome. Three problems:

1. **You cannot enumerate the off-targets.** Even restricting to a compartment
   leaves thousands of proteins, each requiring a complex prediction.
2. **The cost is multiplicative.** Every optimisation step would need a forward
   pass per off-target.
3. **The models are not calibrated for non-binding.** Structure predictors are
   trained on complexes that exist. Asking "would these two proteins bind" is
   out of distribution in a way that asking "how do these two proteins bind" is
   not — the model has essentially never been trained on negative examples.

**Pitfall:** The third problem is the one that catches people, because the model
answers anyway. Hand a cofolding model two proteins that have never met and it
returns a complex, often a confident-looking one, because "how would these bind"
is the only question it was ever trained to answer. A low confidence score is
weak evidence of non-binding and a high one is not evidence of binding; the
model was never shown what a non-interaction looks like, so it cannot have
learned to report one.

Current practice sidesteps all three: design for the target, then screen
experimentally for cross-reactivity. The surface-hydrophobicity filter is a crude
proxy for the whole problem, on the theory that promiscuous binders are usually
greasy ones — and note that being a filter rather than a loss term, it does not
even steer the search away from promiscuity, it only discards what it catches.

This is a genuine open problem and a good source of project ideas. Note that it
also affects the *evaluation* of designed binders — a paper reporting binding
without reporting specificity has measured half the property.

## Continuous relaxation of a discrete search

Hallucination optimises over sequences, which are discrete. The standard
mechanism:

Represent position $i$ by logits $\mathbf{u}_i \in \mathbb{R}^{20}$, and feed the
predictor a soft one-hot
$\mathbf{p}_i = \mathrm{softmax}(\mathbf{u}_i / \tau)$. The predictor's input
embedding is linear in the one-hot, so a soft input is a convex combination of
amino-acid embeddings — meaningful, though not corresponding to any real
sequence.

Gradients flow to $\mathbf{u}$. As optimisation proceeds, $\tau$ is annealed
toward zero so the distribution sharpens toward one-hot. Alternatives include
straight-through estimators (forward pass with a hard sample, backward pass
through the soft distribution) and Gumbel-softmax.

The characteristic failure is that the soft-sequence optimum is not the hard-
sequence optimum: the predictor is confident about a blend of residues that no
actual residue reproduces. Annealing mitigates it, and the ProteinMPNN redesign
step in BindCraft's pipeline effectively fixes it — the backbone from
hallucination is kept, and the sequence is re-derived by a model that only ever
outputs real amino acids.

That two-stage structure (hallucinate geometry, redesign sequence properly) is
worth remembering as a general pattern. It appears wherever a continuous
optimiser is used on a discrete design space.

## Reading a design paper's funnel

The number that matters is designs-tested-per-success, and reconstructing it
requires the whole funnel. A well-reported one looks like:

| Stage | Count |
|---|---|
| Backbones or trajectories generated | $10^4$–$10^6$ |
| Passed *in silico* filters | $10^2$–$10^3$ |
| Selected for synthesis | $10$–$10^2$ |
| Expressed and purified | most of those |
| Showed binding | the reported success rate applies here |
| Affinity in useful range | usually a subset |
| Specificity confirmed | often not reported |

Questions to ask at each transition:

- What were the filter thresholds, and were they set before or after seeing
  results?
- Was selection for synthesis automated or hand-curated? Expert curation is
  legitimate but it is a method component, and it does not scale.
- Are the reported affinities from the same assay across targets? $K_D$ from
  surface plasmon resonance, biolayer interferometry and a cell assay are not
  interchangeable.
- Was any experimental optimisation applied? "One-shot" is a strong claim and it
  is the interesting one.

## The comparison to antibody discovery

Worth having in mind because it is the incumbent technology and the real
baseline.

Traditional routes — immunising an animal, or panning a phage or yeast display
library — screen $10^{8}$–$10^{11}$ variants against a target and select binders
experimentally. They work reliably, they are slow and expensive, and they give
you an antibody, which brings its own manufacturing and immunogenicity profile.

Computational design's advantages, if it works: small proteins instead of
antibodies (better tissue penetration, cheaper production, easier formatting),
control over the epitope, and no animals.

The honest comparison is not success rate but cost per useful molecule including
the failures, and time to a lead. On that basis computational design became
genuinely competitive only recently, and the papers that matter are the ones
reporting affinity, specificity, and function rather than binding alone.

The direction things move next is visible in the module: better priors, more
test-time compute, and — the missing piece — verifiers that are less correlated
with the generators. Experimental feedback loops that retrain the verifier on
measured outcomes are the obvious answer, and they are where several groups are
now.
