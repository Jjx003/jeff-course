# Study guide

## Do the affinity arithmetic

Convert between $K_D$ and $\Delta G$ at 300 K until it is automatic: each factor
of 1000 in $K_D$ is about 17 kJ/mol. Then locate the target range — nanomolar,
so roughly $-51$ kJ/mol — and compare it against the $20$–$60$ kJ/mol total
folding stability of a protein from module 2.

That comparison is the intuition worth having: binding free energies are the same
size as whole-protein stabilities, arising as small differences between large
opposing terms, and every *in silico* metric is a learned correlate of that
difference rather than a calculation of it.

## Retrieval prompts

- Write the hallucination objective. What is the optimisation variable?
- Why is hallucination the same mechanism as adversarial example generation, and
  what hazard follows?
- Name four terms in BindCraft's composite loss and say what each prevents.
- Where is hydrophobicity constrained in BindCraft — loss or filter — which
  surface does the constraint apply to, and what does the answer reveal about
  what AlphaFold's confidence tracks?
- What is Teddymer and what data problem does it solve?
- Give three reasons negative design (specificity) is hard to express as a loss.
- Why does test-time compute scaling behave differently here than in maths or
  code?

## Common traps

- **Reading a success rate without the funnel.** Per-tested-design success says
  nothing without knowing how many were generated and filtered. Two campaigns
  can both report 30% and differ by four orders of magnitude in designs
  generated per hit.
- **Treating ipTM as affinity.** It is a learned correlate of "looks like a real
  complex", trained only on complexes that exist.
- **Ignoring specificity.** A binder that binds is half a result.
- **Assuming more sampling is always better.** With a learned verifier correlated
  with the generator, further sampling optimises the proxy.
- **Forgetting that epitope selection is manual.** A large part of what makes a
  campaign work is a human choosing a good patch.
- **Comparing against no baseline.** Display and immunisation are the incumbent
  technologies, and they work.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| $RT$ at 300 K | 2.49 kJ/mol (0.60 kcal/mol) |
| Factor of 10 in $K_D$ | 5.7 kJ/mol (1.37 kcal/mol) |
| Factor of 1000 in $K_D$ | ~17 kJ/mol |
| 1 kcal/mol of prediction error | factor 5.4 in predicted $K_D$ |
| Nanomolar binding | ~$-51$ kJ/mol |
| Entropy cost of association | ~$+20$ to $+40$ kJ/mol |
| BindCraft experimental success | ~10% to near-total, target-dependent |
| Display library sizes | $10^{8}$–$10^{11}$ variants |

## Productive extension

Pick a published designed binder and try to reconstruct its funnel from the
paper and supplement: how many designs generated, filtered, ordered, tested,
worked. Then compute designs-tested-per-success and compare it against another
paper on a different target. You will usually find the number is hard to extract,
and that difficulty is itself the finding — it is the main reason cross-paper
comparison in design is unreliable, and a reporting convention the field still
needs.
