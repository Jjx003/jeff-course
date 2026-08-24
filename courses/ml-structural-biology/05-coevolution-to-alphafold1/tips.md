# Study guide

## Draw the chain of inference

From memory, sketch: sequence → homolog search → MSA → covariation → direct
couplings → contact or distance map → coordinates. At every arrow, write the one
thing that is lost. Then mark which arrows AlphaFold2 deleted entirely. You
should end up with only two arrows surviving into the next module, and that is
the cleanest possible summary of what AF2 changed.

## Retrieval prompts

- Why does mutual information between two MSA columns overstate contact
  probability?
- Write the Potts model likelihood and say what $J_{ij}$ means.
- What is $N_{\text{eff}}$ and why is the raw sequence count misleading?
- Why did AlphaFold1 divide the predicted distance distribution by a reference
  distribution before taking a log?
- What did trRosetta predict that AlphaFold1 did not, and why did it help?
- Name three limitations of the CASP13-era pipeline and match each to an
  AlphaFold2 design decision.

## Common traps

- **Thinking DCA is a machine-learning method.** It is statistical inference in a
  graphical model, fitted per protein family, with no training set of structures.
  Supervised contact predictors are a different thing that use DCA as input.
- **Assuming deep MSAs are always available.** Orphan proteins, designed
  proteins, and fast-evolving viral proteins are exactly the cases where the
  alignment is shallow, and they are disproportionately the cases anyone cares
  about.
- **Treating contact prediction and distance prediction as equivalent.** A
  binary contact at 8 Å throws away the uncertainty that makes the downstream
  optimisation stable.
- **Reading the differentiable simulator as a failed idea.** It was overtaken,
  which is different. Unrolled samplers with gradients flowing through them are
  now everywhere.
- **Forgetting that a fixed distogram cannot be revised.** This is the specific
  structural weakness that recycling fixes.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| DCA usability threshold | $N_{\text{eff}} \gtrsim 5L$ |
| AlphaFold1 distogram bins | 64, roughly 2–22 Å |
| AlphaFold1 residual blocks | 220 dilated convolutional blocks |
| AlphaFold1 training crop | $64 \times 64$ pair-map crops |
| trRosetta per-pair predictions | 6 values: $d$, $\omega$, $\theta_{12}$, $\theta_{21}$, $\varphi_{12}$, $\varphi_{21}$ |

## Productive extension

Find a recent paper that reports accuracy as a function of MSA depth — most
structure-prediction papers include such a plot. Compare the curve for an
MSA-based method against a language-model-based one. The shape of the crossover,
not the endpoint, is the interesting quantity, and it is the evidence you will
need for the argument in module 22.
