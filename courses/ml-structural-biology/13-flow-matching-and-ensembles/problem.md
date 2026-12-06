# Flow matching, and turning a predictor into a generator

Flow matching arrives at roughly the same capability as diffusion by a shorter
route, and the shorter route matters here for a specific reason: it makes it
straightforward to convert an existing structure predictor into a generative
model over conformations. That is what Jing, Berger and Jaakkola's *AlphaFold
Meets Flow Matching* (ICML 2024) does, and it is the cleanest answer available to
the question module 6 left open — how do you get a *distribution* over structures
out of a model trained to output one?

## Learning objectives

By the end of this module you should be able to:

- define a continuous normalizing flow and say why training it naively is
  impractical;
- state the conditional flow matching objective and explain why regressing on a
  conditional target learns the marginal vector field;
- explain the optimal-transport path and why it produces near-straight
  trajectories;
- describe how AlphaFlow re-purposes AlphaFold2 as a denoiser;
- evaluate an ensemble-generation claim against the right baselines.

## Continuous normalizing flows

The idea is to generate by *transport*: move every point of a simple
distribution along a smooth flow until the cloud as a whole looks like data.

> **Definition (continuous normalizing flow):** A learned, time-dependent vector
> field $v_\theta(\mathbf{x}, t)$ that transports samples by the ODE
>
> $$\frac{d\mathbf{x}_t}{dt} = v_\theta(\mathbf{x}_t, t), \qquad t \in [0,1].$$
>
> Start at $\mathbf{x}_0 \sim p_0$ (a simple prior), integrate to $t=1$, and you
> have a sample from the induced distribution $p_1$. Change the vector field and
you change $p_1$. This is a continuous normalizing flow, and it is extremely
expressive: no invertibility constraint on any layer, because the ODE is
invertible automatically by running it backwards.

![Diagram contrasting a diffusion trajectory, which is a stochastic path with many small noisy steps, against a flow-matching trajectory, which is a nearly straight deterministic path from prior to data](/courses/ml-structural-biology/13-flow-matching.svg)

*Both transport a simple distribution to the data distribution. Flow matching
learns the velocity field directly, and with optimal-transport paths the
trajectories are nearly straight, so few integration steps are needed.*

The obstacle is training. To maximise likelihood you must integrate the ODE
forward, and compute the divergence $\nabla\cdot v_\theta$ along the trajectory
to track the density. Both are expensive, and backpropagating through an ODE
solver is worse. Before 2022 this made CNFs elegant and impractical.

## The flow matching trick

Suppose you somehow knew the ideal vector field $u_t(\mathbf{x})$ that transports
$p_0$ to the data distribution $p_1$ along some chosen path. Then you could just
regress on it:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, \mathbf{x} \sim p_t}\left\|v_\theta(\mathbf{x},t) - u_t(\mathbf{x})\right\|^2$$

No ODE integration, no divergence, just supervised regression. The problem is
that $u_t$ is unknown — it depends on the whole data distribution.

The insight of Lipman et al. (2023): pick the path *conditionally on a data
point*, where the vector field is trivially known, and regress on that instead.
Define a conditional probability path $p_t(\mathbf{x}\mid\mathbf{x}_1)$ from the
prior to a point mass at $\mathbf{x}_1$, with conditional vector field
$u_t(\mathbf{x}\mid\mathbf{x}_1)$. Then

$$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t,\ \mathbf{x}_1 \sim p_{\text{data}},\ \mathbf{x} \sim p_t(\cdot\mid\mathbf{x}_1)}\left\|v_\theta(\mathbf{x},t) - u_t(\mathbf{x}\mid\mathbf{x}_1)\right\|^2$$

**Theorem (conditional flow matching; Lipman et al. 2023):**
$\mathcal{L}_{\text{CFM}}$ and $\mathcal{L}_{\text{FM}}$ differ by a constant
independent of $\theta$, so they have the same gradients. Minimising the
conditional objective learns the marginal vector field. (Derivation in the
theory notes.)

The reason is the same one that makes diffusion work: regressing on a random
target whose conditional expectation is the true target recovers the true target,
because squared error is minimised by the conditional mean. In diffusion the
random target is the noise; here it is the conditional velocity.

## The optimal-transport path

The simplest useful choice of conditional path is a straight line from a noise
sample $\mathbf{x}_0 \sim \mathcal{N}(0,I)$ to a data point $\mathbf{x}_1$:

$$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\mathbf{x}_1.$$

What velocity does a point on this path have? Differentiate before opening the
box.

> **Derivation (the straight-line target):** Holding the pair
> $(\mathbf{x}_0, \mathbf{x}_1)$ fixed,
> $\frac{d\mathbf{x}_t}{dt} = -\mathbf{x}_0 + \mathbf{x}_1$, so
>
> $$u_t(\mathbf{x}_t\mid\mathbf{x}_0, \mathbf{x}_1) = \mathbf{x}_1 - \mathbf{x}_0,$$
>
> the same at every $t$. (Strictly this conditions on the pair; Lipman et al.'s
> version conditions on $\mathbf{x}_1$ alone and lets the path's width shrink to a
> small $\sigma_{\min}$, which gives the same target as $\sigma_{\min} \to 0$.)
> The network never sees the pair, only $\mathbf{x}_t$, so what it learns is the
> average of $\mathbf{x}_1 - \mathbf{x}_0$ over all pairs whose lines pass through
> that point at that time — the marginal field of the theorem above.

The training target is a constant vector — the displacement from noise to data.
The whole algorithm is:

```text
x1 ~ data
x0 ~ prior
t  ~ Uniform[0,1]
xt = (1 - t) * x0 + t * x1
loss = || v_theta(xt, t) - (x1 - x0) ||^2
```

Compare with the DDPM loop from module 12. They are nearly identical in shape,
and in fact diffusion with a particular schedule is a special case of flow
matching with a particular (curved) probability path.

The practical payoff of the straight-line path: **trajectories are close to
straight, so few integration steps are needed.** Diffusion's variance-preserving
path is curved, which is part of why it needs more steps. Ten to fifty Euler
steps is typical for flow matching where DDPM would want hundreds.

## AlphaFlow: a predictor becomes a generator

Now the application. AlphaFold2 maps sequence to *one* structure. Real proteins
occupy ensembles. Module 6's theory notes described the community's workaround —
subsample the MSA aggressively and hope the variation is meaningful — which is a
heuristic with no probabilistic interpretation.

AlphaFlow's idea: **fine-tune AlphaFold2 as the vector field of a flow.**

The mechanism borrows a feature AlphaFold2 already has. AlphaFold2 accepts
**templates** — structures supplied as input conditioning — so there is already a
path by which a structure can enter the network. AlphaFlow builds a new module in
that image: "an input embedding module very similar to AlphaFold's template
embedding stack", prepended to the pairwise folding trunk. Feed a noisy structure
through it and ask for the corresponding clean one, and you have a denoiser.

**Pitfall:** Saying AlphaFlow "reuses the template stack". The template *idea*
is reused; the template stack itself is not. The new
embedding module has its own weights, and the whole model is then fine-tuned. The
authors describe the result as a "thin wrapper" around a well-validated
single-structure predictor — thin, but not zero.

Training then follows the flow-matching recipe:

1. Sample a real structure $\mathbf{x}_1$ from a training ensemble.
2. Sample $\mathbf{x}_0$ from a prior over protein-like geometries — a **harmonic
   prior** that keeps consecutive residues at plausible bond distances, rather
   than an isotropic Gaussian that would produce an unphysical cloud.
3. Interpolate to get $\mathbf{x}_t$.
4. Feed sequence, MSA and $\mathbf{x}_t$ — through the new template-style
   embedding module — into AlphaFold2, and train it to predict $\mathbf{x}_1$.

At inference, start from a prior sample and integrate: predict, step, re-feed,
repeat. Different prior samples give different final structures, and the
collection is the predicted ensemble. The same construction applied to ESMFold
gives **ESMFlow**, which needs no MSA.

Two design points worth noting. The harmonic prior matters — starting from
protein-like geometry rather than white noise means the early steps are not spent
discovering that proteins are chains. And because AlphaFold2's weights are the
initialisation, the model inherits everything AF2 knows; this is fine-tuning a
strong predictor into a generator, not training a generator from scratch.

## What it was trained and evaluated on

Two training regimes, answering two different questions:

- **PDB ensembles.** Cluster PDB entries by sequence; where a protein has been
  solved multiple times, those structures are samples from its conformational
  distribution as observed by crystallography. This teaches the model the
  variation that experiments actually see.
- **MD ensembles.** The ATLAS dataset provides all-atom molecular dynamics
  trajectories for a large set of proteins. Training here targets the *physical*
  equilibrium distribution rather than the experimentally observed one.

Evaluation compares predicted ensembles against held-out MD trajectories on
properties that a single structure cannot express: per-residue flexibility,
the spread of conformations, whether distinct states are recovered, and whether
observables computed from the ensemble match those computed from MD.

The headline claims are that AlphaFlow gives a better diversity-versus-accuracy
trade-off than MSA subsampling, that it recovers ensemble observables reasonably
well, and that generating samples this way is much faster than running the
corresponding MD.

## How to evaluate an ensemble claim

This is where the seminar discussion should go, because ensemble evaluation is
genuinely hard and the field has not settled it.

**Pitfall:** Diversity alone is meaningless. Any model can produce diverse
output by adding noise. The claim must be that the *distribution* is right, not
that the samples differ.

**The baselines that matter:**

| Baseline | What it tests |
|---|---|
| Single AlphaFold2 prediction | Does the ensemble add anything? |
| MSA subsampling | Does a principled method beat the heuristic? |
| Independent seeds of the same model | Is variation from the method or from sampling noise? |
| Short MD from a predicted structure | Is a physics baseline of equal compute cheaper and better? |

That last one is the sharpest and is often omitted. Given the compute used to
generate an ensemble, could you have run MD for the same cost and got a
better-justified answer?

**The unresolved question is Boltzmann weighting.** A generative model trained on
MD trajectories learns the distribution *of the training trajectories*, which
approximates the Boltzmann distribution only insofar as those trajectories were
converged. For proteins with slow transitions they are not converged — that is
precisely why MD is hard. So the model may faithfully reproduce an unconverged
sample, and there is no internal way to tell.

Module 25 takes this up properly, and it is the deepest open problem in this part
of the field: without exact likelihoods you cannot reweight to the true
distribution, and without reweighting you are trusting that your training
trajectories were right.

## Recap

- A continuous normalizing flow transports a prior to data along an ODE;
  training it naively requires integration and divergence computation.
- Conditional flow matching replaces the unknown marginal vector field with a
  known conditional one, and the two objectives share gradients.
- The optimal-transport path makes the target a constant displacement and the
  trajectories nearly straight, so few steps are needed at inference.
- AlphaFlow prepends a template-style input embedding module to AlphaFold2's
  trunk, turning it into a denoiser, and
  fine-tunes it as a flow's vector field, with a harmonic prior over
  protein-like geometry.
- Training on PDB ensembles targets what experiments see; training on MD targets
  what physics says.
- Evaluating an ensemble requires distributional comparison against several
  baselines, and the Boltzmann-weighting question remains open.

Next: a checkpoint, then design — where these generative models get pointed at
molecules that do not exist yet.
