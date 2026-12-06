# Deeper theory: hierarchy, calibration, and leakage

For cell $i$ from patient $j$, a mixed model can separate patient variation:

$$y_{ij}=\beta_0+\beta_1 x_{ij}+u_j+\epsilon_{ij},\qquad u_j\sim N(0,\sigma_u^2).$$

$y_{ij}$ is the measured outcome for cell $i$ in patient $j$; $x_{ij}$ is a
cell-level predictor; $\beta_0$ and $\beta_1$ are the population intercept and
association; $u_j$ is a patient-specific shift; and $\epsilon_{ij}$ is remaining
cell-level variation. The final term states that patient shifts are modeled with
variance $\sigma_u^2$. How much does the nesting actually cost you? The effect
has a closed form.

> **Derivation (effective sample size):** With $m$ cells per patient and
> intraclass correlation
> $\rho=\sigma_u^2/(\sigma_u^2+\sigma_\epsilon^2)$ — the share of variance that
> is between patients rather than between cells — the variance of the mean
> inflates by the design effect $1+(m-1)\rho$, so
>
> $$n_{\text{eff}} = \frac{n_{\text{cells}}}{1+(m-1)\rho}.$$
>
> Take 3 patients × 3,333 cells and a modest $\rho=0.1$. The design effect is
> $1+3332\times0.1=334$, so $n_{\text{eff}} = 10{,}000/334 \approx 30$ — not
> 10,000. Worse, as $m\to\infty$ the bound is $n_{\text{eff}}\to n_{\text{patients}}/\rho = 30$:
> sequencing more cells from the same three people cannot pass that ceiling.

**Key idea:** the model does not fix a three-patient study; it makes the
dependence explicit. Biological replication comes from additional independent
patients, not more cells.

## Compositional coordinates

For two populations, a log-ratio such as

$$z=\log\frac{p_{T}}{p_{myeloid}}$$

where $p_T$ and $p_{myeloid}$ are the measured fractions of T cells and myeloid
cells in the same sample. The log-ratio $z$ compares their relative abundance and
can be more interpretable than testing each fraction independently. Zeros,
absolute abundance, and the chosen reference still require biological care.

## Calibration and utility

**Pitfall:** confusing discrimination with calibration. A model can rank
patients perfectly — AUROC 0.95 — and still predict probabilities that are
uniformly far too high, because ranking is invariant to any monotone rescaling
of the scores. Check calibration in the deployment population. Decision
curves compare the net value of model-guided action with treat-all and treat-none
strategies at clinically meaningful thresholds.

## Leakage audit

Fit normalization, feature selection, imputation, and batch correction inside
each training fold. Remove technical duplicates and near-homologs across folds.
Do not let post-treatment data enter a baseline predictor, even indirectly through
a label or feature-selection step.

## Causal bridge

An inferred ligand-receptor edge becomes credible through spatial proximity,
protein expression, receptor competence, perturbation, dose response, rescue,
and a downstream functional readout.

**Pitfall:** counting algorithmic consensus as replication. Several
cell-cell-interaction methods run on the *same* expression matrix with the same
curated ligand-receptor database will agree by construction; that agreement
contains no new biological evidence.
