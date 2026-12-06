## Hints

### TODO 1 — Kabsch

```python
def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (R @ Pc.T).T, Qc
```

Centre, take the SVD of the $3 \times 3$ covariance, rebuild. The `d` term
forces $\det R = +1$. Leave it out and `np.linalg.svd` will sometimes hand
back a reflection — which is *better* by least squares, and wrong, because a
mirror-image protein is not the same protein.

Note `(R @ Pc.T).T` rather than `Pc @ R`: `R` acts on column vectors, and `Pc`
is stored row-per-atom.

### TODO 2 and 3 — deviations and the metrics

```python
def deviations(P, Q):
    Pr, Qc = kabsch(P, Q)
    return np.sqrt(((Pr - Qc) ** 2).sum(1))

def sc_rmsd(P, Q):
    return float(np.sqrt((deviations(P, Q) ** 2).mean()))

def d0_for(L):
    return 1.24 * np.cbrt(L - 15) - 1.8

def tm_score(P, Q):
    dist = deviations(P, Q)
    return float(np.mean(1.0 / (1.0 + (dist / d0_for(len(P))) ** 2)))
```

`np.cbrt`, not `** (1/3)` — the latter returns `nan` for negative arguments,
which bites the moment someone tries $L < 15$.

**A caveat about this TM-score.** The published TM-score does not superpose
once and score; it *searches* for the superposition that maximises the score,
because the optimal least-squares rotation is not the one that maximises a
sum of $1/(1+(d/d_0)^2)$ terms. TM-align does this with iterative extension
from seed fragments. The single-Kabsch version here is a lower bound on the
true TM-score, and a close one when the two structures are globally similar.
It is still a large improvement on module 19's version, which used a fixed
$d_0 = 2$ and no superposition at all.

### TODO 4 — burial

```python
def burial(ca, radius=BURIAL_RADIUS):
    d = np.sqrt(((ca[:, None] - ca[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return (d < radius).sum(1)
```

`np.fill_diagonal(d, np.inf)` excludes each residue from its own count. Forget
it and every burial value is one too high — harmless for the z-score, but the
printed min/max will not match.

### TODO 5 — the designer

```python
z = (bury - bury.mean()) / bury.std()
logits = np.zeros((len(bury), 20))
for j, a in enumerate(AA):
    logits[:, j] = np.log(BACKGROUND[a] / 100.0)
    logits[:, j] += 1.35 * z * (KD[a] / 4.5)
    if a in HELIX_FORMERS:
        logits[:, j] += 0.85 * helical
    if a == "P":
        logits[:, j] -= 2.5 * helical
    if a == "G":
        logits[:, j] += 1.2 * (1.0 - helical) - 0.8 * helical
return logits
```

The composition prior is doing more work than it looks. Without it, the
burial term alone drives every buried position to isoleucine (the most
hydrophobic residue on the Kyte–Doolittle scale) and every exposed one to
arginine (the least), and the "design" is a two-letter sequence. Real
inverse-folding models learn this prior from data; here it is written down.

Dividing by 4.5 puts the hydropathy on roughly a unit scale, so 1.35 is
readable as "the burial term is worth about 1.35 nats at one standard
deviation of burial".

## Sanity checks

- **Kabsch is idempotent on itself.** `sc_rmsd(X, X)` must be 0 to machine
  precision, and `tm_score(X, X)` exactly 1.0.
- **Reflection check.** `sc_rmsd(X * [1, 1, -1], X)` must be clearly non-zero.
  If it comes out ~0, your determinant correction is missing.
- **Invariance.** Rotate and translate one structure arbitrarily before
  scoring; both metrics must be unchanged. This is the single best test that
  the superposition is right.
- **$d_0$ at $L = 50$** is 2.26 Å. If you get 2.77 you have used $L$ instead of
  $L - 15$.
- **Burial spread.** min 9, max 28 on this backbone. A flat profile means
  `fill_diagonal` or the radius is wrong.
- **The partitioning.** 100 % hydrophobic at the most buried positions and 0 %
  at the most exposed. If both come out near 50 %, the burial term is not
  reaching the logits.
- **Monotonicity.** scRMSD must increase and scTM decrease down the whole
  ensemble table. A non-monotonic row means you are drawing fresh random
  numbers per sigma instead of reusing seeds.

## Wiring in a real predictor

To replace the stipulated ensemble with actual refolding, keep every metric
function as written and swap the structure source. The ESMFold path, using the
same stack as module 18:

```python
from transformers import AutoTokenizer, EsmForProteinFolding

tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
folder = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
folder.esm = folder.esm.half()
folder = folder.cuda().eval()

def fold(seq: str) -> np.ndarray:
    inputs = tok([seq], return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        out = folder(inputs["input_ids"].cuda())
    # positions: (recycles, batch, L, atoms, 3); atom 1 is CA
    return out["positions"][-1, 0, :, 1].float().cpu().numpy()
```

and for the designer, the real ProteinMPNN from module 21 in place of
`design_logits`. On module 18's numbers, ESMFold with an FP16 backbone needs
roughly 7–10 GB of VRAM at this length, and a few seconds per sequence. With
twelve designs the whole loop runs in about a minute on a single GPU.

Two things to add once you are running real models, because they change the
numbers materially:

- **A pLDDT floor.** `out["plddt"]` is in the same output dict. Requiring mean
  pLDDT > 70 on the refolded structure removes designs where the predictor
  never committed to anything.
- **Sampling temperature.** ProteinMPNN's default of 0.1 gives high recovery
  and low diversity; 0.3 or higher is more usual for design campaigns. The
  designability rate moves a lot with this knob, so quote it.

## Going deeper

- **Dauparas et al, 2022** — *Robust deep learning-based protein sequence design using ProteinMPNN* — [https://www.science.org/doi/10.1126/science.add2187](https://www.science.org/doi/10.1126/science.add2187). Source of the 52.4 % / 32.9 % recovery comparison, and of the random-decoding-order idea from module 21.
- **Watson et al, 2023** — *De novo design of protein structure and function with RFdiffusion* — [https://www.nature.com/articles/s41586-023-06415-8](https://www.nature.com/articles/s41586-023-06415-8). The paper that made ProteinMPNN-then-refold the standard in-silico filter, with the designability / diversity / novelty triple used throughout.
- **Pacesa et al, 2025** — *One-shot design of functional protein binders with BindCraft* — [https://www.nature.com/articles/s41586-025-09429-6](https://www.nature.com/articles/s41586-025-09429-6). Reports its in-silico filter pass rates and its experimental hit rates side by side, which is as close as the literature gets to telling you what a self-consistency filter is worth. Module 22.5 builds its optimisation schedule.
- **Zhang & Skolnick, 2005** — *TM-align: a protein structure alignment algorithm based on the TM-score* — [https://doi.org/10.1093/nar/gki524](https://doi.org/10.1093/nar/gki524). The superposition search that the single-Kabsch version here approximates.
- **Hsu et al, 2022** — *Learning inverse folding from millions of predicted structures* (ESM-IF1) — published at ICML 2022, [https://proceedings.mlr.press/v162/hsu22a.html](https://proceedings.mlr.press/v162/hsu22a.html); preprint at [https://www.biorxiv.org/content/10.1101/2022.04.10.487779](https://www.biorxiv.org/content/10.1101/2022.04.10.487779). Section 4 is unusually direct about the limits of sequence recovery as a metric.
- **Kabsch, 1976** — *A solution for the best rotation to relate two sets of vectors* — [https://doi.org/10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873). Two pages; the determinant correction is in the 1978 follow-up note, [https://doi.org/10.1107/S0567739478001680](https://doi.org/10.1107/S0567739478001680).

## Things to try after

1. **Break Kabsch on purpose.** Remove the determinant correction and re-run.
   The mirror-image check drops to ~0 Å and every metric silently becomes
   chirality-blind — the same blind spot module 14.5 found in the distogram,
   arriving by a completely different route.
2. **Sweep the length.** Compute $d_0$ and the scRMSD equivalent of scTM = 0.5
   for $L$ = 50, 100, 200, 400. Plot the ratio. This tells you exactly how
   badly the two conventions diverge on real design targets.
3. **Make a bad backbone.** Replace the fitted loop torsions with random ones,
   rebuild, and compare the radius of gyration, the long-range contact count
   and the burial spread against the bundle. Then look at what the designer
   produces for it. The point is how little signal an extended backbone offers.
4. **Add the pLDDT floor** to the pass criterion — using the stipulated
   ensemble, stand in a confidence value that falls with perturbation — and
   watch the designability rate drop. Then argue about whether that is the
   filter working or the filter double-counting.
5. **Hinge somewhere else.** Move the twist to the *first* loop, so two thirds
   of the chain swings instead of one third, and redo the part-5 table. The
   scRMSD/scTM gap should widen; work out why before running it.
