## Hints

### TODO 1 — NeRF placement

The whole construction is: build an orthonormal frame at atom C, then step
into it using spherical coordinates.

```python
def place_atom(a, b, c, bond, angle_deg, torsion_deg):
    ang, tor = np.deg2rad(angle_deg), np.deg2rad(torsion_deg)
    bc = c - b
    bc = bc / np.linalg.norm(bc)          # along the B->C bond
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)             # normal to the ABC plane
    m = np.cross(n, bc)                   # in-plane, perpendicular to bc
    return (c
            + (-bond * np.cos(ang)) * bc
            + (bond * np.sin(ang) * np.cos(tor)) * m
            + (bond * np.sin(ang) * np.sin(tor)) * n)
```

Two sign conventions to get right. The `-cos(angle)` is because the bond angle
is measured at C *between* B and D, so D leans back against the incoming bond
rather than continuing along it — a 180° angle means a straight chain. And the
frame $(\mathbf{bc}, \mathbf{m}, \mathbf{n})$ must be right-handed for
positive torsions to come out clockwise when sighting down B→C, which is the
IUPAC convention.

### TODO 2 — walking the chain

```python
for i in range(1, L):
    N[i] = place_atom(N[i-1], CA[i-1], C[i-1], B_C_N, A_CA_C_N, psi[i-1])
    CA[i] = place_atom(CA[i-1], C[i-1], N[i], B_N_CA, A_C_N_CA, OMEGA)
    C[i] = place_atom(C[i-1], N[i], CA[i], B_CA_C, A_N_CA_C, phi[i])
```

Read each line as "the torsion about the bond I am rotating around". $\psi_i$
is defined as N–CA–C–N, so it is the torsion you supply when placing the *next*
residue's N. $\phi_i$ is C–N–CA–C, so it is supplied when placing that
residue's own C. $\omega$ is the peptide bond, essentially always 180°.

### TODO 3 — the distogram

```python
z = (distances[:, None] - centres) / sigma
p = np.exp(-0.5 * z ** 2)
return p / p.sum(1, keepdims=True)
```

Broadcasting does the work: `(n_pairs, 1)` against `(n_bins,)` gives
`(n_pairs, n_bins)`. There is no need for the Gaussian normalising constant —
the row normalisation absorbs it.

### TODO 4 — Kabsch and the metrics

```python
def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (R @ Pc.T).T, Qc
```

The `d` term is the whole point: flipping the sign of the smallest singular
value's contribution forces $\det R = +1$, so you get a rotation and never a
reflection. Drop it and stage 6 reports an RMSD of 0.00 Å between a structure
and its mirror image, which is wrong in an interesting way — try it once.

`rmsd` and `tm_score` then both start from `Pr, Qc = kabsch(P, Q)` and work
with `dist = np.sqrt(((Pr - Qc) ** 2).sum(1))`.

### TODO 5 — the potential and the energy

```python
ref = P.mean(0)
ref = ref / ref.sum()
V = -(np.log(P + 1e-9) - np.log(ref + 1e-9))
```

and inside `energy_and_grad`:

```python
vec = CA[pi] - CA[pj]
d = np.sqrt((vec ** 2).sum(1))
value, deriv = potential.value_and_deriv(d)
w = (deriv / np.maximum(d, 1e-9))[:, None] * vec
dE_dCA = np.zeros_like(CA)
np.add.at(dE_dCA, pi, w)
np.add.at(dE_dCA, pj, -w)
g_phi, g_psi = torsion_gradient(N, CA, C, dE_dCA)
return float(value.sum()), np.concatenate([g_phi, g_psi]) * (np.pi / 180.0)
```

`np.add.at` rather than `dE_dCA[pi] += w`: a residue appears in many pairs, and
fancy-index assignment silently keeps only the last write instead of
accumulating. This is one of the classic numpy traps and it produces a gradient
that is wrong but plausible-looking — stage 3 will catch it.

The chain rule for the distance term is
$\partial d_{ij} / \partial \mathbf{r}_i = (\mathbf{r}_i - \mathbf{r}_j)/d_{ij}$,
with the opposite sign for $j$. That is what the two `np.add.at` lines encode.

## Sanity checks

Work through these in order; each one isolates a different bug.

- **Geometry.** With all $\phi = -57$, $\psi = -47$, consecutive CA atoms should
  sit 3.80 Å apart, CA$(i)$–CA$(i{+}3)$ about 5.2 Å and CA$(i)$–CA$(i{+}4)$
  about 6.4 Å. If the first is right and the others are not, your torsion
  arguments are attached to the wrong `place_atom` calls.
- **Handedness.** An α-helix built with $\phi = -57, \psi = -47$ must be
  **right-handed**. Take three consecutive CA atoms plus the next one and
  compute the CA–CA–CA–CA dihedral: it should be about $+50°$. A value near
  $-50°$ means your frame is left-handed — check the order of the arguments to
  the cross products in `place_atom`.
- **Round trip.** `build_backbone(phi_true, psi_true)` twice must give
  bit-identical output; there is no randomness in it.
- **Gradient.** Stage 3 should report a relative error around $10^{-6}$. A
  value around $10^{-2}$ usually means the degree/radian factor; a value near
  1.0 means the sign of `w` is flipped or you used `+=` instead of `np.add.at`.
- **Entropy.** A $\sigma = 0.6$ Å Gaussian on 0.5 Å bins should land near 1.58
  nats, comfortably below the 3.69 of a uniform distribution. If you get
  exactly 3.69 your Gaussian is far too wide, or `sigma` is being read in the
  wrong units.
- **Mirror.** The energy difference in stage 6 must be *exactly* zero to
  floating-point noise. Anything else means the scored pair list and the
  distances you are comparing have drifted out of sync.

## Runtime

About 25 seconds on a laptop CPU: eight restarts, roughly 300–400 L-BFGS
iterations each, around 6 ms per energy-and-gradient evaluation. There is no
GPU path and none is needed.

If it is taking minutes rather than seconds, check that you actually returned
the gradient and passed `jac=True`. Without it, SciPy estimates the gradient by
finite differences, which costs 52 extra `build_backbone` calls per iteration —
roughly a 30× slowdown, and the module was specifically designed to avoid it.

## Going deeper

- **Senior et al, 2020** — *Improved protein structure prediction using potentials from deep learning* — [https://www.nature.com/articles/s41586-019-1923-7](https://www.nature.com/articles/s41586-019-1923-7). The AlphaFold1 paper. Section "Structure realisation by gradient descent" is precisely this module. Worth reading for how much of the system is not learned.
- **AlphaFold1 lecture, Princeton COS 598L (Spring 2026)** — [lecture 2 slides](https://www.cs.princeton.edu/courses/archive/spr26/cos598L/lectures/2026_02_03_lec2_alphafold1.pdf). Ellen Zhong's treatment of the same pipeline, with the distogram binning and the spline potential drawn out.
- **Parsons et al, 2005** — *Practical conversion from torsion space to Cartesian space for in silico protein synthesis* — [https://doi.org/10.1002/jcc.20237](https://doi.org/10.1002/jcc.20237). The NeRF paper. Describes the same construction you wrote, plus the $O(\log n)$ divide-and-conquer variant for very long chains.
- **Kabsch, 1976** — *A solution for the best rotation to relate two sets of vectors* — [https://doi.org/10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873). Two pages. The reflection case — the determinant correction in the code above — is settled in the follow-up note, *A discussion of the solution for the best rotation to relate two sets of vectors* (1978, [https://doi.org/10.1107/S0567739478001680](https://doi.org/10.1107/S0567739478001680)).
- **Zhang & Skolnick, 2004** — *Scoring function for automated assessment of protein structure template quality* — [https://doi.org/10.1002/prot.20264](https://doi.org/10.1002/prot.20264). Where $d_0 = 1.24\sqrt[3]{L-15} - 1.8$ comes from, and why TM-score is length-independent in a way RMSD is not.
- **Crippen & Havel, 1988** — *Distance Geometry and Molecular Conformation*. The classical treatment of what a distance matrix does and does not determine, written for NMR structure determination a decade before anyone tried it with a neural network.

## Things to try after

1. **Break the torsion prior.** Initialise from `rng.uniform(-180, 180)`
   instead of the noisy truth. Convergence collapses, and some restarts land in
   the mirror-image basin with an energy as good as the correct one. This is
   stage 6's point made dynamically rather than statically.
2. **Blur the distogram harder.** Raise `SIGMA` to 1.5 Å, then 3.0 Å, and plot
   best RMSD against it. The degradation is the honest version of "how good does
   the distance prediction have to be?" — which is the question AlphaFold1's
   whole architecture was an answer to.
3. **Remove the reference correction.** Set `V = -log(P)` and re-run. The
   optimiser now spends most of its effort satisfying the generic
   distance-distribution hump, and the structures get noticeably worse.
4. **Add a steric term.** Penalise any CA pair closer than 4 Å with
   $k(4 - d)^2$. It changes little here, and a great deal once you have blurred
   the distogram in exercise 2 — which is exactly why the published system
   carried one.
5. **Coarsen the bins.** Drop `N_BINS` to 10 and watch the spline potential
   become too smooth to localise anything. Then raise it to 200 and watch it
   become jagged enough to trap the optimiser. The 64 bins AlphaFold1 used were
   not an arbitrary choice.
6. **Fold a real protein.** Parse a small PDB with the Biopython code from
   *PDB files and 3D structure parsing*, take its real CA–CA distances, and run the same pipeline. You will
   need the steric term from exercise 4, and the result will be worse — real
   backbones are not built from ideal torsions.
