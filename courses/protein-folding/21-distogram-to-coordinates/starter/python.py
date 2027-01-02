"""
AlphaFold1 in miniature: distogram -> spline potential -> L-BFGS -> coordinates.

Five TODOs. `PairPotential` and `torsion_gradient` are provided; everything
else is yours. See problem.md for the expected output format.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

# Ideal backbone geometry (Engh & Huber), in angstroms and degrees.
B_N_CA, B_CA_C, B_C_N = 1.458, 1.525, 1.329
A_N_CA_C, A_CA_C_N, A_C_N_CA = 111.2, 116.2, 121.7
OMEGA = 180.0

HELIX = (-57.0, -47.0)
SEGMENTS = [("H", 11), ("L", 5), ("H", 11)]
LOOP_TORSIONS = [(-70.0, 140.0), (-125.0, 65.0), (58.0, 38.0),
                 (-95.0, 5.0), (-64.0, -32.0)]

N_BINS, D_MIN, D_MAX = 40, 2.0, 22.0
SIGMA = 0.6            # width of the simulated prediction, in A
SEQ_SEP = 3            # only score pairs at least this far apart in sequence
TORSION_SIGMA = 45.0   # spread of the simulated torsion network, in degrees
N_RESTARTS = 8
MAX_ITER = 400


# ── Stage 1: torsions to coordinates ──────────────────────────────────────

def place_atom(a, b, c, bond, angle_deg, torsion_deg):
    """Natural extension reference frame.

    Given three placed atoms A, B, C (each a length-3 array), place a fourth
    atom D such that |CD| = bond, angle(B, C, D) = angle_deg, and the dihedral
    A-B-C-D = torsion_deg.

    The construction: build an orthonormal frame at C from the BC direction
    and the ABC plane normal, then step off into it.
    """
    # TODO 1: implement NeRF placement.
    #   bc = unit(c - b)
    #   n  = unit(cross(b - a, bc))       # normal to the ABC plane
    #   m  = cross(n, bc)                 # completes the right-handed frame
    #   return c - bond*cos(angle)*bc
    #            + bond*sin(angle)*cos(torsion)*m
    #            + bond*sin(angle)*sin(torsion)*n
    return np.zeros(3)


def build_backbone(phi, psi):
    """Place N, CA and C for every residue, walking N-terminus to C.

    phi[0] and psi[-1] are unused: the first residue has no preceding C and
    the last has no following N. Returns three (L, 3) arrays.

    The first residue is placed by hand to fix the frame; after that each
    residue needs three calls to place_atom:
        N[i]  from (N, CA, C)[i-1]   with torsion psi[i-1]
        CA[i] from (CA, C)[i-1], N[i] with torsion OMEGA
        C[i]  from C[i-1], N[i], CA[i] with torsion phi[i]
    """
    L = len(phi)
    N = np.zeros((L, 3))
    CA = np.zeros((L, 3))
    C = np.zeros((L, 3))
    N[0] = (0.0, 0.0, 0.0)
    CA[0] = (B_N_CA, 0.0, 0.0)
    ang = np.deg2rad(A_N_CA_C)
    C[0] = CA[0] + B_CA_C * np.array([-np.cos(ang), np.sin(ang), 0.0])
    # TODO 2: fill in residues 1..L-1.
    return N, CA, C


def target_torsions():
    """Expand SEGMENTS into per-residue (phi, psi) arrays."""
    phi, psi, li = [], [], 0
    for kind, n in SEGMENTS:
        for _ in range(n):
            if kind == "H":
                phi.append(HELIX[0])
                psi.append(HELIX[1])
            else:
                p, s = LOOP_TORSIONS[li % len(LOOP_TORSIONS)]
                li += 1
                phi.append(p)
                psi.append(s)
    return np.array(phi), np.array(psi)


# ── Stage 2: the distogram ────────────────────────────────────────────────

def make_distogram(distances, centres, sigma):
    """Simulate a predicted distogram.

    `distances` is (n_pairs,), `centres` is (n_bins,). Put a Gaussian of
    width `sigma` over the bin centres for each pair and normalise each row
    to sum to 1. Returns (n_pairs, n_bins).
    """
    # TODO 3: build and row-normalise the Gaussian.
    return np.zeros((len(distances), len(centres)))


# ── Provided: the pair potential ──────────────────────────────────────────

class PairPotential:
    """One cubic spline per pair, all evaluated in a single vectorised call.

    SciPy's CubicSpline can hold a whole stack of splines at once (pass y with
    the interpolation axis first), but calling it evaluates every spline at
    every query point. Here each pair needs its own spline at its own
    distance, so we reach into the fitted coefficients and evaluate the cubic
    by hand. `self.c` has shape (4, n_intervals, n_pairs).
    """

    def __init__(self, centres, V):
        spline = CubicSpline(centres, V.T, axis=0, extrapolate=True)
        self.x = centres
        self.c = spline.c
        self.idx = np.arange(V.shape[0])
        self.lo, self.hi = centres[0], centres[-1]

    def value_and_deriv(self, d):
        inside = (d >= self.lo) & (d <= self.hi)
        dc = np.clip(d, self.lo, self.hi)
        k = np.clip(np.searchsorted(self.x, dc) - 1, 0, len(self.x) - 2)
        dx = dc - self.x[k]
        c0 = self.c[0, k, self.idx]
        c1 = self.c[1, k, self.idx]
        c2 = self.c[2, k, self.idx]
        c3 = self.c[3, k, self.idx]
        value = ((c0 * dx + c1) * dx + c2) * dx + c3
        deriv = (3.0 * c0 * dx + 2.0 * c1) * dx + c2
        # Outside the binned range the potential is held flat: no force.
        return value, np.where(inside, deriv, 0.0)


# ── Provided: the analytic torsion gradient ───────────────────────────────

def torsion_gradient(N, CA, C, dE_dCA):
    """Chain-rule Cartesian forces back to dE/dphi and dE/dpsi, per radian.

    Turning phi_i rotates every atom downstream of the N_i -> CA_i bond;
    turning psi_i rotates everything downstream of CA_i -> C_i. For a rotation
    by theta about a unit axis u passing through pivot p,

        d r / d theta = u x (r - p)

    so each torsion derivative is a sum of dot products over the atoms it
    moves. This is why folding in torsion space costs one backward walk rather
    than 2L finite-difference rebuilds.
    """
    L = len(CA)
    g_phi = np.zeros(L - 1)
    g_psi = np.zeros(L - 1)
    for i in range(1, L):
        u = CA[i] - N[i]
        u = u / np.linalg.norm(u)
        g_phi[i - 1] = np.sum(dE_dCA[i:] * np.cross(u, CA[i:] - CA[i]))
    for i in range(L - 1):
        u = C[i] - CA[i]
        u = u / np.linalg.norm(u)
        g_psi[i] = np.sum(dE_dCA[i + 1:] * np.cross(u, CA[i + 1:] - CA[i]))
    return g_phi, g_psi


# ── Stage 5: superposition and metrics ────────────────────────────────────

def kabsch(P, Q):
    """Optimally rotate P onto Q about their centroids.

    Centre both, take the SVD of the covariance P^T Q, and build the rotation
    from it. The det correction stops the SVD handing back a reflection, which
    would let a mirror-image model score as a perfect match.

    Returns (rotated_P_centred, Q_centred).
    """
    # TODO 4a: implement Kabsch superposition.
    return P - P.mean(0), Q - Q.mean(0)


def rmsd(P, Q):
    """Root-mean-square deviation after optimal superposition."""
    # TODO 4b
    return 0.0


def tm_score(P, Q):
    """TM-score after optimal superposition, with the standard d0.

        d0 = 1.24 * cbrt(L - 15) - 1.8
        TM = (1/L) * sum_i 1 / (1 + (d_i / d0)^2)
    """
    # TODO 4c
    return 0.0


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    phi_true, psi_true = target_torsions()
    L = len(phi_true)
    _, ca_true, _ = build_backbone(phi_true, psi_true)
    Dtrue = np.sqrt(((ca_true[:, None] - ca_true[None]) ** 2).sum(-1))
    rg = float(np.sqrt(((ca_true - ca_true.mean(0)) ** 2).sum(1).mean()))
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None])
    closest = float(Dtrue[sep >= 3].min())

    n_h = sum(n for k, n in SEGMENTS if k == "H")
    n_l = sum(n for k, n in SEGMENTS if k == "L")
    print("Stage 1 - ideal backbone from torsions")
    print(f"  Residues: {L} ({n_h} helical, {n_l} loop)")
    print(f"  CA(i)-CA(i+1): {Dtrue[0, 1]:.3f} A")
    print(f"  CA(i)-CA(i+3): {Dtrue[2, 5]:.3f} A   (inside a helix)")
    print(f"  CA(i)-CA(i+4): {Dtrue[2, 6]:.3f} A   (inside a helix)")
    print(f"  Radius of gyration: {rg:.2f} A")
    print(f"  Closest |i-j| >= 3 CA pair: {closest:.2f} A")
    print()

    edges = np.linspace(D_MIN, D_MAX, N_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    iu = np.triu_indices(L, SEQ_SEP)
    keep = Dtrue[iu] < D_MAX
    pi, pj = iu[0][keep], iu[1][keep]
    d_true = Dtrue[pi, pj]

    P = make_distogram(d_true, centres, SIGMA)
    entropy = float(-(P * np.log(P + 1e-12)).sum(1).mean())
    print("Stage 2 - simulated distogram")
    print(f"  Bins: {N_BINS} over [{D_MIN:.1f}, {D_MAX:.1f}] A, "
          f"width {edges[1] - edges[0]:.3f} A")
    print(f"  Scored pairs (|i-j| >= {SEQ_SEP}, d < {D_MAX:.0f} A): "
          f"{len(pi)} of {len(iu[0])}")
    print(f"  Mean per-pair entropy: {entropy:.3f} nats "
          f"(uniform would be {np.log(N_BINS):.3f})")
    print()

    # TODO 5a: build the reference-corrected potential.
    #   ref = column mean of P, renormalised to sum to 1
    #   V   = -(log(P + 1e-9) - log(ref + 1e-9))      shape (n_pairs, n_bins)
    ref = np.ones(N_BINS) / N_BINS
    V = np.zeros_like(P)
    potential = PairPotential(centres, V)

    def unpack(x):
        """x holds phi[1:] then psi[:-1]; pad the two unused slots."""
        phi = np.concatenate([[0.0], x[: L - 1]])
        psi = np.concatenate([x[L - 1:], [0.0]])
        return phi, psi

    def energy_and_grad(x):
        """Return (energy, gradient) for L-BFGS, gradient in per-degree units."""
        phi, psi = unpack(x)
        N, CA, C = build_backbone(phi, psi)
        # TODO 5b: pairwise vectors and distances for (pi, pj), then
        #   value, deriv = potential.value_and_deriv(d)
        #   scatter  w = (deriv / d)[:, None] * vec  into dE_dCA with
        #   np.add.at(dE_dCA, pi, w) and np.add.at(dE_dCA, pj, -w)
        #   g_phi, g_psi = torsion_gradient(N, CA, C, dE_dCA)
        #   the optimiser works in degrees, so scale the gradient by pi/180
        return 0.0, np.zeros_like(x)

    rng = np.random.default_rng(1)
    x_probe = np.concatenate([rng.uniform(-150, -40, L - 1),
                              rng.uniform(-60, 150, L - 1)])
    _, g_analytic = energy_and_grad(x_probe)
    h, worst = 1e-5, 0.0
    for k in rng.choice(len(x_probe), 12, replace=False):
        xp, xm = x_probe.copy(), x_probe.copy()
        xp[k] += h
        xm[k] -= h
        num = (energy_and_grad(xp)[0] - energy_and_grad(xm)[0]) / (2 * h)
        worst = max(worst, abs(num - g_analytic[k]) / max(abs(num), 1e-8))
    print("Stage 3 - gradient check")
    print(f"  Max relative error vs finite difference: {worst:.1e}")
    print()

    native_energy = energy_and_grad(
        np.concatenate([phi_true[1:], psi_true[:-1]]))[0]

    rng = np.random.default_rng(0)
    rows = []
    print("Stage 4 - folding from the distogram")
    print("  restart    energy    RMSD      TM")
    for r in range(N_RESTARTS):
        x0 = np.concatenate([
            phi_true[1:] + rng.normal(0, TORSION_SIGMA, L - 1),
            psi_true[:-1] + rng.normal(0, TORSION_SIGMA, L - 1),
        ])
        res = minimize(energy_and_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": MAX_ITER})
        phi, psi = unpack(res.x)
        _, ca, _ = build_backbone(phi, psi)
        rows.append((float(res.fun), rmsd(ca, ca_true), tm_score(ca, ca_true)))
        print(f"  {r + 1:7d}  {rows[-1][0]:8.1f}  {rows[-1][1]:6.2f}  "
              f"{rows[-1][2]:6.3f}")
    print()

    best_e = min(range(N_RESTARTS), key=lambda i: rows[i][0])
    best_rmsd = min(r[1] for r in rows)
    print("Stage 5 - picking a model without knowing the answer")
    print(f"  Native energy at the true torsions: {native_energy:.1f}")
    print(f"  Lowest-energy restart: {best_e + 1} (energy {rows[best_e][0]:.1f})")
    print(f"  Its RMSD: {rows[best_e][1]:.2f} A, TM-score {rows[best_e][2]:.3f}")
    print(f"  Best RMSD available across restarts: {best_rmsd:.2f} A")
    print(f"  RMSD cost of that choice: {rows[best_e][1] - best_rmsd:.2f} A")
    print()

    mirror = ca_true * np.array([1.0, 1.0, -1.0])
    d_mirror = np.sqrt(((mirror[pi] - mirror[pj]) ** 2).sum(1))
    e_native = float(potential.value_and_deriv(Dtrue[pi, pj])[0].sum())
    e_mirror = float(potential.value_and_deriv(d_mirror)[0].sum())
    print("Stage 6 - what the distogram cannot see")
    print(f"  Energy of the native fold:   {e_native:.4f}")
    print(f"  Energy of its mirror image:  {e_mirror:.4f}")
    print(f"  Difference: {abs(e_native - e_mirror):.4f}")
    print(f"  RMSD between them: {rmsd(mirror, ca_true):.2f} A")


if __name__ == "__main__":
    main()
