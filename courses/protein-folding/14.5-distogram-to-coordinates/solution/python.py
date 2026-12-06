"""
Reference solution for module 14.5: AlphaFold1 in miniature.

Build an ideal backbone from torsions, turn its CA-CA distances into a
binned distogram, convert that distogram into a smooth pairwise potential,
and recover the coordinates by L-BFGS over the torsions.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

# Ideal backbone geometry (Engh & Huber bond lengths / angles, in A and deg).
B_N_CA, B_CA_C, B_C_N = 1.458, 1.525, 1.329
A_N_CA_C, A_CA_C_N, A_C_N_CA = 111.2, 116.2, 121.7
OMEGA = 180.0

HELIX = (-57.0, -47.0)
SEGMENTS = [("H", 11), ("L", 5), ("H", 11)]
LOOP_TORSIONS = [(-70.0, 140.0), (-125.0, 65.0), (58.0, 38.0),
                 (-95.0, 5.0), (-64.0, -32.0)]

N_BINS, D_MIN, D_MAX = 40, 2.0, 22.0
SIGMA = 0.6          # width of the simulated prediction, in A
SEQ_SEP = 3          # only score pairs at least this far apart in sequence
TORSION_SIGMA = 45.0  # spread of the simulated torsion network, in deg
N_RESTARTS = 8
MAX_ITER = 400


# ── Stage 1: torsions to coordinates ──────────────────────────────────────

def place_atom(a, b, c, bond, angle_deg, torsion_deg):
    """Natural extension reference frame: place D given A-B-C plus the
    C-D bond length, the B-C-D angle and the A-B-C-D torsion."""
    ang, tor = np.deg2rad(angle_deg), np.deg2rad(torsion_deg)
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)
    m = np.cross(n, bc)
    return (c
            + (-bond * np.cos(ang)) * bc
            + (bond * np.sin(ang) * np.cos(tor)) * m
            + (bond * np.sin(ang) * np.sin(tor)) * n)


def build_backbone(phi, psi):
    """Place N, CA and C for every residue. phi[0] and psi[-1] are unused."""
    L = len(phi)
    N = np.zeros((L, 3))
    CA = np.zeros((L, 3))
    C = np.zeros((L, 3))
    N[0] = (0.0, 0.0, 0.0)
    CA[0] = (B_N_CA, 0.0, 0.0)
    ang = np.deg2rad(A_N_CA_C)
    C[0] = CA[0] + B_CA_C * np.array([-np.cos(ang), np.sin(ang), 0.0])
    for i in range(1, L):
        N[i] = place_atom(N[i-1], CA[i-1], C[i-1], B_C_N, A_CA_C_N, psi[i-1])
        CA[i] = place_atom(CA[i-1], C[i-1], N[i], B_N_CA, A_C_N_CA, OMEGA)
        C[i] = place_atom(C[i-1], N[i], CA[i], B_CA_C, A_N_CA_C, phi[i])
    return N, CA, C


def target_torsions():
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


# ── Stage 2: the distogram and its potential ──────────────────────────────

def make_distogram(distances, centres, sigma):
    """Simulate a prediction: a Gaussian over bins centred on the truth."""
    z = (distances[:, None] - centres) / sigma
    p = np.exp(-0.5 * z ** 2)
    return p / p.sum(1, keepdims=True)


class PairPotential:
    """One cubic spline per pair over -log(p / p_ref), all evaluated at once."""

    def __init__(self, centres, V):
        spline = CubicSpline(centres, V.T, axis=0, extrapolate=True)
        self.x = centres
        self.c = spline.c                       # (4, n_intervals, n_pairs)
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
        # Outside the binned range the potential is held flat, so no force.
        return value, np.where(inside, deriv, 0.0)


# ── Stage 3: the analytic torsion gradient ────────────────────────────────

def torsion_gradient(N, CA, C, dE_dCA):
    """Chain-rule dE/dCA through to dE/dphi and dE/dpsi, per radian.

    Turning phi_i rotates everything downstream of the N_i->CA_i bond;
    turning psi_i rotates everything downstream of CA_i->C_i. For a rotation
    by theta about a unit axis u through pivot p, d r / d theta = u x (r - p),
    so the chain rule is a sum of dot products.
    """
    L = len(CA)
    g_phi = np.zeros(L - 1)
    g_psi = np.zeros(L - 1)
    for i in range(1, L):
        u = CA[i] - N[i]
        u = u / np.linalg.norm(u)
        g_phi[i-1] = np.sum(dE_dCA[i:] * np.cross(u, CA[i:] - CA[i]))
    for i in range(L - 1):
        u = C[i] - CA[i]
        u = u / np.linalg.norm(u)
        g_psi[i] = np.sum(dE_dCA[i+1:] * np.cross(u, CA[i+1:] - CA[i]))
    return g_phi, g_psi


# ── Superposition and metrics ─────────────────────────────────────────────

def kabsch(P, Q):
    """Rotate P onto Q about their centroids. Returns both, centred."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (R @ Pc.T).T, Qc


def rmsd(P, Q):
    Pr, Qc = kabsch(P, Q)
    return float(np.sqrt(((Pr - Qc) ** 2).sum(1).mean()))


def tm_score(P, Q):
    L = len(P)
    d0 = 1.24 * np.cbrt(L - 15) - 1.8
    Pr, Qc = kabsch(P, Q)
    dist = np.sqrt(((Pr - Qc) ** 2).sum(1))
    return float(np.mean(1.0 / (1.0 + (dist / d0) ** 2)))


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

    ref = P.mean(0)
    ref = ref / ref.sum()
    V = -(np.log(P + 1e-9) - np.log(ref + 1e-9))
    potential = PairPotential(centres, V)

    def unpack(x):
        phi = np.concatenate([[0.0], x[: L - 1]])
        psi = np.concatenate([x[L - 1:], [0.0]])
        return phi, psi

    def energy_and_grad(x):
        phi, psi = unpack(x)
        N, CA, C = build_backbone(phi, psi)
        vec = CA[pi] - CA[pj]
        d = np.sqrt((vec ** 2).sum(1))
        value, deriv = potential.value_and_deriv(d)
        w = (deriv / np.maximum(d, 1e-9))[:, None] * vec
        dE_dCA = np.zeros_like(CA)
        np.add.at(dE_dCA, pi, w)
        np.add.at(dE_dCA, pj, -w)
        g_phi, g_psi = torsion_gradient(N, CA, C, dE_dCA)
        grad = np.concatenate([g_phi, g_psi]) * (np.pi / 180.0)
        return float(value.sum()), grad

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
