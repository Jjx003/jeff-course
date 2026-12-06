"""
Self-consistency: design for a backbone, refold, and compare.

Five TODOs, all in the metrics and the designer. The backbone builder and
the refolded ensemble are provided. See problem.md for the expected output.
"""

import numpy as np

# Ideal backbone geometry (Engh & Huber), in angstroms and degrees.
B_N_CA, B_CA_C, B_C_N = 1.458, 1.525, 1.329
A_N_CA_C, A_CA_C_N, A_C_N_CA = 111.2, 116.2, 121.7
OMEGA = 180.0
HELIX = (-57.0, -47.0)

H, LP = 14, 4
SEGMENTS = [("H", H), ("L", LP), ("H", H), ("L", LP), ("H", H)]
# Loop torsions found by minimising the radius of gyration subject to a
# no-clash penalty; they fold the three helices back into a bundle.
LOOP_TORSIONS = [
    (-61.1, -0.3), (39.7, 97.9), (-139.1, -158.3), (-126.9, -158.1),
    (127.8, 47.7), (-55.9, 3.4), (76.8, -66.1), (-107.4, 111.6),
]
NRES = 3 * H + 2 * LP

BURIAL_RADIUS = 10.0
N_DESIGNS = 12
SAMPLE_T = 0.45
RMSD_PASS = 2.0
TM_PASS = 0.5
# Stipulated accuracies for the refolded ensemble: torsion noise in degrees.
SIGMAS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
N_REPEATS = 24

AA = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydropathy; positive is hydrophobic.
KD = {"A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
      "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
      "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
      "W": -0.9, "Y": -1.3}
HELIX_FORMERS = set("AELMQKRH")
# Approximate natural abundances (percent). A composition prior, so the
# designer does not collapse onto the two most extreme residues.
BACKGROUND = {"A": 8.3, "R": 5.5, "N": 4.1, "D": 5.5, "C": 1.4, "Q": 3.9,
              "E": 6.8, "G": 7.1, "H": 2.3, "I": 5.9, "L": 9.7, "K": 5.8,
              "M": 2.4, "F": 3.9, "P": 4.7, "S": 6.6, "T": 5.4, "W": 1.1,
              "Y": 2.9, "V": 6.9}


# ── provided: the target backbone ─────────────────────────────────────────

def place_atom(a, b, c, bond, angle_deg, torsion_deg):
    ang, tor = np.deg2rad(angle_deg), np.deg2rad(torsion_deg)
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)
    m = np.cross(n, bc)
    return (c + (-bond * np.cos(ang)) * bc
              + (bond * np.sin(ang) * np.cos(tor)) * m
              + (bond * np.sin(ang) * np.sin(tor)) * n)


def build_ca(phi, psi):
    L = len(phi)
    Np = np.zeros(3)
    CAp = np.array([B_N_CA, 0.0, 0.0])
    ang = np.deg2rad(A_N_CA_C)
    Cp = CAp + B_CA_C * np.array([-np.cos(ang), np.sin(ang), 0.0])
    ca = np.zeros((L, 3))
    ca[0] = CAp
    for i in range(1, L):
        Ni = place_atom(Np, CAp, Cp, B_C_N, A_CA_C_N, psi[i - 1])
        CAi = place_atom(CAp, Cp, Ni, B_N_CA, A_C_N_CA, OMEGA)
        Ci = place_atom(Cp, Ni, CAi, B_CA_C, A_N_CA_C, phi[i])
        ca[i] = CAi
        Np, CAp, Cp = Ni, CAi, Ci
    return ca


def target_torsions():
    phi = np.full(NRES, HELIX[0])
    psi = np.full(NRES, HELIX[1])
    i, li = 0, 0
    for kind, n in SEGMENTS:
        if kind == "L":
            for k in range(n):
                phi[i + k], psi[i + k] = LOOP_TORSIONS[li]
                li += 1
        i += n
    return phi, psi


def helix_mask():
    mask = np.zeros(NRES)
    i = 0
    for kind, n in SEGMENTS:
        if kind == "H":
            mask[i:i + n] = 1.0
        i += n
    return mask


# ── the metrics ───────────────────────────────────────────────────────────

def kabsch(P, Q):
    """Optimally rotate P onto Q about their centroids, without reflecting.

    Centre both, take the SVD of Pc^T Qc, and build the rotation from it.
    The determinant correction matters: without it the SVD can hand back a
    reflection, and a mirror-image model would score as a perfect match.

    Returns (rotated_P_centred, Q_centred).
    """
    # TODO 1
    return P - P.mean(0), Q - Q.mean(0)


def deviations(P, Q):
    """Per-residue distance after optimal superposition. Shape (L,)."""
    # TODO 2
    return np.zeros(len(P))


def sc_rmsd(P, Q):
    """Self-consistency RMSD: root mean square of the deviations."""
    # TODO 3a
    return 0.0


def d0_for(L):
    """d0 = 1.24 * cbrt(L - 15) - 1.8."""
    # TODO 3b
    return 1.0


def tm_score(P, Q):
    """TM-score: mean of 1 / (1 + (d_i / d0)^2) over residues."""
    # TODO 3c
    return 0.0


def burial(ca, radius=BURIAL_RADIUS):
    """Neighbour count within `radius` for each residue, excluding self.

    This is the crudest possible burial measure and it is enough: the
    designer only needs to know which positions face in.
    """
    # TODO 4
    return np.zeros(len(ca), dtype=int)


# ── the designer ──────────────────────────────────────────────────────────

def design_logits(bury, helical):
    """Burial- and helix-conditioned log-odds. A stub, not a trained model:
    ProteinMPNN learns this from structure; here it is written down."""
    # TODO 5: for each amino acid a, combine
    #   log(BACKGROUND[a] / 100)                     composition prior
    #   + 1.35 * z * (KD[a] / 4.5)                   burial x hydropathy
    #   + 0.85 * helical          if a in HELIX_FORMERS
    #   - 2.50 * helical          if a == "P"        proline breaks helices
    #   + 1.20 * (1 - helical) - 0.80 * helical   if a == "G"
    # where z is the z-scored burial. Returns (L, 20).
    z = (bury - bury.mean()) / bury.std()
    return np.zeros((len(bury), 20))


def sample_sequence(logits, rng, temperature):
    p = np.exp(logits / temperature)
    p /= p.sum(1, keepdims=True)
    return "".join(AA[rng.choice(20, p=row)] for row in p)


def argmax_sequence(logits):
    return "".join(AA[i] for i in logits.argmax(1))


def mean_pairwise_identity(seqs):
    tot, n = 0.0, 0
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            tot += sum(a == b for a, b in zip(seqs[i], seqs[j])) / len(seqs[i])
            n += 1
    return tot / n


# ── the refolded ensemble ─────────────────────────────────────────────────

def perturbed(phi, psi, sigma, seed):
    """A structure at a stipulated distance from the target.

    This stands in for running ESMFold on a designed sequence. It does NOT
    predict anything: it produces a structure whose accuracy we chose, so
    that the metric code has a controlled ensemble to work on. See tips.md
    for wiring in a real predictor.
    """
    rng = np.random.default_rng(seed)
    return build_ca(phi + rng.normal(0, sigma, NRES),
                    psi + rng.normal(0, sigma, NRES))


def mean_metrics(phi, psi, ca_target, sigma):
    """Average over repeats, reusing the same seeds at every sigma.

    Common random numbers: each repeat is the same random direction scaled
    by sigma, so the curve is monotonic and two sigmas can be compared
    without the noise of independent sampling swamping the difference.
    """
    rs, ts = [], []
    for k in range(N_REPEATS):
        ca = perturbed(phi, psi, sigma, seed=1000 + k)
        rs.append(sc_rmsd(ca, ca_target))
        ts.append(tm_score(ca, ca_target))
    return float(np.mean(rs)), float(np.mean(ts))


def hinge_decoy(phi, psi, loop_index, twist_deg):
    """Perturb one loop only, swinging everything after it as a rigid unit.

    This is the realistic failure mode: most of the model is right and one
    segment is hinged the wrong way. Isotropic noise cannot produce it, and
    it is exactly the case where scRMSD and scTM part company.
    """
    phi2, psi2 = phi.copy(), psi.copy()
    i, seen = 0, 0
    for kind, n in SEGMENTS:
        if kind == "L":
            if seen == loop_index:
                # One torsion, uncompensated: everything downstream of this
                # bond rotates rigidly and everything upstream is untouched.
                psi2[i] += twist_deg
                break
            seen += 1
        i += n
    return build_ca(phi2, psi2)


def solve_sigma(phi, psi, ca_target, key, target_value):
    """Bisect for the perturbation at which a metric hits a threshold."""
    lo, hi = 0.1, 20.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        r, t = mean_metrics(phi, psi, ca_target, mid)
        value = r if key == "rmsd" else t
        increasing = key == "rmsd"
        if (value < target_value) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    phi, psi = target_torsions()
    ca_target = build_ca(phi, psi)
    helical = helix_mask()
    bury = burial(ca_target)
    rg = float(np.sqrt(((ca_target - ca_target.mean(0)) ** 2).sum(1).mean()))
    d = np.sqrt(((ca_target[:, None] - ca_target[None]) ** 2).sum(-1))
    sep = np.abs(np.arange(NRES)[:, None] - np.arange(NRES)[None])

    print("Part 1 - the target backbone")
    print(f"  Residues: {NRES} (3 helices of {H}, 2 loops of {LP})")
    print(f"  Radius of gyration: {rg:.2f} A "
          f"(globular reference for L={NRES}: {2.2 * NRES ** 0.38:.2f} A)")
    print(f"  Closest non-local CA pair: {d[sep >= 3].min():.2f} A")
    print(f"  Long-range contacts (<8 A, |i-j| >= 6): "
          f"{int(((d < 8.0) & (sep >= 6)).sum() // 2)}")
    print(f"  Burial within {BURIAL_RADIUS:.0f} A: min {bury.min()}, "
          f"max {bury.max()}, mean {bury.mean():.1f}")
    print(f"  d0 for TM-score at this length: {d0_for(NRES):.2f} A")
    print()

    logits = design_logits(bury, helical)
    reference = argmax_sequence(logits)
    rng = np.random.default_rng(3)
    designs = [sample_sequence(logits, rng, SAMPLE_T) for _ in range(N_DESIGNS)]
    order = np.argsort(bury)
    buried_idx, exposed_idx = order[-12:], order[:12]
    agree = np.mean([sum(a == b for a, b in zip(s, reference)) / NRES
                     for s in designs])

    print("Part 2 - designing for it")
    print(f"  Sequences sampled: {N_DESIGNS} at temperature {SAMPLE_T}")
    print(f"  Modal sequence: {reference}")
    print(f"  Hydrophobic at the 12 most buried positions:  "
          f"{np.mean([KD[reference[i]] > 0 for i in buried_idx]) * 100:.0f}%")
    print(f"  Hydrophobic at the 12 most exposed positions: "
          f"{np.mean([KD[reference[i]] > 0 for i in exposed_idx]) * 100:.0f}%")
    print(f"  Mean pairwise identity among designs: "
          f"{mean_pairwise_identity(designs) * 100:.0f}%")
    print(f"  Mean agreement with the modal sequence: {agree * 100:.0f}%")
    print("  This backbone is de novo: there is no wild type, so sequence")
    print("  recovery is not even defined for it.")
    print()

    print("Part 3 - the refolded ensemble (accuracies stipulated, not predicted)")
    print("  torsion noise   scRMSD    scTM   <2A   >0.5")
    rows = []
    for sigma in SIGMAS:
        r, t = mean_metrics(phi, psi, ca_target, sigma)
        rows.append((sigma, r, t))
        print(f"  {sigma:9.1f} deg   {r:6.2f}  {t:6.3f}   "
              f"{'yes' if r < RMSD_PASS else ' no'}   "
              f"{'yes' if t > TM_PASS else ' no'}")
    print()

    s_rmsd = solve_sigma(phi, psi, ca_target, "rmsd", RMSD_PASS)
    s_tm = solve_sigma(phi, psi, ca_target, "tm", TM_PASS)
    r_at_tm, _ = mean_metrics(phi, psi, ca_target, s_tm)
    n_r = sum(r < RMSD_PASS for _, r, _ in rows)
    n_t = sum(t > TM_PASS for _, _, t in rows)

    print("Part 4 - where the two pass marks actually sit")
    print(f"  scRMSD reaches {RMSD_PASS:.1f} A at {s_rmsd:.2f} deg of noise")
    print(f"  scTM reaches {TM_PASS:.2f} at {s_tm:.2f} deg of noise")
    print(f"  At scTM = {TM_PASS:.2f} the scRMSD is {r_at_tm:.2f} A")
    print(f"  Ensemble members passing scRMSD < {RMSD_PASS:.1f} A: "
          f"{n_r}/{len(rows)}")
    print(f"  Ensemble members passing scTM > {TM_PASS:.2f}:     "
          f"{n_t}/{len(rows)}")
    print("  The two conventional criteria are not the same test.")
    print()

    print("Part 5 - the failure mode they disagree about")
    print("  A hinge error: one loop torsion twisted, so the last helix")
    print("  swings out while everything before it stays exact.")
    print("  twist   scRMSD    scTM   <2A   >0.5")
    for twist in (5.0, 10.0, 15.0, 20.0, 30.0):
        ca_h = hinge_decoy(phi, psi, loop_index=1, twist_deg=twist)
        r, t = sc_rmsd(ca_h, ca_target), tm_score(ca_h, ca_target)
        print(f"  {twist:5.0f}   {r:6.2f}  {t:6.3f}   "
              f"{'yes' if r < RMSD_PASS else ' no'}   "
              f"{'yes' if t > TM_PASS else ' no'}")
    ca_h = hinge_decoy(phi, psi, loop_index=1, twist_deg=30.0)
    devs = deviations(ca_h, ca_target)
    dev = np.sort(devs)[::-1]
    n_bad = int((devs > 4.0).sum())
    share = (dev[:n_bad] ** 2).sum() / (dev ** 2).sum() if n_bad else 0.0
    print()
    print("  Breaking down the 30-degree case, where they disagree:")
    print(f"    Residues within 1 A of the target: "
          f"{int((devs < 1.0).sum())} of {NRES}")
    print(f"    Residues beyond 4 A: {n_bad}")
    print(f"    Those {n_bad} carry {share * 100:.0f}% of the mean square "
          f"deviation,")
    print(f"    but can cost at most {n_bad / NRES * 100:.0f}% of the "
          f"TM-score.")


if __name__ == "__main__":
    main()
