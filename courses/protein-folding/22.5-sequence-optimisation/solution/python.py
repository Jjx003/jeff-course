"""
Reference solution for module 22.5: design as optimisation.

Relax a sequence into continuous logits, optimise, anneal back to discrete,
and compare the four-stage schedule against plain discrete hill-climbing at
a matched evaluation budget.
"""

import numpy as np
import torch
import torch.nn.functional as F

AA = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydropathy; positive is hydrophobic.
KD = {"A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
      "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
      "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
      "W": -0.9, "Y": -1.3}
# Helix propensity, kcal/mol relative to alanine; lower is a better helix
# former. The nineteen non-proline values are Pace & Scholtz 1998. Their
# published scale excludes proline, so the 3.16 below is a conventional added
# penalty rather than one of their measurements. See tips.md.
HP = {"A": 0.0, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26, "Q": 0.39,
      "E": 0.40, "I": 0.41, "W": 0.49, "S": 0.50, "Y": 0.53, "F": 0.54,
      "H": 0.61, "V": 0.61, "N": 0.65, "T": 0.66, "C": 0.68, "D": 0.69,
      "G": 1.00, "P": 3.16}
# Approximate natural abundances, percent.
BG = {"A": 8.3, "R": 5.5, "N": 4.1, "D": 5.5, "C": 1.4, "Q": 3.9, "E": 6.8,
      "G": 7.1, "H": 2.3, "I": 5.9, "L": 9.7, "K": 5.8, "M": 2.4, "F": 3.9,
      "P": 4.7, "S": 6.6, "T": 5.4, "W": 1.1, "Y": 2.9, "V": 6.9}

L = 24
PERIOD = 100.0            # degrees per residue around an alpha-helix
W_MOMENT, W_HELIX, W_PACK, W_COMP = 1.0, 0.8, 0.15, 0.5
STAGE_STEPS = (150, 150, 100)
POLISH_EVALS = 200
AF2_SECONDS = 5.0         # a realistic cost for one AlphaFold2 pass
LENGTH_SWEEP = (24, 60, 120, 240)

kd = torch.tensor([KD[a] for a in AA])
hp = torch.tensor([HP[a] for a in AA])
bg = torch.tensor([BG[a] / 100.0 for a in AA])
COS, SIN = None, None


def set_length(length):
    """Set the design length and rebuild the helical-wheel angles."""
    global L, COS, SIN
    L = length
    ang = torch.deg2rad(torch.arange(L, dtype=torch.float32) * PERIOD)
    COS, SIN = torch.cos(ang), torch.sin(ang)


set_length(L)


# ── the objective ─────────────────────────────────────────────────────────

def score(X):
    """Design score for a relaxed sequence. X is (L, 20), rows on the simplex.

    Four terms, all differentiable in X:
      moment  - Eisenberg hydrophobic moment at 100 deg/residue. Large when
                hydrophobic residues cluster on one face of the helix.
      helix   - mean helix propensity (negated, so higher is better).
      pack    - i,i+3 and i,i+4 hydrophobic pairs, which sit on the same
                face. Quadratic in X, so positions genuinely interact.
      comp    - KL from the design's composition to natural abundance,
                subtracted, to stop the optimiser emitting poly-anything.
    """
    h = X @ kd
    moment = torch.sqrt((h * COS).sum() ** 2 + (h * SIN).sum() ** 2) / L
    helix = -(X @ hp).mean()
    pack = ((h[:-3] * h[3:]).sum() + (h[:-4] * h[4:]).sum()) / (2 * L)
    comp = X.mean(0)
    kl = (comp * (torch.log(comp + 1e-9) - torch.log(bg))).sum()
    return W_MOMENT * moment + W_HELIX * helix + W_PACK * pack - W_COMP * kl


def one_hot(seq):
    return F.one_hot(torch.tensor([AA.index(c) for c in seq]), 20).float()


def to_seq(logits):
    return "".join(AA[i] for i in logits.argmax(1).tolist())


def hard_score(seq):
    with torch.no_grad():
        return float(score(one_hot(seq)))


# ── method 1: the four-stage schedule ─────────────────────────────────────

def four_stage(seed):
    """BindCraft's schedule: logits -> annealed softmax -> straight-through
    one-hot -> discrete polish. Returns (trace, best_sequence)."""
    torch.manual_seed(seed)
    logits = (0.1 * torch.randn(L, 20)).requires_grad_(True)
    trace = []
    best_seq, best_v, passes = None, -1e9, 0

    def note(tag):
        nonlocal best_seq, best_v
        seq = to_seq(logits.detach())
        v = hard_score(seq)
        if v > best_v:
            best_seq, best_v = seq, v
        trace.append((tag, v, best_v, passes))

    # Stage 1: unconstrained logits through a plain softmax. The sequence is
    # a cloud of superposed amino acids and the landscape is smooth.
    opt = torch.optim.Adam([logits], lr=0.2)
    for _ in range(STAGE_STEPS[0]):
        opt.zero_grad()
        (-score(F.softmax(logits, -1))).backward()
        opt.step()
        passes += 2
    note("1 logits")

    # Stage 2: anneal the softmax temperature towards zero, so the relaxed
    # sequence is squeezed back onto the vertices of the simplex.
    opt = torch.optim.Adam([logits], lr=0.1)
    for s in range(STAGE_STEPS[1]):
        T = 1.0 * (0.02 / 1.0) ** (s / (STAGE_STEPS[1] - 1))
        opt.zero_grad()
        (-score(F.softmax(logits / T, -1))).backward()
        opt.step()
        passes += 2
    note("2 annealed")

    # Stage 3: straight-through. Forward pass sees a hard one-hot, backward
    # pass pretends it was the softmax, so gradients still flow.
    opt = torch.optim.Adam([logits], lr=0.05)
    for _ in range(STAGE_STEPS[2]):
        opt.zero_grad()
        soft = F.softmax(logits, -1)
        hard = F.one_hot(soft.argmax(-1), 20).to(soft.dtype)
        (-score(hard + soft - soft.detach())).backward()
        opt.step()
        passes += 2
    note("3 one-hot")

    # Stage 4: discrete polish from the best sequence seen so far.
    seq = list(best_seq)
    rng = np.random.default_rng(seed)
    for _ in range(POLISH_EVALS):
        i, a = int(rng.integers(L)), AA[int(rng.integers(20))]
        old, seq[i] = seq[i], a
        v = hard_score("".join(seq))
        passes += 1
        if v > best_v:
            best_v, best_seq = v, "".join(seq)
        else:
            seq[i] = old
    trace.append(("4 mutation", best_v, best_v, passes))
    return trace, best_seq


# ── method 2: discrete hill-climbing ──────────────────────────────────────

def hill_climb(seed, budget):
    rng = np.random.default_rng(1000 + seed)
    seq = [AA[int(rng.integers(20))] for _ in range(L)]
    best = hard_score("".join(seq))
    history = [best]
    for _ in range(budget):
        i, a = int(rng.integers(L)), AA[int(rng.integers(20))]
        old, seq[i] = seq[i], a
        v = hard_score("".join(seq))
        if v > best:
            best = v
        else:
            seq[i] = old
        history.append(best)
    return best, "".join(seq), history


def passes_to_reach(history, target):
    for k, v in enumerate(history):
        if v >= target:
            return k
    return None


def describe(seq):
    h = np.array([KD[a] for a in seq])
    ang = np.deg2rad(np.arange(len(seq)) * PERIOD)
    mu = np.hypot((h * np.cos(ang)).sum(), (h * np.sin(ang)).sum()) / len(seq)
    face = np.degrees(np.arctan2((h * np.sin(ang)).sum(),
                                 (h * np.cos(ang)).sum())) % 360
    on = [a for a, t in zip(seq, ang)
          if np.cos(t - np.deg2rad(face)) > 0.5]
    off = [a for a, t in zip(seq, ang)
           if np.cos(t - np.deg2rad(face)) < -0.5]
    return mu, face, on, off


def main() -> None:
    design_length = L        # set_length() rebinds the global L during the sweep
    rng = np.random.default_rng(0)
    rand_seqs = ["".join(AA[int(rng.integers(20))] for _ in range(L))
                 for _ in range(200)]
    rand = [hard_score(s) for s in rand_seqs]
    rand_mu = float(np.mean([describe(s)[0] for s in rand_seqs]))

    print("The objective")
    print(f"  Designing {L} residues from scratch: an amphipathic helix.")
    print(f"  Terms: hydrophobic moment at {PERIOD:.0f} deg/residue, helix")
    print("  propensity, i+3 / i+4 face packing, composition KL to background.")
    print(f"  Random 24-mers (n=200): mean {np.mean(rand):+.3f}, "
          f"best {max(rand):+.3f}")
    print(f"  Poly-leucine {hard_score('L' * L):+.3f}   "
          f"poly-alanine {hard_score('A' * L):+.3f}")
    print()

    print("Method 1 - the four-stage schedule")
    print("  stage         score   best    fwd/bwd passes")
    traces = []
    for seed in range(3):
        trace, seq = four_stage(seed)
        traces.append((trace, seq))
    trace, seq = traces[0]
    for tag, v, best, p in trace:
        print(f"  {tag:<12} {v:+.3f}  {best:+.3f}   {p:14d}")
    print(f"  Design: {seq}")
    print(f"  Across 3 seeds: "
          + ", ".join(f"{t[-1][2]:+.3f}" for t, _ in traces))
    print()

    budget = trace[-1][3]
    print(f"Method 2 - discrete hill-climbing, same budget ({budget} passes)")
    hc = [hill_climb(seed, budget) for seed in range(3)]
    for seed, (best, s, _) in enumerate(hc):
        print(f"  seed {seed}: {best:+.3f}  {s}")
    print(f"  Across 3 seeds: " + ", ".join(f"{b:+.3f}" for b, _, _ in hc))
    print()

    best_four = max(t[-1][2] for t, _ in traces)
    best_hill = max(b for b, _, _ in hc)
    print(f"  At L = {L}, hill-climbing wins: "
          f"{best_hill:+.3f} against {best_four:+.3f}.")
    print()

    print("Method 3 - the same comparison across lengths, same budget")
    print("  length   four-stage   hill-climb   winner")
    for length in LENGTH_SWEEP:
        set_length(length)
        f_scores, b = [], 0
        for seed in range(3):
            tr, _ = four_stage(seed)
            f_scores.append(tr[-1][2])
            b = tr[-1][3]
        h_scores = [hill_climb(seed, b)[0] for seed in range(3)]
        fm, hm = float(np.mean(f_scores)), float(np.mean(h_scores))
        print(f"  {length:6d}   {fm:+10.3f}   {hm:+10.3f}   "
              f"{'four-stage' if fm > hm else 'hill-climb'}")
    set_length(design_length)
    print()
    print(f"  One backward pass yields a derivative for every one of the")
    print(f"  20L possible substitutions at once. One mutation trial yields")
    print("  information about exactly one. That gap does not matter at 24")
    print("  positions and decides the contest by 120.")
    print(f"  At {AF2_SECONDS:.0f} s per AlphaFold2 pass, {budget} passes "
          f"is {budget * AF2_SECONDS / 3600:.1f} hours either way.")
    print()

    mu, face, on, off = describe(seq)
    print("Is it actually amphipathic?")
    print(f"  Hydrophobic moment: {mu:.3f}  "
          f"(random {L}-mers average {rand_mu:.2f})")
    print(f"  Hydrophobic face centred at {face:.0f} deg")
    print(f"  On-face residues:  {''.join(sorted(on))}")
    print(f"  Off-face residues: {''.join(sorted(off))}")
    on_h = np.mean([KD[a] > 0 for a in on]) if on else 0.0
    off_h = np.mean([KD[a] > 0 for a in off]) if off else 0.0
    print(f"  Hydrophobic on-face {on_h * 100:.0f}%, "
          f"off-face {off_h * 100:.0f}%")


if __name__ == "__main__":
    main()
