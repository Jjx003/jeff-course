"""Chapter 3: shared MDP definitions and dynamic-programming solvers.

Imported by the other ch03_*.py figure scripts. Run directly, it prints the
numbers quoted in the chapter (a verification script, no figure).

Two running examples, both from Chapter 1:
  * the three-state thermostat (gamma = 0.9), for hand calculations;
  * the 7x5 slippery "bridge" gridworld (gamma = 1), for pictures.
"""
import numpy as np

# ------------------------------------------------------------------ thermostat
T_STATES = ["cold", "comfy", "hot"]
T_ACTIONS = ["on", "off"]
T_P = np.array([  # T_P[s, a, s']
    [[0.2, 0.8, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.4, 0.6], [0.5, 0.5, 0.0]],
    [[0.0, 0.0, 1.0], [0.0, 0.7, 0.3]],
])
T_R = np.array([[-1.5, -1.0], [0.5, 1.0], [-1.5, -1.0]])  # r(s, a)
T_GAMMA = 0.9

# ------------------------------------------------------------------ gridworld
W, H = 7, 5
WALLS = {(2, 3), (3, 3), (4, 3)}
PITS = {(2, 1), (3, 1), (4, 1)}
GOAL, START = (6, 2), (0, 2)
MOVES = {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}
G_ACTIONS = ["U", "D", "L", "R"]
PERP = {"U": "LR", "D": "LR", "L": "UD", "R": "UD"}
CELLS = [(x, y) for x in range(W) for y in range(H) if (x, y) not in WALLS]
IDX = {c: i for i, c in enumerate(CELLS)}


def terminal(c):
    return c == GOAL or c in PITS


def step_dist(c, a, slip=0.1):
    out = {}
    for b, p in [(a, 1 - 2 * slip), (PERP[a][0], slip), (PERP[a][1], slip)]:
        if p == 0:
            continue
        dx, dy = MOVES[b]
        n = (c[0] + dx, c[1] + dy)
        if not (0 <= n[0] < W and 0 <= n[1] < H) or n in WALLS:
            n = c
        out[n] = out.get(n, 0) + p
    return out


def grid_reward(n, step=-1.0):
    return 10.0 if n == GOAL else (-10.0 if n in PITS else step)


def grid_mdp(step=-1.0, slip=0.1):
    """Return P[s,a,s'] and r[s,a] (expected reward) for the gridworld.
    Terminal cells are absorbing with zero reward."""
    n, m = len(CELLS), 4
    P = np.zeros((n, m, n))
    R = np.zeros((n, m))
    for c in CELLS:
        i = IDX[c]
        for j, a in enumerate(G_ACTIONS):
            if terminal(c):
                P[i, j, i] = 1.0
                continue
            for nn, p in step_dist(c, a, slip).items():
                P[i, j, IDX[nn]] += p
                R[i, j] += p * grid_reward(nn, step)
    return P, R


def bridge(c):
    x, y = c
    if y == 2:
        return "R"
    if y > 2:
        return "D" if x in (0, 1, 5, 6) else "R"
    return "U" if x in (0, 1, 5, 6) else "R"


def safe(c):
    x, y = c
    if y == 4:
        return "R" if x < 6 else "D"
    if x == 6:
        return "D" if y > 2 else "U"
    if x <= 1:
        return "U"
    if y == 3:
        return "D"
    if y == 2:
        return "L" if x <= 2 else "R"
    return "L" if x <= 2 else ("R" if x >= 5 else "L")


def policy_matrix(fn):
    """Deterministic grid policy (cell -> action letter) as pi[s, a]."""
    pi = np.zeros((len(CELLS), 4))
    for c in CELLS:
        pi[IDX[c], G_ACTIONS.index(fn(c))] = 1.0
    return pi


# ------------------------------------------------------------------ solvers
def P_pi(P, pi):
    return np.einsum("sa,sat->st", pi, P)


def r_pi(R, pi):
    return (pi * R).sum(1)


def evaluate_exact(P, R, pi, gamma, term_mask=None):
    """Solve (I - gamma P_pi) v = r_pi. For gamma = 1 terminal states are
    pinned to 0 (their rows become v(s) = 0)."""
    Pp, rp = P_pi(P, pi), r_pi(R, pi)
    n = len(rp)
    A = np.eye(n) - gamma * Pp
    b = rp.copy()
    if term_mask is not None:
        A[term_mask] = 0.0
        A[term_mask, term_mask] = 1.0
        b[term_mask] = 0.0
    return np.linalg.solve(A, b)


def evaluate_iter(P, R, pi, gamma, v0=None, sweeps=50):
    Pp, rp = P_pi(P, pi), r_pi(R, pi)
    v = np.zeros(len(rp)) if v0 is None else v0.copy()
    hist = [v.copy()]
    for _ in range(sweeps):
        v = rp + gamma * Pp @ v
        hist.append(v.copy())
    return hist


def q_from_v(P, R, v, gamma):
    return R + gamma * np.einsum("sat,t->sa", P, v)


def greedy(q, tol=1e-9):
    """Deterministic greedy policy; ties broken towards the lowest index."""
    pi = np.zeros_like(q)
    pi[np.arange(len(q)), q.argmax(1)] = 1.0
    return pi


def greedy_ties(q, tol=1e-9):
    """Greedy policy spreading probability evenly over tied best actions
    (used for drawing, so that ties show up as split arrows)."""
    best = q >= q.max(1, keepdims=True) - tol
    return best / best.sum(1, keepdims=True)


def policy_iteration(P, R, gamma, pi0, term_mask=None, max_iter=100):
    pi = pi0.copy()
    hist = []
    for _ in range(max_iter):
        v = evaluate_exact(P, R, pi, gamma, term_mask)
        hist.append((pi.copy(), v.copy()))
        q = q_from_v(P, R, v, gamma)
        new = greedy(q)
        # keep the old action where it is still (within tol) greedy
        keep = (pi.max(1) == 1.0) & (
            q[np.arange(len(q)), pi.argmax(1)] >= q.max(1) - 1e-9)
        new[keep] = pi[keep]
        if np.array_equal(new, pi):
            break
        pi = new
    return hist


def value_iteration(P, R, gamma, v0=None, sweeps=100):
    v = np.zeros(R.shape[0]) if v0 is None else v0.copy()
    hist = [v.copy()]
    for _ in range(sweeps):
        v = (R + gamma * np.einsum("sat,t->sa", P, v)).max(1)
        hist.append(v.copy())
    return hist


TERM = np.array([terminal(c) for c in CELLS])


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    # ---- thermostat: all 8 deterministic policies
    print("== thermostat, gamma 0.9")
    import itertools
    for acts in itertools.product([0, 1], repeat=3):
        pi = np.zeros((3, 2)); pi[np.arange(3), acts] = 1
        v = evaluate_exact(T_P, T_R, pi, T_GAMMA)
        print([T_ACTIONS[a] for a in acts], v)
    soft = np.array([[0.9, 0.1], [0.3, 0.7], [0.1, 0.9]])
    print("soft", evaluate_exact(T_P, T_R, soft, T_GAMMA))
    print("random", evaluate_exact(T_P, T_R, np.full((3, 2), .5), T_GAMMA))
    hist = value_iteration(T_P, T_R, T_GAMMA, sweeps=200)
    print("v* =", hist[-1])
    q = q_from_v(T_P, T_R, hist[-1], T_GAMMA)
    print("q* =\n", q)
    for k in range(4):
        print("VI sweep", k, hist[k])
    # ---- gridworld
    P, R = grid_mdp()
    vb = evaluate_exact(P, R, policy_matrix(bridge), 1.0, TERM)
    vs = evaluate_exact(P, R, policy_matrix(safe), 1.0, TERM)
    print("== grid  J bridge %.4f  J safe %.4f" % (vb[IDX[START]], vs[IDX[START]]))


# ------------------------------------------------------------------ drawing
def draw_grid(ax, values=None, norm=None, cmap=None, fmt="{:.1f}", fs=6.3,
              term_labels=True, show_start=True, text=True, ty=0.5):
    """Draw the bridge gridworld; optionally shade open cells by `values`
    (a vector indexed like CELLS) and print the numbers."""
    from matplotlib.patches import FancyBboxPatch
    import lmstyle as lm
    for x in range(W):
        for y in range(H):
            c = (x, y)
            tc = lm.INK
            if c in WALLS:
                fc, ec = "#5B6168", "#5B6168"
            elif c in PITS:
                fc, ec = "#F6D5CC", lm.CORAL
            elif c == GOAL:
                fc, ec = "#D3EEDB", lm.GREEN
            elif values is not None:
                val = values[IDX[c]]
                fc, ec = cmap(norm(val)), "#C9CED4"
                if abs(norm(val) - 0.5) > 0.30:
                    tc = "white"
            else:
                fc, ec = "#F4F6F8", "#C9CED4"
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=fc, ec=ec, lw=0.6))
            if values is not None and text and not (c in WALLS or terminal(c)):
                lab = fmt.format(values[IDX[c]])
                if lab.lstrip("-").strip("0.") == "":
                    lab = lab.lstrip("-")
                ax.text(x + 0.5, y + ty, lab.replace("-", "\u2212"),
                        ha="center", va="center", fontsize=fs, color=tc)
    if term_labels:
        for p in PITS:
            ax.text(p[0] + 0.5, p[1] + 0.5, "$-10$", ha="center", va="center",
                    fontsize=fs, color=lm.CORAL)
        ax.text(GOAL[0] + 0.5, GOAL[1] + 0.5, "$+10$", ha="center", va="center",
                fontsize=fs, color="#24713C")
    if show_start:  # label the start cell from outside the board, at 7pt
        ax.text(START[0] - 0.04, START[1] + 0.5, "S", fontsize=7, ha="right",
                va="center", color=lm.INK, fontweight="bold")
    ax.set_xlim(-0.36 if show_start else -0.03, W + 0.03)
    ax.set_ylim(-0.03, H + 0.03)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_policy(ax, pi, color, lw=1.0, scale=1.0, offset=0.0, cy=0.5,
                values=None, norm=None, light="white", halo=False):
    """Arrows for a (possibly stochastic) policy matrix pi[s, a]. If values
    and norm are given, arrows on strongly shaded cells are drawn in `light`.
    halo=True draws a thin white outline round each arrow (for busy
    backgrounds such as the q-value triangles)."""
    from matplotlib.patches import FancyArrowPatch
    import matplotlib.patheffects as pe
    fx = [pe.withStroke(linewidth=2.2, foreground="white")] if halo else None
    base = color
    for c in CELLS:
        if terminal(c):
            continue
        row = pi[IDX[c]]
        color = base
        if values is not None and abs(norm(values[IDX[c]]) - 0.5) > 0.30:
            color = light
        for j, a in enumerate(G_ACTIONS):
            p = row[j]
            if p < 1e-9:
                continue
            dx, dy = MOVES[a]
            if p == 1.0:
                L = 0.36 * scale
                x0 = c[0] + 0.5 + offset * dx
                y0 = c[1] + cy + offset * dy
                ax.add_patch(FancyArrowPatch((x0 - 0.5 * L * dx, y0 - 0.5 * L * dy),
                                             (x0 + 0.5 * L * dx, y0 + 0.5 * L * dy),
                                             arrowstyle="-|>", mutation_scale=6.5 * scale,
                                             color=color, lw=lw, shrinkA=0, shrinkB=0,
                                             path_effects=fx))
            else:
                L = 0.30 * p * 4 * 0.5
                x0, y0 = c[0] + 0.5, c[1] + cy
                ax.add_patch(FancyArrowPatch((x0 + 0.06 * dx, y0 + 0.06 * dy),
                                             (x0 + (0.06 + L) * dx, y0 + (0.06 + L) * dy),
                                             arrowstyle="-|>", mutation_scale=4,
                                             color=color, lw=0.6, shrinkA=0, shrinkB=0,
                                             path_effects=fx))


def value_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    import lmstyle as lm
    return LinearSegmentedColormap.from_list(
        "lm_val", ["#B23A1E", lm.CORAL, "#F7C9B9", "#F7F7F5", "#A8D5C6", "#3F9C83", lm.ACCENT])
