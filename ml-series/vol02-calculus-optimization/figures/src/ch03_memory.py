"""Chapter 3, Section 4: the memory price of reverse mode.
Figure: ch03_memory. A chain of L = 36 tanh layers (width 8) is differentiated
three ways, and after every step (one layer forward, or one layer backward) we
count how many activation vectors are being held in memory:
  (i)   forward mode, one sweep: the current value and its tangent;
  (ii)  reverse mode, storing every activation of the forward pass;
  (iii) reverse mode with checkpoints every c = 6 layers: only every 6th
        activation is kept, and each segment is recomputed just before the
        backward sweep needs it.
The two reverse-mode strategies are checked to give identical gradients, and
one entry is checked against central differences."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="6C3483")
L, d, C = 36, 8, 6
rng = np.random.default_rng(7)
Ws = [rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(L)]
x0 = rng.standard_normal(d)


def step(k, h):                      # layer k maps h_k to h_{k+1}
    return np.tanh(Ws[k] @ h)


def back(k, h_in, h_out, g):         # adjoint of h_{k+1} -> adjoints of W_k and h_k
    a_bar = g * (1 - h_out ** 2)
    return np.outer(a_bar, h_in), Ws[k].T @ a_bar


def loss(Wlist):
    h = x0
    for W in Wlist:
        h = np.tanh(W @ h)
    return h.sum()


def reverse_store_all():
    mem = {0: x0}; trace = [len(mem)]
    for k in range(L):
        mem[k + 1] = step(k, mem[k]); trace.append(len(mem))
    g, grads = np.ones(d), [None] * L          # loss = sum of h_L
    for k in reversed(range(L)):
        grads[k], g = back(k, mem[k], mem[k + 1], g)
        del mem[k + 1]; trace.append(len(mem))
    return grads, g, trace


def reverse_checkpointed():
    mem = {0: x0}; trace = [len(mem)]
    for k in range(L):                         # forward: keep only checkpoints
        mem[k + 1] = step(k, mem[k])
        if k % C != 0:
            del mem[k]
        trace.append(len(mem))
    g, grads = np.ones(d), [None] * L
    for i0 in reversed(range(0, L, C)):        # segments, last one first
        i1 = min(i0 + C, L)
        for k in range(i0, i1 - 1):            # recompute the inside of the segment
            mem[k + 1] = step(k, mem[k]); trace.append(len(mem))
        for k in reversed(range(i0, i1)):      # then sweep backwards through it
            grads[k], g = back(k, mem[k], mem[k + 1], g)
            del mem[k + 1]; trace.append(len(mem))
    return grads, g, trace


def forward_mode_trace():
    return [2] * (L + 1)                       # value + tangent at every step


def main():
    gA, xA, tA = reverse_store_all()
    gB, xB, tB = reverse_checkpointed()
    assert all(np.allclose(a, b) for a, b in zip(gA, gB)) and np.allclose(xA, xB)
    E = np.zeros((d, d)); E[2, 3] = 1e-6
    num = (loss([W + E if k == 5 else W for k, W in enumerate(Ws)]) -
           loss([W - E if k == 5 else W for k, W in enumerate(Ws)])) / 2e-6
    assert abs(num - gA[5][2, 3]) < 1e-6
    print("steps:", len(tA) - 1, len(tB) - 1, " peak memory:", max(tA), max(tB))

    fig, ax = lm.figure("text", aspect=0.52)
    ax.axvspan(0, L, color=lm.ACCENT, alpha=0.06, lw=0)
    ax.text(L / 2, 39.5, "forward pass", ha="center", fontsize=8, color=lm.ACCENT)
    ax.text(L + 33, 39.5, "backward pass", ha="center", fontsize=8, color=lm.ACCENT)
    ax.step(range(len(tA)), tA, where="post", color=lm.CORAL, lw=1.8)
    ax.step(range(len(tB)), tB, where="post", color=lm.PURPLE, lw=1.6)
    ax.step(range(len(forward_mode_trace())), forward_mode_trace(), where="post", color=lm.BLUE, lw=1.6)
    lm.annotate(ax, "reverse mode, store everything", xy=(L + 3, max(tA) - 3), xytext=(L + 14, 33),
                color=lm.CORAL)
    lm.annotate(ax, "reverse mode with checkpoints\n(extra work: recomputation)",
                xy=(len(tB) - 12, 8.4), xytext=(66, 17), color=lm.PURPLE)
    lm.annotate(ax, "forward mode\n(one sweep)", xy=(30, 2.3), xytext=(17, 9.0), color=lm.BLUE)
    ax.set_xlim(0, len(tB) + 1); ax.set_ylim(0, 42)
    ax.set_xlabel("step (one layer forward or one layer backward)", labelpad=2)
    ax.set_ylabel("activation vectors\nheld in memory", labelpad=2)
    ax.set_yticks([0, 10, 20, 30, 40])
    lm.save(fig, __file__, "ch03_memory")


if __name__ == "__main__":
    main()
