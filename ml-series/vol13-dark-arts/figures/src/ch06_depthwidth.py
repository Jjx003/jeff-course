"""Ch 6: depth vs width at (roughly) matched parameter count, on the organism.

Shapes (n_layer, d_model) chosen so every model has ~100-110k parameters.
Everything else is the organism default (600 steps, AdamW, cosine). LR sweep
{1e-3, 3e-3, 1e-2, 3e-2} on seed 0; three seeds at the default LR 3e-3 and
at each shape's best LR.
Cached in figures/data/ch06_depthwidth.json.
"""
import os, sys, json, pathlib
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
sys.path.insert(0, str(HERE.parents[2] / "lab"))
import numpy as np

DATA = HERE.parents[1] / "data" / "ch06_depthwidth.json"
SHAPES = [(1, 88), (2, 64), (4, 44), (8, 32)]


def run_one(L, d, lr, seed):
    import organism as org
    cfg = org.Config(n_layer=L, d_model=d, lr=lr, seed=seed)
    log = org.train(cfg)
    return dict(L=L, d=d, lr=lr, seed=seed, n_params=log["n_params"], final_val=log["final_val"],
                eval_step=log["eval_step"], val_loss=log["val_loss"], seconds=log["seconds"])


def plot():
    import lmstyle as lm
    lm.setup(accent="9A6B12")
    res = json.loads(DATA.read_text())
    cols = {1: lm.BLUE, 2: lm.ACCENT, 4: lm.PURPLE, 8: lm.CORAL}
    fig, (a1, a2, a3) = lm.figure("wide", aspect=0.34, ncols=3, gridspec_kw=dict(wspace=0.38))
    best = {}
    for L, d in SHAPES:
        rs = [r for r in res if r["L"] == L and r["d"] == d]
        lrs = sorted({r["lr"] for r in rs})
        s0 = [next(r["final_val"] for r in rs if r["lr"] == lr and r["seed"] == 0) for lr in lrs]
        a1.plot(lrs, s0, color=cols[L], marker="o", ms=3)
        for lr in lrs:
            v = [r["final_val"] for r in rs if r["lr"] == lr and r["seed"] > 0]
            a1.scatter([lr] * len(v), v, color=cols[L], s=7, alpha=0.5, zorder=3)
        best[L] = lrs[int(np.argmin(s0))]
    a1.set_xscale("log"); a1.set_xlabel("peak learning rate"); a1.set_ylabel("validation loss")
    a1.set_title("(a) LR sweep per shape", fontsize=8, loc="left")
    xs = np.arange(len(SHAPES))
    for i, (L, d) in enumerate(SHAPES):
        for lr, c, off in [(3e-3, lm.GRAY, -0.13), (best[L], cols[L], 0.13)]:
            v = [r["final_val"] for r in res if r["L"] == L and r["d"] == d and r["lr"] == lr]
            a2.scatter([i + off] * len(v), v, color=c, s=10, alpha=0.7, zorder=3)
            a2.plot([i + off - 0.1, i + off + 0.1], [np.mean(v)] * 2, color=c, lw=2)
    a2.set_xticks(xs); a2.set_xticklabels([f"{L}×{d}" for L, d in SHAPES])
    for t, (L, d) in zip(a2.get_xticklabels(), SHAPES):
        t.set_color(cols[L])
    a2.set_xlim(-0.5, len(SHAPES) - 0.5)
    a2.set_xlabel("layers × width"); a2.set_ylabel("validation loss")
    a2.set_title("(b) default LR (grey) vs tuned", fontsize=8, loc="left")
    for L, d in SHAPES:
        rs = [r for r in res if r["L"] == L and r["d"] == d and r["lr"] == best[L]]
        V = np.array([r["val_loss"] for r in rs]); st = rs[0]["eval_step"]
        a3.plot(st, V.mean(0), color=cols[L], lw=1.5, label=f"{L} × {d}  (lr {best[L]:g})")
    a3.legend(loc="upper right", fontsize=6.8, frameon=False, handlelength=1.4, labelspacing=0.3,
              title="layers × width", title_fontsize=6.8)
    a3.set_xlabel("step"); a3.set_ylabel("validation loss"); a3.set_ylim(None, 3.0)
    a3.set_title("(c) curves at each shape's best LR", fontsize=8, loc="left")
    lm.save(fig, __file__, "ch06_depthwidth")


if __name__ == "__main__":
    if not DATA.exists():
        res = [run_one(L, d, lr, 0) for lr in (1e-3, 3e-3, 1e-2, 3e-2) for (L, d) in SHAPES]
        best = {(L, d): min((r for r in res if r["L"] == L), key=lambda r: r["final_val"])["lr"] for L, d in SHAPES}
        lrs = {(L, d): sorted({3e-3, best[L, d]}) for L, d in SHAPES}
        res += [run_one(L, d, lr, s) for (L, d) in SHAPES for lr in lrs[L, d] for s in (1, 2)]
        DATA.write_text(json.dumps(res))
    plot()
