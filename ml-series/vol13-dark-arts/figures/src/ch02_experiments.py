"""Chapter 2 organism experiments. Each job is cached as figures/data/ch02_<job>.json.

    python ch02_experiments.py sweep_s0 misc1 horizon ...

Jobs
  sweep_s0, sweep_s1 : peak-LR sweep, 3.75e-4 ... 9.6e-2 (factor 2), cosine, 2% warmup
  misc1              : schedules (constant / linear / WSD, seeds 0, 1)
  misc2              : no warmup at three LRs (seeds 0, 1); 10% warmup at 1.2e-2
  misc3              : one-knob-at-a-time sensitivity (seed 0)
  misc4              : init_std 0.005 / 0.08 at seeds 1, 2 and the default at seed 2 (checks misc3)
  horizon            : peak-LR sweep at a 150-step horizon (seeds 0, 1)
  misc5              : constant and WSD at peak 6e-3 (seeds 0, 1)
  cooldown           : WSD with cooldown 0.05 and 0.5 (seeds 0, 1); 0.2 is in misc1 (Exercise 2.9)
  ex_b64_s0, ex_b64_s1 : batch 64 at 600 steps, peak LR 3e-3, 4.24e-3, 6e-3 (Exercise 2.8)
  horizon_w          : the same, but with a 12-step warmup (warmup=0.08) as in the 600-step runs
  noise, noise2      : gradient noise scale along the default run (noise: b=8 vs 256, too noisy;
                       noise2: spread of 64 batches of 32, seeds 0 and 1)
  batch, batch2      : steps-to-target at batch sizes 8 ... 128 / 256 (constant LR, sqrt-scaled);
                       batch stops at train loss 2.6, batch2 at 2.35
  scale_d16 ... d128 : WSD runs with cooldown branches at four widths
                       (scale_d64L: d64 with the 768-step branch added;
                        scale_d16XL, scale_d32XL: branches up to 3072 steps)
All runs use the default organism (d_model 64, 2 layers, batch 32, 600 steps)
unless the job says otherwise.
"""
import math
import sys

import ch02_lab as L

org = L.org
BASE = org.Config(eval_every=10 ** 9)
LRS = [3e-3 * 2 ** k for k in range(-3, 6)]          # 3.75e-4 ... 9.6e-2
KNOBS = {"weight_decay": (0.025, 0.4), "init_std": (0.005, 0.08), "grad_clip": (0.25, 4.0)}
BATCHES = (8, 16, 32, 64, 128)


def one_by_one(cfg, runs, **kw):
    """Same as L.train_batch(cfg, runs) but one copy at a time (faster on a busy CPU)."""
    return [L.train_batch(cfg, [r], verbose=False, **kw)[0] for r in runs]


def job(name):
    if name.startswith("sweep_s"):
        s = int(name[-1])
        return L.train_batch(BASE, [dict(lr=lr, seed=s) for lr in LRS])
    if name == "misc1":
        runs = [dict(schedule=sch, seed=s) for sch in ("constant", "linear", "wsd") for s in (0, 1)]
        return one_by_one(BASE, runs)
    if name == "misc2":
        runs = [dict(lr=lr, warmup=0.0, seed=s) for lr in (3e-3, 6e-3, 1.2e-2) for s in (0, 1)]
        runs += [dict(lr=1.2e-2, warmup=0.1, seed=s) for s in (0, 1)]
        return one_by_one(BASE, runs)
    if name == "misc3":
        return one_by_one(BASE, [{k: v, "seed": 0} for k, vals in KNOBS.items() for v in vals])
    if name == "misc4":
        runs = [dict(init_std=v, seed=s) for v in (0.005, 0.08) for s in (1, 2)] + [dict(seed=2)]
        return one_by_one(BASE, runs)
    if name == "batch2":
        return [L.steps_to_target(BASE.replace(batch_size=B, lr=4e-3 * math.sqrt(B / 32)),
                                  max_examples=32 * 800, target=2.35, window=256) for B in BATCHES + (256,)]
    if name == "horizon":
        return one_by_one(BASE.replace(steps=150),
                          [dict(lr=lr, seed=s) for lr in (3e-3, 6e-3, 1.2e-2, 2.4e-2, 4.8e-2) for s in (0, 1)],
                          every=5)
    if name == "misc5":
        return one_by_one(BASE, [dict(schedule=sch, lr=6e-3, seed=s) for sch in ("constant", "wsd") for s in (0, 1)])
    if name.startswith("ex_b64_s"):
        s = int(name[-1])
        return one_by_one(BASE.replace(batch_size=64), [dict(lr=lr, seed=s) for lr in (3e-3, 3e-3 * math.sqrt(2), 6e-3)])
    if name == "cooldown":
        return one_by_one(BASE, [dict(schedule="wsd", cooldown=c, seed=s) for c in (0.05, 0.5) for s in (0, 1)])
    if name == "horizon_w":
        return one_by_one(BASE.replace(steps=150, warmup=0.08),
                          [dict(lr=lr, seed=s) for lr in (3e-3, 6e-3, 1.2e-2, 2.4e-2, 4.8e-2) for s in (0, 1)],
                          every=5)
    if name == "noise":
        return L.noise_scale(BASE, checkpoints=[0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 600])
    if name == "noise2":
        return [L.noise_scale_spread(BASE.replace(seed=sd), checkpoints=[0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 600])
                for sd in (0, 1)]
    if name == "batch":
        return [L.steps_to_target(BASE.replace(batch_size=B, lr=3e-3 * math.sqrt(B / 32)),
                                  max_examples=32 * 500, target=2.6) for B in BATCHES]
    if name.startswith("scale_d"):
        d = int(name[7:].rstrip("LX"))
        br = [96, 192, 384] if d >= 128 else [96, 192, 384, 768]
        if name.endswith("XL"):
            br = [96, 192, 384, 768, 1536, 3072]
        return L.wsd_branches(BASE.replace(d_model=d), br)
    raise ValueError(name)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print("job", name, flush=True)
        org.cached(f"ch02_{name}", lambda: job(name))
