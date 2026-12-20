"""Chapter 5 helper: a tiny synthetic image dataset of procedurally drawn
landscapes (sky gradient, sun, two rolling hills), 40x40 RGB in [-1, 1].
A stand-in for a real photo dataset (no internet); captions say so."""
import numpy as np

H = W = 40


def _mix(c1, c2, w):
    return c1[None, None, :] * (1 - w[..., None]) + c2[None, None, :] * w[..., None]


def scene(rng):
    yy, xx = np.mgrid[0:H, 0:W] / (H - 1.0)
    # sky: vertical gradient between two random-ish blues/oranges
    dusk = rng.random()
    top = np.array([0.15, 0.35, 0.75]) * (1 - dusk) + np.array([0.35, 0.2, 0.5]) * dusk
    bot = np.array([0.65, 0.85, 1.0]) * (1 - dusk) + np.array([1.0, 0.65, 0.4]) * dusk
    img = _mix(top, bot, yy)
    # sun
    cx, cy, r = 0.15 + 0.7 * rng.random(), 0.12 + 0.3 * rng.random(), 0.07 + 0.06 * rng.random()
    sun = np.array([1.0, 0.85, 0.3]) if dusk < 0.5 else np.array([1.0, 0.5, 0.25])
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    a = np.clip((r - d) * 60 + 0.5, 0, 1)
    img = img * (1 - a[..., None]) + sun * a[..., None]
    # two hills (far: lighter, near: darker)
    for k, (base, amp, col) in enumerate([(0.55, 0.10, np.array([0.35, 0.6, 0.35])),
                                         (0.72, 0.08, np.array([0.15, 0.42, 0.2]))]):
        ph, fr = 2 * np.pi * rng.random(), 1.5 + 2 * rng.random()
        hb = base + 0.08 * (rng.random() - 0.5)
        ridge = hb + amp * np.sin(2 * np.pi * fr * xx / 2 + ph)
        col = np.clip(col * (0.8 + 0.4 * rng.random()), 0, 1)
        a = np.clip((yy - ridge) * 60 + 0.5, 0, 1)
        img = img * (1 - a[..., None]) + col * a[..., None]
    return img * 2 - 1


def dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([scene(rng) for _ in range(n)])


def to_rgb(x):
    """[-1,1] -> [0,1] for display (clipped)."""
    return np.clip((x + 1) / 2, 0, 1)
