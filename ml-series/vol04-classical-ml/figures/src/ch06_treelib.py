"""Chapter 6: a small, honest CART implementation in NumPy, shared by the
ch06 figure scripts (this file draws no figure itself).

  Tree(task="class"|"reg", criterion="gini"|"entropy"|"sse",
       max_depth=None, min_leaf=1, max_features=None, rng=None).fit(X, y)

Classification is binary (y in {0, 1}); a leaf stores the fraction of
class 1. Regression leaves store the mean. Splits are axis-aligned,
x_f <= t, with t halfway between consecutive distinct sorted values, chosen
greedily to minimise the weighted child impurity (exactly as in the text).
"""
import numpy as np


def _impurity_class(pos, n, criterion):
    p = np.where(n > 0, pos / np.maximum(n, 1), 0.0)
    if criterion == "gini":
        return 2 * p * (1 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(p > 0, p * np.log2(p), 0) +
              np.where(p < 1, (1 - p) * np.log2(1 - p), 0))
    return h


class Tree:
    def __init__(self, task="class", criterion=None, max_depth=None,
                 min_leaf=1, max_features=None, rng=None):
        self.task = task
        self.criterion = criterion or ("gini" if task == "class" else "sse")
        self.max_depth = np.inf if max_depth is None else max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # ---------------------------------------------------------- split search
    def _best_split(self, X, y, idx):
        n = len(idx)
        D = X.shape[1]
        feats = np.arange(D)
        if self.max_features is not None and self.max_features < D:
            feats = self.rng.choice(D, self.max_features, replace=False)
        best = (np.inf, None, None)
        yi = y[idx]
        for f in feats:
            xs = X[idx, f]
            order = np.argsort(xs, kind="mergesort")
            xs_s, ys = xs[order], yi[order]
            nl = np.arange(1, n)
            nr = n - nl
            if self.task == "class":
                c = np.cumsum(ys)[:-1]
                tot = ys.sum()
                cost = (nl * _impurity_class(c, nl, self.criterion) +
                        nr * _impurity_class(tot - c, nr, self.criterion)) / n
            else:
                s1 = np.cumsum(ys)[:-1]
                s2 = np.cumsum(ys ** 2)[:-1]
                t1, t2 = ys.sum(), (ys ** 2).sum()
                cost = ((s2 - s1 ** 2 / nl) + ((t2 - s2) - (t1 - s1) ** 2 / nr)) / n
            ok = (xs_s[1:] > xs_s[:-1]) & (nl >= self.min_leaf) & (nr >= self.min_leaf)
            if not ok.any():
                continue
            cost = np.where(ok, cost, np.inf)
            k = int(np.argmin(cost))
            if cost[k] < best[0] - 1e-12:
                best = (cost[k], f, 0.5 * (xs_s[k] + xs_s[k + 1]))
        return best

    def _node_impurity(self, yi):
        if self.task == "class":
            return float(_impurity_class(np.array(yi.sum()), np.array(len(yi)), self.criterion))
        return float(((yi - yi.mean()) ** 2).mean())

    # ---------------------------------------------------------- growing
    def fit(self, X, y, idx=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.feature, self.threshold, self.left, self.right = [], [], [], []
        self.value, self.n, self.impurity, self.depth = [], [], [], []
        if idx is None:
            idx = np.arange(len(y))
        self._grow(X, y, np.asarray(idx), 0)
        for a in ("feature", "left", "right"):
            setattr(self, a, np.array(getattr(self, a), int))
        for a in ("threshold", "value", "impurity"):
            setattr(self, a, np.array(getattr(self, a), float))
        self.n = np.array(self.n, int)
        return self

    def _grow(self, X, y, idx, depth):
        node = len(self.value)
        yi = y[idx]
        imp = self._node_impurity(yi)
        self.feature.append(-1); self.threshold.append(np.nan)
        self.left.append(-1); self.right.append(-1)
        self.value.append(yi.mean()); self.n.append(len(idx))
        self.impurity.append(imp); self.depth.append(depth)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or imp <= 1e-12:
            return node
        cost, f, t = self._best_split(X, y, idx)
        if f is None:          # no valid split (all inputs identical)
            return node
        mask = X[idx, f] <= t
        self.feature[node] = f
        self.threshold[node] = t
        self.left[node] = self._grow(X, y, idx[mask], depth + 1)
        self.right[node] = self._grow(X, y, idx[~mask], depth + 1)
        return node

    # ---------------------------------------------------------- using
    def apply(self, X):
        """Leaf index for each row of X."""
        X = np.asarray(X, float)
        node = np.zeros(len(X), int)
        while True:
            internal = self.feature[node] >= 0
            if not internal.any():
                return node
            nd = node[internal]
            go_left = X[internal, self.feature[nd]] <= self.threshold[nd]
            node[internal] = np.where(go_left, self.left[nd], self.right[nd])

    def predict(self, X):
        return self.value[self.apply(X)]

    @property
    def n_leaves(self):
        return int((self.feature < 0).sum())


def bootstrap(rng, N):
    return rng.integers(0, N, N)
