"""Extremely Randomized Trees (ExtraTrees) regressor in MLX, trained on the Apple GPU.

ExtraTrees (Geurts, Ernst & Wehenkel 2006) differ from Random Forests in two ways:
no bootstrap (each tree sees all rows) and, crucially, **random split thresholds** --
at each node, for each candidate feature a single cut-point is drawn uniformly in
[min, max], and the best of those random candidates is kept. No exhaustive threshold
search means no per-feature sort, which makes the per-node work a handful of reductions
that vectorize cleanly on the GPU.

This is the random-split cousin of zphang/extratrees_cuda, expressed in MLX. The
per-node candidate scoring (min/max, partition counts, child sums, variance-reduction
gain, argmax) all run as MLX ops on `Device(gpu, 0)`; only the recursion bookkeeping
and feature sampling are host-side. Fitted trees use the same Structure-of-Arrays
layout the rest of this repo expects, so `soft_routing.SoftForest` can differentiate
them directly (see soft_etr_mlx.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import mlx.core as mx

_NEG = -1e30


@dataclass
class TreeArrays:
    feature_indices: mx.array  # (n_nodes,) int32, -1 at leaves
    thresholds: mx.array  # (n_nodes,) float32
    left_children: mx.array  # (n_nodes,) int32, -1 at leaves
    right_children: mx.array  # (n_nodes,) int32, -1 at leaves
    values: mx.array  # (n_nodes,) float32 leaf means
    is_leaf: mx.array  # (n_nodes,) bool
    n_nodes: int


def _predict_tree(tree: TreeArrays, X: mx.array, max_depth: int) -> mx.array:
    """Vectorized GPU traversal: all samples through one tree at once."""
    n = X.shape[0]
    node = mx.zeros((n,), dtype=mx.int32)
    rows = mx.arange(n)
    for _ in range(max_depth + 1):
        feat = tree.feature_indices[node]
        thr = tree.thresholds[node]
        leaf = tree.is_leaf[node]
        safe_feat = mx.clip(feat, 0, X.shape[1] - 1)
        xf = X[rows, safe_feat]
        go_left = xf <= thr
        nxt = mx.where(go_left, tree.left_children[node], tree.right_children[node])
        nxt = mx.clip(nxt, 0, tree.feature_indices.shape[0] - 1)
        node = mx.where(leaf, node, nxt)
    return tree.values[node]


class ExtraTreesRegressorMLX:
    """GPU-trained Extremely Randomized Trees regressor (MLX).

    Args:
        n_estimators: number of trees (predictions are averaged).
        max_depth: maximum tree depth.
        max_features: candidates drawn per node. None/"all"/1.0 = all features
            (sklearn's regressor default), "sqrt", an int, or a fraction in (0, 1].
        min_samples_split: minimum samples to attempt a split.
        min_samples_leaf: minimum samples each child must keep.
        random_state: seed for feature sampling and random thresholds.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 8,
        max_features=None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.trees_: list[TreeArrays] = []
        self._feature_indices = None  # trees store global feature indices
        self.n_features_in_: int | None = None

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None or mf == "all" or mf == 1.0:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(mf, (int, np.integer)):
            return max(1, min(int(mf), n_features))
        if isinstance(mf, float):
            return max(1, min(int(mf * n_features), n_features))
        raise ValueError(f"bad max_features={mf!r}")

    def fit(self, X, y) -> "ExtraTreesRegressorMLX":
        X = mx.array(np.asarray(X, dtype=np.float32))
        y = mx.array(np.asarray(y, dtype=np.float32)).reshape(-1)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features
        self._k = self._resolve_max_features(n_features)

        if self.random_state is not None:
            np.random.seed(self.random_state)
            mx.random.seed(self.random_state)

        self.trees_ = [self._build_tree(X, y, n_samples) for _ in range(self.n_estimators)]
        return self

    def _build_tree(self, X: mx.array, y: mx.array, n_samples: int) -> TreeArrays:
        feat: list[int] = []
        thr: list[float] = []
        left: list[int] = []
        right: list[int] = []
        val: list[float] = []
        is_leaf: list[bool] = []

        def new_node() -> int:
            feat.append(-1)
            thr.append(0.0)
            left.append(-1)
            right.append(-1)
            val.append(0.0)
            is_leaf.append(True)
            return len(feat) - 1

        def build(idx: np.ndarray, depth: int) -> int:
            nid = new_node()
            idx_mx = mx.array(idx)
            y_node = y[idx_mx]
            mean_v = float(mx.mean(y_node).item())
            val[nid] = mean_v

            m = idx.shape[0]
            pure = bool((mx.max(y_node) - mx.min(y_node) < 1e-12).item())
            if depth >= self.max_depth or m < self.min_samples_split or m < 2 or pure:
                return nid

            split = self._find_split(X[idx_mx], y_node, m)
            if split is None:
                return nid
            f, t, left_mask = split

            is_leaf[nid] = False
            feat[nid] = int(f)
            thr[nid] = float(t)
            left_idx = idx[left_mask]
            right_idx = idx[~left_mask]
            left[nid] = build(left_idx, depth + 1)
            right[nid] = build(right_idx, depth + 1)
            return nid

        build(np.arange(n_samples), 0)

        return TreeArrays(
            feature_indices=mx.array(np.asarray(feat, dtype=np.int32)),
            thresholds=mx.array(np.asarray(thr, dtype=np.float32)),
            left_children=mx.array(np.asarray(left, dtype=np.int32)),
            right_children=mx.array(np.asarray(right, dtype=np.int32)),
            values=mx.array(np.asarray(val, dtype=np.float32)),
            is_leaf=mx.array(np.asarray(is_leaf, dtype=bool)),
            n_nodes=len(feat),
        )

    def _find_split(self, X_node: mx.array, y_node: mx.array, m: int):
        """Draw random (feature, threshold) candidates, score on GPU, keep the best.

        Returns (feature, threshold, left_mask_np) or None if no valid split.
        """
        n_features = X_node.shape[1]
        k = min(self._k, n_features)
        feats = np.random.choice(n_features, size=k, replace=False)
        feats_mx = mx.array(feats)

        Xf = X_node[:, feats_mx]  # (m, k)
        fmin = mx.min(Xf, axis=0)  # (k,)
        fmax = mx.max(Xf, axis=0)
        u = mx.random.uniform(shape=(k,))
        thresholds = fmin + u * (fmax - fmin)  # (k,) random cut in [min, max]

        left_mask = Xf <= thresholds[None, :]  # (m, k)
        n_left = left_mask.sum(axis=0)  # (k,)
        n_right = m - n_left

        y_col = y_node[:, None]
        sum_left = (left_mask.astype(mx.float32) * y_col).sum(axis=0)  # (k,)
        sum_total = mx.sum(y_node)
        sum_right = sum_total - sum_left

        valid = (
            (n_left >= self.min_samples_leaf)
            & (n_right >= self.min_samples_leaf)
            & (fmax > fmin)
        )
        nl = mx.maximum(n_left, 1).astype(mx.float32)
        nr = mx.maximum(n_right, 1).astype(mx.float32)
        # variance-reduction gain (constant terms dropped): maximize this
        gain = sum_left * sum_left / nl + sum_right * sum_right / nr
        gain = mx.where(valid, gain, mx.array(_NEG))

        best = int(mx.argmax(gain).item())
        if float(gain[best].item()) <= _NEG / 2:
            return None

        best_feature = int(feats[best])
        best_threshold = float(thresholds[best].item())
        best_left_mask = np.asarray(left_mask[:, best])
        return best_feature, best_threshold, best_left_mask

    def predict(self, X) -> mx.array:
        if not self.trees_:
            raise ValueError("not fitted; call fit() first")
        X = mx.array(np.asarray(X, dtype=np.float32))
        if X.ndim == 1:
            X = X.reshape(1, -1)
        acc = mx.zeros((X.shape[0],), dtype=mx.float32)
        for tree in self.trees_:
            acc = acc + _predict_tree(tree, X, self.max_depth)
        out = acc / len(self.trees_)
        mx.eval(out)
        return out


def _demo():
    from sklearn.datasets import make_regression
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(n_samples=1500, n_features=10, noise=0.2, random_state=0)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

    mlx_etr = ExtraTreesRegressorMLX(
        n_estimators=100, max_depth=10, random_state=0
    ).fit(Xtr, ytr)
    sk_etr = ExtraTreesRegressor(
        n_estimators=100, max_depth=10, random_state=0
    ).fit(Xtr, ytr)

    mlx_rmse = np.sqrt(mean_squared_error(yte, np.asarray(mlx_etr.predict(Xte))))
    sk_rmse = np.sqrt(mean_squared_error(yte, sk_etr.predict(Xte)))
    print(f"device: {mx.default_device()}")
    print(f"ExtraTreesRegressorMLX  test RMSE: {mlx_rmse:.4f}")
    print(f"sklearn ExtraTrees      test RMSE: {sk_rmse:.4f}")


if __name__ == "__main__":
    _demo()
