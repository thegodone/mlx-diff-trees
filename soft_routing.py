"""Shared differentiable soft tree-routing in MLX (Apple GPU).

Both consumers in this repo differentiate a *fitted* tree ensemble the same way:

  * mlxb.SoftMLXForest      -> boosting sum:  base_score + lr * sum_t tree_t(X)
  * etr_mlx.SoftExtraTreesMLX -> ensemble mean: mean_t tree_t(X)

Each hard split `x_feature <= threshold` is replaced by a smooth routing
probability `p_left = sigmoid(alpha * (threshold - x_feature))`, so the ensemble
becomes a differentiable function of the input. Everything is MLX, so the forward
pass stays on the GPU and the Jacobian comes from `mx.grad`. As `alpha -> inf` the
soft ensemble converges to the hard model.

A tree is any object exposing the Structure-of-Arrays fields
`feature_indices, thresholds, left_children, right_children, values, is_leaf`
(numpy or mx arrays), with node 0 the root and -1 marking leaf children. We
precompute padded root->leaf paths once:

    feat (L, P) global feature index per step   sign (L, P) +1 left / -1 right
    thr  (L, P) threshold per step              mask (L, P) 1 real / 0 pad
    val  (L,)   leaf value
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx


def _tree_to_padded(tree, feat_map: np.ndarray):
    """Convert one tree (SoA) into padded root->leaf path tensors (mx arrays)."""
    feature = np.asarray(tree.feature_indices)
    threshold = np.asarray(tree.thresholds)
    left = np.asarray(tree.left_children)
    right = np.asarray(tree.right_children)
    is_leaf = np.asarray(tree.is_leaf)
    values = np.asarray(tree.values).reshape(-1)

    leaves: list[int] = []
    paths: list[list[tuple[int, float]]] = []

    def recurse(node: int, path: list[tuple[int, float]]):
        if bool(is_leaf[node]) or int(left[node]) == -1:
            leaves.append(node)
            paths.append(list(path))
            return
        recurse(int(left[node]), path + [(node, 1.0)])
        recurse(int(right[node]), path + [(node, -1.0)])

    recurse(0, [])

    n_leaves = len(leaves)
    max_path = max((len(p) for p in paths), default=0)

    feat = np.zeros((n_leaves, max_path), dtype=np.int32)
    thr = np.zeros((n_leaves, max_path), dtype=np.float32)
    sign = np.zeros((n_leaves, max_path), dtype=np.float32)
    mask = np.zeros((n_leaves, max_path), dtype=np.float32)
    val = np.zeros((n_leaves,), dtype=np.float32)

    for li, (leaf, path) in enumerate(zip(leaves, paths)):
        val[li] = values[leaf]
        for pi, (node, s) in enumerate(path):
            feat[li, pi] = int(feat_map[int(feature[node])])
            thr[li, pi] = float(threshold[node])
            sign[li, pi] = s
            mask[li, pi] = 1.0

    return mx.array(feat), mx.array(thr), mx.array(sign), mx.array(mask), mx.array(val)


class SoftForest:
    """Differentiable soft surrogate for a fitted hard tree ensemble (MLX/GPU).

    Args:
        trees: list of fitted trees (SoA-compatible, see module docstring).
        feat_maps: per-tree arrays mapping tree-local feature index -> global
            column, or None if every tree uses all columns directly.
        n_features: number of input columns.
        alpha: split sharpness (small = smooth, large = closer to hard).
        base_score, learning_rate: only used by aggregate="sum" (boosting).
        aggregate: "sum" (base + lr * sum_t) or "mean" (ensemble average).
    """

    def __init__(
        self,
        trees,
        feat_maps,
        n_features: int,
        alpha: float = 20.0,
        base_score: float = 0.0,
        learning_rate: float = 1.0,
        aggregate: str = "sum",
    ):
        if aggregate not in ("sum", "mean"):
            raise ValueError("aggregate must be 'sum' or 'mean'")
        self.alpha = float(alpha)
        self.base_score = float(base_score)
        self.learning_rate = float(learning_rate)
        self.aggregate = aggregate
        self.n_features_in_ = int(n_features)

        self._trees = []
        for i, tree in enumerate(trees):
            fmap = (
                np.asarray(feat_maps[i])
                if feat_maps is not None
                else np.arange(n_features)
            )
            self._trees.append(_tree_to_padded(tree, fmap))

    def __call__(self, X) -> mx.array:
        X = mx.array(X).astype(mx.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = X.shape[0]

        per_tree = []
        for feat, thr, sign, mask, val in self._trees:
            n_leaves, max_path = feat.shape
            if max_path == 0:  # stump: all samples in the single leaf
                per_tree.append(val[0] * mx.ones((n,), dtype=mx.float32))
                continue
            xf = mx.take(X, feat.reshape(-1), axis=1).reshape(n, n_leaves, max_path)
            p = mx.sigmoid(self.alpha * sign * (thr - xf))
            p = mx.where(mask > 0, p, mx.ones_like(p))
            leaf_prob = mx.prod(p, axis=2)  # (N, L)
            per_tree.append((leaf_prob * val).sum(axis=1))  # (N,)

        stacked = mx.stack(per_tree, axis=1)  # (N, T)
        if self.aggregate == "mean":
            return stacked.mean(axis=1)
        return self.base_score + self.learning_rate * stacked.sum(axis=1)

    def jacobian(self, X) -> mx.array:
        """Per-sample Jacobian d y_i / d X_i, shape (N, F), in one backward pass."""
        X = mx.array(X).astype(mx.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return mx.grad(lambda x: self(x).sum())(X)
