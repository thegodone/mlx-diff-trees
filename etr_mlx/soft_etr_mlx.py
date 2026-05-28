"""Differentiable soft ExtraTrees in MLX (Apple GPU).

The MLX-trained `ExtraTreesRegressorMLX` predicts by *averaging* hard trees. This wraps
a fitted one and routes every split softly (sigmoid), so the ensemble mean becomes a
differentiable function of the input and the Jacobian comes from `mx.grad` -- all on
the GPU. It is the MLX, GPU-native counterpart of the PyTorch SoftETR in `soft_etr/`.
See `soft_routing.SoftForest` for the routing math; here aggregation is the ensemble
mean (no base_score / learning_rate).

    p_left = sigmoid(alpha * (threshold - x_feature))
    alpha = 5 very smooth | 20 good start | 50+ closer to the hard tree
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from soft_routing import SoftForest
from etr_mlx.extra_trees import ExtraTreesRegressorMLX


class SoftExtraTreesMLX(SoftForest):
    """Differentiable soft surrogate for a fitted ExtraTreesRegressorMLX."""

    def __init__(self, etr: ExtraTreesRegressorMLX, alpha: float = 20.0):
        if not getattr(etr, "trees_", None):
            raise ValueError("etr has no fitted trees_; call etr.fit(...) first")
        super().__init__(
            trees=etr.trees_,
            feat_maps=None,  # trees store global feature indices
            n_features=int(etr.n_features_in_),
            alpha=alpha,
            aggregate="mean",
        )


def _demo():
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(n_samples=1000, n_features=10, noise=0.2, random_state=0)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.float32)

    etr = ExtraTreesRegressorMLX(n_estimators=50, max_depth=8, random_state=0).fit(X, y)

    Xt = mx.array(X[:5])
    hard = np.asarray(etr.predict(Xt))

    print(f"device: {mx.default_device()}")
    print("alpha   max|soft-hard|   mean|soft-hard|")
    for alpha in (5.0, 20.0, 50.0, 200.0):
        soft = np.asarray(SoftExtraTreesMLX(etr, alpha=alpha)(Xt))
        diff = np.abs(soft - hard)
        print(f"{alpha:6.0f}   {diff.max():13.4f}   {diff.mean():14.4f}")

    soft = SoftExtraTreesMLX(etr, alpha=50.0)
    print("\nHard:", np.array2string(hard, precision=3))
    print("Soft:", np.array2string(np.asarray(soft(Xt)), precision=3))

    jac = soft.jacobian(X[0:1])
    print("\nJacobian shape:", jac.shape, "(on", mx.default_device(), ")")
    print("Jacobian:", np.array2string(np.asarray(jac), precision=3))


if __name__ == "__main__":
    _demo()
