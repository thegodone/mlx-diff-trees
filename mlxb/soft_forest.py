"""Differentiable soft-forest layer over a fitted mlx-boosting model (MLX / Apple GPU).

mlx-boosting (qnguyen3/mlx-boosting) trains an XGBoost-style GBDT on the Apple GPU,
predicting  y = base_score + learning_rate * sum_t tree_t(X)  with hard splits
`feature_value <= threshold`. This wraps a *fitted* `XGBoostRegressor` and routes
every split softly (sigmoid), so the forest becomes differentiable and the Jacobian
comes from `mx.grad` -- all on the GPU. See `soft_routing.SoftForest` for the math.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from soft_routing import SoftForest


class SoftMLXForest(SoftForest):
    """Differentiable soft surrogate for a fitted mlx-boosting XGBoostRegressor."""

    def __init__(self, model, alpha: float = 20.0):
        if not getattr(model, "trees_", None):
            raise ValueError("model has no fitted trees_; call model.fit(...) first")
        super().__init__(
            trees=model.trees_,
            feat_maps=getattr(model, "_feature_indices", None),
            n_features=int(model.n_features_in_),
            alpha=alpha,
            base_score=float(model.base_score),
            learning_rate=float(model.learning_rate),
            aggregate="sum",
        )


def _demo():
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler
    from mlx_boosting import XGBoostRegressor

    X, y = make_regression(n_samples=1000, n_features=10, noise=0.2, random_state=0)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.float32)

    model = XGBoostRegressor(n_estimators=50, max_depth=5, learning_rate=0.3)
    model.fit(mx.array(X), mx.array(y))

    Xt = mx.array(X[:5])
    hard = np.asarray(model.predict(Xt))

    print("alpha   max|soft-hard|   mean|soft-hard|")
    for alpha in (5.0, 20.0, 50.0, 200.0):
        soft = np.asarray(SoftMLXForest(model, alpha=alpha)(Xt))
        diff = np.abs(soft - hard)
        print(f"{alpha:6.0f}   {diff.max():13.4f}   {diff.mean():14.4f}")

    soft = SoftMLXForest(model, alpha=20.0)
    print("\nHard:", np.array2string(hard, precision=3))
    print("Soft:", np.array2string(np.asarray(soft(Xt)), precision=3))

    jac = soft.jacobian(X[0:1])
    print("\nJacobian shape:", jac.shape, "(on", mx.default_device(), ")")
    print("Jacobian:", np.array2string(np.asarray(jac), precision=3))


if __name__ == "__main__":
    _demo()
