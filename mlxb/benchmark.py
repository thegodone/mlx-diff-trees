"""Benchmark mlx-boosting (Apple GPU) vs XGBoost, then differentiate the GPU forest.

Two parts:
  1. Train an mlx-boosting XGBoostRegressor (MLX, Apple GPU) and a stock
     xgboost.XGBRegressor on California housing with matched hyper-parameters;
     report test RMSE and fit/predict wall-clock time.
  2. Wrap the fitted mlx-boosting model in SoftMLXForest and show the soft surrogate
     tracks the hard predictions as alpha grows, plus a GPU autodiff Jacobian.

    python -m mlxb.benchmark
"""

import time

import numpy as np
import mlx.core as mx
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlx_boosting import XGBoostRegressor
from xgboost import XGBRegressor

from mlxb.soft_forest import SoftMLXForest

PARAMS = dict(n_estimators=100, max_depth=6, learning_rate=0.3)


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.asarray(y_pred))))


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    print(
        f"California housing: {Xtr.shape[0]} train, {Xte.shape[0]} test, "
        f"{Xtr.shape[1]} features | params {PARAMS}\n"
    )

    # ---- mlx-boosting (Apple GPU) ----
    Xtr_mx, ytr_mx, Xte_mx = mx.array(Xtr), mx.array(ytr), mx.array(Xte)
    # warm up numba JIT so timing reflects steady state
    XGBoostRegressor(n_estimators=2, max_depth=3).fit(Xtr_mx, ytr_mx)

    t0 = time.perf_counter()
    mlxb_model = XGBoostRegressor(**PARAMS).fit(Xtr_mx, ytr_mx)
    mx.eval(mlxb_model.trees_[-1].values)
    mlxb_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    mlxb_pred = mlxb_model.predict(Xte_mx)
    mx.eval(mlxb_pred)
    mlxb_predict = time.perf_counter() - t0
    mlxb_rmse = _rmse(yte, mlxb_pred)

    # ---- stock XGBoost (CPU) ----
    t0 = time.perf_counter()
    xgb_model = XGBRegressor(**PARAMS).fit(Xtr, ytr)
    xgb_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    xgb_pred = xgb_model.predict(Xte)
    xgb_predict = time.perf_counter() - t0
    xgb_rmse = _rmse(yte, xgb_pred)

    print(f"{'engine':<16}{'test RMSE':>12}{'fit (s)':>12}{'predict (s)':>14}")
    print("-" * 54)
    print(f"{'mlx-boosting':<16}{mlxb_rmse:>12.4f}{mlxb_fit:>12.3f}{mlxb_predict:>14.4f}  (GPU)")
    print(f"{'xgboost':<16}{xgb_rmse:>12.4f}{xgb_fit:>12.3f}{xgb_predict:>14.4f}  (CPU)")
    print(f"\nfit speedup mlx-boosting vs xgboost: {xgb_fit / mlxb_fit:.2f}x")

    # ---- differentiable layer over the fitted GPU forest ----
    print("\n--- SoftMLXForest (differentiable surrogate) ---")
    hard = np.asarray(mlxb_model.predict(Xte_mx))
    print(f"{'alpha':>7}{'soft-vs-hard RMSE':>20}")
    for alpha in (5.0, 20.0, 50.0, 200.0):
        soft_pred = np.asarray(SoftMLXForest(mlxb_model, alpha=alpha)(Xte_mx))
        print(f"{alpha:>7.0f}{_rmse(hard, soft_pred):>20.4f}")

    soft = SoftMLXForest(mlxb_model, alpha=50.0)
    t0 = time.perf_counter()
    jac = soft.jacobian(Xte_mx)
    mx.eval(jac)
    jac_t = time.perf_counter() - t0
    jac_np = np.asarray(jac)
    print(
        f"\nGPU Jacobian d y/d X for all {jac_np.shape[0]} test rows: "
        f"shape {jac_np.shape} in {jac_t * 1e3:.1f} ms"
    )
    print(
        "mean |d y / d x_j| per feature:",
        np.array2string(np.abs(jac_np).mean(0), precision=3),
    )


if __name__ == "__main__":
    main()
