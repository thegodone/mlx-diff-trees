"""Benchmark: autodiff'd XGBoost custom objective, PyTorch vs JAX vs built-in.

Reproduces the benchmark from 1danielr/auto-gb. We fit an XGBRegressor on
California housing with the Squared Log Error objective supplied three ways:

  * torch  -- grad/hess from torch.autograd
  * jax    -- grad/hess from jax.grad + a Hessian-vector product, jitted
  * manual -- XGBoost's built-in 'reg:squaredlogerror'

and time how long the fit takes for each.

    python -m auto_gb.benchmark            # basic benchmark (n_estimators=100)
    python -m auto_gb.benchmark --full     # sweep over dataset sizes
"""

import argparse
import timeit
from functools import partial

import numpy as np
import sklearn.datasets
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from xgboost.sklearn import XGBRegressor

import jax

from auto_gb.objective import (
    jax_autodiff_grad_hess,
    jax_sle_loss,
    torch_autodiff_grad_hess,
    torch_fast_grad_hess,
    torch_sle_loss,
    torch_sle_loss_scalar,
)

# Fast path (default): O(N) grad + diagonal Hessian via torch.func.vmap.
torch_fast_objective = partial(torch_fast_grad_hess, torch_sle_loss_scalar)
# The article's original O(N^2) full-Hessian path, for comparison only.
torch_slow_objective = partial(torch_autodiff_grad_hess, torch_sle_loss)

# jax stays jitted (returns jnp arrays); convert to numpy past the jit boundary
# since XGBoost >= 2.1 only accepts numpy/cupy from a custom objective.
_jax_jit = jax.jit(partial(jax_autodiff_grad_hess, jax_sle_loss))


def jax_objective(y_true, y_pred):
    grad, hess = _jax_jit(y_true, y_pred)
    return np.asarray(grad), np.asarray(hess)


def _rmsle(y_true, y_pred):
    # predictions can dip slightly negative; clip so log1p stays defined.
    return np.sqrt(mean_squared_log_error(y_true, np.clip(y_pred, 0, None)))


def basic_benchmark(n_estimators: int = 100, repeats: int = 3, include_slow: bool = False):
    X, y = sklearn.datasets.fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.05, random_state=0
    )
    print(
        f"Train Data: {X_train.shape[0]} examples, {X_train.shape[1]} features "
        f"| n_estimators={n_estimators}\n"
    )

    objectives = {
        "torch-fast": torch_fast_objective,
        "jax": jax_objective,
        "manual": "reg:squaredlogerror",
    }
    if include_slow:
        # article's O(N^2) version -- slow; only when explicitly requested
        objectives["torch-slow"] = torch_slow_objective

    for name, obj in objectives.items():
        def run():
            reg = XGBRegressor(objective=obj, n_estimators=n_estimators)
            reg.fit(X_train, y_train)
            return reg

        # warm up (jit compile / first-touch) then time
        reg = run()
        t = timeit.timeit(run, number=repeats) / repeats
        print(f"{name:>7}: {t * 1e3:8.1f} ms/fit   test RMSLE {_rmsle(y_test, reg.predict(X_test)):.4f}")


def full_benchmark(
    n_estimators: int = 10,
    repeats: int = 3,
    n_samples_options=(100, 1000, 2000, 5000, 10000, 20000),
):
    X, y = sklearn.datasets.fetch_california_housing(return_X_y=True)

    print(f"Full sweep | n_estimators={n_estimators}\n")
    header = f"{'n_samples':>10} {'torch (ms)':>12} {'jax (ms)':>12} {'manual (ms)':>12}"
    print(header)
    print("-" * len(header))

    for n_samples in n_samples_options:
        X_train, y_train = resample(X, y, n_samples=n_samples, random_state=0)

        def run(obj):
            XGBRegressor(objective=obj, n_estimators=n_estimators).fit(X_train, y_train)

        # warm up each
        for obj in (torch_fast_objective, jax_objective, "reg:squaredlogerror"):
            run(obj)

        t_torch = timeit.timeit(lambda: run(torch_fast_objective), number=repeats) / repeats
        t_jax = timeit.timeit(lambda: run(jax_objective), number=repeats) / repeats
        t_manual = (
            timeit.timeit(lambda: run("reg:squaredlogerror"), number=repeats) / repeats
        )
        print(
            f"{n_samples:>10} {t_torch * 1e3:>12.1f} {t_jax * 1e3:>12.1f} {t_manual * 1e3:>12.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="run the dataset-size sweep")
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="also time the article's O(N^2) full-Hessian torch path",
    )
    args = parser.parse_args()

    if args.full:
        full_benchmark(
            n_estimators=args.n_estimators or 10, repeats=args.repeats
        )
    else:
        basic_benchmark(
            n_estimators=args.n_estimators or 100,
            repeats=args.repeats,
            include_slow=args.include_slow,
        )


if __name__ == "__main__":
    main()
