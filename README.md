# differentiable-trees

Fast and/or **differentiable** tree ensembles, with a bias toward the **Apple GPU via MLX**.
Started as a faithful reproduction of a JAX-vs-PyTorch XGBoost article and grew into a
small toolkit for differentiating and GPU-accelerating gradient boosting / ExtraTrees.

| Component | What it is | Stack | GPU |
|---|---|---|---|
| [`auto_gb/`](auto_gb) | Autodiff the grad + Hessian of an XGBoost custom loss (Squared Log Error); PyTorch vs JAX | torch + jax | — |
| [`differentiable_xgboost/`](differentiable_xgboost) | Differentiable **soft decision tree** ensemble (sigmoid splits, einsum routing) | TensorFlow 2.15 / Keras 2 | Metal |
| [`soft_etr/`](soft_etr) | Fitted sklearn **ExtraTrees** → differentiable PyTorch surrogate + Jacobian | torch | — |
| [`mlxb/`](mlxb) | Differentiable soft-forest over a fitted **mlx-boosting** GBDT + benchmark vs XGBoost | mlx + mlx-boosting | **MLX** |
| [`etr_mlx/`](etr_mlx) | **ExtraTrees trained in MLX** + its differentiable soft-ETR (`mx.grad` Jacobian) | mlx | **MLX** |

Shared: [`soft_routing.py`](soft_routing.py) — the soft sigmoid path-routing used by both
`mlxb` and `etr_mlx` (`p_left = sigmoid(alpha·(threshold − x))`, MLX, autodiff via `mx.grad`).

## Two angles on differentiability

A hard split `x_j <= t` is a step function (no usable gradient). Two ways around it:

1. **Keep trees discrete, autodiff the loss** (`auto_gb`). XGBoost's custom-objective API
   wants `(grad, hess)`; instead of hand-deriving them for an exotic loss, get them from
   autodiff. JAX uses `jax.grad` + a Hessian-vector product; PyTorch uses `torch.func.vmap`
   over `grad` for the diagonal Hessian.
2. **Soften the split** (`differentiable_xgboost`, `soft_etr`, `mlxb`, `etr_mlx`). Replace
   `x_j <= t` with `sigmoid(alpha·(t − x_j))`; the whole ensemble becomes smooth and you can
   take gradients / Jacobians through it. `alpha` is the sharpness knob (5 smooth · 20 good
   start · 50+ near-hard, spikier gradients). Standardize features first so `alpha` is tunable.

## How the references fit

The work pulls ideas from: the [auto-gb article](https://towardsdatascience.com/jax-vs-pytorch-automatic-differentiation-for-xgboost-10222e1404ec/),
[kiwi-src/differentiable-xgboost](https://github.com/kiwi-src/differentiable-xgboost) (TF soft trees),
[kiwi-src/tiny-xgboost](https://github.com/kiwi-src/tiny-xgboost) (exact-greedy split finding),
[zphang/extratrees_cuda](https://github.com/zphang/extratrees_cuda) (GPU random-cut ExtraTrees),
[rapidsai/cuML](https://github.com/rapidsai/cuml) (histogram splits, FIL inference) and
[qnguyen3/mlx-boosting](https://github.com/qnguyen3/mlx-boosting) (GPU GBDT on MLX).
The two CUDA references run on NVIDIA only — on Apple Silicon their *algorithms* (random-threshold
ExtraTrees, vectorized batched node evaluation) are reimplemented in MLX (`etr_mlx`).

## Setup (uv, two environments)

TensorFlow and the torch/jax/mlx stack pin incompatible NumPy versions, so two envs.

```bash
cd ~/Github/differentiable-trees

# env A (Python 3.12) — auto_gb, soft_etr, mlxb, etr_mlx
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r auto_gb/requirements.txt -r mlxb/requirements.txt

# env B (Python 3.11) — differentiable_xgboost (TF 2.15.1 + Metal GPU)
uv venv --python 3.11 .venv-tf
uv pip install --python .venv-tf/bin/python -r differentiable_xgboost/requirements.txt
```

Why TF **2.15.1**: it is the last TensorFlow that bundles **Keras 2 natively** *and* still
works with the **`tensorflow-metal`** Apple-GPU plugin. TF 2.16+ defaults to Keras 3, which
breaks the 2021-era subclassed-`Model` code (raw `tf.Variable` tracking, `metric.reset_states()`).
Needs Python 3.11 (no 2.15 wheels for 3.12).

## Run

```bash
# auto_gb — PyTorch vs JAX autodiff for an XGBoost SLE objective (fast by default)
.venv/bin/python -m auto_gb.benchmark                 # torch-fast, jax, manual
.venv/bin/python -m auto_gb.benchmark --include-slow  # add the article's O(N^2) torch path
.venv/bin/python -m auto_gb.benchmark --full          # dataset-size sweep

# soft_etr — differentiable PyTorch ExtraTrees + Jacobian
.venv/bin/python -m soft_etr.soft_etr

# mlxb — mlx-boosting (Apple GPU) vs XGBoost + differentiable soft-forest + Jacobian
.venv/bin/python -m mlxb.benchmark
.venv/bin/python -m mlxb.soft_forest

# etr_mlx — ExtraTrees trained in MLX (vs sklearn) and its differentiable soft-ETR
.venv/bin/python -m etr_mlx.extra_trees
.venv/bin/python -m etr_mlx.soft_etr_mlx

# differentiable_xgboost — TF 2.15 soft trees on the Apple GPU (env B)
cd differentiable_xgboost
../.venv-tf/bin/python run_differentiable_xgboost.py --epochs 200            # routing variant
../.venv-tf/bin/python run_differentiable_xgboost.py --epochs 200 --xgboost  # XGBoost-style split
../.venv-tf/bin/python run_fc_nn.py --epochs 200                             # FC NN baseline
../.venv-tf/bin/python run_xgboost.py                                        # real XGBoost baseline
```

## Notable findings

* **mlx-boosting vs XGBoost** (California housing, 16.5k×8, 100 trees): XGBoost's C++ CPU path
  (~0.26 s, RMSE 0.456) beats mlx-boosting's GPU (~0.68 s, RMSE 0.483). mlx-boosting's "3× faster"
  is vs sklearn `GradientBoosting`, not XGBoost; the MLX win is **differentiability** (GPU Jacobian
  for all 4128 test rows in ~270 ms) and wide-feature problems, not this shape.
* **auto_gb fast path**: `torch.func.vmap` diagonal Hessian is O(N) and lands beside the JAX and
  built-in objectives (all identical RMSLE); the article's full-Hessian path is O(N²) — kept only
  behind `--include-slow` to show the gap.
* **etr_mlx**: the GPU-trained ExtraTrees matches sklearn `ExtraTreesRegressor` to within noise,
  and its soft surrogate converges to the hard ensemble as `alpha` grows.

## Compatibility notes

* `differentiable_xgboost` is byte-faithful to upstream except for an added `--epochs` flag.
* `run_xgboost.py`: XGBoost ≥ 2.0 moved `early_stopping_rounds` into the constructor (adjusted).
* `auto_gb`: XGBoost ≥ 2.1 requires numpy arrays from a custom objective (torch/jax outputs converted).

## Credits — source repositories

This project reproduces or builds directly on three repos (code we actually used):

- **[1danielr/auto-gb](https://github.com/1danielr/auto-gb)** — `auto_gb/` reproduces its
  PyTorch/JAX autodiff grad+Hessian for an XGBoost custom objective (the
  [JAX-vs-PyTorch article](https://towardsdatascience.com/jax-vs-pytorch-automatic-differentiation-for-xgboost-10222e1404ec/)),
  then adds a fast `torch.func.vmap` diagonal-Hessian path.
- **[kiwi-src/differentiable-xgboost](https://github.com/kiwi-src/differentiable-xgboost)** —
  `differentiable_xgboost/` is a near-byte-faithful port of its TensorFlow soft-decision-tree
  ensemble, run on TF 2.15.1 + Metal.
- **[qnguyen3/mlx-boosting](https://github.com/qnguyen3/mlx-boosting)** — `mlxb/` builds on its
  Apple-GPU GBDT, wrapping the fitted model in a differentiable soft-forest.

Algorithmic inspiration only (CUDA — not run here; ideas reimplemented in MLX):
[kiwi-src/tiny-xgboost](https://github.com/kiwi-src/tiny-xgboost),
[zphang/extratrees_cuda](https://github.com/zphang/extratrees_cuda),
[rapidsai/cuML](https://github.com/rapidsai/cuml).

## License

Reproductions and ports retain their upstream licenses; please consult each source repo above.
