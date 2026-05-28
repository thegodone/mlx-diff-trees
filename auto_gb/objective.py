"""Automatic differentiation of an XGBoost custom objective.

Faithful reproduction of the core of 1danielr/auto-gb (the "JAX vs PyTorch:
Automatic Differentiation for XGBoost" article). XGBoost's custom-objective API
expects a callable that returns the gradient and the Hessian (diagonal) of the
loss with respect to the predictions. Instead of hand-deriving those for the
Squared Log Error (SLE) loss, we let autodiff do it.

  XGBRegressor(objective=fn) calls  fn(y_true, y_pred) -> (grad, hess)
"""

from typing import Callable

import numpy as np
import torch
from torch.func import grad, vmap

import jax
import jax.numpy as jnp


# --------------------------------------------------------------------------
# PyTorch
# --------------------------------------------------------------------------
def torch_sle_loss(y_true: torch.Tensor, y_pred: torch.Tensor):
    """Calculate the Squared Log Error loss."""
    return 1 / 2 * (torch.log1p(y_pred) - torch.log1p(y_true)) ** 2


def torch_autodiff_grad_hess(
    loss_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    y_true: np.ndarray,
    y_pred: np.ndarray,
):
    """The article's original PyTorch version (kept for reference).

    It materializes the full N x N Hessian with
    `torch.autograd.functional.hessian` and then takes the diagonal -- O(N^2)
    memory and the reason PyTorch looked slow in the benchmark. Prefer
    `torch_fast_grad_hess` below.
    """
    y_true = torch.tensor(y_true, dtype=torch.float, requires_grad=False)
    y_pred = torch.tensor(y_pred, dtype=torch.float, requires_grad=True)
    loss_function_sum = lambda y_pred: loss_function(y_true, y_pred).sum()

    loss_function_sum(y_pred).backward()
    grad = y_pred.grad

    hess_matrix = torch.autograd.functional.hessian(
        loss_function_sum, y_pred, vectorize=True
    )
    hess = torch.diagonal(hess_matrix)

    # XGBoost >= 2.1 requires numpy arrays from a custom objective.
    return grad.detach().numpy(), hess.detach().numpy()


def torch_fast_grad_hess(
    elementwise_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    y_true: np.ndarray,
    y_pred: np.ndarray,
):
    """Fast PyTorch grad + diagonal Hessian via vmap (O(N), no N x N matrix).

    XGBoost's per-sample losses are element-wise, so the true Hessian is
    diagonal. We compute per-element first and second derivatives with
    `torch.func.grad` mapped over the batch -- same answer as the article's
    version but without ever forming the dense Hessian.

    `elementwise_loss(y_true_i, y_pred_i)` must take and return scalars.
    """
    yt = torch.as_tensor(np.asarray(y_true), dtype=torch.float)
    yp = torch.as_tensor(np.asarray(y_pred), dtype=torch.float)

    d1 = grad(elementwise_loss, argnums=1)
    d2 = grad(d1, argnums=1)

    g = vmap(d1)(yt, yp)
    h = vmap(d2)(yt, yp)
    # XGBoost >= 2.1 requires numpy arrays from a custom objective.
    return g.detach().numpy(), h.detach().numpy()


def torch_sle_loss_scalar(y_true: torch.Tensor, y_pred: torch.Tensor):
    """Element-wise (scalar) Squared Log Error, for the vmap fast path."""
    return 0.5 * (torch.log1p(y_pred) - torch.log1p(y_true)) ** 2


# --------------------------------------------------------------------------
# JAX
# --------------------------------------------------------------------------
def jax_sle_loss(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculate the Squared Log Error loss."""
    return 1 / 2 * (jnp.log1p(y_pred) - jnp.log1p(y_true)) ** 2


def hvp(f, inputs, vectors):
    """Hessian-vector product."""
    return jax.jvp(jax.grad(f), inputs, vectors)[1]


def jax_autodiff_grad_hess(
    loss_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
):
    """Perform automatic differentiation to get the
    Gradient and the Hessian of `loss_function`."""
    loss_function_sum = lambda y_pred: loss_function(y_true, y_pred).sum()

    grad_fn = jax.grad(loss_function_sum)
    grad = grad_fn(y_pred)

    hess = hvp(loss_function_sum, (y_pred,), (jnp.ones_like(y_pred),))

    return grad, hess
