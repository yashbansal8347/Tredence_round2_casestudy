"""A minimal reverse-mode autodiff engine built on NumPy."""

from .functional import (
    apply_mask,
    gelu,
    relu,
    sigmoid,
    softmax,
    softmax_cross_entropy,
    tanh,
)
from .gradcheck import analytic_grad, check_grad, max_rel_error, numerical_grad
from .tensor import DEFAULT_DTYPE, Tensor, tensor, zero_grad

__all__ = [
    "Tensor",
    "tensor",
    "zero_grad",
    "DEFAULT_DTYPE",
    "relu",
    "tanh",
    "sigmoid",
    "gelu",
    "softmax",
    "softmax_cross_entropy",
    "apply_mask",
    "check_grad",
    "numerical_grad",
    "analytic_grad",
    "max_rel_error",
]
