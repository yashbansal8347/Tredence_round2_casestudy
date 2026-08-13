"""Reverse-mode automatic differentiation over NumPy arrays.

The design is deliberately small: a `Tensor` wraps an `np.ndarray`, remembers the
tensors it was produced from (`_parents`), and carries a closure (`_backward`)
that pushes an incoming gradient to those parents.  `Tensor.backward()` walks the
graph in reverse topological order and accumulates.

Two properties are load-bearing for the rest of this repository:

1.  **Accumulation, not assignment.**  A tensor consumed by several downstream
    ops receives the *sum* of the incoming gradients.  Every `_backward` closure
    does `+=`, never `=`.

2.  **Broadcasting is undone explicitly.**  NumPy will happily compute
    ``(N, D) + (D,)``; the gradient flowing back to the ``(D,)`` operand must be
    summed over the broadcast axes.  `_unbroadcast` is the single place that
    happens, and every binary op routes through it.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

# Default dtype used when promoting Python scalars / lists into tensors.
# float64 for tests (finite differences need the precision); training scripts
# build their parameters as float32 explicitly for speed.
DEFAULT_DTYPE = np.float64

ArrayLike = Union["Tensor", np.ndarray, float, int, list, tuple]


def _as_array(x: ArrayLike) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.data
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x, dtype=DEFAULT_DTYPE)


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce `grad` back to `shape`, undoing NumPy broadcasting.

    Broadcasting a tensor of shape `shape` up to `grad.shape` is a linear map;
    its adjoint is a sum over exactly the axes that were expanded.  Two kinds of
    expansion can happen and both must be undone:

      * leading axes that did not exist in `shape`      -> sum them away
      * axes that were size 1 in `shape` and got stretched -> sum with keepdims
    """
    if grad.shape == shape:
        return grad
    # Drop leading axes that the original operand did not have.
    extra = grad.ndim - len(shape)
    for _ in range(extra):
        grad = grad.sum(axis=0)
    # Sum (keeping the axis) wherever the original had a singleton dimension.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """A node in the computation graph."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_parents", "_op")

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _parents: Sequence["Tensor"] = (),
        _op: str = "leaf",
    ):
        self.data = _as_array(data)
        if self.data.dtype.kind not in "fc":
            # Integer arrays silently truncate gradient updates; force float.
            self.data = self.data.astype(DEFAULT_DTYPE)
        self.grad: Optional[np.ndarray] = None
        self.requires_grad = bool(requires_grad)
        self._parents: Tuple["Tensor", ...] = tuple(_parents)
        self._backward = lambda: None
        self._op = _op

    # ---------------------------------------------------------------- basics

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def size(self) -> int:
        return self.data.size

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op}, requires_grad={self.requires_grad})"

    def zero_grad(self) -> None:
        self.grad = None

    def detach(self) -> "Tensor":
        """A leaf sharing the same buffer but cut off from the graph."""
        return Tensor(self.data, requires_grad=False, _op="detach")

    def item(self) -> float:
        return float(self.data.reshape(()))

    def _accumulate(self, g: np.ndarray) -> None:
        """Add `g` into `.grad`, allocating on first use."""
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += g.astype(self.grad.dtype, copy=False)

    def _child(self, data: np.ndarray, parents: Sequence["Tensor"], op: str) -> "Tensor":
        """Build an output node, propagating requires_grad from the parents."""
        needs = any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=needs, _parents=parents if needs else (), _op=op)

    # ------------------------------------------------------------- backward

    def _topo_order(self) -> list:
        """Post-order DFS: every node appears after all of its inputs.

        Iterative rather than recursive so that deep graphs (long unrolled
        training steps) cannot blow the Python stack.
        """
        topo: list = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            # Push self back as "expanded"; children go on top so they pop first.
            stack.append((node, True))
            for parent in node._parents:
                if id(parent) not in visited:
                    stack.append((parent, False))
        return topo

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """Accumulate d(self)/d(node) into `.grad` for every node upstream."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError(
                    "backward() without an explicit gradient is only defined for "
                    f"scalar outputs; this tensor has shape {self.shape}"
                )
            grad = np.ones_like(self.data)
        else:
            grad = np.asarray(grad)
            if grad.shape != self.shape:
                raise ValueError(f"seed gradient {grad.shape} != tensor shape {self.shape}")

        self._accumulate(grad)
        # Reverse post-order == outputs before inputs.
        for node in reversed(self._topo_order()):
            if node.grad is not None:
                node._backward()

    # ------------------------------------------------------- binary element-wise

    def __add__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data + other.data, (self, other), "add")

        def _backward():
            g = out.grad
            if self.requires_grad:
                self._accumulate(_unbroadcast(g, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(g, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data * other.data, (self, other), "mul")

        def _backward():
            g = out.grad
            if self.requires_grad:
                self._accumulate(_unbroadcast(g * other.data, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(g * self.data, other.shape))

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        out = self._child(-self.data, (self,), "neg")

        def _backward():
            self._accumulate(-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data - other.data, (self, other), "sub")

        def _backward():
            g = out.grad
            if self.requires_grad:
                self._accumulate(_unbroadcast(g, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(-g, other.shape))

        out._backward = _backward
        return out

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._child(self.data / other.data, (self, other), "div")

        def _backward():
            g = out.grad
            if self.requires_grad:
                self._accumulate(_unbroadcast(g / other.data, self.shape))
            if other.requires_grad:
                # d(a/b)/db = -a / b^2
                other._accumulate(
                    _unbroadcast(-g * self.data / (other.data * other.data), other.shape)
                )

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> "Tensor":
        if not isinstance(exponent, (int, float, np.integer, np.floating)):
            raise TypeError("only scalar exponents are supported")
        out = self._child(self.data ** exponent, (self,), "pow")

        def _backward():
            self._accumulate(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    # reflected / in-place-free conveniences
    def __radd__(self, other):
        return self.__add__(other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __rsub__(self, other):
        return Tensor(other).__sub__(self)

    def __rtruediv__(self, other):
        return Tensor(other).__truediv__(self)

    # -------------------------------------------------------------- matmul

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError(
                "matmul expects both operands to have ndim >= 2; reshape 1-D "
                "vectors to (1, D) or (D, 1) so the adjoint stays unambiguous"
            )
        out = self._child(self.data @ other.data, (self, other), "matmul")

        def _backward():
            g = out.grad
            if self.requires_grad:
                # dL/dA = G @ B^T
                self._accumulate(_unbroadcast(g @ np.swapaxes(other.data, -1, -2), self.shape))
            if other.requires_grad:
                # dL/dB = A^T @ G
                other._accumulate(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, other.shape))

        out._backward = _backward
        return out

    # ------------------------------------------------------------ unary math

    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        out = self._child(e, (self,), "exp")

        def _backward():
            self._accumulate(out.grad * e)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = self._child(np.log(self.data), (self,), "log")

        def _backward():
            self._accumulate(out.grad / self.data)

        out._backward = _backward
        return out

    # ------------------------------------------------------------ reductions

    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = self._child(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")
        shape = self.shape

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accumulate(np.broadcast_to(g, shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = self._child(self.data.mean(axis=axis, keepdims=keepdims), (self,), "mean")
        shape = self.shape
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            count = int(np.prod([shape[a] for a in axes]))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accumulate(np.broadcast_to(g / count, shape))

        out._backward = _backward
        return out

    # -------------------------------------------------------------- reshapes

    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._child(self.data.reshape(shape), (self,), "reshape")
        orig = self.shape

        def _backward():
            self._accumulate(out.grad.reshape(orig))

        out._backward = _backward
        return out

    def transpose(self, *axes) -> "Tensor":
        axes = tuple(axes) if axes else None
        out = self._child(np.transpose(self.data, axes), (self,), "transpose")
        inv = None if axes is None else np.argsort(axes)

        def _backward():
            self._accumulate(np.transpose(out.grad, inv))

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose()


# ------------------------------------------------------------------ helpers


def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def zero_grad(params: Iterable[Tensor]) -> None:
    for p in params:
        p.zero_grad()
