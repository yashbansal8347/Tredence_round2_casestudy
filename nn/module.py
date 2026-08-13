"""Parameters and the module base class."""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

import numpy as np

from engine.tensor import Tensor


class Parameter(Tensor):
    """A trainable leaf that additionally carries pruning state.

    Beyond `Tensor`, a `Parameter` owns:

    ``mask``
        A 0/1 array of the same shape, or ``None`` for "never pruned".  The mask
        is a *constant* as far as autodiff is concerned; it enters the graph
        through `engine.functional.apply_mask`.

    ``dense_grad``
        dL/d(W (*) mask) — the gradient with respect to the **effective** weight.
        For live connections this equals ``grad``; for masked ones it is the
        counterfactual "gradient you would have received if you were alive",
        which is exactly the quantity a regrowth criterion needs.  Accumulated
        the same way as ``grad`` and cleared by the same ``zero_grad``.
    """

    __slots__ = ("mask", "dense_grad", "name", "prunable")

    def __init__(self, data, name: str = "", prunable: bool = False):
        super().__init__(data, requires_grad=True, _op="parameter")
        self.mask: Optional[np.ndarray] = None
        self.dense_grad: Optional[np.ndarray] = None
        self.name = name
        self.prunable = prunable

    def zero_grad(self) -> None:
        self.grad = None
        self.dense_grad = None

    # -- pruning helpers -------------------------------------------------

    def ensure_mask(self) -> np.ndarray:
        if self.mask is None:
            self.mask = np.ones_like(self.data)
        return self.mask

    def set_mask(self, mask: np.ndarray) -> None:
        if mask.shape != self.shape:
            raise ValueError(f"mask shape {mask.shape} != parameter shape {self.shape}")
        self.mask = mask.astype(self.data.dtype, copy=False)

    @property
    def n_active(self) -> int:
        return int(self.size if self.mask is None else self.mask.sum())

    @property
    def sparsity(self) -> float:
        return 1.0 - self.n_active / self.size


class Module:
    """Base class: tracks sub-modules and parameters by attribute assignment."""

    def __init__(self):
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_params", {})

    def __setattr__(self, key, value):
        if isinstance(value, Parameter):
            self._params[key] = value
        elif isinstance(value, Module):
            self._modules[key] = value
        elif isinstance(value, (list, tuple)) and value and all(
            isinstance(v, Module) for v in value
        ):
            for i, v in enumerate(value):
                self._modules[f"{key}.{i}"] = v
        object.__setattr__(self, key, value)

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for name, p in self._params.items():
            yield (f"{prefix}{name}", p)
        for name, m in self._modules.items():
            yield from m.named_parameters(prefix=f"{prefix}{name}.")

    def parameters(self) -> List[Parameter]:
        return [p for _, p in self.named_parameters()]

    def prunable_parameters(self) -> List[Tuple[str, Parameter]]:
        return [(n, p) for n, p in self.named_parameters() if p.prunable]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # -- reporting -------------------------------------------------------

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.parameters()))

    def num_active_parameters(self) -> int:
        return int(sum(p.n_active for p in self.parameters()))

    def overall_sparsity(self) -> float:
        total = self.num_parameters()
        return 1.0 - self.num_active_parameters() / total if total else 0.0

    def prunable_sparsity(self) -> float:
        params = [p for _, p in self.prunable_parameters()]
        total = sum(p.size for p in params)
        if not total:
            return 0.0
        return 1.0 - sum(p.n_active for p in params) / total
