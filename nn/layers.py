"""Composable layers built on the Part 1 engine."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from engine import functional as F
from engine.tensor import Tensor

from .module import Module, Parameter

ACTIVATIONS: dict = {
    "relu": F.relu,
    "tanh": F.tanh,
    "sigmoid": F.sigmoid,
    "gelu": F.gelu,
    "identity": lambda x: x,
}

# Gain such that Var[activation(z)] ~= Var[z] when z is zero-mean Gaussian.
#   ReLU/GELU kill (about) half the signal -> variance halves -> compensate by 2.
#   tanh/sigmoid are ~linear near 0 -> unit gain (Glorot/Xavier).
_INIT_GAIN = {"relu": 2.0, "gelu": 2.0, "tanh": 1.0, "sigmoid": 1.0, "identity": 1.0}


class Linear(Module):
    """y = x @ (W (*) mask) + b, with W stored as (in_features, out_features).

    Initialisation
    --------------
    ``W ~ N(0, gain / fan_in)``.  The point of the ``1/fan_in`` scaling is that a
    pre-activation ``z_j = sum_i x_i W_ij`` is a sum of ``fan_in`` independent
    terms, so ``Var[z] = fan_in * Var[W] * Var[x]``; choosing
    ``Var[W] = gain/fan_in`` makes ``Var[z] = gain * Var[x]``.  With
    ``gain = 2`` for ReLU (He et al., 2015) this exactly cancels the halving of
    variance that the rectifier causes, so activation scale neither explodes nor
    collapses as depth grows.  For tanh/sigmoid the unit gain is Glorot's choice,
    which keeps the pre-activations inside the near-linear region where the
    derivative is not vanishing.

    Biases start at zero: they carry no fan-in argument, and a non-zero start is
    a gratuitous asymmetry.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "relu",
        bias: bool = True,
        prunable: bool = True,
        rng: Optional[np.random.Generator] = None,
        dtype=np.float32,
        name: str = "",
    ):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        gain = _INIT_GAIN.get(activation, 1.0)
        std = np.sqrt(gain / in_features)
        w = rng.normal(0.0, std, size=(in_features, out_features)).astype(dtype)
        self.weight = Parameter(w, name=f"{name}.weight", prunable=prunable)
        self.bias: Optional[Parameter] = None
        if bias:
            # Biases are deliberately *not* prunable: they are O(out_features) of
            # the parameter budget (well under 1% here) so pruning them buys
            # almost no sparsity, while zeroing a bias shifts every unit's
            # operating point and destabilises training for no compute win.
            self.bias = Parameter(np.zeros(out_features, dtype=dtype), name=f"{name}.bias")
        self.in_features = in_features
        self.out_features = out_features

    def effective_weight(self) -> Tensor:
        if self.weight.mask is None:
            return self.weight
        return F.apply_mask(self.weight, self.weight.mask)

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.effective_weight()
        if self.bias is not None:
            # (N, out) + (out,) -- the broadcasting case the engine must handle.
            out = out + self.bias
        return out


class MLP(Module):
    """Fully-connected net: [Linear -> activation] * (L-1) -> Linear (logits)."""

    def __init__(
        self,
        sizes: Sequence[int],
        activation: str = "relu",
        seed: int = 0,
        dtype=np.float32,
        prune_last_layer: bool = True,
    ):
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("need at least an input and an output size")
        rng = np.random.default_rng(seed)
        self.activation_name = activation
        self.act: Callable[[Tensor], Tensor] = ACTIVATIONS[activation]
        layers: List[Linear] = []
        n_layers = len(sizes) - 1
        for i in range(n_layers):
            is_last = i == n_layers - 1
            layers.append(
                Linear(
                    sizes[i],
                    sizes[i + 1],
                    activation="identity" if is_last else activation,
                    prunable=(not is_last) or prune_last_layer,
                    rng=rng,
                    dtype=dtype,
                    name=f"layer{i}",
                )
            )
        self.layers = layers
        self.sizes = tuple(sizes)

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x

    # -- inference helpers ------------------------------------------------

    def dense_weights(self) -> List[np.ndarray]:
        """Effective (masked) weight matrices, for the sparse inference path."""
        out = []
        for layer in self.layers:
            w = layer.weight.data
            out.append(w if layer.weight.mask is None else w * layer.weight.mask)
        return out

    def biases(self) -> List[np.ndarray]:
        return [
            np.zeros(l.out_features, dtype=l.weight.dtype) if l.bias is None else l.bias.data
            for l in self.layers
        ]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Dense forward pass without building a graph (for evaluation)."""
        h = x
        weights, biases = self.dense_weights(), self.biases()
        act = ACTIVATIONS[self.activation_name]
        for i, (w, b) in enumerate(zip(weights, biases)):
            h = h @ w + b
            if i < len(weights) - 1:
                # Reuse the same activation maths without the graph machinery.
                h = act(Tensor(h)).data
        return h
