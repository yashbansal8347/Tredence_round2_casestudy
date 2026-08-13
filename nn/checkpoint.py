"""Saving and loading a trained (possibly pruned) model.

The mask is part of the checkpoint, not an afterthought.  A pruned model's
identity is the pair (weights, topology): two models at 90% sparsity have
*different* sparsity patterns and are different artifacts.  Saving weights alone
would silently produce a dense model on load, since masked entries are stored as
exact zeros and would simply become trainable again.
"""

from __future__ import annotations

import numpy as np

from .layers import MLP


def save_mlp(model: MLP, path: str) -> None:
    """Write weights, biases and masks to a `.npz`."""
    arrays = {
        "sizes": np.asarray(model.sizes, dtype=np.int64),
        "activation": np.asarray(model.activation_name),
    }
    for i, layer in enumerate(model.layers):
        arrays[f"w{i}"] = layer.weight.data
        if layer.bias is not None:
            arrays[f"b{i}"] = layer.bias.data
        if layer.weight.mask is not None:
            arrays[f"m{i}"] = layer.weight.mask
    np.savez_compressed(path, **arrays)


def load_mlp(path: str, dtype=np.float32) -> MLP:
    """Rebuild the model saved by `save_mlp`, masks included."""
    with np.load(path, allow_pickle=False) as z:
        sizes = [int(s) for s in z["sizes"]]
        activation = str(z["activation"])
        model = MLP(sizes, activation=activation, seed=0, dtype=dtype)
        for i, layer in enumerate(model.layers):
            layer.weight.data = np.ascontiguousarray(z[f"w{i}"], dtype=dtype)
            if f"b{i}" in z and layer.bias is not None:
                layer.bias.data = np.ascontiguousarray(z[f"b{i}"], dtype=dtype)
            if f"m{i}" in z:
                layer.weight.set_mask(np.ascontiguousarray(z[f"m{i}"], dtype=dtype))
    return model
