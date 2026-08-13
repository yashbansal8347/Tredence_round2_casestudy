"""Dataset loading, splitting, normalisation and mini-batching.

Only the *fetching* of Fashion-MNIST uses scikit-learn (`fetch_openml`), because
re-implementing an OpenML/IDX downloader proves nothing.  Everything after the
bytes land — the split, the normalisation statistics, the shuffling, the
batching — is written here, since those are the parts that can leak test
information if done carelessly.

Split policy
------------
Fashion-MNIST ships as 70 000 rows whose canonical split is "first 60 000 train,
last 10 000 test".  That is honoured, and the 60 000 is further cut into 54 000
train / 6 000 validation.  Every design decision in this repository (learning
rate, schedule shape, pruning hyper-parameters) was made against validation
accuracy; the 10 000 test rows are touched once, at the end of a run, to produce
the reported number.

Normalisation statistics are computed on the *training split only* and then
applied to validation and test.  Using whole-dataset statistics is a small but
real leak, and it is exactly the kind of thing that quietly inflates a
sparsity-accuracy curve.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

# Fashion-MNIST class names, in label order.
FASHION_CLASSES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


@dataclass(frozen=True)
class Dataset:
    """A train/val/test triple of dense float32 arrays."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_features: int
    n_classes: int
    name: str

    def summary(self) -> str:
        return (
            f"{self.name}: train={self.x_train.shape} val={self.x_val.shape} "
            f"test={self.x_test.shape} classes={self.n_classes}"
        )


# ------------------------------------------------------------------ fetching


def _fetch_fashion_mnist_raw() -> Tuple[np.ndarray, np.ndarray]:
    """Return the raw (70000, 784) uint8 pixels and (70000,) int labels.

    Cached to ``data/cache/fashion_mnist.npz`` on first call so that repeated
    experiment runs (the Part 4 sweep re-loads the data per run) do not re-hit
    the network, and so that a sweep is reproducible offline once primed.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, "fashion_mnist.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return z["x"], z["y"]

    # The single permitted use of scikit-learn: fetching a standard dataset.
    from sklearn.datasets import fetch_openml

    print("downloading Fashion-MNIST from OpenML (once; ~30 MB, then cached) ...")
    bundle = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="liac-arff")
    x = np.asarray(bundle.data, dtype=np.uint8)
    y = np.asarray(bundle.target, dtype=np.int64)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


# ------------------------------------------------------------------- loading


def load_fashion_mnist(
    n_val: int = 6_000,
    subsample_train: Optional[int] = None,
    seed: int = 0,
) -> Dataset:
    """Load Fashion-MNIST, standardised, as float32.

    Parameters
    ----------
    n_val
        Rows held out of the 60 000 training rows for validation.
    subsample_train
        If given, keep only this many training rows (class-balanced draw).  Used
        for quick smoke runs, never for reported numbers.
    """
    x, y = _fetch_fashion_mnist_raw()
    x = x.astype(np.float32) / 255.0

    x_trainval, y_trainval = x[:60_000], y[:60_000]
    x_test, y_test = x[60_000:], y[60_000:]

    # Deterministic shuffle before carving off validation: the raw file is not
    # guaranteed to be class-balanced at the tail.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_trainval))
    x_trainval, y_trainval = x_trainval[perm], y_trainval[perm]

    x_val, y_val = x_trainval[:n_val], y_trainval[:n_val]
    x_train, y_train = x_trainval[n_val:], y_trainval[n_val:]

    if subsample_train is not None and subsample_train < len(x_train):
        keep = rng.permutation(len(x_train))[:subsample_train]
        x_train, y_train = x_train[keep], y_train[keep]

    # Statistics from the training split only -- see the module docstring.
    # A single global mean/std rather than per-pixel: border pixels in
    # Fashion-MNIST are constant zero for the whole training set, so a per-pixel
    # std would be 0 there and dividing by it would produce inf/NaN inputs.
    mu = float(x_train.mean())
    sigma = float(x_train.std())
    for arr in (x_train, x_val, x_test):
        arr -= mu
        arr /= sigma

    return Dataset(
        x_train=np.ascontiguousarray(x_train, dtype=np.float32),
        y_train=np.ascontiguousarray(y_train, dtype=np.int64),
        x_val=np.ascontiguousarray(x_val, dtype=np.float32),
        y_val=np.ascontiguousarray(y_val, dtype=np.int64),
        x_test=np.ascontiguousarray(x_test, dtype=np.float32),
        y_test=np.ascontiguousarray(y_test, dtype=np.int64),
        n_features=784,
        n_classes=10,
        name="fashion-mnist",
    )


def load_spirals(
    n_per_class: int = 1_500,
    n_classes: int = 3,
    noise: float = 0.20,
    seed: int = 0,
) -> Dataset:
    """Interleaved spirals -- a fast, dependency-free smoke-test dataset.

    Not used for any reported result; it exists so the training loop and the
    pruning machinery can be exercised in a second without a network round-trip.
    """
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(n_classes):
        t = np.sqrt(rng.uniform(0.02, 1.0, n_per_class)) * 3.0 * np.pi
        theta = t + c * (2.0 * np.pi / n_classes) + rng.normal(0, noise, n_per_class)
        xs.append(np.stack([t * np.cos(theta), t * np.sin(theta)], axis=1))
        ys.append(np.full(n_per_class, c))
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)

    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]
    n = len(x)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)

    x_train, y_train = x[:n_tr], y[:n_tr]
    x_val, y_val = x[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va]
    x_test, y_test = x[n_tr + n_va:], y[n_tr + n_va:]

    mu, sigma = x_train.mean(axis=0), x_train.std(axis=0)
    x_train = (x_train - mu) / sigma
    x_val = (x_val - mu) / sigma
    x_test = (x_test - mu) / sigma

    return Dataset(
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
        n_features=2, n_classes=n_classes, name="spirals",
    )


# ------------------------------------------------------------------ batching


class Batcher:
    """Deterministic mini-batch iterator.

    Owns its own `Generator`, seeded per-epoch as ``seed + epoch``, so the batch
    order is a pure function of (seed, epoch).  That matters for the Part 4
    sweep: two runs that differ only in pruning criterion must see *identical*
    data in identical order, otherwise the accuracy difference between them is
    partly a difference in data ordering and the comparison is worthless.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int, seed: int = 0,
                 drop_last: bool = False):
        if len(x) != len(y):
            raise ValueError(f"{len(x)} inputs but {len(y)} labels")
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self.x)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def epoch(self, epoch_index: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed + epoch_index)
        order = rng.permutation(len(self.x))
        limit = len(order) - (len(order) % self.batch_size) if self.drop_last else len(order)
        for start in range(0, limit, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.x[idx], self.y[idx]
