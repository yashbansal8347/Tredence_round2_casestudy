"""A genuinely sparse forward path, plus honest cost accounting.

The claim "my model is 10x smaller" is worthless unless something actually does
less work.  A dense matmul against a matrix full of zeros does exactly as many
multiplies as it did before pruning; it is not a speedup, it is a speedup-shaped
hole.  So this module stores the pruned weights in a compressed format that has
no entry for a removed connection, and computes with that.

Format
------
CSC (compressed sparse column) over the weight matrix ``W`` of shape
``(in_features, out_features)``.  Columns are output units.  For output ``j``:

    y[:, j] = sum_{i in nz(j)} x[:, i] * v[i, j]

so the nonzeros of column ``j`` live in ``rows[indptr[j] : indptr[j+1]]`` with
values in ``vals[...]``.  Column-major is the right choice here because the
output is what gets summed over, which makes the whole layer expressible as one
segmented reduction.

Why the kernel is written as `add.reduceat`
-------------------------------------------
The obvious NumPy implementations are both bad.  A Python loop over output
columns pays interpreter overhead per column.  ``np.add.at`` on a scattered
index is notoriously slow (it takes an unbuffered path).  ``add.reduceat`` over
the CSC ``indptr`` does the entire layer as a single vectorised segmented sum:

    prod = x[:, rows] * vals        # (N, nnz)  -- exactly nnz multiplies
    y    = add.reduceat(prod, indptr[:-1], axis=1)

Every multiply in that expression involves a stored nonzero.  There is no
multiplication by a zero anywhere, which is the property being claimed.

What this costs, honestly
-------------------------
The intermediate ``prod`` is (N, nnz), so this trades memory traffic for
arithmetic: it materialises one value per nonzero per batch row instead of
keeping partial sums in registers the way a real SpMM kernel would.  Against
BLAS -- which is blocked, vectorised and multi-threaded -- that is a real
handicap, and at large batch sizes the dense path can still win on wall-clock
despite doing 10x more arithmetic.  `benchmark` reports both, and the README
reports the loss as well as the win.  FLOPs and active-parameter counts are
hardware-independent and are the honest headline; wall-clock is reported for the
regime where it is favourable (batch-1 latency serving) and against the regime
where it is not.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.tensor import Tensor

from .layers import ACTIVATIONS, MLP


# --------------------------------------------------------------------- layer


class SparseLinear:
    """One CSC-compressed affine layer.  Inference only -- no autodiff here."""

    __slots__ = ("indptr", "rows", "vals", "bias", "in_features", "out_features",
                 "nnz", "_empty_cols", "_starts", "_needs_pad")

    def __init__(self, weight: np.ndarray, bias: Optional[np.ndarray] = None,
                 dtype=np.float32):
        if weight.ndim != 2:
            raise ValueError(f"expected a 2-D weight, got shape {weight.shape}")
        self.in_features, self.out_features = weight.shape

        nz_rows, nz_cols = np.nonzero(weight)
        # Sort by column so that each column's nonzeros are contiguous.
        order = np.argsort(nz_cols, kind="stable")
        nz_rows, nz_cols = nz_rows[order], nz_cols[order]

        self.rows = nz_rows.astype(np.int32)
        self.vals = weight[nz_rows, nz_cols].astype(dtype)
        self.nnz = int(self.rows.size)
        # indptr[j] = index of the first nonzero of column j.
        counts = np.bincount(nz_cols, minlength=self.out_features)
        self.indptr = np.zeros(self.out_features + 1, dtype=np.int32)
        np.cumsum(counts, out=self.indptr[1:])

        self.bias = (np.zeros(self.out_features, dtype=dtype) if bias is None
                     else bias.astype(dtype, copy=True))

        # `reduceat` quirks, precomputed once.  Both of these are sharp edges
        # that produce *silently wrong* numbers rather than an error:
        #
        #  - Segment k runs from starts[k] to starts[k+1] -- the end of a
        #    segment is the *next* start, not indptr[k+1].  So `starts` must be
        #    indptr[:-1] verbatim.  Clamping it (the obvious fix for the next
        #    problem) corrupts the preceding column: with indptr [.. 8, 10, 10]
        #    a clamped final start of 9 makes column 4 sum a[8:9] and drop a[9].
        #
        #  - A start index equal to nnz is out of bounds, which happens whenever
        #    the last column is empty.  Handled by padding `prod` with one zero
        #    column at forward time, so index nnz is valid and reads as 0.
        #
        #  - A segment with start == end returns the element at `start` instead
        #    of 0, so empty columns are overwritten with 0 afterwards.
        self._empty_cols = counts == 0
        self._starts = self.indptr[:-1].astype(np.intp)
        self._needs_pad = bool(self.nnz > 0 and self._starts.max(initial=0) >= self.nnz)

    # ------------------------------------------------------------------ forward

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
        if self.nnz == 0:
            return np.broadcast_to(self.bias, (x.shape[0], self.out_features)).copy()

        # Gather the input features each nonzero needs, multiply by the stored
        # values -- exactly `nnz` multiplies per batch row -- and segment-sum.
        prod = x[:, self.rows] * self.vals
        if self._needs_pad:
            # Only when a trailing column is empty; one extra zero column makes
            # the out-of-range start index valid and read as 0.
            padded = np.zeros((prod.shape[0], self.nnz + 1), dtype=prod.dtype)
            padded[:, :self.nnz] = prod
            prod = padded
        y = np.add.reduceat(prod, self._starts, axis=1)
        if self._empty_cols.any():
            y[:, self._empty_cols] = 0.0
        y += self.bias
        return y

    __call__ = forward

    # -------------------------------------------------------------- accounting

    def flops(self, batch_size: int = 1) -> int:
        """Multiply-accumulates + bias adds, counted as individual operations.

        One FMA is counted as 2 FLOPs, which is the usual convention and the one
        that makes the dense comparison apples-to-apples.
        """
        return batch_size * (2 * self.nnz + self.out_features)

    def dense_flops(self, batch_size: int = 1) -> int:
        return batch_size * (2 * self.in_features * self.out_features + self.out_features)

    def nbytes(self) -> int:
        """Storage for the compressed layer: values + row indices + indptr + bias."""
        return int(self.vals.nbytes + self.rows.nbytes + self.indptr.nbytes + self.bias.nbytes)

    def dense_nbytes(self) -> int:
        return int(self.in_features * self.out_features * self.vals.itemsize + self.bias.nbytes)


# ----------------------------------------------------------------------- net


class SparseMLP:
    """A pruned `MLP` re-expressed in CSC form, for inference."""

    def __init__(self, layers: Sequence[SparseLinear], activation: str = "relu"):
        self.layers = list(layers)
        self.activation_name = activation
        self._act = ACTIVATIONS[activation]

    @classmethod
    def from_mlp(cls, model: MLP, dtype=np.float32) -> "SparseMLP":
        """Compress a trained model.  Masked entries are *dropped*, not stored.

        `model.dense_weights()` already returns ``W * mask``, so the removed
        connections are exact zeros and `np.nonzero` simply does not see them.
        A weight that happens to have decayed to exactly 0.0 without being
        pruned is also dropped, which is correct -- it contributes nothing.
        """
        layers = [
            SparseLinear(w, b, dtype=dtype)
            for w, b in zip(model.dense_weights(), model.biases())
        ]
        return cls(layers, activation=model.activation_name)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.ascontiguousarray(x, dtype=self.layers[0].vals.dtype)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            h = layer.forward(h)
            if i < last:
                # ReLU is inlined because it is the common case and np.maximum
                # avoids allocating a graph node; everything else reuses the
                # engine's own implementation on a throwaway Tensor, so the
                # sparse path cannot drift from the trained model's activation.
                h = (np.maximum(h, 0.0) if self.activation_name == "relu"
                     else self._act(Tensor(h)).data)
        return h

    __call__ = forward

    def predict(self, x: np.ndarray, batch_size: Optional[int] = None,
                max_intermediate: int = 4_000_000) -> np.ndarray:
        """Batched inference with a memory-bounded batch size.

        The `(N, nnz)` intermediate is the cost of expressing the layer as one
        segmented reduction, and it grows with the batch.  Left unchecked on a
        barely-pruned model (nnz ~ 2e5) a 1024-row batch would allocate ~800 MB
        per layer, which is how the 0%-sparsity control run first announced
        itself -- as a training loop that appeared to be 40x too slow.  The
        batch is therefore sized from the widest layer so the intermediate stays
        under `max_intermediate` elements.
        """
        if batch_size is None:
            widest = max((l.nnz for l in self.layers), default=1)
            batch_size = int(np.clip(max_intermediate // max(widest, 1), 1, 4096))
        out = []
        for start in range(0, len(x), batch_size):
            out.append(self.forward(x[start:start + batch_size]))
        return np.concatenate(out) if out else np.zeros((0, self.layers[-1].out_features))

    # -------------------------------------------------------------- accounting

    @property
    def nnz(self) -> int:
        return int(sum(l.nnz for l in self.layers))

    def flops(self, batch_size: int = 1) -> int:
        return int(sum(l.flops(batch_size) for l in self.layers))

    def dense_flops(self, batch_size: int = 1) -> int:
        return int(sum(l.dense_flops(batch_size) for l in self.layers))

    def nbytes(self) -> int:
        return int(sum(l.nbytes() for l in self.layers))

    def dense_nbytes(self) -> int:
        return int(sum(l.dense_nbytes() for l in self.layers))

    def cost_report(self, batch_size: int = 1) -> Dict[str, float]:
        sf, df = self.flops(batch_size), self.dense_flops(batch_size)
        sb, db = self.nbytes(), self.dense_nbytes()
        return {
            "batch_size": batch_size,
            "nnz": self.nnz,
            "sparse_flops": sf,
            "dense_flops": df,
            "flop_reduction": df / sf if sf else float("inf"),
            "sparse_bytes": sb,
            "dense_bytes": db,
            "byte_reduction": db / sb if sb else float("inf"),
        }


# ----------------------------------------------------------------- benchmark


@dataclass
class BenchResult:
    batch_size: int
    dense_ms: float
    sparse_ms: float
    sparse_flops: int
    dense_flops: int
    nnz: int
    n_dense_params: int

    @property
    def speedup(self) -> float:
        return self.dense_ms / self.sparse_ms if self.sparse_ms else float("inf")

    @property
    def flop_reduction(self) -> float:
        return self.dense_flops / self.sparse_flops if self.sparse_flops else float("inf")


def _time(fn, x, repeats: int, warmup: int = 5) -> float:
    """Best-of-`repeats` wall-clock in ms.

    The minimum, not the mean: the quantity of interest is the cost of the work
    itself, and everything that makes a sample slower (scheduler preemption, a
    cache eviction from another process) is additive noise.  On a laptop the
    mean mostly measures what else was running.
    """
    for _ in range(warmup):
        fn(x)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def benchmark(
    model: MLP,
    batch_sizes: Sequence[int] = (1, 8, 64, 512),
    repeats: int = 50,
    seed: int = 0,
) -> List[BenchResult]:
    """Time the dense masked path against the CSC path at several batch sizes."""
    sparse = SparseMLP.from_mlp(model)
    weights = [np.ascontiguousarray(w, dtype=np.float32) for w in model.dense_weights()]
    biases = [np.ascontiguousarray(b, dtype=np.float32) for b in model.biases()]
    n_dense = int(sum(w.size for w in weights))

    def dense_forward(x):
        h = x
        for i, (w, b) in enumerate(zip(weights, biases)):
            h = h @ w + b
            if i < len(weights) - 1:
                h = np.maximum(h, 0.0)
        return h

    rng = np.random.default_rng(seed)
    results = []
    for bs in batch_sizes:
        x = rng.normal(size=(bs, model.sizes[0])).astype(np.float32)
        # Correctness first: a timing comparison between two things that compute
        # different functions is meaningless.
        d, s = dense_forward(x), sparse.forward(x)
        if not np.allclose(d, s, rtol=1e-4, atol=1e-4):
            raise AssertionError(
                f"sparse path disagrees with dense at batch {bs}: "
                f"max|diff| = {np.abs(d - s).max():.3e}"
            )
        results.append(BenchResult(
            batch_size=bs,
            dense_ms=_time(dense_forward, x, repeats),
            sparse_ms=_time(sparse.forward, x, repeats),
            sparse_flops=sparse.flops(bs),
            dense_flops=sparse.dense_flops(bs),
            nnz=sparse.nnz,
            n_dense_params=n_dense,
        ))
    return results
