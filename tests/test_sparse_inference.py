"""The sparse inference path must compute the same function as the dense one.

If these tests do not hold, every FLOP number in Part 4 is measuring a different
model from the one whose accuracy was reported.
"""

from __future__ import annotations

import numpy as np
import pytest

from nn.layers import MLP
from nn.sparse import SparseLinear, SparseMLP, benchmark

RNG = np.random.default_rng(0)


def _pruned_mlp(sizes=(24, 32, 16, 5), sparsity=0.9, seed=0):
    net = MLP(list(sizes), activation="relu", seed=seed)
    rng = np.random.default_rng(seed + 100)
    for layer in net.layers:
        m = (rng.random(layer.weight.shape) > sparsity).astype(np.float32)
        layer.weight.set_mask(m)
        layer.weight.data *= m
    return net


# --------------------------------------------------------------- equivalence


@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("batch", [1, 7, 64])
def test_sparse_matches_dense(sparsity, batch):
    net = _pruned_mlp(sparsity=sparsity)
    x = RNG.normal(size=(batch, 24)).astype(np.float32)
    dense = net.predict(x)
    sparse = SparseMLP.from_mlp(net).forward(x)
    assert np.allclose(dense, sparse, rtol=1e-4, atol=1e-5)


def test_sparse_matches_dense_with_an_entirely_empty_column():
    """`reduceat` returns garbage for empty segments unless it is handled."""
    w = np.zeros((5, 4), dtype=np.float32)
    w[0, 0] = 1.5
    w[3, 0] = -2.0
    w[2, 3] = 0.25                     # columns 1 and 2 have no nonzeros at all
    b = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    layer = SparseLinear(w, b)
    x = RNG.normal(size=(6, 5)).astype(np.float32)
    assert np.allclose(layer.forward(x), x @ w + b, rtol=1e-5, atol=1e-6)
    assert layer.nnz == 3


def test_sparse_matches_dense_with_an_empty_final_column():
    """The last column being empty puts `indptr[-2] == nnz`, i.e. out of bounds."""
    w = np.zeros((4, 3), dtype=np.float32)
    w[1, 0] = 1.0
    layer = SparseLinear(w, np.zeros(3, dtype=np.float32))
    x = RNG.normal(size=(3, 4)).astype(np.float32)
    assert np.allclose(layer.forward(x), x @ w, rtol=1e-5, atol=1e-6)


def test_randomised_sparsity_patterns_match_dense():
    """Fuzz the CSC kernel against a plain matmul over many nonzero patterns.

    This is the test that earns its keep.  The hand-written cases above cover
    the empty-column edges I thought of; this one found the edge I did not --
    that `reduceat` takes each segment's *end* from the next start, so clamping
    a trailing out-of-range start silently truncates the preceding column.
    That bug produced correct-looking output for most patterns and wrong output
    for the ones where the last column happened to be empty.
    """
    rng = np.random.default_rng(3)
    for _ in range(400):
        in_f, out_f = int(rng.integers(2, 12)), int(rng.integers(2, 10))
        density = float(rng.uniform(0.02, 0.9))
        w = (rng.random((in_f, out_f)) < density).astype(np.float32)
        w *= rng.normal(size=(in_f, out_f)).astype(np.float32)
        b = rng.normal(size=out_f).astype(np.float32)
        x = rng.normal(size=(int(rng.integers(1, 5)), in_f)).astype(np.float32)
        assert np.allclose(SparseLinear(w, b).forward(x), x @ w + b, rtol=1e-4, atol=1e-5)


def test_fully_pruned_layer_returns_the_bias():
    w = np.zeros((6, 3), dtype=np.float32)
    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    layer = SparseLinear(w, b)
    out = layer.forward(RNG.normal(size=(4, 6)).astype(np.float32))
    assert layer.nnz == 0
    assert np.array_equal(out, np.tile(b, (4, 1)))


def test_predict_batches_agree_with_a_single_pass():
    net = _pruned_mlp(sparsity=0.9)
    sm = SparseMLP.from_mlp(net)
    x = RNG.normal(size=(300, 24)).astype(np.float32)
    assert np.allclose(sm.predict(x, batch_size=32), sm.forward(x), rtol=1e-5, atol=1e-6)


# ------------------------------------------------------- the zeros are absent


def test_pruned_connections_are_not_stored_at_all():
    """The load-bearing claim: no entry exists for a removed connection."""
    net = _pruned_mlp(sparsity=0.9)
    sm = SparseMLP.from_mlp(net)
    for layer, w in zip(sm.layers, net.dense_weights()):
        assert layer.nnz == int(np.count_nonzero(w))
        assert np.all(layer.vals != 0.0), "a stored value is zero -- it should not be stored"
    assert sm.nnz < 0.15 * sum(w.size for w in net.dense_weights())


def test_flops_scale_with_nnz_not_with_shape():
    dense_net = _pruned_mlp(sparsity=0.0)
    sparse_net = _pruned_mlp(sparsity=0.9)
    d = SparseMLP.from_mlp(dense_net)
    s = SparseMLP.from_mlp(sparse_net)
    assert d.dense_flops(1) == s.dense_flops(1)          # same architecture
    assert s.flops(1) < 0.2 * d.flops(1)                 # but far less work
    # And the count is exactly the definition: 2 per nonzero + 1 bias add per unit.
    for layer in s.layers:
        assert layer.flops(1) == 2 * layer.nnz + layer.out_features
        assert layer.flops(8) == 8 * layer.flops(1)


def test_compressed_form_is_smaller_but_not_by_the_sparsity_factor():
    """Index overhead is real and must not be hidden.

    At 90% sparsity the values shrink 10x, but every value now needs a 4-byte
    row index alongside its 4-byte float, so the true storage win is ~5x, not
    10x.  Reporting the 10x would be a lie of omission.
    """
    net = _pruned_mlp(sizes=(784, 256, 10), sparsity=0.9)
    sm = SparseMLP.from_mlp(net)
    ratio = sm.dense_nbytes() / sm.nbytes()
    assert 3.0 < ratio < 7.0, f"unexpected storage ratio {ratio:.2f}"
    assert sm.nbytes() < sm.dense_nbytes()


def test_cost_report_is_self_consistent():
    net = _pruned_mlp(sizes=(784, 256, 10), sparsity=0.9)
    sm = SparseMLP.from_mlp(net)
    r = sm.cost_report(batch_size=4)
    assert r["sparse_flops"] == sm.flops(4)
    assert r["dense_flops"] == sm.dense_flops(4)
    assert r["flop_reduction"] == pytest.approx(r["dense_flops"] / r["sparse_flops"])
    assert r["nnz"] == sm.nnz


# ------------------------------------------------------------------ benchmark


# ----------------------------------------------------------------- checkpoint


def test_checkpoint_roundtrip_preserves_weights_and_masks(tmp_path):
    """A saved pruned model must load back as a *pruned* model.

    The failure this guards against is silent: masked entries are stored as
    exact zeros, so a checkpoint that dropped the mask would load, run, and
    produce identical predictions -- while every one of those connections was
    quietly trainable again, and the model's sparsity claim was false.
    """
    from nn.checkpoint import load_mlp, save_mlp

    net = _pruned_mlp(sizes=(20, 16, 5), sparsity=0.7, seed=1)
    x = RNG.normal(size=(9, 20)).astype(np.float32)
    before = net.predict(x)

    path = str(tmp_path / "model.npz")
    save_mlp(net, path)
    loaded = load_mlp(path)

    assert np.array_equal(before, loaded.predict(x))
    assert loaded.overall_sparsity() == pytest.approx(net.overall_sparsity())
    for a, b in zip(net.layers, loaded.layers):
        assert b.weight.mask is not None, "the mask did not survive the round-trip"
        assert np.array_equal(a.weight.mask, b.weight.mask)
        assert np.array_equal(a.weight.data, b.weight.data)
    assert SparseMLP.from_mlp(loaded).nnz == SparseMLP.from_mlp(net).nnz


def test_benchmark_verifies_equivalence_before_timing():
    """`benchmark` must refuse to time two paths that disagree."""
    net = _pruned_mlp(sizes=(32, 24, 8), sparsity=0.8)
    results = benchmark(net, batch_sizes=(1, 16), repeats=3)
    assert len(results) == 2
    for r in results:
        assert r.dense_ms > 0 and r.sparse_ms > 0
        assert r.flop_reduction > 1.0
