# sparse-mlp

A reverse-mode autodiff engine, an MLP, and a self-pruning training loop — all
written from scratch on NumPy. The network removes its own least-useful
connections during training under a hard compute budget, and the result is
verified to be genuinely sparse rather than merely full of zeros.

**Headline result.** On Fashion-MNIST, a 784-256-128-10 MLP pruned to **90.0%
sparsity** during training scores **89.21%** test accuracy against a **89.78%**
dense baseline — **0.57 points** for **9.93× fewer inference FLOPs** and 4.93×
smaller weights. The sparse forward path agrees with the dense one on **100% of
all 10,000 test predictions**.

**The result the evidence actually supports** is a trend, and it is the reason
to prefer a saliency criterion over magnitude at all. Averaged over 5 seeds,
Fisher/OBD saliency beats magnitude pruning by +0.04 pp at 50% sparsity, +0.26 pp
at 90% (not statistically resolved), **+0.64 pp at 95%** (p = 0.008) and
**+2.94 pp at 98%** (p = 0.015). Curvature information is worth nothing when the
budget is loose and a great deal when it is tight. Full numbers, intervals and
the places the difference *fails* to resolve are in
[Part 4](#part-4--the-evidence).

---

## What is and is not hand-written

Everything load-bearing is hand-written: the tensor type, the computation graph,
every forward and backward rule, gradient checking, the layers, Adam and SGD,
the importance criteria, the pruning schedule, the mask machinery, the training
loop, the sparse CSC inference kernel, and the statistics (including the
Student-*t* distribution, via a continued-fraction incomplete beta — there is no
SciPy dependency).

**scikit-learn is used for exactly one thing: downloading Fashion-MNIST**
(`fetch_openml`, in [data/datasets.py](data/datasets.py)). No sklearn model,
transform, metric, optimizer, or gradient is used anywhere in this repository.
The split, normalisation, shuffling and batching are all written here, because
those are the parts that can leak test information if done carelessly. NumPy and
Matplotlib are used as permitted.

---

## Install and run

Requires Python 3.10+.

```bash
# with uv (recommended)
uv venv && uv pip install -r requirements.txt

# or with pip
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then run any command below with the environment active. The commands are written
as `python -m ...` and must be run from the repository root, which is what puts
`engine/`, `nn/`, `prune/` and `train/` on the import path.

The first run downloads Fashion-MNIST (~30 MB) and caches it under
`data/cache/`; every later run is offline.

| Goal | Command |
|---|---|
| **Gradient-check tests** (Part 1) | `python -m pytest tests/ -q` |
| **Part 2** — dense training | `python -m train.train_dense` |
| **Part 3** — self-pruning to 90% | `python -m train.train_sparse --target-sparsity 0.90` |
| **Part 4** — Pareto sweep | `python -m train.sweep --ablation` |
| **Part 4** — measured inference cost | `python -m train.benchmark_cost` |
| Figures from committed results | `python -m train.plots` |
| Regenerate the README's result tables | `python -m train.report` |

Every seed is fixed; `python -m train.train_dense` reproduces 89.78% exactly.
The full sweep is 80 runs and takes roughly 100 minutes on a laptop CPU;
`python -m train.sweep --quick` is a 6-run smoke test.

---

## Part 1 — the autodiff engine

[engine/tensor.py](engine/tensor.py), [engine/functional.py](engine/functional.py)

A `Tensor` wraps an `ndarray`, records its parents, and carries a closure that
pushes gradients to them. `backward()` walks the graph in reverse topological
order, accumulating with `+=` so a tensor consumed twice receives the sum of
both paths.

Ops: `+ - * / @`, `**`, `exp`, `log`, `sum`, `mean`, `reshape`, `transpose`,
ReLU, tanh, sigmoid, GELU, softmax, and a fused numerically-stable
softmax-cross-entropy.

Three things worth pointing at:

- **Broadcasting is undone explicitly.** `(N, D) + (D,)` requires the gradient
  reaching the `(D,)` operand to be summed over the broadcast axes. `_unbroadcast`
  is the single place this happens and every binary op routes through it
  ([tests/test_broadcast.py](tests/test_broadcast.py)).
- **The topological sort is iterative**, so a 2000-op chain cannot blow Python's
  stack (`test_deep_chain_does_not_recurse`).
- **The loss is fused, not composed.** `softmax_cross_entropy` subtracts the row
  max before exponentiating and uses the closed-form adjoint
  `(softmax(z) − onehot)/N`, which never forms `1/p`. It survives logits of
  ±1000, where the naive composition returns NaN.

**Gradient checking.** Every op is checked against central differences at 1e-6
relative tolerance in float64 ([tests/test_ops_gradcheck.py](tests/test_ops_gradcheck.py)).
The softmax-CE gradient is additionally pinned to its closed form at 1e-15
absolute, because finite differences bottom out around 1e-9 and cannot rule out
a subtle scaling error on small entries.

### The correctness requirement: masked weights

[tests/test_masked_weights.py](tests/test_masked_weights.py) — 18 tests.

The engine keeps **two different gradients**, and the separation is the whole
trick. With `W_eff = W ⊙ m`:

| quantity | masked entry | who consumes it |
|---|---|---|
| `param.grad` = ∂L/∂W | **exactly 0** | the optimizer |
| `param.dense_grad` = ∂L/∂W_eff | generally non-zero | the pruner (regrowth) |

The zero is not a convention — it is the true derivative, and the ordinary
finite-difference checker confirms it with no special-casing, because perturbing
a masked weight genuinely cannot change the loss. The counterfactual is
well-defined because `W_eff` is an ordinary variable that merely happens to be
pinned at 0, and it answers "what gradient would this connection get if it were
alive?" — the only reason regrowth is possible.

**The subtle part: a zero gradient does not freeze a weight.** Under Adam with
`g = 0` forever, `m` and `v` decay at *different* rates (0.9 vs 0.999), so the
update `m/√v` decays as `(0.9/√0.999)^k = 0.9005^k` — not to zero, and not
quickly. Summing the geometric series predicts a post-pruning drift of about
`10·lr·m₀/√v₀`. Measured:

| optimizer | drift of a "pruned" weight, lr = 0.01 |
|---|---|
| naive Adam | **0.090** (9× the learning rate) |
| naive SGD + momentum | **0.88** |
| mask-aware (this repo) | **exactly 0.0** |

So [nn/optim.py](nn/optim.py) enforces three invariants — no update where the
mask is 0, no optimizer state where the mask is 0, and masked weights are
exactly 0 — and keeps a deliberately-naive code path so the test suite can
*measure* the bug rather than assert it away.

**A revived connection is treated as a fresh parameter.** That requires a
**per-element step counter**: with a single global `t`, a revived connection's
bias correction `1 − β₁^t ≈ 1` makes its first step ~30× too small, so the
connection you just decided was important is the one that learns slowest.
`test_revived_connection_gets_a_full_size_first_step` pins the revived step to
the fresh-parameter step at 1e-9 relative.

---

## Part 2 — dense training

`python -m train.train_dense` → **89.78%** test accuracy, 20 epochs, 66 seconds.

784-256-128-10, ReLU, Adam (hand-written, decoupled weight decay), batch 128,
cosine LR decay with 200-step warm-up. Raw per-epoch numbers in
`results/part2_dense.json`.

![Learning curves](results/learning_curves.png)

**Initialisation.** `W ~ N(0, gain/fan_in)`. A pre-activation
`z_j = Σᵢ xᵢ W_ij` sums `fan_in` independent terms, so
`Var[z] = fan_in · Var[W] · Var[x]`; choosing `Var[W] = gain/fan_in` gives
`Var[z] = gain · Var[x]`. With `gain = 2` for ReLU (He et al.) this exactly
cancels the halving of variance the rectifier causes, so activation scale
neither explodes nor collapses with depth. tanh/sigmoid get unit gain (Glorot),
keeping pre-activations in the near-linear region where the derivative has not
vanished. Biases start at zero — they carry no fan-in argument and a non-zero
start is a gratuitous asymmetry.

Training is NaN-free throughout; `test_dense_training_learns_and_stays_finite`
asserts finiteness on every epoch, and the stability of the fused loss is tested
directly at ±1000 logits.

---

## Part 3 — the network prunes itself

`python -m train.train_sparse --target-sparsity 0.90`

| | dense | pruned to 90% |
|---|---|---|
| test accuracy | 89.78% | **89.21%** (−0.57 pp) |
| active weights | 235,146 | **23,869** |
| stored nonzeros | 234,496 | **23,475** |
| FLOPs / example | 469,898 | **47,344** (9.93× fewer) |
| weight bytes | 940,584 | **190,964** (4.93× smaller) |

**Importance criterion — Fisher/OBD saliency.** Full derivation in
[DESIGN.md](DESIGN.md). In brief: removing connection *i* is the displacement
`δw = −wᵢeᵢ`, so `ΔLᵢ = −gᵢwᵢ + ½Hᵢᵢwᵢ² + O(w³)`. The first-order term vanishes
at a stationary point and is pure mini-batch noise there, so keep the second
(Optimal Brain Damage). The Hessian is out of reach, but our loss is a negative
log-likelihood, and for an NLL the Fisher matrix equals the expected Hessian, so
`Hᵢᵢ ≈ E[gᵢ²]` — which backprop already computes. Hence

> **sᵢ = ½ · E[gᵢ²] · wᵢ²**

Magnitude pruning is *this same expression* with the extra assumption
`Hᵢᵢ = const` — i.e. it assumes every parameter sits in an equally sharp
direction of the loss, which is exactly the thing that is not true.

Because the saliency is an estimated loss change measured in nats, it is
**comparable across layers**, so ranking is global and the network picks its own
per-layer sparsity. It picked:

| layer | shape | sparsity chosen |
|---|---|---|
| `layers.0.weight` | (784, 256) | 91.0% |
| `layers.1.weight` | (256, 128) | 85.4% |
| `layers.2.weight` | (128, 10) | **44.5%** |

Nothing told it to protect the output layer; it did so because removing those
connections has a large estimated `ΔL`. Magnitude cannot make this decision at
all — `|w|` is in units of weight, and the layers are initialised at different
scales (0.05 vs 0.125), so a global `|w|` ranking would strip the widest layer
first for reasons unrelated to importance. The pruner therefore gives magnitude
a per-layer budget, which is the setting the baseline performs best in.

**Schedule.** Cubic ramp (Zhu & Gupta), `s(t) = s_f(1 − (1−u)³)`, over steps
15%→75% of training. `ds/du = 3s_f(1−u)²` is maximal at the start and zero at
the end, which matches the problem: the first weights removed are inert and cost
nothing, the last few percent come from a load-bearing pool and need recovery
steps in between. The ramp deliberately **ends before training does**, leaving a
fine-tuning tail against a frozen mask.

**Regrowth** (RigL-style, on by default at 0.2): at each of the 52 pruning
events, the lowest-saliency live connections are dropped and an equal number of
dead ones with the largest `|∂L/∂W_eff|` are revived, so the budget is exactly
conserved. Growth uses the *first-order* signal, not saliency — at `w = 0` the
second-order term is identically zero for every candidate and would rank
nothing. A revived connection enters at exactly `w = 0`, so it perturbs the
function not at all on the step it appears; the regrowth fraction is annealed to
zero on a cosine so the topology freezes with time left to converge into it.

**Regrowth does not measurably help at this scale, and the ablation says so.**
89.28 ±0.13 with it versus **89.27 ±0.18** without, over 5 seeds — a 0.01 pp
difference against a 0.15 pp spread, which is nothing. The mechanism is
implemented and tested (connections genuinely die and come back, with clean
optimizer state), and it is the right machinery to have; but on a 3-layer MLP at
90% sparsity, gradual pruning plus a fine-tuning tail already finds a good
topology, and there is nothing left for reallocation to recover. I would expect
it to matter at higher sparsity or on a network deep enough for early layers to
mis-allocate their budget — that is a hypothesis this sweep does not test, not a
result it supports.

---

## Part 4 — the evidence

### A real cost measurement, including where it does not pay off

[nn/sparse.py](nn/sparse.py) stores the pruned model in CSC and computes with
it: `prod = x[:, rows] * vals` then a segmented `np.add.reduceat`. Exactly
`nnz` multiplies per row — **there is no multiplication by zero anywhere**, and
removed connections have no entry in the data structure at all. It is verified
against the dense path on 100% of the test set and fuzz-tested over 400 random
sparsity patterns.

Reproduce all of this with `python -m train.benchmark_cost`; raw output is in
`results/cost_benchmark.json`. But wall-clock is where honesty is required:

| batch | dense | CSC sparse | speedup | FLOP reduction |
|---|---|---|---|---|
| 1 | 0.066 ms | 0.213 ms | **0.31×** | 9.93× |
| 8 | 0.299 ms | 2.02 ms | **0.15×** | 9.93× |
| 64 | 0.756 ms | 13.2 ms | **0.06×** | 9.93× |
| 512 | 3.68 ms | 247 ms | **0.01×** | 9.93× |

**At 90% sparsity the sparse path is slower, and I am not going to report the
FLOP number as if it were a speedup.** The reason is measurable
(`python -m train.profile_engine`): gathering the 19,889 scattered float32s of
layer 0 costs **0.126 ms**, while the *entire* dense GEMV over its 200,704
contiguous values costs **0.039 ms**. The gather alone is 3.2× the cost of the
whole dense matmul while touching 10× fewer values. At these matrix sizes the
dense matmul is not FLOP-bound at all — the weight matrix is contiguous,
cache-resident and handled by BLAS — so trading 10× the arithmetic for random
access is a bad trade.

Sweeping sparsity locates the crossover at **99%**:

| sparsity | speedup @ batch 1 | speedup @ batch 32 |
|---|---|---|
| 90% | 0.32× | 0.12× |
| 95% | 0.45× | 0.24× |
| 98% | 0.55× | 0.72× |
| **99%** | 0.61× | **1.10×** |
| 99.5% | 0.71× | **1.56×** |

Two things that fall out of this and are worth stating. Sparse wins earlier at
larger batch, because the weight gather is amortised across the batch — which is
an argument for request batching in serving, not against sparsity. And batch-1
never wins even at 99.5%, because at that size both paths are dominated by NumPy
per-call dispatch overhead (~0.05 ms floor) rather than by arithmetic.

So the defensible cost claims are the hardware-independent ones — **9.93× fewer
FLOPs** and **9.8× fewer active parameters**, both exact — plus **4.93× smaller
weights**, which is the number that actually matters for multi-tenant serving
(model residency, not matmul time). Note that 4.93× is not 10×: at 90% sparsity
each surviving float32 needs a 4-byte row index beside it, so index overhead
halves the storage win. A test pins that ratio so it cannot quietly become the
10× claim.

Making unstructured sparsity genuinely fast needs block/structured sparsity or a
compiled SpMM kernel, not a better NumPy expression — see
[DESIGN.md](DESIGN.md) §4.

### Sparsity–accuracy Pareto curve

![Sparsity-accuracy Pareto curve](results/pareto.png)

Raw numbers: `results/part4_sweep.csv` (per-run) and `results/part4_sweep.json`
(per-run plus aggregates and significance tests). 5 seeds per point; the band is
±1 sd.

<!--PARETO_TABLE-->
| target | criterion | achieved sparsity | test accuracy (%) | vs dense (pp) | FLOP reduction | active weights |
|---|---|---|---|---|---|---|
| 0% | — (dense) | 0.00% | **89.65 ± 0.08** | — | 1.00× | 235,146 |
| 50% | **Fisher (ours)** | 50.00% | 89.53 ± 0.21 | -0.12 | 2.00× | 117,770 |
| 50% | magnitude | 50.00% | 89.49 ± 0.14 | -0.16 | 2.00× | 117,770 |
| 75% | **Fisher (ours)** | 75.00% | 89.51 ± 0.13 | -0.14 | 3.99× | 59,082 |
| 75% | magnitude | 75.00% | 89.37 ± 0.16 | -0.28 | 3.99× | 59,082 |
| 90% | **Fisher (ours)** | 90.00% | 89.28 ± 0.13 | -0.37 | 9.93× | 23,869 |
| 90% | magnitude | 90.00% | 89.03 ± 0.17 | -0.62 | 9.93× | 23,869 |
| 95% | **Fisher (ours)** | 95.00% | 88.80 ± 0.09 | -0.85 | 19.69× | 12,132 |
| 95% | magnitude | 95.00% | 88.16 ± 0.31 | -1.49 | 19.69× | 12,131 |
| 98% | **Fisher (ours)** | 98.00% | 87.70 ± 0.20 | -1.95 | 48.03× | 5,089 |
| 98% | magnitude | 98.00% | 84.75 ± 1.51 | -4.90 | 48.03× | 5,089 |
<!--/PARETO_TABLE-->

### Baseline comparison, and whether the difference is real

Runs are **paired by seed**. For a given seed the Fisher run and the magnitude
run start from an identical initialisation and see an identical batch order —
the only difference is which connections were removed. Pairing cancels the
seed-to-seed variance, which is the dominant term, and is the difference between
a claim that resolves with 5 seeds and one that would need 50
(`test_pairing_is_what_makes_the_comparison_sensitive` demonstrates this
directly).

Both a paired *t*-test and an exact sign test are reported. The *t*-test assumes
the differences are roughly normal, which n=5 cannot verify; the sign test
assumes almost nothing. When they agree, the conclusion is safe. Note the sign
test's floor at n=5 is p=0.0625, so it can never reach p<0.05 — it is a
robustness check on the *t*-test, not a replacement.

**The headline finding is a trend, not a single number.** Fisher's advantage is
negligible at 50–75%, does not resolve at 90%, and becomes both large and
unambiguous at 95% and 98%. That is what the derivation predicts: at moderate
sparsity there is enough slack for the surviving weights to absorb a wrong
removal during the fine-tuning tail, so the criteria converge. Curvature
information only earns its keep once the budget is tight enough that a mistake
cannot be compensated for.

A second effect shows up in the spread rather than the mean, and it matters more
for shipping than the average does. At 98%, magnitude's standard deviation
across seeds is **±1.51 pp** against Fisher's **±0.20 pp** — magnitude is not
merely worse there, it is *erratic*. Its five seeds land at 82.36, 84.24, 85.46,
85.55, 86.15; Fisher's at 87.47, 87.60, 87.69, 87.72, 88.00 — a 3.79 pp spread
against 0.53 pp. A criterion whose outcome swings that much with the seed is one
you cannot put in a release pipeline, independent of where its mean sits.

<!--COMPARISON_TABLE-->
| sparsity | Fisher (%) | magnitude (%) | difference (pp) | 95% CI (pp) | p (paired t) | p (sign) | seeds won |
|---|---|---|---|---|---|---|---|
| 50% | 89.53 | 89.49 | **+0.04** | [-0.10, +0.17] | 0.4934 | 0.3750 | 4/5 |
| 75% | 89.51 | 89.37 | **+0.14** | [-0.11, +0.39] | 0.1919 | 1.0000 | 3/5 |
| 90% | 89.28 | 89.03 | **+0.26** | [-0.10, +0.62] | 0.1192 | 0.3750 | 4/5 |
| 95% | 88.80 | 88.16 | **+0.64** | [+0.28, +1.00] | 0.0077 | 0.0625 | 5/5 |
| 98% | 87.70 | 84.75 | **+2.94** | [+0.95, +4.94] | 0.0148 | 0.0625 | 5/5 |
<!--/COMPARISON_TABLE-->

### Ablation

![Criterion and schedule ablation at 90% sparsity](results/ablation_90.png)

<!--ABLATION_TABLE-->
| variant | test accuracy (%) | vs best |
|---|---|---|
| `fisher` — cubic schedule + regrowth (default) | 89.28 ± 0.13 | +0.00 pp |
| `fisher` — regrowth disabled | 89.27 ± 0.18 | -0.01 pp |
| `taylor` — cubic schedule + regrowth (default) | 89.20 ± 0.16 | -0.08 pp |
| `movement` — cubic schedule + regrowth (default) | 89.09 ± 0.09 | -0.19 pp |
| `fisher` — linear ramp instead of cubic | 89.04 ± 0.10 | -0.24 pp |
| `magnitude` — cubic schedule + regrowth (default) | 89.03 ± 0.17 | -0.26 pp |
| `fisher` — one-shot pruning instead of gradual | 88.39 ± 0.28 | -0.90 pp |
<!--/ABLATION_TABLE-->

### The falsifiable claim

<!--CLAIM-->
> **At 98% sparsity, Fisher/OBD saliency pruning retains 87.70% test accuracy versus 84.75% for magnitude pruning — a difference of +2.94 percentage points, averaged over 5 seeds (95% CI [+0.95, +4.94] pp, paired t-test p = 0.0148), with Fisher ahead on 5 of 5 seeds.**

The full paired picture, every sparsity level in the sweep:

- at 50%: +0.04 pp, 95% CI [-0.10, +0.17], p = 0.4934, 4/5 seeds — **not** resolved
- at 75%: +0.14 pp, 95% CI [-0.11, +0.39], p = 0.1919, 3/5 seeds — **not** resolved
- at 90%: +0.26 pp, 95% CI [-0.10, +0.62], p = 0.1192, 4/5 seeds — **not** resolved
- at 95%: +0.64 pp, 95% CI [+0.28, +1.00], p = 0.0077, 5/5 seeds — resolved
- at 98%: +2.94 pp, 95% CI [+0.95, +4.94], p = 0.0148, 5/5 seeds — resolved

**The effect is not uniform, and the places it fails to resolve are stated rather than dropped.** The advantage grows as the budget tightens, which is what the derivation predicts: at moderate sparsity there is enough slack that magnitude's mistakes are absorbed by the surviving weights during the fine-tuning tail, so the two criteria converge. Curvature information only pays once removing the wrong connection can no longer be compensated for.

Falsifiable as stated: re-run `python -m train.sweep --ablation` and the paired difference at 98% should again be positive with a 95% interval excluding zero. If it straddles zero, the claim is wrong. Backing numbers are committed in `results/part4_sweep.csv` (one row per run) and `results/part4_sweep.json` (aggregates, intervals and tests).
<!--/CLAIM-->

---

## Repository layout

```
engine/    Tensor, autodiff graph, ops, gradient checking
nn/        Module/Parameter, Linear, MLP, Adam, SGD, sparse CSC inference
prune/     importance criteria, sparsity schedules, the pruner
train/     training loop, Part 2/3/4 drivers, plots, statistics
data/      Fashion-MNIST loading (the only sklearn use), spirals, batching
tests/     gradient checks, masked-weight correctness, pruning, sparse, CLI
results/   committed plots, raw CSV/JSON, and run logs
```

## Tests

```
python -m pytest tests/ -q      # 220 tests
```

| file | what it covers |
|---|---|
| `test_ops_gradcheck.py` | every op vs central differences; stability at extremes |
| `test_broadcast.py` | broadcast adjoints, including `(N,D) + (D,)` |
| `test_masked_weights.py` | **the Part 1 correctness requirement** — masked forward, both gradients, optimizer drift, revival |
| `test_pruning.py` | exact budgets, honest masking, regrowth, each criterion |
| `test_sparse_inference.py` | CSC ≡ dense, fuzzed; FLOP and byte accounting |
| `test_training.py` | training, reproducibility, and the statistics |
| `test_cli.py` | every command in this README actually runs |

## References

LeCun, Denker & Solla, *Optimal Brain Damage* (1990) · Zhu & Gupta, *To prune,
or not to prune* (2017) · Evci et al., *Rigging the Lottery* (RigL, 2020) ·
Sanh et al., *Movement Pruning* (2020) · He et al. (2015) · Glorot & Bengio (2010)
