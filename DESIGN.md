# DESIGN

Four questions, answered in order. Everything here refers to code in this
repository; file references are clickable paths.

---

## 1. Derive the importance criterion, and explain why it approximates the loss change from removing a connection

### The quantity we actually want

Pruning connection *i* means forcing $w_i \to 0$. The exact thing we want to
rank by is the resulting increase in loss:

$$\Delta L_i \;=\; L(\mathbf{w} - w_i \mathbf{e}_i) - L(\mathbf{w})$$

Computing this exactly costs one forward pass per connection — 235k forward
passes per pruning event here, and we prune ~50 times. That is not affordable,
so we approximate. Taylor-expand $L$ about the current weights, with the
displacement $\delta \mathbf{w} = -w_i \mathbf{e}_i$:

$$\Delta L_i \;=\; \underbrace{-\,g_i w_i}_{\text{first order}} \;+\; \underbrace{\tfrac{1}{2} H_{ii} w_i^2}_{\text{second order}} \;+\; O(w_i^3)$$

where $g = \nabla_\mathbf{w} L$ and $H = \nabla^2_\mathbf{w} L$. Every criterion
in [prune/criteria.py](prune/criteria.py) is a different answer to "which of
these terms do I keep, and how do I estimate it?"

### Why the first-order term is not enough

Keeping only the linear term gives $\Delta L_i \approx -g_i w_i$, so importance
is $|g_i w_i|$. This is `TaylorCriterion`. It has a specific, fatal weakness at
exactly the moment we care about.

We prune a network that is *training*, i.e. one being driven toward a stationary
point. At a stationary point the full-batch gradient is zero **by definition**:
$g_i \to 0$ for every $i$, so the first-order term vanishes for every connection
simultaneously and the criterion ranks nothing. What it actually measures on a
mini-batch is $|w_i| \cdot |\hat g_i|$ where $\hat g_i$ is dominated by sampling
noise. Averaging does not rescue it, because $|\cdot|$ is applied *before* the
average — the noise accumulates instead of cancelling.

This is not a hypothetical objection: it is why `taylor` underperforms in the
ablation, and it is the reason the repository does not lead with it.

### The second-order term, and how to estimate it cheaply

So keep the quadratic term instead. This is the Optimal Brain Damage argument
(LeCun et al., 1990): near a minimum the linear term vanishes in expectation
while the quadratic one does not, so the quadratic term is the *leading*
contribution to the loss increase.

$$\Delta L_i \;\approx\; \tfrac{1}{2} H_{ii} \, w_i^2$$

This still needs $H_{ii}$, and the Hessian is a $235{,}000 \times 235{,}000$
object. The move that makes it free:

**Our loss is a negative log-likelihood.** Softmax cross-entropy is
$-\log p_\theta(y \mid x)$. For an NLL, the Fisher information matrix

$$F \;=\; \mathbb{E}_{x,\;y \sim p_\theta}\!\left[ \nabla_\mathbf{w} L \, \nabla_\mathbf{w} L^{\top} \right]$$

equals the expected Hessian when the expectation is taken over the model's own
predictive distribution — it is the generalised Gauss-Newton matrix for this
loss. Taking the diagonal:

$$H_{ii} \;\approx\; F_{ii} \;=\; \mathbb{E}\!\left[ g_i^2 \right]$$

and $g_i$ is a quantity backprop already computes on every single step. So the
criterion is

$$\boxed{\;s_i \;=\; \tfrac{1}{2}\, \mathbb{E}\!\left[g_i^2\right] \, w_i^2\;}$$

implemented as `FisherCriterion`, with $\mathbb{E}[g_i^2]$ tracked as a
bias-corrected exponential moving average (β = 0.95) so it reflects recent
curvature rather than curvature from the start of training.

### Two properties this buys that magnitude does not have

**It is a loss, so it is comparable across layers.** $s_i$ carries units of
nats. A saliency of $3{\times}10^{-6}$ in layer 0 and one in layer 2 mean the
same thing, so a *global* ranking across the whole network is meaningful and the
network can choose its own per-layer sparsities. `MagnitudeCriterion` returns
$|w_i|$, which is in units of *weight* — and layers are initialised at different
scales by construction ($\sqrt{2/784} = 0.05$ for layer 0 versus
$\sqrt{2/128} = 0.125$ for layer 2). Ranking those against each other globally
would strip the first layer first for a reason that has nothing to do with
importance. This is why [prune/pruner.py](prune/pruner.py) has a `scope="auto"`
that gives magnitude a per-layer budget and Fisher a global one; the decision is
driven by `Criterion.comparable_across_layers()`, not by a hard-coded table.

**It is non-negative by construction**, so the estimated $\Delta L \ge 0$:
removing a connection never "helps". That is the right prior for a ranking, and
it is what the signed first-order estimate gets wrong.

### What magnitude pruning implicitly assumes

Magnitude is not a different idea — it is *this* criterion with an extra
assumption. Set $H_{ii} = c$ for all $i$ and the ranking by
$\tfrac{1}{2} c\, w_i^2$ is exactly the ranking by $|w_i|$. So magnitude pruning
assumes **every parameter sits in an equally sharp direction of the loss**. That
is precisely the assumption that is false, and it is why some large weights are
redundant and some small ones are load-bearing. Magnitude pruning is a curvature
estimate that declines to measure curvature.

`test_fisher_separates_weights_that_magnitude_cannot` in
[tests/test_pruning.py](tests/test_pruning.py) isolates this: two weights with
identical magnitude but 100× different curvature, which magnitude ranks equal
and Fisher separates by >100×.

### The honest caveat

Using mini-batch gradients gives the **empirical** Fisher, not the true Fisher.
For batch size $B$:

$$\mathbb{E}\big[\hat g_{\text{batch},i}^2\big] \;=\; \big(\mathbb{E}[g_i]\big)^2 \;+\; \frac{\mathrm{Var}[g_i]}{B}$$

so the estimate mixes the squared mean gradient with a $1/B$-shrunk variance
term, and is not the per-sample Fisher $\mathbb{E}_{\text{sample}}[g_i^2]$. Two
consequences worth stating plainly: the variance component is biased low, and
the bias is **not uniform across coordinates**, so it perturbs the ranking
rather than merely rescaling it. Per-sample gradients would remove the
approximation at roughly $B\times$ the cost. This is a deliberate
accuracy-for-compute trade, and Part 4 measures whether the resulting criterion
still beats magnitude — rather than assuming the derivation guarantees it.

A second caveat: the diagonal approximation ignores $H_{ij}$ entirely, so
removing $k$ connections is treated as $k$ independent removals. Correlated
connections are therefore mis-scored when pruned together. This is the main
argument for a *gradual* schedule — pruning a few percent at a time and letting
the network re-converge keeps each step inside the regime where the diagonal
approximation is defensible.

### The schedule follows from the same reasoning

[prune/schedule.py](prune/schedule.py) uses the Zhu & Gupta cubic ramp:

$$s(t) \;=\; s_f\left(1 - (1-u)^3\right), \qquad u = \frac{t - t_{\text{start}}}{t_{\text{end}} - t_{\text{start}}}$$

Differentiating, $ds/du = 3 s_f (1-u)^2$: fastest at the start, zero at the end.
That matches the shape of the problem. Saliency distributions are heavy-tailed
near zero, so the first weights removed are genuinely inert and cost nothing —
no reason to spend training steps on them. The last few percent come from an
increasingly load-bearing pool where each removal does real damage and the
network needs recovery steps in between. A linear schedule spends its budget
backwards: too slow when pruning is free, too fast when it is expensive.

The ramp also **ends before training does** (at 75% of steps), leaving a
fine-tuning tail with a frozen mask. Every pruning event is a discrete jump in
the function being optimised; if pruning is still happening at the last step,
the final weights have never been trained against the final topology.

**Regrowth.** At each event a decaying fraction of the budget is reallocated:
the lowest-saliency live connections are dropped and the same number of dead
ones with the largest $|\partial L / \partial W_{\text{eff}}|$ are revived
(RigL, Evci et al. 2020). Note this uses a *different* quantity from survival —
for growth the right question is first-order ("how fast would the loss fall if
this were switched on"), because a dead weight is at $w=0$ where the
second-order term $\tfrac12 H_{ii} w_i^2$ is identically zero for every
candidate and therefore ranks nothing.

Stability: a revived connection enters at exactly $w = 0$, so it changes the
function not at all on the step it appears — regrowth is non-disruptive by
construction. It then has to earn its place by gradient descent. The regrowth
fraction is annealed to zero on a cosine before the ramp ends, because a
connection revived in the last hundred steps is strictly worse than the one it
displaced: it contributes nothing yet, and the displaced one contributed
something.

**And it does not help here.** The ablation puts regrowth at 89.28 ±0.13 against
89.27 ±0.18 without it, over 5 seeds — a 0.01 pp difference against a 0.15 pp
spread. I am keeping the mechanism because it is correct, tested, and the piece
that makes `dense_grad` earn its place in the design; but the honest reading of
this experiment is that on a 3-layer MLP at 90% sparsity, a gradual schedule
plus a fine-tuning tail already finds a topology good enough that reallocation
has nothing to recover. The conditions under which I would expect it to pay —
higher sparsity, or depth enough that early layers mis-allocate their share of
the budget — are not tested here, and I am not going to claim them.

---

## 2. What does the engine compute as "the gradient of a masked weight", and why is that the right choice?

**It computes two different things, and keeping them separate is the whole
trick.** See [engine/functional.py](engine/functional.py) (`apply_mask`) and
[nn/module.py](nn/module.py) (`Parameter`).

Let $W$ be the stored dense parameter, $m \in \{0,1\}$ a constant mask, and
$W_{\text{eff}} = W \odot m$ the tensor the forward pass actually consumes.

### `param.grad` — the derivative w.r.t. the stored weight

$$\frac{\partial L}{\partial W_{ij}} \;=\; \frac{\partial L}{\partial W_{\text{eff},ij}} \cdot m_{ij}$$

For a masked entry this is **exactly zero**. That is not a convention we
imposed, and it is not a decision at all — it is the true derivative. The loss
genuinely does not depend on $W_{ij}$ when $m_{ij} = 0$; you can set that entry
to $10^6$ and the output does not move. The finite-difference checker confirms
it as an ordinary gradient check, with no special-casing for masked entries:
`test_masked_gradient_survives_finite_differences`.

This is the number the optimizer consumes.

### `param.dense_grad` — the counterfactual

$$\frac{\partial L}{\partial W_{\text{eff},ij}}$$

For a masked entry this is generally **non-zero**. It is well-defined because
$W_{\text{eff},ij}$ is a perfectly ordinary variable that merely happens to be
pinned at 0, and its derivative answers: *"what gradient would this connection
receive if it were alive?"* That is exactly the signal a regrowth rule needs,
and it is why regrowth is possible at all —
`test_gradient_criteria_score_dead_connections_via_dense_grad`.

For a live connection the two coincide.

**Why this is the right split:** the optimizer must see the honest zero, or it
will move a weight the loss does not depend on. The pruner must see the
counterfactual, or a pruned connection can never come back. A single "gradient
of a masked weight" cannot serve both; conflating them means either dead weights
drift or regrowth is impossible.

### The part that is actually subtle: zero gradient does **not** freeze a weight

This is the trap the brief warns about, and it is worth being precise. Under
Adam, feeding $g_t = 0$ forever gives

$$m_t = \beta_1^{\,k} m_0, \qquad v_t = \beta_2^{\,k} v_0$$

Both decay — but at *different rates*. The update is proportional to

$$\frac{m_t}{\sqrt{v_t}} \;=\; \frac{m_0}{\sqrt{v_0}} \left(\frac{\beta_1}{\sqrt{\beta_2}}\right)^{k} \;=\; \frac{m_0}{\sqrt{v_0}}\,(0.9005)^{k}$$

which decays at 0.9005 per step, not at $\beta_1$ and not to zero immediately.
Summing the geometric series, a "pruned" weight travels a further

$$\sum_k \text{lr} \cdot \frac{m_0}{\sqrt{v_0}} (0.9005)^k \;\approx\; 10 \cdot \text{lr} \cdot \frac{m_0}{\sqrt{v_0}}$$

after it was supposedly removed. **Measured** in
`test_naive_adam_lets_a_pruned_weight_drift`: **0.090** at lr = 0.01, i.e. 9×
the learning rate, matching the prediction. SGD with momentum has the identical
problem for the identical reason, measured at **0.88**.

This is invisible if you only ever read the masked forward pass — the mask hides
it — and it corrupts you the moment the weight is revived or the mask is
exported to a checkpoint.

[nn/optim.py](nn/optim.py) therefore enforces three invariants, and the
`mask_aware=False` path is retained **only** so the test suite can measure what
happens without them:

- **I1 — no update where the mask is 0.** The step is multiplied by the mask
  before it touches the parameter. *This* is what freezes the weight.
- **I2 — no optimizer state where the mask is 0.** Moments are zeroed every
  step, so a revived connection is not steered by momentum accumulated before it
  died — state which is both stale and, after a topology change, describing a
  different loss surface.
- **I3 — masked weights are exactly 0.** So a revived connection restarts from
  zero rather than snapping back to its pre-pruning value.

### What happens to a revived connection (the live-defence question)

It is treated as a **freshly initialised parameter**, and one detail is needed
to make that true rather than approximately true.

Standard Adam bias-corrects with a single global $t$. After I2 zeroes a revived
connection's moments, a large global $t$ makes $1 - \beta_1^t \approx 1$, so its
first update is

$$\frac{(1-\beta_1)\,g}{\sqrt{(1-\beta_2)\,g^2}} \;=\; \frac{0.1}{\sqrt{0.001}} \;\approx\; 3.16 \;\Rightarrow\; \text{a step } \approx 0.032\,\text{lr}$$

— roughly 30× too small — and it then takes $\sim 1/(1-\beta_1)$ steps to reach
full scale. So the connection you just decided was important is the one that
learns slowest.

The fix is a **per-element step counter**, incremented only while a connection
is alive, so a revived connection bias-corrects from $t = 1$ and gets the same
full-size $\approx \text{lr}$ first step a fresh parameter gets. Verified in
`test_revived_connection_gets_a_full_size_first_step`, which checks the revived
step equals the fresh-parameter step to 1e-9 relative.

Cost: one int64 array per parameter. That is training-time-only state and a
cheap price for the correctness.

---

## 3. Where does the autodiff engine bottleneck, and how would you optimise it?

Measured, not guessed — 784-256-128-10 at batch 128, one training step,
best-of-200 on an idle machine (`python -m train.profile_engine`, raw output in
`results/engine_profile.json`):

| stage | time | note |
|---|---|---|
| raw NumPy forward (no graph) | 0.75 ms | the BLAS floor for this arithmetic |
| forward through the engine | 1.21 ms | 1.6× the floor: graph overhead |
| forward + backward | 3.15 ms | backward ≈ 1.6× forward |
| **Adam step** | **3.53 ms** | **the single largest component** |
| full step | 8.96 ms | |
| topological sort | 0.014 ms | 16 nodes — not the problem |

**The bottleneck is the optimizer, not the graph** — Adam is 39% of the step and
slightly exceeds forward and backward combined. That is the opposite of the
intuitive answer, and it is why the table above exists.

One honesty note on the table: the parts sum to 6.7 ms against a measured 9.0 ms
for the whole. That gap is real, not sloppy arithmetic. Each stage benchmarked
in isolation runs in a tight loop with only its own working set resident, while
the full step touches activations, parameters and both Adam moments in
succession and pays the cache misses. Timing components separately
systematically flatters them, which is worth knowing before optimising against
such a table.

The reason is arithmetic intensity. The matmuls are large, contiguous and land
in BLAS, which is blocked, vectorised and multi-threaded. Adam touches all 235k
parameters with roughly ten separate NumPy passes (two moment decays, two moment
updates, two bias-correction lookups, a sqrt, two divides, a subtract), each of
which streams the full array from memory and does one cheap operation on it. It
is entirely memory-bandwidth-bound, and NumPy gives no way to fuse those passes.

Two real wins already taken, both found by profiling:

Micro-benchmarks below are per 200k-element parameter (layer 0), both betas:

1. **`np.power` with an integer-array exponent cost 13.97 ms** for the
   per-element bias correction — several times the entire forward and backward
   pass. Tabulating $1 - \beta^t$ and reading it with a fancy index costs
   **1.13 ms**, a 12.3× reduction, for bit-identical values.
2. **A float64 lookup table then silently promoted the whole float32 update to
   float64**, taking the multiply/sqrt/divide chain from **1.93 → 3.95 ms** for
   precision nobody asked for. Caching the table per dtype fixed it. The table
   is still *built* in float64 so the `1 - 0.999` cancellation happens in double
   precision; only the finished factor is rounded.

Together those took the two dominant terms of the update from ~17.9 ms to
~3.1 ms per large parameter. The full training step went from 21.0 to 13.3 ms
when measured under load; on an idle machine the current code sits at 8.96 ms.

What I would do next, in the order I would do it:

- **Fuse the optimizer update.** The ten passes over each parameter should be
  one pass. In NumPy the honest options are `np.einsum`-style tricks (which do
  not apply here) or dropping to a compiled kernel; a `numba.njit` or Cython
  inner loop over the flat arrays would collapse it to a single streaming pass
  and should recover most of the 8 ms. This is the single highest-value change.
- **Flatten parameters into one contiguous buffer.** With every parameter a view
  into one array, the optimizer becomes three or four array operations *total*
  rather than per-tensor, which also removes the per-parameter Python dispatch.
- **Reuse gradient buffers instead of reallocating.** `_accumulate` calls
  `np.zeros_like` on first touch each step; a persistent buffer zeroed in place
  avoids ~235k-element allocations per step and the attendant page faults.
- **Fuse `x @ W + b` into one node.** Currently two nodes and two allocations;
  the bias add is a separate full-size pass over the activations.
- **In-place accumulation in the backward closures.** `self.grad += g` already
  is; but the intermediate `g * other.data` in `__mul__` allocates. `np.multiply(..., out=)` with a scratch buffer would remove it.

Where the current design is genuinely fine and I would not touch it: the
topological sort (0.011 ms for 16 nodes — it is $O(V+E)$ and iterative, so deep
graphs cannot blow the stack), and the fused ops. `softmax_cross_entropy` as a
single node with a closed-form adjoint is both the numerically stable choice and
one node instead of a dozen.

The scaling caveat: these proportions hold for a small MLP where the graph is 16
nodes. For a deep network with thousands of small ops the Python-per-node
overhead becomes dominant instead, and the answer changes to graph-level fusion
and avoiding the interpreter in the inner loop entirely.

---

## 4. How would you serve a self-pruned model in a multi-tenant inference service at thousands of RPS?

### Start with what this repository actually measured, because it constrains the answer

At 90% sparsity the model needs **9.93× fewer FLOPs** and **4.93× less weight
memory** — and the NumPy CSC path is **3.2× *slower* than the dense path at
batch 1** and 8× slower at batch 32. The measured crossover where sparse wins on
wall-clock is **99% sparsity at batch 32** (1.10×), and batch 1 never wins even
at 99.5%. Unstructured sparsity at 90% does not pay for itself on a CPU with a
good BLAS.

Anyone who ships "90% sparse, therefore 10× faster" without measuring has
shipped a regression. So the serving design has to be built around that fact,
not around the FLOP count.

### Where the win actually is

**Memory, not arithmetic.** 5× smaller weights is the number that matters in a
multi-tenant service, for a reason that has nothing to do with FLOPs: it decides
how many tenant models fit in RAM simultaneously. If each model is 940 KB dense
and 189 KB sparse, a 64 GB host holds 5× more tenants resident — which converts
directly into avoiding a cold-start model load on the request path. At thousands
of RPS across many tenants, model residency is usually the binding constraint,
and tail latency is dominated by cold loads rather than by matmul time.

Quantising to int8 alongside pruning is roughly orthogonal and multiplies with
it; and the CSC index overhead should be attacked (see below) because at 90%
sparsity the indices cost as much as the values.

### Making sparsity actually fast, if you need it to be

The reason unstructured sparsity loses is memory access, not arithmetic: a
gather of 19,889 scattered float32s costs more than the entire dense GEMV of
200,704 contiguous ones (measured: **0.126 ms vs 0.039 ms** — 3.2x the cost for
10x fewer values). Prefetching and SIMD both defeat it. The fixes, in increasing
order of effort:

- **Structured / block sparsity.** Prune 4×1 or 4×4 blocks rather than
  individual weights, so each surviving block is a contiguous SIMD-width load.
  Costs a little accuracy at equal sparsity, buys a kernel that vectorises. On
  NVIDIA hardware, 2:4 semi-structured sparsity has direct tensor-core support.
- **A compiled SpMM kernel** with register blocking and cache tiling instead of
  a `(N, nnz)` intermediate — the current kernel materialises one value per
  nonzero per row, which is the thing a real kernel exists to avoid.
- **Batch aggressively.** Sparse wins earlier at larger batch (at 99% it is
  1.10x at batch 32 but only 0.61x at batch 1; at 99.5%, 1.56x versus 0.71x),
  because the weight gather is amortised across the batch. Batch 1 never wins at
  any sparsity tested -- below ~0.05 ms both paths are dominated by NumPy's
  per-call dispatch overhead rather than by arithmetic. Which points squarely at
  the serving architecture below.

### The serving architecture

- **Continuous batching with a short queue window** (~5 ms). Requests from *all*
  tenants sharing a model version are coalesced into one batched forward. This
  is what makes the sparse kernel viable at all, and it is the difference between
  batch 1 (sparse always loses) and batch 32+ (sparse can win at high sparsity).
- **The mask is frozen at export.** Everything in this repository about revival,
  dense gradients and per-element step counters is *training-time* machinery.
  What ships is a CSC blob and a bias vector — no mask array, no optimizer state,
  no dense weights. A mask that could change at serving time would invalidate
  every compiled kernel and every cache.
- **Version the topology, not just the weights.** Two models at the same sparsity
  have *different* sparsity patterns, so they are different compiled artifacts.
  The mask is part of the model's identity and belongs in the version hash.
- **Per-tenant sparsity as a product knob.** The Pareto curve in Part 4 is
  exactly a price/quality menu: a latency-sensitive tenant takes 95%, an
  accuracy-sensitive tenant takes 50%, and both are served from the same
  training pipeline by changing one number. Publishing that curve per model
  family is more valuable than picking one operating point centrally.
- **Guardrail: verify the sparse path against the dense one at deploy time.**
  [train/loop.py](train/loop.py) already refuses to report a run whose sparse and
  dense paths disagree on any prediction. The same check belongs in the deploy
  gate, because a silently-wrong sparse kernel is the single most dangerous
  failure mode here — the CSC bug found in
  `test_randomised_sparsity_patterns_match_dense` produced *plausible* wrong
  numbers, not a crash.

### What I would measure before believing any of it

Sparsity level vs. p99 latency at the real batch-size distribution, not mean
latency at batch 1; models resident per host; and cold-start rate. If pruning
does not move one of those three, it did not help, whatever the FLOP count says.
