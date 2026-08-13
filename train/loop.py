"""The training loop, shared by Parts 2, 3 and 4.

One `run()` covers dense training and self-pruning training: a dense run is
simply a run whose target sparsity is 0, which keeps the Part 4 comparison
honest -- the 0% point on the Pareto curve is produced by the same code path,
the same seed, the same batch order and the same LR schedule as every other
point.  If the dense baseline had its own script it would inevitably drift.

Ordering within a step is load-bearing::

    forward -> backward -> criterion.observe() -> pruner.maybe_prune() -> opt.step()

`observe` must see this step's gradients before the optimizer overwrites
anything, and `maybe_prune` must run before `step` so that the optimizer's
mask-sync happens in the same step as the mask change rather than one step late.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from data.datasets import Batcher, Dataset
from engine import functional as F
from engine.tensor import Tensor
from nn.layers import MLP
from nn.optim import SGD, Adam
from nn.sparse import SparseMLP
from prune.criteria import build_criterion
from prune.pruner import Pruner
from prune.schedule import CubicSchedule, LinearSchedule, OneShotSchedule


@dataclass
class TrainConfig:
    # architecture
    hidden: Tuple[int, ...] = (256, 128)
    activation: str = "relu"
    # optimisation
    epochs: int = 20
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    lr_schedule: str = "cosine"
    seed: int = 0
    # pruning ("" criterion == dense run)
    criterion: str = ""
    target_sparsity: float = 0.0
    schedule: str = "cubic"
    prune_start_frac: float = 0.15
    prune_end_frac: float = 0.75
    prune_every: int = 100
    regrow_fraction: float = 0.0
    scope: str = "auto"
    prune_last_layer: bool = True
    # reporting
    eval_every_epoch: bool = True
    verbose: bool = True
    #: Rows used for the sparse-vs-dense equivalence check at the end of a run.
    #: This is a *correctness* check, not a second accuracy estimate -- once the
    #: two paths are shown to agree, one accuracy number describes both.  It is
    #: subsetted because the CSC path's (N, nnz) intermediate makes it very slow
    #: on a barely-pruned model, and the 0%-sparsity control is exactly that.
    sparse_check_rows: int = 2000
    #: Run the sparse path over the whole test set as well.  Affordable at high
    #: sparsity; used for the headline Part 3 run.
    full_sparse_eval: bool = False

    def to_json(self) -> Dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


@dataclass
class RunResult:
    config: Dict
    history: List[Dict]
    final: Dict
    prune_events: List[Dict] = field(default_factory=list)
    layer_report: List[Dict] = field(default_factory=list)
    #: The trained network.  Deliberately excluded from `to_json` -- the results
    #: files are metrics, not checkpoints -- but kept on the object so callers
    #: that want to benchmark or inspect the model do not have to retrain it.
    model: Optional[MLP] = None

    def to_json(self) -> Dict:
        return {
            "config": self.config,
            "history": self.history,
            "final": self.final,
            "prune_events": self.prune_events,
            "layer_report": self.layer_report,
        }


# ------------------------------------------------------------------ helpers


def accuracy(model: MLP, x: np.ndarray, y: np.ndarray, batch_size: int = 2048) -> float:
    correct = 0
    for start in range(0, len(x), batch_size):
        logits = model.predict(x[start:start + batch_size])
        correct += int(np.sum(np.argmax(logits, axis=1) == y[start:start + batch_size]))
    return correct / len(x)


def evaluate(model: MLP, x: np.ndarray, y: np.ndarray,
             batch_size: int = 2048) -> Tuple[float, float]:
    """Mean cross-entropy and accuracy, without building a graph."""
    total_loss, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        logits = model.predict(xb)
        z = logits - logits.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(z).sum(axis=1))
        total_loss += float(np.sum(log_sum - z[np.arange(len(yb)), yb]))
        correct += int(np.sum(np.argmax(logits, axis=1) == yb))
    return total_loss / len(x), correct / len(x)


def cosine_lr(step: int, total: int, base: float, warmup: int = 0,
              final_frac: float = 0.02) -> float:
    """Linear warm-up then cosine decay to `final_frac * base`.

    The warm-up exists because Adam's second moment is a poor estimate for the
    first few dozen steps, and the decay because the surviving weights need a
    low-noise phase to settle into the final topology.  Decaying to a small
    non-zero floor rather than exactly 0 keeps the last epoch from being a
    no-op.
    """
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + np.cos(np.pi * progress))
    return base * (final_frac + (1.0 - final_frac) * cos)


def build_schedule(cfg: TrainConfig, total_steps: int):
    start = int(cfg.prune_start_frac * total_steps)
    end = int(cfg.prune_end_frac * total_steps)
    if cfg.schedule == "oneshot":
        return OneShotSchedule(final_sparsity=cfg.target_sparsity, at_step=end)
    cls = {"cubic": CubicSchedule, "linear": LinearSchedule}[cfg.schedule]
    return cls(final_sparsity=cfg.target_sparsity, start_step=start, end_step=end)


# --------------------------------------------------------------------- run


def run(cfg: TrainConfig, data: Dataset) -> RunResult:
    """Train one model end to end.  Deterministic given `cfg.seed`."""
    sizes = [data.n_features, *cfg.hidden, data.n_classes]
    model = MLP(sizes, activation=cfg.activation, seed=cfg.seed,
                dtype=np.float32, prune_last_layer=cfg.prune_last_layer)

    opt_cls = {"adam": Adam, "sgd": SGD}[cfg.optimizer]
    opt_kw = {"weight_decay": cfg.weight_decay}
    if cfg.optimizer == "sgd":
        opt_kw["momentum"] = 0.9
    optimizer = opt_cls(model.parameters(), lr=cfg.lr, **opt_kw)

    batcher = Batcher(data.x_train, data.y_train, cfg.batch_size, seed=cfg.seed * 1000)
    steps_per_epoch = len(batcher)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = min(200, total_steps // 20)

    pruner: Optional[Pruner] = None
    if cfg.criterion and cfg.target_sparsity > 0.0:
        pruner = Pruner(
            model,
            build_criterion(cfg.criterion),
            build_schedule(cfg, total_steps),
            optimizer=optimizer,
            prune_every=cfg.prune_every,
            scope=cfg.scope,
            regrow_fraction=cfg.regrow_fraction,
        )

    history: List[Dict] = []
    step = 0
    t_start = time.perf_counter()

    for epoch in range(cfg.epochs):
        running_loss, n_seen, n_correct = 0.0, 0, 0
        for xb, yb in batcher.epoch(epoch):
            optimizer.lr = cosine_lr(step, total_steps, cfg.lr, warmup=warmup)

            model.zero_grad()
            logits = model(Tensor(xb))
            loss = F.softmax_cross_entropy(logits, yb)
            loss.backward()

            if pruner is not None:
                pruner.observe()          # must see this step's gradients ...
                pruner.maybe_prune(step)  # ... and prune before the update
            optimizer.step()

            running_loss += loss.item() * len(xb)
            n_correct += int(np.sum(np.argmax(logits.data, axis=1) == yb))
            n_seen += len(xb)
            step += 1

        row = {
            "epoch": epoch,
            "step": step,
            "lr": float(optimizer.lr),
            "train_loss": running_loss / n_seen,
            "train_acc": n_correct / n_seen,
            "sparsity": float(pruner.sparsity) if pruner else 0.0,
            "overall_sparsity": float(model.overall_sparsity()),
        }
        if cfg.eval_every_epoch:
            row["val_loss"], row["val_acc"] = evaluate(model, data.x_val, data.y_val)
        history.append(row)

        if cfg.verbose:
            msg = (f"  epoch {epoch + 1:3d}/{cfg.epochs}  loss {row['train_loss']:.4f}  "
                   f"train {row['train_acc'] * 100:5.2f}%")
            if "val_acc" in row:
                msg += f"  val {row['val_acc'] * 100:5.2f}%"
            msg += f"  sparsity {row['sparsity'] * 100:5.1f}%"
            print(msg, flush=True)

    train_seconds = time.perf_counter() - t_start

    # ---- final evaluation, including the sparse path -------------------
    test_loss, test_acc = evaluate(model, data.x_test, data.y_test)
    val_loss, val_acc = evaluate(model, data.x_val, data.y_val)

    sparse = SparseMLP.from_mlp(model)
    n_check = len(data.x_test) if cfg.full_sparse_eval else min(cfg.sparse_check_rows,
                                                               len(data.x_test))
    x_chk, y_chk = data.x_test[:n_check], data.y_test[:n_check]
    sparse_logits = sparse.predict(x_chk)
    dense_logits = model.predict(x_chk)
    # The two paths must agree; if they do not, the accuracy and the FLOP count
    # describe different models and neither number means anything.  float32
    # accumulates in a different order in the two kernels, so the bar is
    # "same predictions, logits within float32 noise", not bitwise equality.
    max_disagreement = float(np.abs(dense_logits - sparse_logits).max())
    pred_agreement = float(np.mean(np.argmax(dense_logits, axis=1)
                                   == np.argmax(sparse_logits, axis=1)))
    sparse_acc = float(np.mean(np.argmax(sparse_logits, axis=1) == y_chk))
    if pred_agreement < 1.0:
        raise RuntimeError(
            f"sparse and dense paths disagree on {(1 - pred_agreement) * n_check:.0f} "
            f"of {n_check} predictions; the reported cost does not describe the "
            f"model whose accuracy was measured"
        )

    cost = sparse.cost_report(batch_size=1)
    final = {
        "test_loss": test_loss,
        "test_acc": test_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "sparse_path_acc_on_checked_rows": sparse_acc,
        "sparse_check_rows": n_check,
        "sparse_vs_dense_pred_agreement": pred_agreement,
        "sparse_vs_dense_max_logit_diff": max_disagreement,
        "prunable_sparsity": float(pruner.sparsity) if pruner else 0.0,
        "overall_sparsity": float(model.overall_sparsity()),
        "n_params": int(model.num_parameters()),
        "n_active_params": int(model.num_active_parameters()),
        "nnz_weights": int(sparse.nnz),
        "train_seconds": train_seconds,
        "total_steps": total_steps,
        **{k: v for k, v in cost.items() if k != "batch_size"},
    }
    if not np.isfinite(history[-1]["train_loss"]):
        raise RuntimeError("training diverged (non-finite loss)")

    return RunResult(
        config=cfg.to_json(),
        history=history,
        final=final,
        prune_events=[vars(e) for e in pruner.events] if pruner else [],
        layer_report=pruner.layer_report() if pruner else [],
        model=model,
    )


def save_result(result: RunResult, path: str) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result.to_json(), fh, indent=2)
