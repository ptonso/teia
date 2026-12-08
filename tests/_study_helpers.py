"""Test helpers: synthetic experiments with groups, folds, replicas, curves and sweeps, in the layout ``teia train`` writes."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from teia.core.eval.reduce import reduce  # noqa: E402
from teia.core.runtime.group_descriptor import write_group_descriptor  # noqa: E402

__all__ = ["make_study", "make_sweep"]

_FOLD_DIFFICULTY = (-0.06, -0.02, 0.0, 0.03, 0.05)


def _write_run(run_dir: Path, *, name: str, score: float, rng: np.random.Generator, fold: int | None = None, folds_hash: str | None = None, epochs: int = 20, objective: str = "val/loss") -> dict[str, float]:
    for sub in ("eval", "config", "artifacts", "logs/teia/version_0"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    summary = {"macro_f1": float(score), "accuracy": float(score + 0.05), "n_samples": 100}
    (run_dir / "eval" / "summary.yaml").write_text(yaml.safe_dump(summary), encoding="utf-8")
    (run_dir / "artifacts" / "run.yaml").write_text(yaml.safe_dump({"run_id": name, "status": "ok", "fold": fold, "folds_hash": folds_hash}), encoding="utf-8")
    (run_dir / "config" / "composed.yaml").write_text(yaml.safe_dump({"evalmodule": {}}), encoding="utf-8")
    (run_dir / "config" / "overrides.yaml").write_text(yaml.safe_dump({"overrides": []}), encoding="utf-8")
    steps = np.arange(epochs)
    with (run_dir / "logs/teia/version_0/metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train/loss", objective, "val/macro_f1"])
        writer.writeheader()
        for e in steps:
            decay = np.exp(-e / 6.0)
            writer.writerow(
                {
                    "epoch": int(e), "step": int(e) * 10,
                    "train/loss": 0.2 + 1.0 * decay + rng.normal(0, 0.01),
                    objective: (1.1 - score) * 0.5 + 0.6 * decay + rng.normal(0, 0.015),
                    "val/macro_f1": score * (1.0 - 0.6 * decay) + rng.normal(0, 0.01),
                }
            )
    return summary


def _write_plot(path: Path, score: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.imshow([[score, 1 - score], [1 - score, score]], cmap="Blues", vmin=0, vmax=1)
    ax.set_title("confusion")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def make_study(experiment: Path, arms: dict[str, float], *, n_folds: int = 5, n_reps: int = 3, folds_hash: str | dict[str, str] = "f00d", seed: int = 0) -> Path:
    """One group per arm: ``fold_<i>`` groups of ``rep_<j>`` runs and a reduced ``eval/summary.yaml`` whose ``_values`` hold one value per fold."""
    rng = np.random.default_rng(seed)
    for arm, base in arms.items():
        arm_table = folds_hash[arm] if isinstance(folds_hash, dict) else folds_hash
        arm_dir = experiment / arm
        write_group_descriptor(arm_dir, members=[f"fold_{f}" for f in range(n_folds)], status="ok", n_runs=n_reps, base_seed=0, n_folds=n_folds, folds_hash=arm_table)
        fold_results = []
        for fold in range(n_folds):
            fold_dir = arm_dir / f"fold_{fold}"
            write_group_descriptor(fold_dir, members=[f"rep_{r}" for r in range(n_reps)], status="ok", n_runs=n_reps, base_seed=0, fold=fold)
            score = base + _FOLD_DIFFICULTY[fold % len(_FOLD_DIFFICULTY)]
            reps = [_write_run(fold_dir / f"rep_{r}", name=f"{arm}-f{fold}-r{r}", score=score + rng.normal(0, 0.01), rng=rng, fold=fold, folds_hash=arm_table) for r in range(n_reps)]
            fold_results.append({"summary": reduce([{"summary": rep} for rep in reps], siblings=False)["summary"]})
        reduced = reduce(fold_results)["summary"]
        (arm_dir / "eval").mkdir(parents=True, exist_ok=True)
        (arm_dir / "eval" / "summary.yaml").write_text(yaml.safe_dump(reduced), encoding="utf-8")
        _write_plot(arm_dir / "eval" / "confusion.png", base)
    return experiment


def make_sweep(sweep_dir: Path, *, n_trials: int = 6, seed: int = 0) -> Path:
    """A sweep directory of single-run trials over a log-uniform ``optim.lr`` and a discrete ``netmodule.depth``."""
    rng = np.random.default_rng(seed)
    trials = []
    for k in range(n_trials):
        lr, depth = float(10 ** rng.uniform(-5, -2)), int(rng.choice([2, 4, 6]))
        score = 0.55 + 0.15 * (abs(np.log10(lr) + 3.5) / 1.5) + 0.01 * depth
        _write_run(sweep_dir / f"trial_{k}", name=f"trial_{k}", score=1.0 - score / 2, rng=rng)
        trials.append({"name": f"trial_{k}", "overrides": [f"optim.lr={lr!r}", f"netmodule.depth={depth}"], "score": float(score)})
    best = min(trials, key=lambda t: t["score"])["name"]
    descriptor = {"objective": "val/loss", "mode": "min", "baseline": [], "dimensions": {"optim.lr": "tag(log,interval(1e-5,1e-2))", "netmodule.depth": "2,4,6"}, "trials": trials, "best": best, "status": "ok"}
    (sweep_dir / "sweep.yaml").write_text(yaml.safe_dump(descriptor), encoding="utf-8")
    return sweep_dir
