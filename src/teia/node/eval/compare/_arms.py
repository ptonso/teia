"""
Arm model shared by the study comparison nodes.

Source: common knowledge

Description:
  Private infrastructure, not a component. An arm is one source given to ``teia eval``. Its sample is
  the ``<metric>_values`` of its reduced summary (fold values, or replica values without folds), and
  its curves are the mean of the logger series of its runs (specs/eval/reducer.md#arm-comparison).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from teia.base.eval import EvalSource
from teia.node.eval.compare._shared import run_id
from teia.node.eval.compare._stats import Delta, is_paired, paired_delta, t_crit, welch_delta
from teia.node.eval.view._shared import _PALETTE

__all__ = ["Arm", "Direction", "read_arms", "metric_keys", "leaf_runs", "run_series", "mean_band", "arm_color", "delta_vs_baseline"]

_NOT_METRICS = ("_std", "_values")


@dataclass(frozen=True, slots=True)
class Arm:
    """One source of the comparison: its ``sample`` of metric values, its ``folds`` (fold index to the data roots it held out) and its ``source``."""

    name: str
    source: EvalSource
    sample: dict[str, list[float]]
    folds: dict[int, frozenset[str]]


@dataclass(frozen=True, slots=True)
class Direction:
    """``maximize`` and ``minimize`` name the summary keys where higher or lower is better; any other key is neutral."""

    maximize: frozenset[str] = frozenset()
    minimize: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if both := self.maximize & self.minimize:
            raise ValueError(f"metrics {sorted(both)} are in both maximize and minimize.")

    def sign(self, metric: str) -> int:
        return 1 if metric in self.maximize else -1 if metric in self.minimize else 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and not np.isnan(float(value))


def metric_keys(sources: Sequence[EvalSource], metrics: Sequence[str] | None, max_metrics: int) -> list[str]:
    """``metrics`` when given (each must be a scalar of some summary), else the numeric summary keys of the first source."""
    scalars = [{k for k, v in s.summary().items() if _is_number(v)} for s in sources]
    if metrics:
        if missing := [m for m in metrics if not any(m in keys for keys in scalars)]:
            raise KeyError(f"metrics {missing} are in no summary.yaml.")
        return list(metrics)
    keys = [k for k in sources[0].summary() if k in scalars[0] and not k.endswith(_NOT_METRICS) and not k.startswith("n_")]
    if not keys:
        raise ValueError(f"{sources[0].run_dir} has no scalar metric in its summary.yaml.")
    return keys[:max_metrics]


def leaf_runs(source: EvalSource) -> list[EvalSource]:
    """The runs under ``source``, itself when it is a run."""
    return [source] if source.kind() == "run" else [run for member in source.members() for run in leaf_runs(member)]


def _folds(source: EvalSource) -> dict[int, frozenset[str]]:
    """Each fold index of the arm with the content hashes of the folds tables its runs read (one per seed when the
    table depends on it)."""
    folds: dict[int, set[str]] = {}
    for descriptor in (run.descriptor() for run in leaf_runs(source)):
        if descriptor.get("fold") is not None:
            folds.setdefault(int(descriptor["fold"]), set()).add(str(descriptor["folds_hash"]))
    return {fold: frozenset(tables) for fold, tables in folds.items()}


def _sample(summary: Any, metric: str) -> list[float]:
    values = summary.get(f"{metric}_values")
    if isinstance(values, list) and all(_is_number(v) for v in values):
        return [float(v) for v in values]
    return [float(summary[metric])] if _is_number(summary.get(metric)) else []


def read_arms(sources: Sequence[EvalSource], metrics: Sequence[str], baseline: str | None) -> list[Arm]:
    """One arm per source with the baseline first, the others in input order. The default baseline is the arm named ``baseline``, else the first source."""
    arms = [Arm(run_id(s), s, {m: _sample(s.summary(), m) for m in metrics}, _folds(s)) for s in sources]
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names):
        raise ValueError(f"arm names must be unique, got {names}.")
    if baseline and baseline not in names:
        raise KeyError(f"baseline {baseline!r} is none of the arms {names}.")
    first = names.index(baseline or "baseline") if (baseline or "baseline") in names else 0
    return [arms[first], *arms[:first], *arms[first + 1 :]]


def arm_color(index: int) -> str:
    """The colour of arm ``index``, cycling through the palette."""
    return _PALETTE[index % len(_PALETTE)]


def run_series(run: EvalSource, column: str, logger: str = "teia") -> tuple[list[float], list[float], str]:
    """``(x, y, x_unit)`` of one logger column: the epoch when the run logged several, else the step."""
    rows = [r for r in (run.curves() or {}).get(logger, []) if r.get(column) not in (None, "")]
    epochs = {r["epoch"] for r in rows if r.get("epoch") not in (None, "")}
    unit = "epoch" if len(epochs) > 1 else "step"
    by_x = {float(r[unit]): float(r[column]) for r in rows if r.get(unit) not in (None, "")}
    xs = sorted(by_x)
    return xs, [by_x[x] for x in xs], unit


def mean_band(source: EvalSource, column: str, *, interval: str, confidence: float, logger: str = "teia") -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """``(grid, mean, half, x_unit)`` of one arm: the runs of a fold average first, then the folds (or replicas) give the band."""
    units = [leaf_runs(m) for m in source.members()] if source.kind() != "run" else [[source]]
    series = [[run_series(run, column, logger) for run in unit] for unit in units]
    usable = [[(xs, ys) for xs, ys, _ in unit if len(xs) >= 2] for unit in series]
    usable = [unit for unit in usable if unit]
    if not usable:
        return None
    x_unit = next(u for unit in series for xs, _, u in unit if len(xs) >= 2)
    grid = np.unique([x for unit in usable for xs, _ in unit for x in xs])
    curves = np.array([np.mean([np.interp(grid, xs, ys) for xs, ys in unit], axis=0) for unit in usable])
    mean, n = curves.mean(axis=0), len(curves)
    if n < 2:
        return grid, mean, np.full_like(mean, np.nan), x_unit
    std = curves.std(axis=0, ddof=1)
    half = {"std": std, "sem": std / np.sqrt(n), "ci": t_crit(n - 1, confidence) * std / np.sqrt(n)}[interval]
    return grid, mean, half, x_unit


def delta_vs_baseline(arm: Arm, baseline: Arm, metric: str, confidence: float) -> Delta | None:
    """The paired difference when both arms share their folds and folds tables, else the Welch difference. None without data."""
    a, b = arm.sample[metric], baseline.sample[metric]
    if not a or not b:
        return None
    if len(a) == len(b) and is_paired(arm.folds, baseline.folds):
        return paired_delta(a, b, confidence=confidence)
    return welch_delta(a, b, confidence=confidence)
