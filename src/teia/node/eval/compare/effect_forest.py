"""
``effect_forest`` comparison: the difference of every arm to the baseline, with its interval.

Source: common knowledge

Description:
  One panel per metric. Each arm other than the baseline is a row with its difference, the
  interval and, for paired arms, the per-fold differences as dots. A zero line marks no effect, and
  rows are coloured only for a metric whose direction is configured (specs/eval/reducer.md#arm-comparison).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from teia.base.eval import Comparison, EvalSource
from teia.node.eval.compare._arms import Arm, Direction, delta_vs_baseline, metric_keys, read_arms
from teia.node.eval.compare._stats import Delta
from teia.node.eval.view._shared import _display_label, plt

__all__ = ["EffectForest"]

_NEUTRAL, _BETTER, _WORSE = "#0072B2", "#009E73", "#D55E00"


class EffectForest(Comparison):
    """Config (``__init__``): ``metrics``, ``max_metrics``, ``maximize``, ``minimize``, ``confidence`` and ``baseline`` as
    in :class:`~.study_table.StudyTable`, ``max_cols`` (panels per row) and ``filename``. A single arm has no baseline to compare with and writes nothing."""

    def __init__(
        self,
        *,
        metrics: Sequence[str] | None = None,
        max_metrics: int = 6,
        maximize: Sequence[str] = (),
        minimize: Sequence[str] = (),
        confidence: float = 0.95,
        baseline: str | None = None,
        max_cols: int = 3,
        filename: str = "effect_forest.png",
    ) -> None:
        self.metrics, self.max_metrics = metrics, max_metrics
        self.direction = Direction(frozenset(maximize), frozenset(minimize))
        self.confidence, self.baseline, self.max_cols, self.filename = confidence, baseline, max_cols, filename

    def compare(self, sources: list[EvalSource], out_dir: Path) -> list[Path]:
        if len(sources) < 2:
            return []
        metrics = metric_keys(sources, self.metrics, self.max_metrics)
        arms = read_arms(sources, metrics, self.baseline)
        cols = min(len(metrics), self.max_cols)
        rows = math.ceil(len(metrics) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, (1.3 + 0.55 * (len(arms) - 1)) * rows), squeeze=False, constrained_layout=True)
        for ax, metric in zip(axes.flat, metrics):
            self._panel(ax, arms, metric)
        for ax in axes.flat[len(metrics) :]:
            ax.set_visible(False)
        fig.suptitle(f"Difference to {arms[0].name} ({self.confidence:.0%} interval, filled marker paired, hollow Welch)", x=0.01, ha="left", fontsize=11, weight="bold")
        dst = Path(out_dir) / self.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=170)
        plt.close(fig)
        return [dst]

    def _color(self, metric: str, delta: Delta) -> str:
        sign = self.direction.sign(metric)
        if not sign or math.isnan(delta.low) or delta.low <= 0.0 <= delta.high:
            return _NEUTRAL
        return _BETTER if sign * delta.mean > 0 else _WORSE

    def _panel(self, ax, arms: list[Arm], metric: str) -> None:
        sign = self.direction.sign(metric) or 1
        deltas = [(arm, d) for arm in arms[1:] if (d := delta_vs_baseline(arm, arms[0], metric, self.confidence))]
        deltas.sort(key=lambda item: sign * item[1].mean)
        for y, (arm, d) in enumerate(deltas):
            color = self._color(metric, d)
            if d.paired:
                diffs = np.asarray(arm.sample[metric]) - np.asarray(arms[0].sample[metric])
                ax.scatter(diffs, np.full(len(diffs), y), s=12, color=color, alpha=0.35, zorder=2)
            if not math.isnan(d.low):
                ax.hlines(y, d.low, d.high, color=color, linewidth=2.2, zorder=3)
            ax.scatter([d.mean], [y], s=48, color=color if d.paired else "white", edgecolor=color, linewidth=1.6, zorder=4)
        ax.axvline(0.0, color="#334155", linewidth=1.0)
        low, high = ax.get_xlim()
        pad = 0.08 * (high - low)
        ax.set_xlim(min(low, -pad), max(high, pad))
        ax.set_yticks(range(len(deltas)), [_display_label(arm.name, width=24, max_lines=2) for arm, _ in deltas])
        ax.set_ylim(-0.6, len(deltas) - 0.4)
        ax.set_title(metric, fontsize=10, weight="bold")
        ax.grid(True, axis="x", alpha=0.3, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
