"""
``curve_bands`` comparison: each arm's logger curve as a mean with an interval band.

Source: common knowledge

Description:
  One panel per logged column. The runs of a fold average first, then the folds (or the replicas of
  a group without folds) give the band, so the band is the spread of the arm's sample. One legend
  below the panels names the arms (specs/eval/reducer.md#arm-comparison).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from matplotlib.ticker import MaxNLocator

from teia.base.eval import Comparison, EvalSource
from teia.node.eval.compare._arms import arm_color, leaf_runs, mean_band, read_arms
from teia.node.eval.view._shared import _display_label, plt

__all__ = ["CurveBands"]

_PREFIXES = ("train/", "val/")


class CurveBands(Comparison):
    """Config (``__init__``):

    - ``columns``: logger columns to draw. Default: the ``train/`` and ``val/`` columns with at least two points, an
      ``_epoch`` column replacing its ``_step`` twin, losses first, up to ``max_panels``.
    - ``interval`` and ``confidence`` as in :class:`~.study_table.StudyTable`. ``baseline`` orders the legend.
    - ``logger``: which logger's CSV to read (default ``"teia"``).
    """

    def __init__(
        self,
        *,
        columns: Sequence[str] | None = None,
        max_panels: int = 6,
        interval: str = "ci",
        confidence: float = 0.95,
        baseline: str | None = None,
        logger: str = "teia",
        max_cols: int = 3,
        filename: str = "curve_bands.png",
    ) -> None:
        self.columns, self.max_panels, self.interval, self.confidence = columns, max_panels, interval, confidence
        self.baseline, self.logger, self.max_cols, self.filename = baseline, logger, max_cols, filename

    def _columns(self, sources: list[EvalSource]) -> list[str]:
        if self.columns:
            return list(self.columns)
        names = {c for s in sources for run in leaf_runs(s) for row in (run.curves() or {}).get(self.logger, []) for c, v in row.items() if v not in (None, "") and c.startswith(_PREFIXES)}
        kept = sorted(c for c in names if not (c.endswith("_step") and f"{c[:-5]}_epoch" in names) and not c.rpartition("/")[2].startswith("lr"))
        return sorted(kept, key=lambda c: "loss" not in c)[: self.max_panels]

    def compare(self, sources: list[EvalSource], out_dir: Path) -> list[Path]:
        arms = read_arms(sources, [], self.baseline)
        bands = {(a.name, col): mean_band(a.source, col, interval=self.interval, confidence=self.confidence, logger=self.logger) for a in arms for col in self._columns(sources)}
        columns = [col for col in dict.fromkeys(c for _, c in bands) if any(bands[(a.name, col)] for a in arms)]
        if not columns:
            return []
        cols = min(len(columns), self.max_cols)
        fig, axes = plt.subplots(math.ceil(len(columns) / cols), cols, figsize=(4.8 * cols, 3.3 * math.ceil(len(columns) / cols) + 0.6), squeeze=False, constrained_layout=True)
        for ax, col in zip(axes.flat, columns):
            for index, arm in enumerate(arms):
                if (band := bands[(arm.name, col)]) is None:
                    continue
                grid, mean, half, x_unit = band
                ax.plot(grid, mean, color=arm_color(index), linewidth=1.8, label=_display_label(arm.name, width=30, max_lines=1))
                ax.fill_between(grid, mean - half, mean + half, color=arm_color(index), alpha=0.18, linewidth=0)
                ax.set_xlabel(x_unit, fontsize=8.5)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(col.removesuffix("_epoch").removesuffix("_step"), fontsize=10, weight="bold")
            ax.grid(True, alpha=0.3, linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes.flat[len(columns) :]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), frameon=False, fontsize=9)
        fig.suptitle(f"Training curves (mean, band: {self.interval} over folds or replicas)", x=0.01, ha="left", fontsize=11, weight="bold")
        dst = Path(out_dir) / self.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=170)
        plt.close(fig)
        return [dst]
