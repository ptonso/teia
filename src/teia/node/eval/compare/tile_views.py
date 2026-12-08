"""
``tile_views`` comparison: the aggregated views of each arm side by side.

Source: common knowledge

Description:
  For every image an arm's ``eval/`` holds, one tile with a panel per arm. A view that fewer than
  two arms hold is not tiled, and an arm is never replaced by one of its runs
  (specs/eval/reducer.md#arm-comparison).
"""

from __future__ import annotations

import math
from pathlib import Path

from teia.base.eval import Comparison, EvalSource
from teia.node.eval.compare._shared import run_id
from teia.node.eval.view._shared import _display_label, plt

__all__ = ["TileViews"]


class TileViews(Comparison):
    """Config (``__init__``): ``max_cols`` (panels per row), ``exclude`` (image names to skip) and ``subdir`` (output folder, default ``tiles``)."""

    def __init__(self, *, max_cols: int = 3, exclude: tuple[str, ...] = (), subdir: str = "tiles") -> None:
        self.max_cols, self.exclude, self.subdir = max_cols, frozenset(exclude), subdir

    def compare(self, sources: list[EvalSource], out_dir: Path) -> list[Path]:
        names = sorted({png.name for s in sources for png in (Path(s.run_dir) / "eval").glob("*.png")} - self.exclude)
        written: list[Path] = []
        for name in names:
            panels = [(run_id(s), Path(s.run_dir) / "eval" / name) for s in sources if (Path(s.run_dir) / "eval" / name).is_file()]
            if len(panels) >= 2:
                written.append(self._tile(panels, Path(out_dir) / self.subdir / name))
        return written

    def _tile(self, panels: list[tuple[str, Path]], dst: Path) -> Path:
        cols = min(len(panels), self.max_cols)
        rows = math.ceil(len(panels) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.0 * rows), squeeze=False, constrained_layout=True)
        for ax, (title, png) in zip(axes.flat, panels):
            ax.imshow(plt.imread(png))
            ax.set_title(_display_label(title, width=34, max_lines=2), fontsize=9, weight="bold")
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#e2e8f0")
        for ax in axes.flat[len(panels) :]:
            ax.set_visible(False)
        fig.suptitle(f"{dst.stem} across arms", x=0.01, ha="left", fontsize=11, weight="bold")
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=160)
        plt.close(fig)
        return dst
