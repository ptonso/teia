"""
``study_table`` comparison: mean, interval and difference to the baseline per arm and metric.

Source: common knowledge

Description:
  One row per arm and metric in a CSV, and a styled table image. The sample of an arm is its fold
  values (replica values without folds), the difference is paired across arms trained with the
  same folds, and a delta is coloured only for a metric whose direction is configured
  (specs/eval/reducer.md#arm-comparison).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path

from teia.base.eval import Comparison, EvalSource
from teia.node.eval.compare._arms import Arm, Direction, delta_vs_baseline, metric_keys, read_arms
from teia.node.eval.compare._stats import summarize
from teia.node.eval.view._shared import _display_label, plt

__all__ = ["StudyTable"]

_BETTER, _WORSE, _HEADER = "#d1f0e3", "#f6d5c2", "#1e293b"


def _fmt(value: float, *, signed: bool = False) -> str:
    return "" if math.isnan(value) else f"{value:+.3f}" if signed else f"{value:.3f}"


class StudyTable(Comparison):
    """Config (``__init__``):

    - ``metrics``: summary keys to report. Default: the numeric keys of the first source, up to ``max_metrics``.
    - ``maximize`` / ``minimize``: keys where higher / lower is better. Other keys are neutral.
    - ``interval``: ``std``, ``sem`` or ``ci`` (t-interval at ``confidence``).
    - ``baseline``: arm name every difference is taken against. Default: the arm named ``baseline``, else the first source.
    - ``filename``: stem of ``<stem>.csv`` and ``<stem>.png``.
    """

    def __init__(
        self,
        *,
        metrics: Sequence[str] | None = None,
        max_metrics: int = 6,
        maximize: Sequence[str] = (),
        minimize: Sequence[str] = (),
        interval: str = "ci",
        confidence: float = 0.95,
        baseline: str | None = None,
        filename: str = "study_table",
    ) -> None:
        self.metrics, self.max_metrics = metrics, max_metrics
        self.direction = Direction(frozenset(maximize), frozenset(minimize))
        self.interval, self.confidence, self.baseline, self.filename = interval, confidence, baseline, filename

    def compare(self, sources: list[EvalSource], out_dir: Path) -> list[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics = metric_keys(sources, self.metrics, self.max_metrics)
        arms = read_arms(sources, metrics, self.baseline)
        rows = [row for metric in metrics for row in self._rows(arms, metric)]
        csv_path = out_dir / f"{self.filename}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return [csv_path, self._draw(arms, metrics, rows, out_dir / f"{self.filename}.png")]

    def _rows(self, arms: list[Arm], metric: str) -> list[dict[str, object]]:
        rows = []
        for arm in arms:
            if not arm.sample[metric]:
                continue
            s = summarize(arm.sample[metric], interval=self.interval, confidence=self.confidence)
            d = None if arm is arms[0] else delta_vs_baseline(arm, arms[0], metric, self.confidence)
            rows.append(
                {
                    "metric": metric, "arm": arm.name, "n": s.n, "mean": s.mean, "std": s.std, "se": s.se,
                    "low": s.low, "high": s.high,
                    "delta": d.mean if d else "", "delta_low": d.low if d else "", "delta_high": d.high if d else "",
                    "paired": d.paired if d else "",
                }
            )
        return rows

    def _verdict(self, row: dict[str, object]) -> str | None:
        sign = self.direction.sign(str(row["metric"]))
        if not sign or row["delta"] == "" or math.isnan(row["delta_low"]) or row["delta_low"] <= 0.0 <= row["delta_high"]:
            return None
        return _BETTER if sign * float(row["delta"]) > 0 else _WORSE

    def _draw(self, arms: list[Arm], metrics: list[str], rows: list[dict[str, object]], dst: Path) -> Path:
        by_key = {(r["metric"], r["arm"]): r for r in rows}
        spread = {"std": "± std", "sem": "± s.e.", "ci": f"± {self.confidence:.0%} CI"}[self.interval]
        text, tint = [], []
        for arm in arms:
            line, colors = [_display_label(arm.name, width=20, max_lines=2)], ["white"]
            for metric in metrics:
                r = by_key.get((metric, arm.name))
                if r is None:
                    line.append("-")
                    colors.append("white")
                    continue
                cell = f"{_fmt(r['mean'])} {spread.split()[0]} {_fmt(r['high'] - r['mean'])}" if r["n"] > 1 else _fmt(r["mean"])
                if r["delta"] != "":
                    cell += f"\nΔ {_fmt(r['delta'], signed=True)}" + ("" if r["paired"] else " (unpaired)")
                line.append(cell)
                colors.append(self._verdict(r) or "white")
            text.append(line)
            tint.append(colors)
        fig, ax = plt.subplots(figsize=(max(7.0, 2.3 * (len(metrics) + 1)), 0.9 + 0.75 * (len(arms) + 1)))
        ax.axis("off")
        table = ax.table(cellText=text, colLabels=["arm", *[f"{m}\n(mean {spread})" for m in metrics]], cellColours=tint, loc="center", cellLoc="center", bbox=[0, 0, 1, 1], colWidths=[0.38, *[0.62 / len(metrics)] * len(metrics)])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if row == 0:
                cell.set_facecolor(_HEADER)
                cell.set_text_props(color="white", weight="bold")
            elif col == 0:
                cell.set_text_props(weight="bold", ha="left")
        note = f"Differences are against {arms[0].name}."
        if self.direction.maximize or self.direction.minimize:
            note += " Green is better and orange is worse where the interval excludes zero."
        ax.set_title(note, loc="left", fontsize=9, color="#475569", pad=8)
        fig.savefig(dst, dpi=170, bbox_inches="tight")
        plt.close(fig)
        return dst
