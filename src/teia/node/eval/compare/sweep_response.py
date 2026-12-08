"""
``sweep_response`` comparison: how a sweep's score responds to each dimension.

Source: common knowledge

Description:
  Takes one sweep source (``sweep.yaml`` and its trials). Writes the trials ranked by score as a CSV,
  one scatter of the score per dimension with the best trial marked, and the objective curves of the
  best trials, read from each trial's logger series because a sweep skips the post-train report
  (specs/core/sweep.md#report).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from matplotlib.ticker import MaxNLocator, NullFormatter

from teia.base.eval import Comparison, EvalSource
from teia.node.eval.compare._arms import arm_color, mean_band
from teia.node.eval.compare._shared import override_map
from teia.node.eval.view._shared import plt

__all__ = ["SweepResponse"]


class SweepResponse(Comparison):
    """Config (``__init__``): ``top`` (best trials whose curves are drawn, default 3), ``max_cols`` and ``logger``."""

    def __init__(self, *, top: int = 3, max_cols: int = 3, logger: str = "teia") -> None:
        self.top, self.max_cols, self.logger = top, max_cols, logger

    def compare(self, sources: list[EvalSource], out_dir: Path) -> list[Path]:
        (sweep,) = sources
        if sweep.kind() != "sweep":
            raise ValueError(f"sweep_response needs one sweep directory, got a {sweep.kind()}: {sweep.run_dir}.")
        desc = sweep.descriptor()
        trials = sorted(desc["trials"], key=lambda t: t["score"] * (-1 if desc["mode"] == "max" else 1))
        dims = list(desc["dimensions"])
        params = {t["name"]: override_map(t["overrides"]) for t in trials}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = out_dir / "sweep_trials.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "trial", "score", "best", *dims])
            for rank, t in enumerate(trials, start=1):
                writer.writerow([rank, t["name"], t["score"], t["name"] == desc["best"], *(params[t["name"]].get(d, "") for d in dims)])
        return [csv_path, self._response(desc, trials, dims, params, out_dir / "sweep_response.png"), self._curves(sweep, desc, trials, out_dir / "sweep_curves.png")]

    def _response(self, desc: dict, trials: list[dict], dims: list[str], params: dict, dst: Path) -> Path:
        cols = min(len(dims), self.max_cols)
        fig, axes = plt.subplots(math.ceil(len(dims) / cols), cols, figsize=(4.6 * cols, 3.4 * math.ceil(len(dims) / cols)), squeeze=False, constrained_layout=True)
        for ax, dim in zip(axes.flat, dims):
            raw = [params[t["name"]].get(dim, "") for t in trials]
            try:
                xs = [float(v) for v in raw]
            except ValueError:
                levels = sorted(set(raw))
                xs = [levels.index(v) for v in raw]
                ax.set_xticks(range(len(levels)), levels)
            ys = [t["score"] for t in trials]
            ax.scatter(xs, ys, s=36, color=arm_color(0), alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
            best = next(i for i, t in enumerate(trials) if t["name"] == desc["best"])
            ax.scatter([xs[best]], [ys[best]], s=150, marker="*", color=arm_color(1), edgecolor="#0f172a", linewidth=0.8, zorder=4, label="best")
            if "log" in str(desc["dimensions"][dim]) and all(x > 0 for x in xs):
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())
            elif all(x == int(x) for x in xs):
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(dim, fontsize=10, weight="bold")
            ax.set_ylabel(desc["objective"], fontsize=8.5)
            ax.grid(True, alpha=0.3, linewidth=0.6)
        for ax in axes.flat[len(dims) :]:
            ax.set_visible(False)
        fig.suptitle(f"Sweep response ({desc['objective']}, {desc['mode']})", x=0.01, ha="left", fontsize=11, weight="bold")
        fig.savefig(dst, dpi=170)
        plt.close(fig)
        return dst

    def _curves(self, sweep: EvalSource, desc: dict, trials: list[dict], dst: Path) -> Path:
        by_name = {m.run_dir.name: m for m in sweep.members()}
        fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
        for rank, t in enumerate(trials):
            band = mean_band(by_name[t["name"]], desc["objective"], interval="std", confidence=0.95, logger=self.logger)
            if band is None:
                continue
            grid, mean, _, x_unit = band
            top = rank < self.top
            ax.plot(grid, mean, color=arm_color(rank) if top else "#94a3b8", linewidth=2.0 if top else 0.9, alpha=1.0 if top else 0.45, label=f"#{rank + 1} {t['name']} ({t['score']:.3g})" if top else None, zorder=3 if top else 2)
            ax.set_xlabel(x_unit, fontsize=8.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(desc["objective"], fontsize=8.5)
        ax.set_title(f"Trial curves, best {self.top} highlighted", loc="left", fontsize=10, weight="bold")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(True, alpha=0.3, linewidth=0.6)
        fig.savefig(dst, dpi=170)
        plt.close(fig)
        return dst
