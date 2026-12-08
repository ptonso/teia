"""Grouped train: ``runtime.n_folds`` folds and ``runtime.n_runs`` replicas of one config in one group directory.

See specs/core/runtime.md.
"""

from __future__ import annotations

from pathlib import Path

from teia.core.eval.runner import run_group_eval, split_evalmodule
from teia.core.runtime.composer import compose_overlay_config
from teia.core.runtime.engine import train_project
from teia.core.runtime.group_descriptor import write_group_descriptor
from teia.core.runtime.layout import resolve_runtime_layout
from teia.core.runtime.validate import validate_folds, validate_n_runs
from teia.core.utils import ensure_dir

__all__ = ["train_group", "is_grouped"]


def is_grouped(runtime: dict) -> bool:
    """Whether ``teia train`` writes a group for this runtime: replicas, or folds not yet narrowed to one."""
    return int(runtime["n_runs"]) > 1 or (int(runtime["n_folds"]) > 1 and runtime["fold"] is None)


def train_group(
    *,
    project_dir: Path | None,
    config_dir: Path | None,
    overrides: list[str],
    run_name: str | None,
    checkpoint: str | None,
    skip_post_test: bool,
    skip_report: bool,
    skip_export: bool | None,
    parent_dir: Path | None = None,
) -> Path:
    """Train fold ``i`` into ``<group>/fold_<i>`` with ``runtime.fold=i``, each fold a nested group when
    ``n_runs`` is above 1. A group without free folds trains replica ``i`` into ``<group>/rep_<i>`` with
    ``runtime.seed`` set to the base seed plus ``i``. The aggregate report follows the last member. A member
    failure propagates and leaves the group ``incomplete``."""
    resolved_project_dir = Path(project_dir or ".").resolve()
    config, _ = compose_overlay_config(project_dir=resolved_project_dir, config_dir=config_dir, overrides=overrides)
    validate_n_runs(config)
    validate_folds(config)
    runtime = config["runtime"]
    n_runs, n_folds, fold = int(runtime["n_runs"]), int(runtime["n_folds"]), runtime["fold"]
    base_seed, split_seed = int(runtime["seed"]), int(runtime["split_seed"])

    group_dir = ensure_dir(resolve_runtime_layout(config, resolved_project_dir, run_name, parent_dir=parent_dir).run_dir)
    descriptor = dict(n_runs=n_runs, n_folds=n_folds, fold=fold, base_seed=base_seed, split_seed=split_seed)
    write_group_descriptor(group_dir, status="incomplete", **descriptor)
    free_folds = n_folds > 1 and fold is None
    members = (
        [(f"fold_{i}", f"runtime.fold={i}") for i in range(n_folds)]
        if free_folds
        else [(f"rep_{i}", f"runtime.seed={base_seed + i}") for i in range(n_runs)]
    )
    for name, override in members:
        train = train_group if free_folds and n_runs > 1 else train_project
        train(
            project_dir=resolved_project_dir,
            config_dir=config_dir,
            overrides=[*overrides, override],
            run_name=name,
            checkpoint=checkpoint,
            skip_post_test=skip_post_test,
            skip_report=skip_report,
            skip_export=skip_export,
            parent_dir=group_dir,
        )

    settings, graph = split_evalmodule(config.get("evalmodule"))
    if graph and settings.enabled and not skip_report and not skip_post_test:
        run_group_eval(group_dir, graph=graph, split=settings.split)
    write_group_descriptor(group_dir, status="ok", **descriptor)
    return group_dir
