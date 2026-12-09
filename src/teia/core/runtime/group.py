"""Grouped train: the folds of a folds table and ``runtime.n_runs`` replicas of one config in one group directory.

See specs/core/runtime.md#cross-validated-runs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from teia.core.eval.runner import run_group_eval, split_evalmodule
from teia.core.runtime.composer import compose_overlay_config, compose_run_config_tree
from teia.core.runtime.engine import train_project
from teia.core.datamodule.folds import fold_count, folds_path
from teia.core.runtime.group_descriptor import is_group_dir, read_group_descriptor, run_dirs, write_group_descriptor
from teia.core.runtime.layout import resolve_runtime_layout
from teia.core.runtime.run_descriptor import run_descriptor_path
from teia.core.runtime.validate import validate_folds, validate_n_runs
from teia.core.utils import ensure_dir, read_yaml

__all__ = ["continue_group", "is_grouped", "train_group"]

_NOT_HASHED = ("runtime.fold=", "runtime.n_runs=")


def is_grouped(config: dict[str, Any], project_dir: Path) -> bool:
    """Whether ``teia train`` writes a group: replicas, a chosen fold, or a folds table of ``fold_*`` columns."""
    runtime = config["runtime"]
    return int(runtime["n_runs"]) > 1 or runtime["fold"] is not None or _n_folds(config, project_dir) > 0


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
    """Train every fold of the folds table (``fold_<k>/rep_<j>``, ``runtime.fold=k``), or only ``runtime.fold``, or
    the replicas of one run (``rep_<j>``). Replica ``j`` runs with ``runtime.seed`` set to the base seed plus
    ``j``. A rerun with the same overrides resumes the group: finished members are kept, unfinished ones are
    trained again from scratch, and a larger ``n_runs`` adds replicas. The aggregate report runs once every member
    has finished. A member failure propagates and leaves the group ``incomplete``."""
    project = Path(project_dir or ".").resolve()
    config, _ = compose_overlay_config(project_dir=project, config_dir=config_dir, overrides=overrides)
    base, _ = compose_overlay_config(project_dir=project, config_dir=config_dir, overrides=[*overrides, "runtime.fold=null"])
    validate_n_runs(config)
    validate_folds(config)
    fold, base_seed = config["runtime"]["fold"], int(config["runtime"]["seed"])
    n_folds = _n_folds(base, project)
    if fold is not None and fold >= n_folds:
        raise ValueError(f"runtime.fold={fold} needs a folds table with a fold_{fold} column, and folds={base.get('folds')!r} holds {n_folds} folds.")

    group_dir = resolve_runtime_layout(base, project, run_name, parent_dir=parent_dir, reuse=True).run_dir
    config_hash = _hash(overrides)
    n_runs = max(int(config["runtime"]["n_runs"]), int(_previous(group_dir, config_hash).get("n_runs", 1)))
    identity = dict(n_runs=n_runs, n_folds=n_folds, base_seed=base_seed, data_root=str(base["data_root"]), folds=base.get("folds"), config_hash=config_hash)
    reps = [f"rep_{j}" for j in range(n_runs)]
    seeds = [f"runtime.seed={base_seed + j}" for j in range(n_runs)]
    if n_folds:
        write_group_descriptor(ensure_dir(group_dir), members=[f"fold_{k}" for k in range(n_folds)], status="incomplete", **identity)
        for k in range(n_folds):
            write_group_descriptor(ensure_dir(group_dir / f"fold_{k}"), members=reps, status="incomplete", n_runs=n_runs, base_seed=base_seed, fold=k)
        targets = [(group_dir / f"fold_{k}" / rep, [*overrides, f"runtime.fold={k}", seed]) for k in ([fold] if fold is not None else range(n_folds)) for rep, seed in zip(reps, seeds)]
    else:
        write_group_descriptor(ensure_dir(group_dir), members=reps, status="incomplete", **identity)
        targets = [(group_dir / rep, [*overrides, seed]) for rep, seed in zip(reps, seeds)]

    for run_dir, member_overrides in targets:
        _train_member(
            run_dir,
            project_dir=project,
            config_dir=config_dir,
            overrides=member_overrides,
            checkpoint=checkpoint,
            skip_post_test=skip_post_test,
            skip_report=skip_report,
            skip_export=skip_export,
        )
    _settle(group_dir, config, skip_post_test=skip_post_test, skip_report=skip_report)
    return group_dir


def continue_group(
    *,
    from_group: Path,
    overrides: list[str],
    run_name: str | None,
    checkpoint: str | None,
    from_run_weights: str,
    skip_post_test: bool,
    skip_report: bool,
    skip_export: bool | None,
) -> Path:
    """Continue every run of ``from_group`` into the run at the same place of a new group (``fold_k/rep_j`` from
    ``fold_k/rep_j``), each as ``teia train --from-run-dir <member>`` would, or with ``runtime.fold=k`` the runs of
    ``fold_k`` alone. Resumes like ``train_group``."""
    from_group = Path(from_group).resolve()
    fold = next((item.split("=", 1)[1] for item in reversed(overrides) if item.lstrip("+~").startswith("runtime.fold=")), "null")
    leaves = run_dirs(from_group if fold == "null" else from_group / f"fold_{fold}")
    config, *_ = compose_run_config_tree(run_dir=leaves[0], overrides=overrides)
    project = Path(str(config["__project_dir__"])).resolve()
    group_dir = resolve_runtime_layout(config, project, run_name, reuse=True).run_dir
    config_hash = _hash([str(from_group), *overrides])
    _previous(group_dir, config_hash)
    _mirror(from_group, group_dir, from_run_dir=str(from_group), config_hash=config_hash)
    for leaf in leaves:
        _train_member(
            group_dir / leaf.relative_to(from_group),
            overrides=overrides,
            checkpoint=checkpoint,
            from_run_dir=leaf,
            from_run_weights=from_run_weights,
            skip_post_test=skip_post_test,
            skip_report=skip_report,
            skip_export=skip_export,
        )
    _settle(group_dir, config, skip_post_test=skip_post_test, skip_report=skip_report)
    return group_dir


def _train_member(run_dir: Path, **train: Any) -> None:
    if _finished(run_dir, train["skip_post_test"]):
        return
    if run_dir.exists():
        shutil.rmtree(run_dir)
    train_project(**train, run_name=run_dir.name, parent_dir=run_dir.parent)


def _finished(run_dir: Path, skip_post_test: bool) -> bool:
    path = run_descriptor_path(run_dir)
    if not path.is_file():
        return False
    descriptor = read_yaml(path)
    return descriptor.get("status") == "ok" and {"train", *(() if skip_post_test else ("test",))} <= set(descriptor.get("stages") or [])


def _settle(group_dir: Path, config: dict[str, Any], *, skip_post_test: bool, skip_report: bool) -> None:
    """Mark each group ``ok`` once all its runs finished, and run the aggregate report of a finished group."""
    if not _mark(group_dir, skip_post_test):
        return
    settings, graph = split_evalmodule(config.get("evalmodule"))
    if graph and settings.enabled and not skip_report and not skip_post_test:
        run_group_eval(group_dir, graph=graph, split=settings.split)


def _mark(group_dir: Path, skip_post_test: bool) -> bool:
    descriptor = read_group_descriptor(group_dir)
    done = [_mark(group_dir / m, skip_post_test) if is_group_dir(group_dir / m) else _finished(group_dir / m, skip_post_test) for m in descriptor["members"]]
    write_group_descriptor(group_dir, **{**descriptor, "status": "ok" if all(done) else "incomplete"})
    return all(done)


def _mirror(source: Path, target: Path, **identity: Any) -> None:
    descriptor = read_group_descriptor(source)
    write_group_descriptor(ensure_dir(target), **{**descriptor, **identity, "status": "incomplete"})
    for member in descriptor["members"]:
        if is_group_dir(source / member):
            _mirror(source / member, target / member)


def _previous(group_dir: Path, config_hash: str) -> dict[str, Any]:
    """The descriptor of the group being resumed, ``{}`` for a new one. Refuses a folder that is no group or a
    group of other overrides."""
    if not group_dir.exists():
        return {}
    if not is_group_dir(group_dir):
        raise FileExistsError(f"{group_dir} exists and is not a group: pick another --run-name.")
    previous = read_group_descriptor(group_dir)
    if previous.get("config_hash") != config_hash:
        raise ValueError(f"{group_dir} is a group of other overrides: resume it with the same overrides (runtime.fold and runtime.n_runs may differ) or pick another --run-name.")
    return previous


def _hash(items: list[str]) -> str:
    kept = [item for item in items if not item.lstrip("+~").startswith(_NOT_HASHED)]
    return hashlib.sha1(json.dumps(kept).encode()).hexdigest()[:12]


def _n_folds(config: dict[str, Any], project_dir: Path) -> int:
    table = folds_path(config, project_dir)
    return 0 if table is None else fold_count(table)
