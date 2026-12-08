"""``group.yaml``: the identity of a group, a directory of ``rep_<i>`` replicas or ``fold_<i>`` folds.

See specs/core/runtime.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from teia.core.utils import read_yaml, write_yaml

__all__ = ["is_group_dir", "read_group_descriptor", "write_group_descriptor", "member_dirs", "run_dirs"]

_FILENAME = "group.yaml"


def is_group_dir(path: str | Path) -> bool:
    return (Path(path) / _FILENAME).is_file()


def read_group_descriptor(group_dir: str | Path) -> dict[str, Any]:
    return read_yaml(Path(group_dir) / _FILENAME)


def write_group_descriptor(group_dir: str | Path, *, members: list[str], status: str, **fields: Any) -> Path:
    """Write ``members`` (in order), ``status`` (``ok`` once every member finished, else ``incomplete``) and the
    group's identity ``fields`` (``n_runs``, ``n_folds``, ``base_seed``, ``data_root``, ``config_hash``, ...)."""
    return write_yaml(Path(group_dir) / _FILENAME, {**fields, "members": members, "status": status})


def member_dirs(group_dir: str | Path) -> list[Path]:
    """The member directories of a group in order; each must exist and is a run or a nested group."""
    group_dir = Path(group_dir)
    if not is_group_dir(group_dir):
        raise FileNotFoundError(f"{group_dir} is not a group directory (no {_FILENAME}).")
    dirs = [group_dir / name for name in read_group_descriptor(group_dir)["members"]]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        raise FileNotFoundError(f"group {group_dir} lacks member directories: {missing}.")
    return dirs


def run_dirs(path: str | Path) -> list[Path]:
    """The run directories under ``path`` in order: ``path`` itself when it is a run, else its members' runs."""
    if not is_group_dir(path):
        return [Path(path)]
    return [run for member in member_dirs(path) for run in run_dirs(member)]
