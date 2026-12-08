"""``group.yaml``: the identity of a group, a directory of ``rep_<i>`` replicas or ``fold_<i>`` folds.

See specs/core/runtime.md.
"""

from __future__ import annotations

from pathlib import Path

from teia.core.utils import read_yaml, write_yaml

__all__ = ["is_group_dir", "write_group_descriptor", "member_dirs", "run_dirs"]

_FILENAME = "group.yaml"


def is_group_dir(path: str | Path) -> bool:
    return (Path(path) / _FILENAME).is_file()


def write_group_descriptor(
    group_dir: str | Path,
    *,
    n_runs: int,
    base_seed: int,
    status: str,
    n_folds: int = 1,
    fold: int | None = None,
    split_seed: int = 42,
) -> Path:
    """A fold group (``n_folds`` above 1 and no fixed ``fold``) holds ``fold_<i>`` members, any other group ``rep_<i>``."""
    members = [f"fold_{i}" for i in range(n_folds)] if n_folds > 1 and fold is None else [f"rep_{i}" for i in range(n_runs)]
    payload = {
        "n_runs": n_runs,
        "n_folds": n_folds,
        "fold": fold,
        "base_seed": base_seed,
        "split_seed": split_seed,
        "members": members,
        "status": status,
    }
    return write_yaml(Path(group_dir) / _FILENAME, payload)


def member_dirs(group_dir: str | Path) -> list[Path]:
    """The member directories of a group in order; each must exist and is a run or a nested group."""
    group_dir = Path(group_dir)
    if not is_group_dir(group_dir):
        raise FileNotFoundError(f"{group_dir} is not a group directory (no {_FILENAME}).")
    dirs = [group_dir / name for name in read_yaml(group_dir / _FILENAME)["members"]]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        raise FileNotFoundError(f"group {group_dir} lacks member directories: {missing}.")
    return dirs


def run_dirs(path: str | Path) -> list[Path]:
    """The run directories under ``path`` in order: ``path`` itself when it is a run, else its members' runs."""
    if not is_group_dir(path):
        return [Path(path)]
    return [run for member in member_dirs(path) for run in run_dirs(member)]
