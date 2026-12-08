"""The folds table: which split each item of the pool belongs to, in one plain run or in every fold of a group.

See specs/core/datamodule.md#folds. The table is the project's: teia never makes or changes a split.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

__all__ = ["folds_path", "fold_count", "folds_hash", "split_of"]

_SPLITS = ("train", "val", "test")


def folds_path(config: dict[str, Any], project_dir: Path) -> Path | None:
    """The config's ``folds`` table: an absolute path as is, a relative one under the resolved ``data_root``."""
    folds = config.get("folds")
    if folds is None:
        return None
    path = Path(str(folds))
    if path.is_absolute():
        return path
    root = Path(str(config["data_root"]))
    root = root if root.is_absolute() else Path(project_dir) / root
    return (root.parent if root.is_file() else root) / path


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """The split columns (``split``, or ``fold_0 ... fold_<K-1>``) and the rows of a valid table."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    splits = columns[1:]
    if columns[:1] != ["key"] or not (splits == ["split"] or splits == [f"fold_{k}" for k in range(len(splits))]) or not splits:
        raise ValueError(f"{path}: a folds table has the columns key and split, or key and fold_0 ... fold_<K-1>; got {columns}.")
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: the key {next(k for k in keys if keys.count(k) > 1)!r} appears twice.")
    if bad := sorted({row[c] for row in rows for c in splits} - {*_SPLITS, ""}):
        raise ValueError(f"{path}: split values are train, val, test or empty; got {bad}.")
    return splits, rows


def fold_count(path: Path) -> int:
    """``K`` for a table of ``fold_*`` columns, ``0`` for a table with one ``split`` column."""
    splits, _ = _read(path)
    return 0 if splits == ["split"] else len(splits)


def split_of(path: Path, fold: int | None) -> dict[str, str]:
    """Each key's split in fold ``fold`` (the ``split`` column when ``None``); keys left out of it are absent."""
    splits, rows = _read(path)
    if (fold is None) != (splits == ["split"]) or (fold is not None and fold >= len(splits)):
        raise ValueError(f"{path} holds {splits}: runtime.fold={fold} selects none of them.")
    column = "split" if fold is None else f"fold_{fold}"
    return {row["key"]: row[column] for row in rows if row[column]}


def folds_hash(path: Path) -> str:
    """The identity of a table's content, so two runs that read equal tables are known to share their splits."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
