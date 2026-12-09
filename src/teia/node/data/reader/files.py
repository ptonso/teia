"""``FilesReader`` — split/subdir file globber keyed by stem (image or label streams).

The generic file-per-item reader for the split-prefixed ``<root>/<split>/<subdir>/<glob>`` layout used by
yolo/coco/labelme datasets. Emits ``(stem, path)`` so a downstream ``join`` aligns image + label streams.

Source: common knowledge

Description:
  See the module summary above.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from teia.base.data import Reader
from teia.base.data.cache import IndexCacheMixin

from teia.node.data._paths import canonical_split_id, resolve_root

_SPLIT_DIRS = {"train": ["train"], "val": ["val", "valid", "validation"], "test": ["test"]}


class FilesReader(Reader, IndexCacheMixin):
    """Glob files under ``<root>/<split>/<subdir>`` keyed by stem (image or label stream)."""
    cache_subdir = "vision-index"

    def __init__(self, *, subdir: str = "images", glob: str = "*", root: str | None = None) -> None:
        self.subdir = subdir
        self.glob = glob
        self.root = root
        self.data_root: str | None = None
        self.project_dir: str | None = None
        self.image_size: Any = None

    def _root(self) -> Path:
        return resolve_root(self.root, data_root=self.data_root, project_dir=self.project_dir)

    def _split_dir(self, split: str) -> Path | None:
        root = self._root()
        tree = self.tree(root)
        for name in _SPLIT_DIRS.get(canonical_split_id(split), [split]):
            candidate = root / name / self.subdir
            if tree.is_dir(candidate):
                return candidate
        return None

    def cache_roots(self) -> list[Path]:
        dirs = [d for split in _SPLIT_DIRS for d in [self._split_dir(split)] if d is not None]
        return dirs or [self._root()]

    def cache_key_parts(self) -> tuple:
        return (str(self._root()), self.subdir, self.glob, "files")

    def iter_instances(self, src: Path) -> Iterable[tuple[Any, Any]]:
        """One file, or every file under a folder that matches ``glob``, keyed by stem as in a split."""
        for path in [src] if src.is_file() else sorted(p for p in src.rglob(self.glob) if p.is_file()):
            yield path.stem, str(path)

    def source_of(self, key: Any, raw: Any) -> str:
        return str(raw)

    def iter_pool(self) -> Iterable[tuple[Any, Any]]:
        """The split folders' files, or the files under ``<root>/<subdir>`` of a pool with no split folder."""
        if any(self._split_dir(split) is not None for split in ("train", "val", "test")):
            yield from super().iter_pool()
            return
        root = self._root()
        tree = self.tree(root)
        for path in tree.glob(root / self.subdir, self.glob):
            yield path.stem, str(tree.resolve(path))

    def iter_split(self, split: str) -> Iterable[tuple[Any, Any]]:
        directory = self._split_dir(split)
        if directory is None:
            return
        tree = self.tree(self._root())
        for path in tree.glob(directory, self.glob):
            yield path.stem, str(tree.resolve(path))
