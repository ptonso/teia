"""``links.tsv``: the files a data root holds besides the ones on disk.

A root may hold a ``links.tsv`` of ``<path under the root><TAB><target>`` lines. Each line adds the file ``<path>`` to
the root's tree, so a reader sees the real files and the links as one tree, and a producer need not copy or link
every file. A target is absolute, or relative to the folder of ``links.tsv``. See teia:base/data/nodes.md#links.

Source: common knowledge

Description:
  See the module summary above.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path, PurePosixPath

__all__ = ["LINKS_FILE", "FileTree"]

LINKS_FILE = "links.tsv"


class FileTree:
    """The files under ``root``: those on disk and the ``links.tsv`` entries, keyed by their path under the root.

    Every method takes and returns paths under ``root``; ``resolve`` maps one to the file that holds its bytes.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.manifest = self.root / LINKS_FILE
        self.entries = self._read() if self.manifest.is_file() else {}
        self._children: dict[Path, set[str]] = {}
        for path in self.entries:
            for parent in path.relative_to(self.root).parents:
                self._children.setdefault(self.root / parent, set()).add(path.relative_to(self.root / parent).parts[0])

    def _read(self) -> dict[Path, Path]:
        entries: dict[Path, Path] = {}
        for number, line in enumerate(self.manifest.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split("\t")
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"{self.manifest}:{number}: a line is '<path under the root><TAB><target>'; got {line!r}.")
            virtual = PurePosixPath(parts[0])
            if virtual.is_absolute() or ".." in virtual.parts:
                raise ValueError(f"{self.manifest}:{number}: the path {parts[0]!r} must stay under the root.")
            path = self.root / virtual
            target = Path(os.path.normpath(self.manifest.parent / parts[1]))
            if path in entries:
                raise ValueError(f"{self.manifest}:{number}: the path {parts[0]!r} appears twice.")
            if os.path.lexists(path):
                raise ValueError(f"{self.manifest}:{number}: the path {parts[0]!r} is also a file on disk.")
            if not target.is_file():
                raise FileNotFoundError(f"{self.manifest}:{number}: the target {target} of {parts[0]!r} is not a file.")
            entries[path] = target
        return entries

    @property
    def manifests(self) -> list[Path]:
        """The ``links.tsv`` that shapes this tree, for a cache signature; empty without one."""
        return [self.manifest] if self.entries else []

    def resolve(self, path: Path) -> Path:
        """The file that holds the bytes of ``path``: the target of an entry, or ``path`` itself."""
        return self.entries.get(path, path)

    def is_dir(self, path: Path) -> bool:
        return path.is_dir() or path in self._children

    def names(self, directory: Path) -> list[str]:
        """The sorted names directly under ``directory``, on disk or linked."""
        real = os.listdir(directory) if directory.is_dir() else []
        return sorted({*real, *self._children.get(directory, ())})

    def files(self, directory: Path, extensions: set[str]) -> list[Path]:
        """Sorted files under ``directory`` (recursive, through linked folders) whose suffix is in ``extensions``."""
        real = (Path(folder) / name for folder, _, names in os.walk(directory, followlinks=True) for name in names)
        linked = (path for path in self.entries if path.is_relative_to(directory))
        return sorted({path for path in (*real, *linked) if path.suffix.lower() in extensions})

    def glob(self, directory: Path, pattern: str) -> list[Path]:
        """Sorted files directly under ``directory`` whose name matches ``pattern``, on disk or linked."""
        real = (path for path in directory.glob(pattern) if path.is_file())
        linked = (path for path in self.entries if path.parent == directory and fnmatch.fnmatch(path.name, pattern))
        return sorted({*real, *linked})
