"""CSV writer: one row per inferred sample.

Source: common knowledge

Description:
  Writes ``predictions.csv`` with one column per ``in`` atom, named by its key without ``capture.``
  (``capture.cls.label`` → ``cls.label``). A vector atom spreads over ``<name>_<j>`` columns,
  named by class when ``meta.class_names`` is also an input, which also maps ``label`` indices to
  names. An input of row records (``item.row``) spreads into its cells and targets, so a row
  reads features, target and predictions side by side. Rows follow the inference order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from teia.base.data import Writer
from teia.base.schema import Record


class CsvWriter(Writer):
    """``([item.row,] capture.* atoms[, meta.class_names]) → dst/predictions.csv``."""

    def __init__(self, *, filename: str = "predictions.csv") -> None:
        self.filename = filename

    def __call__(self, *inputs: Any, dst: Path) -> list[Path]:
        import pandas as pd

        named = dict(zip(self.in_key, inputs))
        class_names = [str(name) for name in named.pop("meta.class_names", [])]
        columns: dict[str, Any] = {}
        for key, value in named.items():
            name = key.removeprefix("capture.")
            if isinstance(value, list) and value and isinstance(value[0], Record):
                columns.update(pd.DataFrame([{**r.cells, **r.target} for r in value]).to_dict("list"))
                continue
            array = np.asarray(value)
            if array.ndim <= 1:
                columns[name] = [class_names[int(v)] for v in array] if name.endswith(".label") and class_names else array
                continue
            flat = array.reshape(array.shape[0], -1)
            labels = class_names if len(class_names) == flat.shape[1] else [str(j) for j in range(flat.shape[1])]
            columns.update({f"{name}_{label}": flat[:, j] for j, label in enumerate(labels)})
        path = Path(dst) / self.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns).to_csv(path, index=False)
        return [path]


__all__ = ["CsvWriter"]
