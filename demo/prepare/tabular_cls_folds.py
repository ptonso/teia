"""Write <root>/folds.csv for the 3-class table at <root>: its rows (train, val, test files in order) are the pool.

Row i holds fold id i % k. Fold k holds out the rows of id k as test and those of id k+1 as val. Usage:
tabular_cls_folds.py <root> [k]
"""

import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
n_rows = sum(len(list(csv.reader((root / f"{split}.csv").open()))) - 1 for split in ("train", "val", "test"))
with open(root / "folds.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["key", *(f"fold_{k}" for k in range(n_folds))])
    for i in range(n_rows):
        writer.writerow([i, *("test" if i % n_folds == k else "val" if i % n_folds == (k + 1) % n_folds else "train" for k in range(n_folds))])
print(f"{n_folds} folds of {n_rows} rows written to {root / 'folds.csv'}")
