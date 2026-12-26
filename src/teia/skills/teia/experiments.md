# Name and plan experiments

A study is many runs, and the run directory is its record. Teia builds that record from three names, so decide them before writing the first command. Names that say what was tested let anyone, including you next week, read `runs/` without opening a config.

## State the plan first

Before proposing commands, write three lines and show them to the user:

- **Hypothesis**: one sentence, with the factor in it. "Augmentation improves validation F1 on the small split."
- **Varied**: the factor or factors that change between runs, and their levels. `aug: off, on`.
- **Controlled**: everything the user wants held fixed that the task default does not already fix. `lr=1e-3`, `batch_size=64`, `epochs=20`, the data root.

If the hypothesis has two factors you cannot name, the experiment is two experiments. Split it.

## The three names

`runs/<project>/<experiment>/<run>/`

| Name | What it holds | Example |
|---|---|---|
| `project` | The study: the question family, usually dataset plus task. Stable for weeks. | `metabric-survival` |
| `experiment` | One hypothesis, as a kebab-case slug built around the varied factor. Every run under it differs only in that factor. | `aug-vs-none`, `does-pretraining-help` |
| `run` | The varied level first, then the controls pinned away from the task default. | `aug-on_lr1e-3_bs64` |

Set them with `project=<p> experiment=<e> run_name=<r>`. These are ordinary overrides, so a script can append more overrides after them. The `--run-name` flag does the same and wins over `run_name=`. Place it before or after all the overrides, never between two of them. Name the comparison arm `baseline`, so every experiment has one.

Rules that keep `runs/` readable:

- **Seeds and folds never appear in a name.** `runtime.n_runs` and a folds table write `rep_<j>` and `fold_<k>` directories and record `seed`, `fold` and the table in `artifacts/run.yaml`.
- **One experiment, one varied set.** A run that changes a factor the hypothesis does not name belongs in another experiment.
- **The name carries every pinned control that differs from the task default**, and nothing else. Read the defaults with `teia train <overrides> -c job`.
- **A `_2` suffix on a run directory means two runs share a name.** Teia added it to avoid overwriting. Treat it as a missing factor in the name and rerun with a name that tells them apart.
- Names are slugified, so keep them to letters, digits, `-` and `_`. Write levels with their unit-free value (`lr1e-3`, `bs64`).

## Pick the machinery that matches the variance

| You want | Use | Result |
|---|---|---|
| Training noise (init, data order) | `runtime.n_runs=5` | `<run>/rep_0 ... rep_4`, mean and std in `<run>/eval` |
| Data noise, or a score that does not depend on one test split | `folds=folds.csv` ([cross-validation](#cross-validation)) | `<run>/fold_k/rep_0`, mean and std across folds |
| Both | `folds=folds.csv runtime.n_runs=3` | `<run>/fold_k/rep_j`, replicas averaged inside each fold first |
| A grid or random search over varied factors, selected on validation | `teia sweep` with sweep expressions (`optim.lr=1e-3,1e-4`) | `trial_<k>` directories and a `sweep.yaml` ledger |
| A factor that is not a config override (different code path, different data root, a baseline from another tool) | One scripted command per variant | One run per `run_name=`, command lines kept in the script |

When the runs have finished, close the study with the final evaluation ([conclude](conclude.md)). Train every arm on the same folds table so the evaluation can compare them fold by fold.

## Cross-validation

Folds come from the data, and Teia never makes a split. The project writes a folds table once, a CSV that says which split each item is in, fold by fold, and `teia train` reads it over one pool of data:

```csv
key,fold_0,fold_1,fold_2,fold_3,fold_4
patient-17_left,test,train,train,val,train
patient-17_right,test,train,train,val,train
patient-23_left,train,test,val,train,train
```

```bash
python scripts/prep_folds.py data/scans data/scans/folds.csv     # the project's split, written once
teia train task=vision-det data_root=data/scans folds=folds.csv \
  project=scans experiment=detector run_name=yolo-m_img1280 runtime.n_runs=3
```

- **`data_root` is the pool.** Nothing is copied or linked. The reader reads every item of the pool, ignoring any split folders it has, and each fold keeps the items its column names. `folds` is relative to `data_root`, or absolute.
- **`key` is the reader's item key**, the identity joins already use: the file stem for image, audio and yolo trees (an image and its label share one row), `file_name` for coco, the `id_col` value or the row number for rows (split files count in train, val, test order). A reader whose items are finer than what you split (the boxes of a photo) keys its rows by the unit, so its items stay together.
- **A cell is `train`, `val`, `test` or empty** (left out of that fold). Columns are `key` plus `fold_0 ... fold_<K-1>`; one `split` column instead defines the splits of a single run the same way.
- **Write the table in a prep script of the project**, because the split depends on the data: every item of one patient or site in one split, near-duplicates kept together, strata balanced. Keep the script with the study; the table is its record and can be diffed. A dataset that ships folds (a paper's `fold_0 ... fold_4` folders) becomes a pool plus a table with one conversion script.
- Preprocessing statistics fit on each fold's training split, so there is no leakage to manage.
- Any override may read `${runtime.fold}` and `${runtime.seed}`, for a per-fold or per-seed input such as a proposals file. When the prep's val split depends on the seed, write one table per seed and set `folds='folds_s${runtime.seed}.csv'`.
- `runtime.fold=<k>` trains only fold `k`, into the same group, so a scheduler can run folds in parallel. Rerunning the same command resumes the group: finished runs are kept, an unfinished one is trained again, and a larger `runtime.n_runs` adds replicas (seed 0 over every fold first, more seeds later).
- `teia train --from-run-dir <group>` continues every run of a group (a warmup then a finetune). `teia infer --run-dir <group> --split test` predicts every held-out fold, once per replica, and `${runtime.fold}` and `${runtime.seed}` resolve in `--src` and `--dst`.

A prep script per modality, each writing `folds.csv` next to the pool:

```python
# images grouped by subject: every photo of a subject lands in the same split
import csv, pathlib, random
stems = sorted(p.stem for p in pathlib.Path("data/pool").rglob("*.jpg"))
subjects = sorted({s.split("_")[0] for s in stems}); random.Random(0).shuffle(subjects)
fold_of = {subject: i % 5 for i, subject in enumerate(subjects)}
with open("data/pool/folds.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["key", *(f"fold_{k}" for k in range(5))])
    for s in stems:
        g = fold_of[s.split("_")[0]]
        w.writerow([s, *("test" if g == k else "val" if g == (k + 1) % 5 else "train" for k in range(5))])
```

```python
# rows with a group column: StratifiedGroupKFold, val from the next fold
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
frame = pd.read_csv("data/table/data.csv")
fold = pd.Series(0, index=frame.index)
for k, (_, test) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(frame, frame["label"], frame["patient"])):
    fold[test] = k
table = pd.DataFrame({"key": frame.index})
for k in range(5):
    table[f"fold_{k}"] = fold.map(lambda g: "test" if g == k else "val" if g == (k + 1) % 5 else "train")
table.to_csv("data/table/folds.csv", index=False)
```

For audio the keys are file stems as for images, and for coco the `file_name` of each image.

## Record the plan

Keep the commands of a study in one script whose header repeats the three plan lines. The script and the run directories together are the record, and the header tells a reader what the numbers are evidence for.
