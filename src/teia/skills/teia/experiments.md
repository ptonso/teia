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

Set them with `project=<p> experiment=<e> run_name=<r>`. These are ordinary overrides, so a script can append more overrides after them. The `--run-name` flag does the same and wins over `run_name=`, but argparse needs it after every override. Name the comparison arm `baseline`, so every experiment has one.

Rules that keep `runs/` readable:

- **Seeds and folds never appear in a name.** `runtime.n_runs` and `runtime.n_folds` write `rep_<j>` and `fold_<i>` directories and record `seed`, `fold` and `split_seed` in `artifacts/run.yaml`.
- **One experiment, one varied set.** A run that changes a factor the hypothesis does not name belongs in another experiment.
- **The name carries every pinned control that differs from the task default**, and nothing else. Read the defaults with `teia train <overrides> -c job`.
- **A `_2` suffix on a run directory means two runs share a name.** Teia added it to avoid overwriting. Treat it as a missing factor in the name and rerun with a name that tells them apart.
- Names are slugified, so keep them to letters, digits, `-` and `_`. Write levels with their unit-free value (`lr1e-3`, `bs64`).

## Pick the machinery that matches the variance

| You want | Use | Result |
|---|---|---|
| Training noise (init, data order) | `runtime.n_runs=5` | `<run>/rep_0 ... rep_4`, mean and std in `<run>/eval` |
| Data noise, or a score that does not depend on one validation split | `runtime.n_folds=5` | `<run>/fold_0 ... fold_4`, mean and std across folds |
| Both | `runtime.n_folds=5 runtime.n_runs=3` | `<run>/fold_i/rep_j`, replicas averaged inside each fold first |
| A grid or random search over varied factors, selected on validation | `teia sweep` with sweep expressions (`optim.lr=1e-3,1e-4`) | `trial_<k>` directories and a `sweep.yaml` ledger |
| A factor that is not a config override (different code path, different data root, a baseline from another tool) | One scripted command per variant | One run per `run_name=`, command lines kept in the script |

When the runs have finished, close the study with the final evaluation ([conclude](conclude.md)). Train every arm with one `runtime.split_seed` so the evaluation can compare them fold by fold.

## Cross-validation

`runtime.n_folds=k` partitions the train and val rows into `k` folds. Fold `i` is the validation split and the other folds train. The test rows are fixed: they are the same for every fold and are never in a training or validation split, so a fold run is comparable with a plain run.

- It needs a reader that derives its splits (the tabular readers do). Readers whose splits come from the folder layout, such as image and audio folders, reject `n_folds` above 1. For those, build the folds into the layout and run one named run per fold.
- With explicit `train` and `val` files, Teia pools them and re-folds. With one `source` file, it carves the test rows first, then folds the rest.
- `runtime.split_seed` draws the partition. A different value is a different cross-validation (repeated CV), and it is a sweep dimension. Keep `runtime.seed` for training randomness.
- Stratify with `datamodule.rows.split_controls.stratify_by=<column>` when classes are unbalanced (`rows` is the reader in the tabular datamodules).
- Preprocessing statistics fit on each fold's training rows, so there is no leakage to manage.
- `runtime.fold=<i>` trains only fold `i` as an ordinary run, which is how a scheduler runs folds in parallel. Give each its own `run_name=` (`fold-2`) in that case, and read what [conclude](conclude.md#what-the-evaluation-cannot-cover) says about them.
- `--from-run-dir` cannot continue a group.

```bash
teia train task=tabular-cls data_root=data/study \
  project=metabric-survival experiment=aug-vs-none run_name=aug-on_lr1e-3 \
  optim.lr=1e-3 runtime.n_folds=5 runtime.n_runs=3
```

## Record the plan

Keep the commands of a study in one script whose header repeats the three plan lines. The script and the run directories together are the record, and the header tells a reader what the numbers are evidence for.
