# Run, evaluate, infer, export

Every stage takes the same overrides as `train`. Only `train` reads the live project. `test`, `eval`, `infer` and `export` rebuild from the config snapshot saved inside the run directory, so they reproduce exactly what was trained, even if the project's config has changed since.

| Stage | Command | Notes |
|---|---|---|
| Train | `teia train task=<task> data_root=<dir>` | Also validates, tests and runs the evalmodule by default. `--skip-post-test` and `--skip-report` (skips eval) turn those off, `--export` adds an export bundle, and `--run-name` names the run. |
| Continue | `teia train --from-run-dir <run> --from-run-weights best <overrides>` | Starts a new run from a parent's snapshot and its weights (`best` when `--from-run-weights` is omitted), so the child continues the parent's training. Parallel arms never use it to share a config: they share a recipe. Cannot be combined with `--project-dir`. |
| Test | `teia test --run-dir <run>` | Also `--checkpoint` and `--skip-report` (skips eval). |
| Evaluate | `teia eval --run-dir <run>` | Rebuilds the eval outputs from captured predictions, with no model. A group directory reduces its replicas or folds. Repeat `--run-dir` (runs or groups) or give `--experiment <dir>` to compare arms into `compare/`, give a sweep directory for its response plots, and use `--split` to pick the captured split. |
| Infer | `teia infer --run-dir <run> [--src <input>] [--split <s>] [--dst <output>] [--render]` | Predicts with the trained model, in fp32. `--src` is a training layout (every split, or those `--split` names), one file, or a folder of files; without it, the run's `data_root`. Writes `predictions.jsonl` (one line per input, with its `source`) and `infer.yaml`; `--render` adds `render/` (image overlays, or a CSV of features, targets and predictions). |
| Export | `teia export --run-dir <run> --output-dir <dir>` | Writes a self-contained bundle (ONNX model plus the preprocessing and decoding it needs). |

Running `teia <stage> --help` lists the current flags.

To keep no weights, set `trainer.enable_checkpointing=false` (with the default `callbacks`; a group that defines a `ModelCheckpoint` still saves). The run then writes no `.ckpt` file, so `test`, `infer`, `export` and `--from-run-dir` have nothing to load. The eval of the finished run still happens.

## Where things land

The run directory is `runs/<project>/<experiment>/<run>/`, set by `project=`, `experiment=` and `run_name=` ([experiments](experiments.md) says how to choose them). With `runtime.n_runs` above 1, or a `folds` table of `fold_*` columns, that path is a group directory that holds `group.yaml`, an aggregate `eval/` and one member per `rep_<j>`, or per `fold_<k>` holding its `rep_<j>`, each a complete run. Each stage adds to the same directory:

- `config/`: the snapshot the later stages replay from;
- `logs/`: training logs;
- `eval/`: plots, tables and `summary.yaml`, whose scalars are the run's headline numbers;
- `artifacts/`: the run descriptor (`run.yaml`, which records `seed`, `fold`, `folds` and a hash of the table) and the capture store (the network's captured predictions);
- `infer/` and `export/`, once those stages have run.

## Chained and scripted runs

Multi-phase training is several `teia train` calls, each seeded from the previous run with `--from-run-dir` (a warm-up with a frozen part, then the full run, for example). For a study, plan the names with [experiments](experiments.md), keep the exact command lines in a script, and compare the runs with the final evaluation ([conclude](conclude.md)). Before a long run, use the cheap checks in [validate in layers](SKILL.md#ground-rules).
