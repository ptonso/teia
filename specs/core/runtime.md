# Runtime Spec

Related: **Read first** [overview](overview.md), [config](config.md). **See also** [deps](deps.md), [eval](eval.md), [infer](infer.md), [export](export.md), [datamodule](datamodule.md).

## Overview

The Lightning execution engine in `teia.core`. It turns a composed config or a saved run snapshot into an executed `train`, `test`, `infer`, `export` or `eval` stage, produces the run layout, and enforces the safety guards.

The runtime always bootstraps through Hydra: the installed package is the source of truth and the project's configs are one of its plugins. The public contract is the routed datamodule and module surface, not task-specific stage runners.

Walk-through: every stage composes or rehydrates a config, validates it, applies the RAM guard, builds the datamodule and module, loads a checkpoint, runs, and performs follow-on work. `train` snapshots only the project plugin's configs. The other stages re-compose from that snapshot and replay the saved training overrides before any stage-specific overrides.

## Language

- **stage**: `train`, `test`, `infer`, `export` or `eval`.
- **run layout**: the directory fields a run resolves (`run_dir`, `config_dir`, `logs_dir`, `eval_dir`, `infer_dir`, `export_dir`, `artifacts_dir`) under `runs_root` and `cache_root`.
- **group**: the directory holding the members of one grouped train (`fold_i` folds, or `rep_i` replicas), with its own `group.yaml` and aggregate `eval/`. A fold of a group with replicas is itself a group.
- **replica**: one `rep_i` run of a group, a complete run directory.
- **fold**: one `fold_i` member of a cross-validated train. Its val rows are fold `i` of the train+val pool and its train rows are the rest. The test rows are the same for every fold.
- **run path**: `runs_root/<project>/<experiment>/<run>`, the parts `run_parts` names, where `project`, `experiment` and `run` are the config aliases of `project_name`, `experiment_name` and `run_name`.
- **ram_guard**: the host-RAM watchdog applied before datamodule and module instantiation.
- **determinism mode**: `runtime.determinism.mode`, the core-owned policy for deterministic algorithms.

## Map

- `teia.core.runtime.engine`: the stage entrypoints. `composer`, `validate`, `layout`, `memory`, `determinism`, `hooks` and `run_descriptor` sit beside it. `group` (`train_group`) and `group_descriptor` (`group.yaml`) hold grouped runs (replicas and folds).
- Stage details: [infer](infer.md), [export](export.md), [eval](eval.md). Config inputs: [config](config.md).

## Contracts

### Entrypoints

`train_project(...)`, `test_project(...)`, `infer_project(...)` and `export_project(...)` in `teia.core.runtime.engine`. Composed config inputs are the root path fields and the `datamodule`, `netmodule`, `trainer`, `runtime`, `callbacks`, `loggers`, `eval`, `train`, `test`, `infer` and `export` groups.

### Stage flows

- **train**: fresh from the installed packages, or continued from `from_run_dir/config/conf/` (replaying parent overrides). Validate `data_root`, resolve a new child run, snapshot the project plugin's `conf/` ([config](config.md#run-snapshot)) plus `composed.yaml`, `overrides.yaml` and `hydra.yaml`, build, load the parent checkpoint when continuing, fit, resolve the downstream checkpoint, then optionally test, run the eval graph and export.
- **test**: rehydrate the snapshot, rebuild, load the checkpoint, run the capture pass, run the eval graph.
- **eval**: rehydrate one or more snapshots and run the eval graph offline from each run's capture store, with no model, datamodule or trainer (see [cli](cli.md)).
- **infer**: rehydrate in fp32, rebind the datamodule to the input source, predict, and write `infer/<src name>/predictions.jsonl` and `infer.yaml` (or under `--dst`), plus `render/` with `--render` ([infer](infer.md)).
- **export**: rehydrate, rebuild the module, load the checkpoint, extract the inference graph and runtime metadata, and write an ONNX-first bundle.

### Run path

A fresh train resolves `run_dir` as `runs_root` joined with the slugs of `run_parts` (default `[project, experiment, run]`). An entry is an alias (`project`, `experiment`, `run`), a dotted config path or a literal. The run part is `--run-name`, else `run_name`, else a timestamp. An existing directory gets a `_2`, `_3` suffix, so a suffixed directory means two runs shared a name. Names follow the `experiments` guide of the teia skill: `project` is the study, `experiment` one hypothesis and `run` the varied factors plus pinned controls. Seeds and folds never appear in a name.

### Replicated runs

With `runtime.n_runs` above 1 and no folds table of `fold_*` columns, `teia train` resolves one group directory through the usual run-parts rules, then trains replica `j` in `<group>/rep_<j>` with the override `runtime.seed=<base seed + j>`, a concrete integer. The base seed is the composed `runtime.seed`. Each replica is a complete run (its own snapshot, `run.yaml`, checkpoints, capture store and post-train report), so `test`, `infer`, `export` and `eval` accept a `rep_j` unchanged. Once every member has finished, the group writes its aggregate report ([eval](eval.md#group-reduction)), unless the report is skipped.

With `n_runs` equal to 1, no `runtime.fold` and no `fold_*` table, no group exists and the run directory is the one described by the run layout.

```
<group>/
  group.yaml         members, n_runs, n_folds, base_seed, data_root, folds, config_hash, status
  rep_0/ ... rep_<n-1>/
  eval/              the aggregate report
```

### Cross-validated runs

Folds come from the data. A `folds` table with `fold_0 ... fold_<K-1>` columns ([datamodule](datamodule.md#folds)) makes `teia train` write a fold group over the pool at `data_root`: replica `j` of fold `k` trains in `<group>/fold_<k>/rep_<j>` with `runtime.fold=<k>` and `runtime.seed=<base seed + j>`. A fold always holds its replicas, also with `n_runs` equal to 1, so a group can grow replicas later. The replica seed is the same in every fold, so the folds differ only in data. Teia never makes or changes a split.

`runtime.fold=<k>` selects the table's column `fold_<k>` in every stage, so `test`, `infer` and `export` of a member read its fold. Any config value may interpolate `${runtime.fold}` and `${runtime.seed}` to pick a per-fold or per-seed input (a proposals file, a checkpoint). `folds` itself may interpolate `${runtime.seed}` when the prep writes one table per seed (`folds_s${runtime.seed}.csv`); the fold count is read from the table of the base seed.

```
<group>/
  group.yaml         members fold_0 ... fold_<K-1>, n_runs, n_folds, base_seed, data_root, folds, config_hash, status
  fold_<k>/
    group.yaml       members rep_0 ... rep_<n-1>, fold
    rep_<j>/         a run
    eval/            fold k, reduced over its replicas
  eval/              the experiment, reduced over folds; pooled/ and folds/ (see eval/reducer)
```

`artifacts/run.yaml` of every run records `seed`, `fold`, `folds` and `folds_hash` (a hash of the table's content), so no consumer parses a directory name and two runs are known to share splits.

### Resuming and partial groups

The group directory is the run directory of the call, without the `_2` suffix: a call on an existing group resumes it. A member whose `run.yaml` is `ok` with the `train` stage (and `test` unless the post-train test is skipped) is kept. Any other member directory is removed and trained again from scratch. A larger `n_runs` adds replicas, and `n_runs` never shrinks a group. `runtime.fold=<k>` with a folds table trains only `fold_<k>`, into the same group, so several jobs can train the folds of one group in parallel and a later call without `runtime.fold` completes it. `group.yaml` records `config_hash`, a hash of the call's overrides without `runtime.fold` and `runtime.n_runs`; a call with other overrides on an existing group raises. A group is `ok` once every member is, and only then writes its aggregate report.

### Continuing a group

`teia train --from-run-dir <group>` writes a new group of the same shape and continues every run from the run at the same place (`fold_k/rep_j` from `fold_k/rep_j`), as `--from-run-dir <run>` does for one run, with the call's overrides on top. `runtime.fold=<k>` continues the runs of `fold_<k>` alone, so a fold trained on its own can be continued before the other folds exist. It resumes like a fresh group. `--from-run-dir` on a member run continues that run alone, as an ordinary run.

### Checkpoint selection

A stage loads an explicit `--checkpoint`, else `<stage>.checkpoint`, else the `ModelCheckpoint` file named by `test.weights` (`core/conf/test/default.yaml`). The post-train test and export use the same resolution after fit. `test.weights: best` (default) takes `best`, then `last`. `test.weights: last` takes the final weights, and a run with checkpoints but no `last` one raises `FileNotFoundError` instead of falling back to `best`. It is for runs whose `best` is picked by a biased monitor, such as an online training return. Any other value raises `ValueError`.

### Running without weights

`trainer.enable_checkpointing=false` trains without writing any weight file. The `trainer` group is passed unchanged to `lightning.Trainer`, and `core/conf/trainer/default.yaml` lists the key together with `limit_train_batches`, `limit_val_batches` and `limit_test_batches`, so a plain override sets each. With the default `callbacks` group, which holds no `ModelCheckpoint`, Lightning then skips its implicit last-epoch checkpoint, and the run holds no `.ckpt` or `.pt` file. `best_checkpoint`, `last_checkpoint` and `report_checkpoint` in `artifacts/stages/*.json` are `null`. The post-train test and the eval graph still run, on the in-memory final weights. The fitted data-transform state under `artifacts/`, the capture store and the logs are still written.

Stages that load weights from the run have nothing to load: `teia test`, `teia infer`, `teia export` and `--from-run-dir` continuation need an explicit `--checkpoint` or `--from-run-weights`. The override is incompatible with the `callbacks/fitness` and `callbacks/online` groups, because Lightning raises `MisconfigurationException` when a `ModelCheckpoint` is in the callbacks list. Those groups reduce what is stored through `callbacks.checkpoint.save_last` and `callbacks.checkpoint.save_weights_only`. `save_top_k: 1` is already the smallest count that still saves a best checkpoint.

### Pre-flight validation

`validate_composed_config` runs before any instantiation and also gates the eval plane. Every eval node's dependencies must be importable and its `in` keys must have a producer. Both checks run before `trainer.fit`, so a mis-wired or un-installable plot fails in seconds (see [eval](eval.md), [deps](deps.md)).

### Determinism

Deterministic behavior is runtime-wide. `runtime.determinism.mode` applies to all stages. `prefer` (default) maps to PyTorch `warn_only=True` and Lightning `deterministic="warn"`. `force` uses strict deterministic algorithms and enriches PyTorch errors with override guidance. `stochastic` disables enforcement and emits a terminal warning.

### RAM guard

`runtime.ram_guard` applies to all stages. The default (`core/conf/runtime/default.yaml`) is `total_percent` at `0.8` of `MemTotal` with `warn_fraction: 0.9`. `usable_percent` (of `MemAvailable`), `gb` and `none` are also supported. It warns every 10 s once RSS reaches `warn_fraction` of the limit and hard-exits once RSS crosses it. It polls process RSS on a thread and never uses `RLIMIT_AS`, which would break CUDA's virtual reservations.

## Constraints

- Relative path fields MUST resolve against `project_dir`.
- A saved run that no longer sits where it was trained (copied from another machine, or its folder moved) MUST keep its project, `runs_root` and `cache_root` at the places they had relative to the run.
- Continued `teia train` MUST reject a change to `datamodule._target_` or `netmodule._target_` (`ValueError` from `_validate_continued_train_compatibility`).
- Continued `teia train` MUST raise `FileNotFoundError` when the parent run holds no checkpoint and no `--checkpoint` is given.
- `data_root` existence MUST be validated before any snapshot is written, and a missing path raises `FileNotFoundError`. A `<scheme>:<id>` value is exempt and the engine node rejects an unknown scheme or id when it opens.
- Packs and project configs MUST NOT set `trainer.deterministic`. Teia derives it from `runtime.determinism.mode`.
- `trainer.benchmark=true` MUST be rejected when the determinism mode is `force` or `prefer`.
- The engine MUST NOT hold the module or datamodule alive for the eval pass. Eval nodes read the capture store, never live objects.
- Fallback checkpoint search MUST exclude `export/` and `infer/`.
- A run with `trainer.enable_checkpointing=false` MUST still complete fit, the post-train test and the eval graph, and MUST record its checkpoint paths as `null`.
- A group directory MUST hold only `group.yaml`, `eval/` and `rep_<i>/` or `fold_<i>/` directories, and a member MUST NOT read another member's files. A fold group MUST nest its replicas (`fold_<k>/rep_<j>`), also for one replica.
- Replica seeds MUST be distinct, and the seed of replica `i` MUST be the base seed plus `i`.
- A failed member MUST stop the group and MUST NOT leave a `group.yaml` with status `ok`.
- `runtime.fold` MUST be unset or the index of a `fold_*` column of the folds table, and raises before training starts otherwise, as does a `runtime.fold` without such a table.
- Teia MUST NOT derive, change or check the content of a split. The folds are the project's.
- Resuming a group MUST keep every finished member untouched and MUST refuse a call whose overrides (without `runtime.fold` and `runtime.n_runs`) differ from the group's.
- Optional dependency checks are lazy: only the encountered non-core target closure is validated before stage build, and suggestions are enriched only after a dependency-shaped failure.
- Instantiation errors MUST include the dotted config path and the attempted `_target_`. A hook object that is neither callable nor exposes `run()` emits a `UserWarning` and is skipped.
