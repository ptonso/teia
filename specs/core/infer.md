# Inference Spec

Related: **Read first** [runtime](runtime.md), [data_graph](data_graph.md). **See also** [module/capture_map](module/capture_map.md), [export](export.md), [module/activation_route](module/activation_route.md).

## Overview

`teia infer` is the standalone, modality-agnostic prediction stage. It serves two jobs with one interface: predicting a whole dataset for a pipeline, and predicting one instance (one image, one row) to inspect a model. Inference is the run's data graph rewired to `--src`: the readers that feed the model, the trained `preprocess` subgraph, the trained module, and optionally the writer nodes that render the predictions. A single instance is a size-1 dataset.

It is dataset prediction only. Stream mode (an engine as source) is a separate stage and does not route through the infer runner.

Walk-through: teia loads the saved config, replays overrides, forces fp32 unless `trainer.precision` is overridden, and rebuilds the datamodule and module. `bind_inference` prunes the data graph to what the model reads and roots its readers at `--src`. One Lightning `trainer.predict` runs `predict_step` (`forward → activate → postprocess` over every activation node, read through the netmodule's `capture:` map). The `capture.*` atoms of each input go to one line of `predictions.jsonl`, and with `--render` to the datamodule's writer nodes.

## Language

- **canonical artifact**: the machine-readable `predictions.jsonl`, one line per input.
- **source**: the input a line came from, given by the reader (`Reader.source_of`): a file path, or `<file>#<row>` for a row of a table.
- **training layout**: the on-disk form the run's reader reads in training (a yolo split tree, a class-folder tree, a COCO json, CSVs per split). Inference reads it split by split.
- **bare instances**: one file or a folder of the reader's raw items (images, audio clips, a CSV or Parquet with the training columns), with no split layout. Inference reads them through `Reader.iter_instances`.
- **prediction route**: the activation-node `forward → activate → postprocess` path shared by infer, capture and ONNX export, read through the `capture:` map ([module/capture_map](module/capture_map.md)).
- **infer graph**: the data graph pruned to the ancestors of the batch fields the task contract does not mark `target`, over `--src`.
- **render**: the modality-specific view of the predictions, written by the datamodule's writer nodes into `<dst>/render/`: an image overlay for vision, a CSV of features, targets and predictions for tabular.

## Map

- Runner: `teia.core.infer`, called from `infer_project` in [runtime](runtime.md).
- The datamodule protocol (`bind_inference`, `inference_sources`, `predict_dataloader`, `write_predictions`, `predict_ctx_builder`): [datamodule](datamodule.md).
- The reader hooks (`has_layout`, `iter_instances`, `source_of`) and writers: [base/data/nodes](../base/data/nodes.md).
- Atom extraction: [module/capture_map](module/capture_map.md).

## Contracts

### Interface

```bash
teia infer --run-dir R [--src <training layout | file | folder>] [--split S ...] [--dst D] [--render] [overrides...]
```

- `--src` resolves from the current directory. Without it, inference reads the run's `data_root` as its training layout, through its `folds` table when it has one: the pool split by column `fold_<runtime.fold>` (or `split`), so `--split test` over a fold group predicts every held-out fold. With `--src` the table is ignored, since its keys name items of the training pool; `folds=<table>` as an override reads the pool through another table.
- A training layout is read split by split, every split by default; a repeatable `--split` restricts it. A split outside `train`, `val`, `test` fails fast.
- Bare instances refuse `--split`.
- `--dst` (alias of `--output-dir`) defaults to `<run-dir>/infer/<src name>`, or `<run-dir>/infer/data_root` without `--src`.
- Inference runs in fp32 (`trainer.precision=32-true`) unless the overrides set `trainer.precision`.
- `--run-dir` may be a group ([runtime](runtime.md#cross-validated-runs)): every run of it predicts in turn. `--src` and `--dst` may interpolate `${runtime.fold}` and `${runtime.seed}`, resolved against each run's composed runtime. A `--dst` without them receives each run at its place in the group (`D/fold_<k>/rep_<j>`), and without `--dst` each run writes its own default.

### Outputs

- `predictions.jsonl`: one line per input, in predict order, holding `source`, `split` (training layout only), `fold` (folds table only) and every `capture.*` atom of that input in the original coordinates.
- `infer.yaml`: the run directory, checkpoint, `src`, `splits`, the number of inputs and `meta.class_names`.
- `render/` with `--render` only: what each writer node writes. Writers receive one value per input for every `capture.*`, `batch.*` and `item.*` key their `in` names (a ragged atom as that input's instances, an `item.*` key from the input's deterministic item workspace), plus `meta.*`.

### Flow

Load saved config → replay overrides (plus fp32) → with `--src`, set `data_root` to it → rebuild the datamodule and module → `datamodule.bind_inference(src, splits)` → load the run's fitted datamodule artifacts → `trainer.predict` over `datamodule.predict_dataloader()` (checkpoint loaded; the host merges `infer.ctx` with per-batch restore values from `predict_ctx_builder`, so decoded atoms land in original coordinates) → `CaptureMap` turns each batch into `capture.*` atoms → one `predictions.jsonl` line per input, led by `datamodule.inference_sources()` → `infer.yaml` → with `--render`, `datamodule.write_predictions` into `render/`.

### Inference graph

`bind_inference` keeps the ancestors of every batch field the contract does not mark `target`. The walk does not enter `target`- or `augment`-phase nodes or writers, except a join, which keeps input `i` only when its output `i` is needed. A kept node reading a key only dropped nodes produce receives `None`, and a batch field no kept collate fills is `None`. The kept readers are rebuilt at `--src`, so no index or frame of the training data is reused. The mode follows the first kept reader: its `has_layout()` picks the training layout, otherwise `iter_instances(src)`. Several kept readers are aligned by the graph's join (`inner` or `left`). The planning pass seeds no training split, and every stateful node takes its fitted state from the run's artifacts, so inference reads no training data.

A graph with a plan-stage reshape (tabular-forecast windows) gives each window the source `<src>#<window index>`.

The source is the run directory. The export bundle carries its own `runtime/run.py --src <file|folder> --dst D`, which writes the same `predictions.jsonl` lines keyed by the bundle's outputs ([export](export.md)).

## Constraints

- A writer node MUST read predictions only through `capture.*` keys, and a key it names that inference does not produce fails fast.
- The infer runner MUST NOT branch per modality. The datamodule's readers and writers bring the modality.
- A reader without a bare form MUST fail fast on bare input, and a reader whose items need annotations (`CocoReader` or `LabelmeReader` with an extension) has none.
- A datamodule lacking `bind_inference` MUST fail fast under `teia infer`.
- A stream-mode run (its data graph has an engine) has no per-sample prediction dataset, so `teia infer` MUST fail fast on it.
