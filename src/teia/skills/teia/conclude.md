# Close a study with the final evaluation

A study is several runs, and one run's `eval/summary.yaml` is a single draw. Replicas, cross-validation folds, several arms and sweeps exist to say how much a number moves and whether a difference exceeds that movement. The final evaluation is the step that turns the finished runs into that evidence. Teia produces it, so the numbers in your report come from `teia eval`, and you never average run directories by hand or in a notebook.

Do it once, after training ends and the configuration is frozen, whenever the work used `runtime.n_runs`, `runtime.n_folds`, several arms under one experiment, or `teia sweep`. A single plain run needs only its own `eval/`.

## Workflow

1. **Check that the arms are finished and comparable.** Each arm is a run directory under `runs/<project>/<experiment>/`, and a group's `group.yaml` says `status: ok`. Two arms are compared fold by fold only when they used the same `runtime.n_folds` and `runtime.split_seed`, which each run's `artifacts/run.yaml` records. Arms that differ there still compare, with a wider interval and the label `unpaired`. Retrain them with one seed when the question needs the tight comparison.
2. **Aggregate each arm.** `teia train` with `n_runs` or `n_folds` above 1 writes the arm's aggregate `eval/` unless `--skip-report` was given. When it was skipped, or the evalmodule changed, rebuild it with `teia eval --run-dir <arm>`. The comparison in the next step also reduces any arm that has no aggregate yet.
3. **Name the direction.** Decide which metric the hypothesis is about and whether higher or lower is better. Find the default bundle (`python -c "import teia.core, pathlib; print(pathlib.Path(teia.core.__file__).parent / 'conf/compare/default.yaml')"`), copy it next to the study script, and set `maximize: [<metric>]` or `minimize: [<metric>]` on `study_table` and `effect_forest`. Without a direction the report shows each difference and its interval and judges nothing, so you may not call an arm better from it.
4. **Run the evaluation.** `teia eval --experiment runs/<project>/<experiment> --compare <your bundle>` writes `<experiment>/compare/`. A sweep takes `teia eval --run-dir <sweep_dir>`, which writes its own `compare/`. A one-arm study takes the same `--experiment` command and gets its mean and interval. The command lists every file it wrote.
5. **Read what it wrote, then report.** Open `study_table.csv` and the images (`study_table.png`, `effect_forest.png`, `curve_bands.png`, `tiles/`). For the headline metric, report the baseline's mean with its interval, each arm's difference to the baseline with its interval, and whether that interval excludes zero. State `n` and what it counts.

## Reading the numbers

- **`n` counts folds.** Replicas inside a fold are averaged first, so an arm with 5 folds and 3 replicas has `n = 5`. An arm without folds has `n` equal to its replicas, and an arm with one run has a point and no interval.
- **Scale the claim to the interval.** An interval that contains zero is no evidence of a difference, and a difference outside it is evidence of that size only. Say "better by 0.05 (95% interval 0.02 to 0.08, 5 paired folds)", and avoid "improves" when the interval touches zero.
- **Say paired or unpaired.** The table carries the label for every difference, and it changes how much a given gap is worth.
- **Selection happens on validation, the report is on test.** Sweeps pick on the logged objective, and folds rotate validation while the test rows stay fixed. When the final test comparison is also what chooses the winner, the winning test number is optimistic, and the report says so.

## What the evaluation cannot cover

Folds trained one by one with `runtime.fold=<i>` are ordinary runs with no group, so the evaluation sees them as separate arms with no interval each. When the study needs a fold-level interval, train it with one `runtime.n_folds` command ([experiments](experiments.md#cross-validation)). When a scheduler forces separate fold runs, report each run and say that no aggregate exists.

The default bundle is task-agnostic. A metric that exists only for one task, or a plot a reader needs that it lacks, goes into your copy of the bundle as another node ([write-component](write-component.md) covers writing one).
