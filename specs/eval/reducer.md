# Reducer Spec

Related: **Read first** [../core/eval](../core/eval.md), [../base/eval/nodes](../base/eval/nodes.md). **See also** [layout](layout.md), [../core/runtime](../core/runtime.md), [../core/cli](../core/cli.md).

## Overview

The reducer aggregates the metric results of the members (replicas or folds) in a group directory ([core/runtime](../core/runtime.md#replicated-runs)) into one result per `eval.*` key. It reads value shapes and never an atom's meaning, so it serves every metric. Views then render the reduced results once, and draw an interval wherever a std sibling is present.

Walk-through: `teia eval --run-dir <group>` builds the eval graph and runs its metric nodes against each run's capture store, collecting each run's `results`. The reducer folds the list of results key by key. In a fold group with replicas each fold first reduces its replicas to their means, and the folds then reduce into the sibling fields, so `f_values` holds one value per fold. The views run once over the reduced results and write into `<group>/eval/`.

Scenario: three replicas publish `eval.cls.confusion` with `accuracy` of 0.91, 0.93 and 0.92. The reduced dict holds `accuracy: 0.92`, `accuracy_std: 0.01` and `accuracy_values: [0.91, 0.93, 0.92]`. A `summary` view writes all three scalars, and a `ranked_bar` wired to a std-aware field draws whiskers.

## Language

- **member**: one `rep_i` or `fold_i` directory of a group. A replica is a run member.
- **reduced result**: the dict the reducer publishes under an `eval.*` key, with the shape of one replica's result plus sibling fields.
- **sibling fields**: for a reduced field `f`, `f_std` (sample std, ddof=1, `0.0` for one replica) and `f_values` (the per-replica values in replica order). The reduced result also carries `n_members`.
- **pass-through**: a field the reducer cannot align. It holds replica 0's value and `f_values` holds the per-replica list.

## Map

- `teia.core.eval.reduce`: the reducer. `teia.core.eval.runner`: the metric pass per replica and the single view pass over reduced results.
- Views that read siblings: `teia.node.eval.view.*` ([layout](layout.md)).

## Contracts

### Reduce rule

`reduce(results: list[dict[str, Any]], *, siblings: bool = True) -> dict[str, Any]` takes one `results` mapping per member, in member order, and returns the reduced mapping with the same keys. Each value reduces by shape:

| value in every replica | reduced `f` | siblings |
|---|---|---|
| number (not `bool`) | mean | `f_std`, `f_values` |
| array or nested list of numbers, equal shape | elementwise mean | `f_std`, `f_values` (stacked on axis 0) |
| list of dicts with equal length and equal non-numeric fields row by row | the same rows, each numeric field reduced as above | siblings inside each row |
| dict | recursion on its keys | siblings inside |
| equal non-numeric value (`str`, `bool`, names) | that value | none |
| anything else (unequal shape, unaligned rows, differing strings) | replica 0's value | `f_values` as the per-replica list |

The top level of every reduced dict also carries `n_members`, the member count. With `siblings=False` the reducer returns the means alone, which is how a fold group's replicas reduce before the folds do. One replica yields `f_std = 0.0`, so the same code path handles `n == 1`.

### View intervals

A view whose `render` declares a parameter `<kwarg>_std` receives it resolved from the same producer and field path as `<kwarg>`, with the leaf renamed `<leaf>_std`. The parameter is `None` when the sibling is absent, and the view renders without an interval. A view with no such parameter is unaffected by siblings. Shipped behavior:

- `table`: sibling numeric fields appear as extra columns.
- `summary`: sibling scalars are flat top-level fields, so `accuracy_std` is written beside `accuracy`.
- `ranked_bar`: error bars from its `values_std` parameter.
- `multi_curve_bundle`: curve dicts are rows, so the reduction puts `y_std` inside each curve and the view draws a band around `y` when it is present.

### Aggregate report

The group report is written to `<group>/eval/`. Each run's own `eval/` is unchanged. Per run, the metric nodes run and every metric's `after_pass` reruns its nodes (the threshold optimization's tuned pass) with the metrics alone; the group reduces the base results and each rerun's results over its members and renders each set of views once, the reruns into their own folder (`eval/threshold-opt/`). Every member must run the same reruns. The members' `walltime.yaml` reduce into the group's.

When `run_group_eval` writes to the default location:

- every nested group (a fold) writes its own views to `<fold>/eval/`, reduced over its replicas;
- a fold group writes `eval/pooled/`: for each replica index `j`, the test captures of `fold_*/rep_j` are read as one source, so each sample of the data appears once, the metrics run on it, the results reduce over `j` and the views render once. A metric that reads what has no meaning across folds (logger curves, episodes) is left out with the views that consume it. The folds must hold equal replica counts;
- a fold group whose folds all wrote a `summary.yaml` writes `eval/folds/`: the default study bundle with each fold as an arm, so the folds are compared side by side.

Passing an explicit `out_dir` writes only the top-level views.

Views that draw curves or matrices read the `_std` siblings of their input: `matrix_heatmap` annotates cells with `± std`, `multi_curve_bundle` and `threshold_curve` draw a band, `calibration_diagram` draws error bars, and `grouped_histogram` pools the per-member `_values`. Metrics that publish curves MUST publish them on a grid shared by all members (equal x values and length) so the reducer aligns them instead of passing them through.

### Arm comparison

An **arm** is one run or one group given to `teia eval` ([core/eval](../core/eval.md#teia-eval)). The study bundle compares arms, and every number in it comes from the arms' `eval/summary.yaml`, whose `<metric>_values` holds one value per fold (replicas already averaged within the fold) or one per replica when the arm has no folds. That list is the **sample** of the arm, and its length is `n`. The members of the groups are read for their descriptors only.

- **Interval.** Per arm and metric: the mean, the standard error `std/√n` with ddof=1, and the interval named by `interval`: `std`, `sem`, or `ci`, the two-sided Student-t interval at `confidence` with `n - 1` degrees of freedom. One value gives a point and no interval. Every plot draws the interval that `interval` names.
- **Pairing.** Two arms are paired when they have the same fold indices and every fold of both read folds tables of the same content (`folds_hash` in the run descriptors), so the same test data. A pair reports the mean and interval of the per-fold differences. Arms that are not paired report the Welch difference, and the table column `paired` says which one it is.
- **Direction.** No contract records whether a summary metric improves upward or downward, so the nodes take it as config: `metrics` (the summary keys to report, default every numeric key up to `max_metrics`), `maximize` and `minimize` (the keys where higher or lower is better). "Best" and the colour of a delta follow the direction. A key in neither list is neutral: the report shows its difference and interval, marks no best arm and colours no delta. A key in both lists raises.
- **Baseline.** The arm named by `baseline` is pinned first and is the reference of every delta. The default is the arm named `baseline`, else the first input.

The nodes of the default bundle ([layout](layout.md)):

| node | writes |
|---|---|
| `study_table` | the table of mean, standard error, interval, difference to the baseline and `paired` per arm and metric, as CSV and as an image |
| `effect_forest` | the difference to the baseline per metric with its interval and a zero line, arms sorted by effect, and the per-fold differences as dots for paired arms. A single arm writes nothing. |
| `curve_bands` | each arm's logger curve as the mean over its sample with a band, one panel per curve column |
| `tile_views` | one image per aggregated view under `tiles/`, with one panel per arm taken from `<arm>/eval/`. An arm without that file is left out of the tile, and a tile with fewer than two arms is not written. |

For a sweep ([core/sweep](../core/sweep.md#report)) the sweep bundle's `sweep_response` plots the score against each dimension and the curves of the best trials. A sweep source has one member per trial and `sweep.yaml` as its descriptor.

## Constraints

- The reducer MUST NOT branch on an atom, route or metric name, and MUST NOT import `teia.node.eval`.
- Sample std MUST use ddof=1.
- A mismatch of keys across replica `results` MUST raise `ValueError` naming the key. A mismatch of value shape MUST pass through and MUST NOT raise.
- A reduced result MUST keep the key set and nesting of one replica's result, plus siblings only.
- Metric nodes MUST NOT receive a reduced result as input. Metrics run per replica and views read the reduced results.
- A group with zero finished replicas MUST fail fast naming the group directory.
- Arm statistics MUST use the fold values of an arm, never every run of it, as the sample, and MUST NOT call two arms paired unless their fold indices and `folds_hash` values match.
- A comparison node MUST read a run only through its `EvalSource` and MUST NOT modify any file under a run directory.
- Unit tests (`tests/test_eval_reduce.py`) MUST cover scalar, array, aligned rows, unaligned rows, string equality, pass-through and one replica.
