# Swap components and build experiments

Once a task runs, most experiments are variations on it: another architecture, another optimizer, a different resolution, a learning-rate sweep. Teia lets you express each as a command-line change while everything else stays as the task set it. The contract does the safety work: any module in the task's folders speaks the task's contract, so it is a valid replacement by construction. Teia ships only the `linear_probe` netmodule of each task, so the architectures to swap between are the project's own, each written from the probe ([write-config](write-config.md)).

## The forms

Selections and overrides are ordinary Hydra syntax, given after the command, and they apply after the task's own choices. Placeholders below are filled with names from [inspect](inspect.md).

| Goal | Form |
|---|---|
| Run a task's probe | `task=<task>` |
| Replace a whole graph with another module for the task | `netmodule=<task>/<name>`, and likewise `datamodule=`. An evaluation is `evalmodule=<family>/<profile>` (for example `cls/default`), valid for any task whose contract captures that family's atoms |
| Replace one node inside a module and keep its wiring | `node/<graph>/<purpose>@<module>.<alias>=<leaf>`, for example `node/net/head@netmodule.head=<leaf>` |
| Replace a leaf mounted at the module's root (an optimizer, for instance) | `node/net/<purpose>@netmodule=<leaf>` |
| Point at the dataset | `data_root=<dir>` |
| Change a value that exists | `netmodule.lr=1e-3`, `datamodule.batch_size=16` |
| Check a setup on one batch of every stage | `--dry-run` |
| Work without a task (no contract check) | `datamodule=<x> netmodule=<y> evalmodule=<z>` |

A few things worth knowing:

- A node swap replaces the leaf's `_target_` and arguments and keeps the module's wiring. If the new leaf needs different `in` or `out`, override those in the same command, or write a module ([write-config](write-config.md)).
- A plain `key=value` whose key does not exist prints a warning about a typo. That usually means a wrong path, so read it. Do not silence it with `+` or `++`: write the key into a leaf, module or preset instead ([write-config](write-config.md#avoid-)).
- The name of the key to override is what `config show` prints. Networks that require a particular input declare it in their own config (for example under `input:`), and the datamodule reads it, so switching architectures can switch the input with it. Look at the module before assuming a datamodule knob.
- A module from another task's folder is accepted when it satisfies the selected contract. Pre-flight names the key that does not.

## A good rhythm for one experiment

1. **List the candidates** in the task's folders, and read two or three of them ([inspect](inspect.md)) so that the choice is informed instead of alphabetical.
2. **Write the command** with the smallest set of overrides that expresses the idea.
3. **Check what it changes**: `teia config explain <overrides>` should show only the groups you meant to change, and `teia train <overrides> -c job` lets you read the composed result of the module you swapped ([validate in layers](SKILL.md#ground-rules)).
4. **Run the one-batch pre-flight**, then the real run ([run](run.md)).

## Several runs

To compare configurations, plan the study first ([experiments](experiments.md)): the hypothesis, the varied factor and the controls decide `project=`, `experiment=` and `run_name=`. Seeds are `runtime.n_runs`, cross-validation is `runtime.n_folds`, and a search over values is `teia sweep`; script one command per variant only for what those cannot express, and keep the exact command lines in the script, which is the record of the experiment. Compare finished runs with the final evaluation ([conclude](conclude.md)). Multi-stage training is a chain of runs, each seeded from the previous one ([run](run.md)).

When no combination of existing parts expresses the idea, the next step is [write-config](write-config.md), and only after that [write-component](write-component.md).
