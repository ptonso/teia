"""``teia eval``: run the eval graph offline against one or more finished runs.

Never constructs a model, datamodule, or trainer. One run rebuilds its own ``eval/`` from its
capture store, a group reduces its members, and several arms, an experiment or a sweep drive ``Comparison`` nodes.

See packages/teia/specs/core/eval.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from teia.core.eval.arms import resolve_inputs
from teia.core.eval.compare_runner import run_compare
from teia.core.eval.runner import RunEvalSource, run_eval, run_group_eval, split_evalmodule
from teia.core.runtime.group_descriptor import run_dirs
from teia.core.utils import ensure_dir, teia_log, read_yaml

COMMAND_NAME = "eval"
HELP = "Re-run the eval graph offline against runs, groups, sweeps or an experiment."

_BUNDLES = Path(__file__).resolve().parents[1] / "conf" / "compare"


def register_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND_NAME, help=HELP)
    parser.add_argument(
        "--run-dir",
        action="append",
        default=[],
        dest="run_dirs",
        help="Run, group or sweep directory. Repeatable; several are compared as arms.",
    )
    parser.add_argument("--experiment", help="Directory whose run, group and sweep subdirectories are all evaluated.")
    parser.add_argument("--split", default="test", help="Capture split to evaluate (default: test).")
    parser.add_argument(
        "--output-dir",
        help="Where to write output. Defaults to <run-dir>/eval (run or group), <sweep>/compare, <experiment>/compare, or ./compare (several --run-dir).",
    )
    parser.add_argument(
        "--compare",
        dest="compare_path",
        help="Path to a YAML file with a top-level `compare:` node map that replaces the default bundle "
        "(core/conf/compare/default.yaml for arms, sweep.yaml for a sweep). Copy a bundle to add task-specific nodes.",
    )
    parser.set_defaults(_teia_handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    experiment = Path(args.experiment).resolve() if args.experiment else None
    inputs = resolve_inputs([Path(item).resolve() for item in args.run_dirs], experiment)
    kinds = {path: RunEvalSource(path, split=args.split).kind() for path in inputs}
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if len(inputs) == 1 and experiment is None:
        (path, kind), = kinds.items()
        if kind == "run":
            return _run_single(path, split=args.split, output_dir=output_dir)
        if kind == "group":
            _reduce_group(path, split=args.split, output_dir=output_dir)
            return 0

    arms = [path for path in inputs if kinds[path] != "sweep"]
    sweeps = [path for path in inputs if kinds[path] == "sweep"]
    for path in arms:
        if kinds[path] == "group" and not (path / "eval" / "summary.yaml").is_file():
            _reduce_group(path, split=args.split, output_dir=None)
    if arms:
        default_out = experiment / "compare" if experiment else Path.cwd() / "compare"
        _compare(arms, split=args.split, out_dir=output_dir or default_out, bundle=args.compare_path or _BUNDLES / "default.yaml")
    for sweep in sweeps:
        only = len(inputs) == 1
        _compare(
            [sweep],
            split=args.split,
            out_dir=(output_dir if only and output_dir else sweep / "compare"),
            bundle=(args.compare_path if only and args.compare_path else _BUNDLES / "sweep.yaml"),
        )
    return 0


def _print_written(paths: list[Path]) -> None:
    for path in paths:
        print(path)


def _run_single(run_dir: Path, *, split: str, output_dir: Path | None) -> int:
    source = RunEvalSource(run_dir, split=split)
    _, graph = split_evalmodule(source.config().get("evalmodule"))
    if not graph:
        teia_log("teia eval: no evalmodule nodes in this run's composed config", run_dir=str(run_dir))
        return 1
    out_dir = ensure_dir(output_dir or run_dir / "eval")
    written = run_eval(run_dir, graph=graph, split=split, out_dir=out_dir)
    paths = [path for node_paths in written.values() for path in node_paths]
    _print_written(paths)
    teia_log("teia eval complete", run_dir=str(run_dir), outputs=len(paths))
    return 0


def _reduce_group(group_dir: Path, *, split: str, output_dir: Path | None) -> None:
    first = run_dirs(group_dir)[0]
    _, graph = split_evalmodule(RunEvalSource(first, split=split).config().get("evalmodule"))
    if not graph:
        raise ValueError(f"No evalmodule nodes in the composed config of {group_dir}.")
    out_dir = ensure_dir(output_dir or group_dir / "eval")
    written = run_group_eval(group_dir, graph=graph, split=split, out_dir=out_dir)
    paths = [path for node_paths in written.values() for path in node_paths]
    _print_written(paths)
    teia_log("teia eval complete", run_dir=str(group_dir), outputs=len(paths))


def _compare(paths: list[Path], *, split: str, out_dir: Path, bundle: str | Path) -> None:
    compare = read_yaml(Path(bundle)).get("compare") or {}
    if not compare:
        raise ValueError(f"Empty compare graph in {bundle}.")
    written = run_compare(paths, compare=compare, split=split, out_dir=out_dir)
    _print_written(written)
    teia_log("teia eval compare complete", inputs=len(paths), outputs=len(written))
