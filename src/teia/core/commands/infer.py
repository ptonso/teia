from __future__ import annotations

import argparse
from pathlib import Path

from teia.core.commands._runtime import add_snapshot_runtime_args, dump_cfg
from teia.core.runtime.composer import compose_run_config_tree
from teia.core.runtime.engine import infer_project
from teia.core.runtime.group_descriptor import is_group_dir, run_dirs
from teia.core.utils import read_yaml


COMMAND_NAME = "infer"
HELP = "Run the infer stage of a run, or of every run of a group."


def register_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND_NAME, help=HELP)
    add_snapshot_runtime_args(parser)
    parser.add_argument(
        "--src",
        help="Input to predict: a training layout the run's reader reads, one file, or a folder of files. "
        "Default: the run's data_root. Relative paths resolve from the current directory. For a group, "
        "${runtime.fold} and ${runtime.seed} are resolved per run.",
    )
    parser.add_argument(
        "--split",
        action="append",
        dest="splits",
        help="Split of a training layout to predict. Repeatable; default every split.",
    )
    parser.add_argument("--render", action="store_true", help="Also run the datamodule's writer nodes into <dst>/render/.")
    parser.add_argument(
        "--dst",
        help="Destination of predictions.jsonl, infer.yaml and render/ (alias of --output-dir; --dst wins). "
        "Default: <run-dir>/infer/<src name>. For a group: a path with ${runtime.fold} or ${runtime.seed} is resolved "
        "per run, any other path receives each run at its place in the group (D/fold_k/rep_j).",
    )
    parser.set_defaults(_teia_handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    if args.cfg:
        composed, hydra_payload, *_ = compose_run_config_tree(
            run_dir=Path(args.run_dir).resolve(), overrides=list(args.overrides)
        )
        return dump_cfg(args.cfg, composed, hydra_payload)

    run_dir = Path(args.run_dir).resolve()
    output = args.dst or args.output_dir
    members = run_dirs(run_dir) if is_group_dir(run_dir) else [run_dir]
    for member in members:
        runtime = read_yaml(member / "config" / "composed.yaml")["runtime"]
        dst = _resolve(output, runtime)
        if dst is not None and member != run_dir and "${" not in output:
            dst = dst / member.relative_to(run_dir)
        src = _resolve(args.src, runtime)
        infer_project(run_dir=member, overrides=list(args.overrides), checkpoint=args.checkpoint, output_dir=dst, src=src, splits=args.splits, render=args.render)
    return 0


def _resolve(path: str | None, runtime: dict) -> Path | None:
    """``path`` with ``${runtime.fold}`` and ``${runtime.seed}`` resolved against one run's composed runtime."""
    if path is None:
        return None
    from omegaconf import OmegaConf

    return Path(OmegaConf.create({"runtime": runtime, "path": path}).path).resolve()
