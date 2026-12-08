from __future__ import annotations

import argparse
from pathlib import Path

from teia.core.commands._runtime import add_snapshot_runtime_args, dump_cfg
from teia.core.runtime.composer import compose_run_config_tree
from teia.core.runtime.engine import infer_project


COMMAND_NAME = "infer"
HELP = "Run the infer stage."


def register_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND_NAME, help=HELP)
    add_snapshot_runtime_args(parser)
    parser.add_argument(
        "--src",
        help="Input to predict: a training layout the run's reader reads, one file, or a folder of files. "
        "Default: the run's data_root. Relative paths resolve from the current directory.",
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
        "Default: <run-dir>/infer/<src name>.",
    )
    parser.set_defaults(_teia_handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    if args.cfg:
        composed, hydra_payload, *_ = compose_run_config_tree(
            run_dir=Path(args.run_dir).resolve(), overrides=list(args.overrides)
        )
        return dump_cfg(args.cfg, composed, hydra_payload)

    output_dir = args.dst or args.output_dir
    infer_project(
        run_dir=Path(args.run_dir).resolve(),
        overrides=list(args.overrides),
        checkpoint=args.checkpoint,
        output_dir=Path(output_dir).resolve() if output_dir else None,
        src=Path(args.src).resolve() if args.src else None,
        splits=args.splits,
        render=args.render,
    )
    return 0
