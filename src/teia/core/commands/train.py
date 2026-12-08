from __future__ import annotations

import argparse
from pathlib import Path

from teia.core.commands._runtime import add_train_runtime_args, dump_cfg
from teia.core.runtime.composer import compose_overlay_config, compose_run_config_tree
from teia.core.runtime.engine import train_project
from teia.core.runtime.group import is_grouped, train_group
from teia.core.runtime.validate import validate_folds, validate_n_runs


COMMAND_NAME = "train"
HELP = "Run the train stage."


def register_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND_NAME, help=HELP)
    add_train_runtime_args(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pre-flight: run one batch of every stage (train, validate, test, eval) to check contract, wiring and data.",
    )
    parser.add_argument("--skip-post-test", action="store_true", help="Skip the post-train test stage.")
    parser.add_argument("--skip-report", action="store_true", help="Skip the post-train eval graph.")
    parser.add_argument(
        "--export",
        dest="skip_export",
        action="store_false",
        default=None,
        help="Run post-train export execution.",
    )
    parser.set_defaults(_teia_handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    overrides = [*args.overrides, "trainer.fast_dev_run=true"] if args.dry_run else list(args.overrides)
    from_run_dir = Path(args.from_run_dir).resolve() if args.from_run_dir else None
    if from_run_dir is not None:
        if args.project_dir is not None:
            raise ValueError("--project-dir cannot be used with --from-run-dir.")
        if args.config_dir is not None:
            raise ValueError("--config-dir cannot be used with --from-run-dir.")
        project_dir = None
        config_dir = None
    else:
        project_dir = Path(args.project_dir or ".").resolve()
        config_dir = Path(args.config_dir).resolve() if args.config_dir else None

    if args.cfg:
        if from_run_dir is not None:
            composed, hydra_payload, *_ = compose_run_config_tree(run_dir=from_run_dir, overrides=overrides)
        else:
            composed, hydra_payload = compose_overlay_config(
                project_dir=project_dir, config_dir=config_dir, overrides=overrides
            )
        return dump_cfg(args.cfg, composed, hydra_payload)

    if _grouped(project_dir=project_dir, config_dir=config_dir, from_run_dir=from_run_dir, overrides=overrides):
        if from_run_dir is not None:
            raise ValueError("--from-run-dir cannot be used with runtime.n_runs or runtime.n_folds above 1.")
        train_group(
            project_dir=project_dir,
            config_dir=config_dir,
            overrides=overrides,
            run_name=args.run_name,
            checkpoint=args.checkpoint,
            skip_post_test=args.skip_post_test,
            skip_report=args.skip_report,
            skip_export=args.skip_export,
        )
        return 0

    train_project(
        project_dir=project_dir,
        config_dir=config_dir,
        overrides=overrides,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        from_run_dir=from_run_dir,
        from_run_weights=args.from_run_weights,
        skip_post_test=args.skip_post_test,
        skip_report=args.skip_report,
        skip_export=args.skip_export,
    )
    return 0


def _grouped(*, project_dir: Path | None, config_dir: Path | None, from_run_dir: Path | None, overrides: list[str]) -> int:
    if from_run_dir is not None:
        composed, *_ = compose_run_config_tree(run_dir=from_run_dir, overrides=overrides)
    else:
        composed, _ = compose_overlay_config(project_dir=project_dir, config_dir=config_dir, overrides=overrides)
    validate_n_runs(composed)
    validate_folds(composed)
    return is_grouped(composed["runtime"])
