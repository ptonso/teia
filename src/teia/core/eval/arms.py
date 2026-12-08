"""Input resolution of ``teia eval``: the run, group and sweep directories a command compares (specs/core/eval.md)."""

from __future__ import annotations

from pathlib import Path

__all__ = ["resolve_inputs"]

_MARKERS = ("sweep.yaml", "group.yaml", "artifacts/run.yaml")


def _is_input_dir(path: Path) -> bool:
    return path.is_dir() and any((path / marker).is_file() for marker in _MARKERS)


def resolve_inputs(run_dirs: list[Path], experiment: Path | None) -> list[Path]:
    """``run_dirs`` followed by every run, group or sweep directory inside ``experiment`` in name order."""
    inputs = list(run_dirs)
    if experiment is not None:
        children = sorted(child for child in experiment.iterdir() if _is_input_dir(child))
        if not children:
            raise FileNotFoundError(f"{experiment} holds no run, group or sweep directory.")
        inputs.extend(children)
    if not inputs:
        raise ValueError("teia eval needs --run-dir or --experiment.")
    missing = [str(path) for path in inputs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Not a directory: {missing}.")
    return inputs
