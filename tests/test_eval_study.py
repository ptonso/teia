"""Tests for study reports in ``teia eval``: arms, experiments, sweeps and their statistics (specs/eval/reducer.md#arm-comparison)."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest

from _study_helpers import make_study, make_sweep
from teia.core.cli import main
from teia.core.eval.arms import resolve_inputs
from teia.core.eval.runner import RunEvalSource
from teia.node.eval.compare._stats import t_crit
from teia.node.eval.compare.study_table import _BETTER, _WORSE, StudyTable

ARMS = {"baseline": 0.70, "aug-on": 0.80, "lr-3e-4": 0.71}


def _rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {(r["metric"], r["arm"]): r for r in csv.DictReader(handle)}


def _digest(root: Path, skip: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file() and skip not in p.parents}


def test_sources_read_kind_members_and_summary_from_descriptors(tmp_path: Path) -> None:
    make_study(tmp_path / "exp", ARMS, n_folds=3, n_reps=2)
    arm = RunEvalSource(tmp_path / "exp" / "aug-on")
    assert arm.kind() == "group"
    folds = arm.members()
    assert [m.run_dir.name for m in folds] == ["fold_0", "fold_1", "fold_2"]
    assert folds[0].kind() == "group" and folds[0].members()[0].kind() == "run"
    assert len(arm.summary()["macro_f1_values"]) == 3
    assert arm.descriptor()["n_folds"] == 3
    with pytest.raises(ValueError, match="no capture store"):
        arm.has("capture.cls.pred")
    with pytest.raises(ValueError, match="no logger curves"):
        arm.curves()


def test_resolve_inputs_expands_an_experiment_and_skips_other_directories(tmp_path: Path) -> None:
    exp = make_study(tmp_path / "exp", ARMS, n_folds=2, n_reps=1)
    (exp / "compare").mkdir()
    (exp / "notes").mkdir()
    assert [p.name for p in resolve_inputs([], exp)] == ["aug-on", "baseline", "lr-3e-4"]
    with pytest.raises(FileNotFoundError):
        resolve_inputs([], tmp_path / "exp" / "notes")
    with pytest.raises(ValueError):
        resolve_inputs([], None)


def test_experiment_report_uses_fold_values_pairs_arms_and_touches_nothing_else(tmp_path: Path) -> None:
    exp = make_study(tmp_path / "exp", ARMS, n_folds=5, n_reps=3)
    before = _digest(exp, skip=exp / "compare")
    assert main(["eval", "--experiment", str(exp)]) == 0
    assert _digest(exp, skip=exp / "compare") == before

    out = exp / "compare"
    for name in ("study_table.csv", "study_table.png", "effect_forest.png", "curve_bands.png", "metric_table.csv", "tiles/confusion.png"):
        assert (out / name).is_file(), name
    rows = _rows(out / "study_table.csv")
    base, aug = rows[("macro_f1", "baseline")], rows[("macro_f1", "aug-on")]
    assert int(aug["n"]) == 5
    assert base["delta"] == ""
    assert float(aug["delta"]) == pytest.approx(0.10, abs=0.02)
    assert aug["paired"] == "True"
    se = float(aug["se"])
    assert float(aug["high"]) - float(aug["mean"]) == pytest.approx(t_crit(4, 0.95) * se, rel=1e-6)


def test_arms_on_different_folds_tables_are_not_paired(tmp_path: Path) -> None:
    exp = make_study(tmp_path / "exp", ARMS, folds_hash={"baseline": "aaaa", "aug-on": "bbbb", "lr-3e-4": "aaaa"})
    assert main(["eval", "--experiment", str(exp)]) == 0
    rows = _rows(exp / "compare" / "study_table.csv")
    assert rows[("macro_f1", "aug-on")]["paired"] == "False"
    assert rows[("macro_f1", "lr-3e-4")]["paired"] == "True"


def test_explicit_run_dirs_and_baseline_default(tmp_path: Path) -> None:
    exp = make_study(tmp_path / "exp", ARMS)
    out = tmp_path / "out"
    assert main(["eval", "--run-dir", str(exp / "aug-on"), "--run-dir", str(exp / "baseline"), "--output-dir", str(out)]) == 0
    rows = _rows(out / "study_table.csv")
    assert rows[("macro_f1", "baseline")]["delta"] == ""
    assert rows[("macro_f1", "aug-on")]["delta"] != ""


def test_direction_decides_the_verdict_and_neutral_judges_nothing() -> None:
    row = {"metric": "macro_f1", "delta": 0.1, "delta_low": 0.05, "delta_high": 0.15}
    assert StudyTable(maximize=["macro_f1"])._verdict(row) == _BETTER
    assert StudyTable(minimize=["macro_f1"])._verdict(row) == _WORSE
    assert StudyTable()._verdict(row) is None
    assert StudyTable(maximize=["macro_f1"])._verdict({**row, "delta_low": -0.05}) is None
    with pytest.raises(ValueError, match="both maximize and minimize"):
        StudyTable(maximize=["macro_f1"], minimize=["macro_f1"])


def test_unknown_metric_and_baseline_fail_fast(tmp_path: Path) -> None:
    exp = make_study(tmp_path / "exp", ARMS, n_folds=2, n_reps=1)
    sources = [RunEvalSource(exp / name) for name in ARMS]
    with pytest.raises(KeyError, match="no_such"):
        StudyTable(metrics=["no_such"]).compare(sources, tmp_path / "out")
    with pytest.raises(KeyError, match="nope"):
        StudyTable(baseline="nope").compare(sources, tmp_path / "out")


def test_sweep_directory_is_reported_by_teia_eval(tmp_path: Path) -> None:
    sweep = make_sweep(tmp_path / "sweep", n_trials=6)
    assert main(["eval", "--run-dir", str(sweep)]) == 0
    out = sweep / "compare"
    assert (out / "sweep_response.png").is_file() and (out / "sweep_curves.png").is_file()
    with (out / "sweep_trials.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores)
    assert rows[0]["best"] == "True" and {r["best"] for r in rows[1:]} == {"False"}
    assert "optim.lr" in rows[0] and "netmodule.depth" in rows[0]
