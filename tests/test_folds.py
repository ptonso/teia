from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from teia.base.eval import EvalSource, Metric, View
from teia.core.capture.store import CaptureWriter
from teia.core.eval.runner import run_group_eval
from teia.core.datamodule.folds import fold_count, folds_hash, folds_path, split_of
from teia.core.runtime.group_descriptor import write_group_descriptor
from teia.node.data.reader.csv import CsvRows


def _table(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.write_text("\n".join(",".join(row) for row in [header, *rows]) + "\n")
    return path


def test_folds_path_is_relative_to_data_root_or_absolute(tmp_path: Path) -> None:
    assert folds_path({"data_root": "data", "folds": None}, tmp_path) is None
    assert folds_path({"data_root": "data", "folds": "folds.csv"}, tmp_path) == tmp_path / "data" / "folds.csv"
    assert folds_path({"data_root": "/ds", "folds": "/tables/f.csv"}, tmp_path) == Path("/tables/f.csv")
    (tmp_path / "rows.csv").write_text("")
    assert folds_path({"data_root": "rows.csv", "folds": "folds.csv"}, tmp_path) == tmp_path / "folds.csv"


def test_fold_table_gives_each_fold_its_splits(tmp_path: Path) -> None:
    table = _table(tmp_path / "f.csv", ["key", "fold_0", "fold_1"], [["a", "test", "train"], ["b", "train", "test"], ["c", "val", ""]])
    assert fold_count(table) == 2
    assert split_of(table, 0) == {"a": "test", "b": "train", "c": "val"}
    assert split_of(table, 1) == {"a": "train", "b": "test"}
    assert len(folds_hash(table)) == 12
    with pytest.raises(ValueError, match="selects none"):
        split_of(table, None)
    with pytest.raises(ValueError, match="selects none"):
        split_of(table, 2)


def test_split_table_gives_one_run_its_splits(tmp_path: Path) -> None:
    table = _table(tmp_path / "s.csv", ["key", "split"], [["a", "train"], ["b", "test"]])
    assert fold_count(table) == 0
    assert split_of(table, None) == {"a": "train", "b": "test"}


@pytest.mark.parametrize(
    ("header", "rows", "match"),
    [
        (["name", "split"], [["a", "train"]], "columns"),
        (["key", "fold_0", "fold_2"], [["a", "train", "test"]], "columns"),
        (["key"], [["a"]], "columns"),
        (["key", "split"], [["a", "train"], ["a", "test"]], "twice"),
        (["key", "split"], [["a", "holdout"]], "split values"),
    ],
)
def test_folds_table_rejects_a_malformed_table(tmp_path: Path, header: list[str], rows: list[list[str]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        fold_count(_table(tmp_path / "bad.csv", header, rows))


def test_runtime_values_interpolate_and_data_root_stays_the_pool(tmp_path: Path) -> None:
    from teia.core.runtime.composer import compose_overlay_config

    overrides = ["task=tabular-cls", "data_root=data/pool", "runtime.seed=4", "runtime.fold=2", "folds=folds_s${runtime.seed}.csv"]
    config, _ = compose_overlay_config(project_dir=tmp_path, overrides=overrides)
    assert (config["data_root"], config["folds"]) == ("data/pool", "folds_s4.csv")


def _datamodule(folds: Path, fold: int | None, root: Path) -> Any:
    from teia.core.datamodule.executor import TeiaDataModule

    dm = TeiaDataModule.__new__(TeiaDataModule)
    dm.folds, dm.fold, dm.data_root = str(folds), fold, str(root)
    dm._split_of, dm._pools = split_of(folds, fold), {}
    return dm


def test_datamodule_reads_a_fold_from_the_pool(tmp_path: Path) -> None:
    from teia.node.data.reader.image_folder import ImageFolderReader

    for cls, stem in [("cat", "a"), ("cat", "b"), ("dog", "c"), ("dog", "d")]:
        (tmp_path / "pool" / cls).mkdir(parents=True, exist_ok=True)
        (tmp_path / "pool" / cls / f"{stem}.png").write_bytes(b"")
    table = _table(tmp_path / "f.csv", ["key", "fold_0", "fold_1"], [["a", "test", "train"], ["b", "train", "test"], ["c", "val", "train"], ["d", "train", ""]])
    reader = ImageFolderReader()
    reader.data_root = str(tmp_path / "pool")
    dm = _datamodule(table, 1, tmp_path / "pool")
    assert {split: [key for key, _ in dm._read_split("imgs", reader, split)] for split in ("train", "val", "test")} == {"train": ["a", "c"], "val": [], "test": ["b"]}


def test_rows_pool_keys_rows_across_split_files(tmp_path: Path) -> None:
    for split, xs in {"train": [0.0, 1.0], "val": [2.0], "test": [3.0]}.items():
        pd.DataFrame({"x": xs, "y": [0] * len(xs)}).to_csv(tmp_path / f"{split}.csv", index=False)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"targets": ["y"]}))
    reader = CsvRows()
    reader.data_root = str(tmp_path)
    assert [(key, record.cells["x"]) for key, record in reader.iter_pool()] == [(0, 0.0), (1, 1.0), (2, 2.0), (3, 3.0)]


class MeanScore(Metric):
    def from_source(self, source: EvalSource, **inputs: Any) -> dict[str, Any]:
        return {"mean": float(np.asarray(inputs["scores"]).mean()), "n": len(inputs["scores"])}


class Tuned(Metric):
    """Publishes a run-specific offset and reruns the view with it, as threshold optimization does."""

    def from_source(self, source: EvalSource, **inputs: Any) -> dict[str, Any]:
        return {"offset": float(np.asarray(inputs["scores"]).max())}

    def after_pass(self, graph: Any) -> None:
        graph.rerun(["shifted", "show_shifted"], out_dir=graph.out_dir / "tuned", extra={"shifted": {"offset": graph.results["eval.cls.tuned"]["offset"]}})


class Shifted(Metric):
    def from_source(self, source: EvalSource, *, scores: Any, offset: float = 0.0, **_: Any) -> dict[str, Any]:
        return {"mean": float(np.asarray(scores).mean()) + offset}


class Curves(Metric):
    def from_source(self, source: EvalSource, **_: Any) -> dict[str, Any]:
        source.curves()
        return {"epochs": 1}


class Record(View):
    written: list[tuple[Path, float, float | None]] = []

    def render(self, out_dir: Path, *, value: float, value_std: float | None = None) -> list[Path]:
        Record.written.append((out_dir, value, value_std))
        return []


GRAPH = {
    "m": {"_target_": f"{__name__}.MeanScore", "in": ["capture.cls.scores"], "out": "eval.cls.m"},
    "tuned": {"_target_": f"{__name__}.Tuned", "in": ["capture.cls.scores"], "out": "eval.cls.tuned"},
    "shifted": {"_target_": f"{__name__}.Shifted", "in": ["capture.cls.scores"], "out": "eval.cls.shifted"},
    "curves": {"_target_": f"{__name__}.Curves", "out": "eval.run.curves"},
    "show": {"_target_": f"{__name__}.Record", "in": {"value": "eval.cls.m:mean"}},
    "show_shifted": {"_target_": f"{__name__}.Record", "in": {"value": "eval.cls.shifted:mean"}},
}


def _run(root: Path, scores: list[float], fold: int) -> None:
    writer = CaptureWriter(root / "artifacts" / "capture" / "test", split="test")
    writer.declare_numeric("capture.cls.scores", shape=(1,), dtype="float32")
    writer.append_numeric("capture.cls.scores", [[s] for s in scores])
    writer.declare_route("cls", scores="capture.cls.scores")
    writer.close()
    (root / "artifacts" / "run.yaml").write_text(yaml.safe_dump({"run_id": root.name, "status": "ok", "fold": fold, "folds_hash": "f00d"}))
    (root / "config").mkdir()
    (root / "config" / "composed.yaml").write_text(yaml.safe_dump({"evalmodule": GRAPH}))
    (root / "eval").mkdir()
    (root / "eval" / "walltime.yaml").write_text(yaml.safe_dump({"stages": {"train": {"wall_seconds": 10.0 + fold}}}))


def _fold_group(root: Path) -> Path:
    scores = {0: [[0.0, 2.0], [2.0, 4.0]], 1: [[4.0, 6.0], [6.0, 8.0]], 2: [[8.0, 10.0], [10.0, 12.0]]}
    for fold, replicas in scores.items():
        for j, values in enumerate(replicas):
            (root / f"fold_{fold}" / f"rep_{j}").mkdir(parents=True)
            _run(root / f"fold_{fold}" / f"rep_{j}", values, fold)
        write_group_descriptor(root / f"fold_{fold}", members=["rep_0", "rep_1"], status="ok", fold=fold)
    write_group_descriptor(root, members=[f"fold_{k}" for k in scores], status="ok", n_folds=3)
    return root


def test_fold_group_eval_writes_the_experiment_each_fold_pooled_reruns_and_walltime(tmp_path: Path) -> None:
    group = _fold_group(tmp_path / "g")
    Record.written.clear()
    run_group_eval(group, graph=GRAPH, split="test")
    seen: dict[str, list[tuple[float, float | None]]] = {}
    for out_dir, value, std in Record.written:
        seen.setdefault(out_dir.relative_to(group).as_posix(), []).append((value, std))
    assert sorted(seen) == ["eval", "eval/pooled", "eval/tuned", *[f"fold_{k}/eval{tail}" for k in range(3) for tail in ("", "/tuned")]]
    fold_means = [2.0, 6.0, 10.0]
    assert seen["eval"][0] == (pytest.approx(6.0), pytest.approx(float(np.std(fold_means, ddof=1))))
    assert seen["fold_1"+"/eval"][0] == (pytest.approx(6.0), pytest.approx(float(np.std([5.0, 7.0], ddof=1))))
    assert seen["eval/pooled"] == [(pytest.approx(6.0), pytest.approx(float(np.std([5.0, 7.0], ddof=1))))] * 2
    fold_tuned = [np.mean([1.0 + 2.0, 3.0 + 4.0]), np.mean([5.0 + 6.0, 7.0 + 8.0]), np.mean([9.0 + 10.0, 11.0 + 12.0])]
    assert seen["eval/tuned"] == [(pytest.approx(float(np.mean(fold_tuned))), pytest.approx(float(np.std(fold_tuned, ddof=1))))]
    assert yaml.safe_load((group / "eval" / "walltime.yaml").read_text())["stages"]["train"]["wall_seconds"] == pytest.approx(11.0)
    assert (group / "fold_1" / "eval" / "walltime.yaml").is_file()


def test_eval_command_on_a_fold_group_writes_each_fold_and_pooled(tmp_path: Path) -> None:
    from teia.core.cli import main

    group = _fold_group(tmp_path / "g")
    Record.written.clear()
    assert main(["eval", "--run-dir", str(group)]) == 0
    assert {out_dir.relative_to(group).as_posix() for out_dir, _, _ in Record.written} >= {"eval", "eval/pooled", "fold_0/eval"}


def test_file_listing_follows_linked_split_folders(tmp_path: Path) -> None:
    from teia.node.data._paths import iter_images

    (tmp_path / "pool" / "cat").mkdir(parents=True)
    (tmp_path / "pool" / "cat" / "a.png").write_bytes(b"")
    (tmp_path / "fold_0").mkdir()
    (tmp_path / "fold_0" / "train").symlink_to(tmp_path / "pool")
    assert iter_images(tmp_path / "fold_0") == [tmp_path / "fold_0" / "train" / "cat" / "a.png"]


def test_group_infer_resolves_paths_per_run() -> None:
    from teia.core.commands.infer import _resolve

    runtime = {"seed": 2, "fold": 4}
    assert _resolve("out/s${runtime.seed}/fold${runtime.fold}", runtime) == Path("out/s2/fold4").resolve()
    assert _resolve(None, runtime) is None
