"""`teia infer` over real tiny runs: training layouts, bare files and folders, render, and no training data."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from teia.core import cli
from teia.core.runtime import engine
from teia.core.runtime.engine import infer_project, train_project

SPLITS = ("train", "val", "test")


def _png(path: Path, channel: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.zeros((24, 32, 3), np.uint8)
    pixels[..., channel] = 200
    Image.fromarray(pixels).save(path)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Path]]:
    root = tmp_path_factory.mktemp("infer")
    rng = np.random.default_rng(0)
    for split in SPLITS:
        for c in range(2):
            for i in range(3):
                _png(root / "vc" / split / f"c{c}" / f"{i}.png", c)
                _png(root / "det" / split / "images" / f"{c}{i}.png", c)
                label = root / "det" / split / "labels" / f"{c}{i}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(f"{c} 0.5 0.5 0.4 0.4\n")
        x = rng.normal(size=(12, 3))
        rows = [f"{a:.3f},{b:.3f},{c:.3f},{int(a > 0)}" for a, b, c in x]
        (root / "tc").mkdir(exist_ok=True)
        (root / "tc" / f"{split}.csv").write_text("f0,f1,f2,label\n" + "\n".join(rows) + "\n")
    (root / "tc" / "data.yaml").write_text("task: cls\ntargets: [label]\n")
    (root / "det" / "data.yaml").write_text("names: [a, b]\n")
    runs = {}
    for task, data in (("tabular-cls", "tc"), ("vision-cls", "vc"), ("vision-det", "det")):
        context = train_project(
            project_dir=root,
            overrides=[f"task={task}", f"data_root={data}", "epochs=1", "trainer.accelerator=cpu"],
            run_name=task,
            skip_post_test=True,
            skip_report=True,
            skip_export=True,
        )
        runs[task] = Path(context["run_dir"])
    return root, runs


def _lines(dst: Path) -> list[dict]:
    return [json.loads(line) for line in (dst / "predictions.jsonl").read_text().splitlines()]


def test_layout_reads_every_split_through_the_join_and_split_restricts(project, tmp_path):
    root, runs = project
    every = _lines(Path(infer_project(run_dir=runs["vision-det"], output_dir=tmp_path / "all")["infer_dir"]))
    assert len(every) == 18 and {line["split"] for line in every} == set(SPLITS)
    test = _lines(Path(infer_project(run_dir=runs["vision-det"], src=root / "det", splits=["test"], output_dir=tmp_path / "t")["infer_dir"]))
    assert len(test) == 6 and {line["split"] for line in test} == {"test"}
    assert all(Path(line["source"]).parent == root / "det" / "test" / "images" for line in test)
    assert "capture.det.boxes" in test[0]


def test_bare_file_and_folder_carry_their_source(project, tmp_path):
    root, runs = project
    image = root / "vc" / "test" / "c1" / "2.png"
    (one,) = _lines(Path(infer_project(run_dir=runs["vision-cls"], src=image, output_dir=tmp_path / "one")["infer_dir"]))
    assert one["source"] == str(image) and "split" not in one and "capture.cls.label" in one
    folder = _lines(Path(infer_project(run_dir=runs["vision-cls"], src=root / "vc" / "test" / "c0", output_dir=tmp_path / "f")["infer_dir"]))
    assert sorted(Path(line["source"]).name for line in folder) == ["0.png", "1.png", "2.png"]
    det = _lines(Path(infer_project(run_dir=runs["vision-det"], src=root / "det" / "val" / "images", output_dir=tmp_path / "d")["infer_dir"]))
    assert len(det) == 6


def test_split_is_refused_on_bare_input_and_unknown_splits(project, tmp_path):
    root, runs = project
    with pytest.raises(ValueError, match="bare instances"):
        infer_project(run_dir=runs["vision-cls"], src=root / "vc" / "test" / "c0", splits=["test"], output_dir=tmp_path / "a")
    with pytest.raises(ValueError, match="unknown splits"):
        infer_project(run_dir=runs["vision-cls"], splits=["holdout"], output_dir=tmp_path / "b")


def test_tabular_rows_and_render(project, tmp_path):
    root, runs = project
    context = infer_project(run_dir=runs["tabular-cls"], src=root / "tc" / "test.csv", output_dir=tmp_path / "r", render=True)
    lines = _lines(Path(context["infer_dir"]))
    assert [line["source"] for line in lines[:2]] == [f"{root / 'tc' / 'test.csv'}#0", f"{root / 'tc' / 'test.csv'}#1"]
    header = (Path(context["infer_dir"]) / "render" / "predictions.csv").read_text().splitlines()[0].split(",")
    assert header[:5] == ["f0", "f1", "f2", "label", "cls.label"]


def test_vision_render_writes_one_overlay_per_input(project, tmp_path):
    root, runs = project
    context = infer_project(run_dir=runs["vision-det"], src=root / "det", splits=["val", "test"], output_dir=tmp_path / "o", render=True)
    rendered = sorted((Path(context["infer_dir"]) / "render").rglob("*.png"))
    assert len(rendered) == 12 and {p.parent.parent.name for p in rendered} == {"val", "test"}


def test_infers_with_the_training_data_gone(project, tmp_path):
    root, runs = project
    shutil.copytree(root / "det" / "test" / "images", tmp_path / "images")
    shutil.copy(root / "tc" / "test.csv", tmp_path / "rows.csv")
    (root / "det").rename(root / "det_away")
    (root / "tc").rename(root / "tc_away")
    try:
        det = infer_project(run_dir=runs["vision-det"], src=tmp_path / "images", output_dir=tmp_path / "d", render=True)
        tab = infer_project(run_dir=runs["tabular-cls"], src=tmp_path / "rows.csv", output_dir=tmp_path / "t")
    finally:
        (root / "det_away").rename(root / "det")
        (root / "tc_away").rename(root / "tc")
    assert len(_lines(Path(det["infer_dir"]))) == 6 and len(_lines(Path(tab["infer_dir"]))) == 12


def test_cli_resolves_src_from_cwd_into_the_default_dst_in_fp32(project, monkeypatch):
    root, runs = project
    seen = {}
    opened = engine._open_snapshot_stage
    monkeypatch.setattr(engine, "_open_snapshot_stage", lambda **kw: seen.update(kw) or opened(**kw))
    monkeypatch.chdir(root / "vc" / "test")
    assert cli.main(["infer", "--run-dir", str(runs["vision-cls"]), "--src", "c1"]) == 0
    assert "trainer.precision=32-true" in seen["overrides"]
    assert len(_lines(runs["vision-cls"] / "infer" / "c1")) == 3


def test_export_bundle_runs_a_src_like_infer(project, tmp_path):
    import subprocess
    import sys

    from teia.core.runtime.engine import export_project

    root, runs = project
    bundle = Path(export_project(run_dir=runs["tabular-cls"], output_dir=tmp_path / "bundle")["result"])
    src = root / "tc" / "test.csv"
    subprocess.run([sys.executable, str(bundle / "runtime" / "run.py"), "--src", str(src), "--dst", str(tmp_path / "b")], check=True)
    bundled = _lines(tmp_path / "b")
    inferred = _lines(Path(infer_project(run_dir=runs["tabular-cls"], src=src, output_dir=tmp_path / "i")["infer_dir"]))
    assert [line["source"] for line in bundled] == [line["source"] for line in inferred]
    np.testing.assert_allclose([line["act"][0]["scores"] for line in bundled], [line["capture.cls.scores"] for line in inferred], atol=1e-5)


def test_bare_files_sharing_a_stem_are_all_predicted(project, tmp_path):
    root, runs = project
    for sub in ("a", "b"):
        _png(tmp_path / "in" / sub / "x.png", 0)
    lines = _lines(Path(infer_project(run_dir=runs["vision-det"], src=tmp_path / "in", output_dir=tmp_path / "o")["infer_dir"]))
    assert sorted(Path(line["source"]).parent.name for line in lines) == ["a", "b"]
