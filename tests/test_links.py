"""``links.tsv``: a data root whose files are partly listed in a manifest reads like a root of real files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from teia.base.data import FileTree
from teia.node.data.reader.audio import AudioFolderReader
from teia.node.data.reader.coco import CocoReader
from teia.node.data.reader.files import FilesReader
from teia.node.data.reader.image_folder import ImageFolderReader
from teia.node.data.reader.labelme import LabelmeReader


def _link(root: Path, source: Path, *entries: str, targets: list[str] | None = None) -> list[Path]:
    """Write ``root/links.tsv`` mapping each entry to a new empty file under ``source``."""
    source.mkdir(parents=True, exist_ok=True)
    real = [source / (targets[i] if targets else Path(entry).name) for i, entry in enumerate(entries)]
    for path in real:
        path.write_bytes(b"")
    root.mkdir(parents=True, exist_ok=True)
    (root / "links.tsv").write_text("".join(f"{entry}\t{path}\n" for entry, path in zip(entries, real)))
    return real


def _reader(reader, root: Path):
    reader.data_root = str(root)
    reader.project_dir = None
    return reader


def test_tree_lists_real_and_linked_files_as_one(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "images").mkdir(parents=True)
    (root / "images" / "real.jpg").write_bytes(b"")
    target = _link(root, tmp_path / "raw", "images/linked.jpg", "images/sub/deep.jpg", targets=["x.jpg", "y.jpg"])
    tree = FileTree(root)
    assert tree.files(root, {".jpg"}) == [root / "images" / "linked.jpg", root / "images" / "real.jpg", root / "images" / "sub" / "deep.jpg"]
    assert tree.glob(root / "images", "*.jpg") == [root / "images" / "linked.jpg", root / "images" / "real.jpg"]
    assert tree.names(root / "images") == ["linked.jpg", "real.jpg", "sub"]
    assert tree.is_dir(root / "images" / "sub") and not tree.is_dir(root / "images" / "linked.jpg")
    assert tree.resolve(root / "images" / "linked.jpg") == target[0]
    assert tree.resolve(root / "images" / "real.jpg") == root / "images" / "real.jpg"


def test_tree_target_relative_to_the_manifest_folder(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.jpg").write_bytes(b"")
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "links.tsv").write_text("images/a.jpg\t../raw/a.jpg\n")
    assert FileTree(tmp_path / "root").resolve(tmp_path / "root" / "images" / "a.jpg") == tmp_path / "raw" / "a.jpg"


@pytest.mark.parametrize(
    ("manifest", "error"),
    [
        ("images/a.jpg\n", ValueError),
        ("images/a.jpg\t{t}\timages/b.jpg\n", ValueError),
        ("../a.jpg\t{t}\n", ValueError),
        ("/a.jpg\t{t}\n", ValueError),
        ("a.jpg\t{t}\na.jpg\t{t}\n", ValueError),
        ("real.jpg\t{t}\n", ValueError),
        ("a.jpg\t/missing/file.jpg\n", FileNotFoundError),
    ],
)
def test_tree_refuses_a_bad_manifest(tmp_path: Path, manifest: str, error: type[Exception]) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "real.jpg").write_bytes(b"")
    target = tmp_path / "t.jpg"
    target.write_bytes(b"")
    (root / "links.tsv").write_text(manifest.format(t=target))
    with pytest.raises(error):
        FileTree(root)


def test_files_reader_pool_without_split_folders(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "labels").mkdir(parents=True)
    (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    targets = _link(root, tmp_path / "raw", "images/a.jpg", "images/b.jpg")
    images = _reader(FilesReader(subdir="images"), root)
    labels = _reader(FilesReader(subdir="labels", glob="*.txt"), root)
    assert list(images.iter_pool()) == [("a", str(targets[0])), ("b", str(targets[1]))]
    assert list(labels.iter_pool()) == [("a", str(root / "labels" / "a.txt"))]


def test_files_reader_virtual_split_folders(tmp_path: Path) -> None:
    root = tmp_path / "root"
    targets = _link(root, tmp_path / "raw", "train/images/a.jpg", "val/images/b.jpg")
    reader = _reader(FilesReader(subdir="images"), root)
    assert list(reader.iter_split("train")) == [("a", str(targets[0]))]
    assert list(reader.iter_split("val")) == [("b", str(targets[1]))]
    assert list(reader.iter_split("test")) == []
    assert reader.has_layout()


def test_image_folder_reads_virtual_class_folders(tmp_path: Path) -> None:
    root = tmp_path / "root"
    targets = _link(root, tmp_path / "raw", "train/cat/a.png", "train/dog/b.png", "val/cat/c.png")
    reader = _reader(ImageFolderReader(), root)
    assert reader.has_layout()
    assert list(reader.iter_split("train")) == [("a", (str(targets[0]), "cat")), ("b", (str(targets[1]), "dog"))]
    assert list(reader.iter_split("val")) == [("c", (str(targets[2]), "cat"))]
    assert reader.cache_roots()[-1] == root / "links.tsv"


def test_audio_folder_reads_virtual_class_folders(tmp_path: Path) -> None:
    root = tmp_path / "root"
    targets = _link(root, tmp_path / "raw", "train/yes/a.wav", "test/no/b.wav")
    reader = _reader(AudioFolderReader(), root)
    assert list(reader.iter_split("train")) == [("a", (str(targets[0]), "yes"))]
    assert list(reader.iter_split("test")) == [("b", (str(targets[1]), "no"))]


def test_labelme_reads_a_linked_image(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "train").mkdir(parents=True)
    (root / "train" / "a.json").write_text(json.dumps({"imagePath": "a.jpg", "shapes": [{"label": "x", "points": [[1, 2], [3, 6]]}]}))
    targets = _link(root, tmp_path / "raw", "train/a.jpg")
    [(stem, (image_path, boxes, labels))] = list(_reader(LabelmeReader(), root).iter_split("train"))
    assert (stem, image_path, labels) == ("a", str(targets[0].resolve()), ["x"])
    assert boxes.tolist() == [[1.0, 2.0, 2.0, 4.0]]


def test_coco_reads_a_linked_image(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "train.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4]}],
                "categories": [{"id": 1, "name": "x", "supercategory": "x"}],
            }
        )
    )
    targets = _link(root, tmp_path / "raw", "images/a.jpg")
    [(name, (image_path, boxes, labels))] = list(_reader(CocoReader(annotations={"train": "train.json"}), root).iter_split("train"))
    assert (name, image_path, labels) == ("a.jpg", str(targets[0]), ["x"])
