from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from teia.node.data._frame import fold_split, split_frame

N_FOLDS = 4


def _frame() -> pd.DataFrame:
    rows = 200
    return pd.DataFrame({"id": range(rows), "y": np.where(np.arange(rows) % 5 == 0, "rare", "common")})


def _controls(fold: int, **extra) -> dict:
    return {"seed": 7, "n_folds": N_FOLDS, "fold": fold, "test_frac": 0.2, "stratify_by": "y", **extra}


def _ids(frame: pd.DataFrame) -> set[int]:
    return set(frame["id"])


def test_test_rows_are_the_same_for_every_fold_and_apart_from_train_and_val() -> None:
    frame = _frame()
    tests = [_ids(split_frame(frame, "test", _controls(f))) for f in range(N_FOLDS)]
    assert all(t == tests[0] for t in tests)
    assert len(tests[0]) == 40
    for f in range(N_FOLDS):
        assert not tests[0] & (_ids(split_frame(frame, "train", _controls(f))) | _ids(split_frame(frame, "val", _controls(f))))


def test_val_folds_are_disjoint_and_cover_the_pool_and_train_is_the_rest() -> None:
    frame = _frame()
    pool = set(frame["id"]) - _ids(split_frame(frame, "test", _controls(0)))
    vals = [_ids(split_frame(frame, "val", _controls(f))) for f in range(N_FOLDS)]
    assert set().union(*vals) == pool
    assert sum(len(v) for v in vals) == len(pool)
    for f in range(N_FOLDS):
        assert _ids(split_frame(frame, "train", _controls(f))) == pool - vals[f]


def test_folds_keep_the_stratum_proportions() -> None:
    frame = _frame()
    for f in range(N_FOLDS):
        val = split_frame(frame, "val", _controls(f))
        assert (val["y"] == "rare").sum() == pytest.approx(8, abs=1)


def test_folds_depend_on_the_split_seed_only() -> None:
    frame = _frame()
    again = split_frame(frame, "val", _controls(1))
    assert _ids(again) == _ids(split_frame(frame, "val", _controls(1)))
    assert _ids(again) != _ids(split_frame(frame, "val", _controls(1, seed=8)))


def test_fold_split_pools_explicit_train_and_val_files() -> None:
    frame = _frame()
    train, val = frame.iloc[:150], frame.iloc[150:]
    pool = pd.concat([train, val], ignore_index=True)
    vals = [_ids(fold_split(pool, "val", _controls(f))) for f in range(N_FOLDS)]
    assert set().union(*vals) == _ids(pool)


@pytest.mark.parametrize("fold", [None, -1, N_FOLDS, 1.0])
def test_fold_split_rejects_a_fold_outside_n_folds(fold) -> None:
    with pytest.raises(ValueError, match="fold"):
        fold_split(_frame(), "val", _controls(0) | {"fold": fold})


def test_split_without_folds_is_unchanged_by_the_fold_keys() -> None:
    frame = _frame()
    plain = {"seed": 7, "test_frac": 0.2, "val_frac": 0.1}
    assert [len(split_frame(frame, s, plain)) for s in ("train", "val", "test")] == [140, 20, 40]
    assert _ids(split_frame(frame, "val", plain)) == _ids(split_frame(frame, "val", plain | {"n_folds": 1, "fold": None}))


def test_folds_differ_in_size_by_at_most_one_row_across_strata() -> None:
    frame = pd.DataFrame({"y": [0] * 80 + [1] * 20 + [2] * 7, "i": range(107)})
    sizes = [len(fold_split(frame, "val", {"seed": 3, "stratify_by": "y", "n_folds": 5, "fold": k})) for k in range(5)]
    assert sum(sizes) == 107 and max(sizes) - min(sizes) <= 1
