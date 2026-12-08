"""Tests for the arm statistics of ``teia eval`` comparisons (specs/eval/reducer.md#arm-comparison)."""

from __future__ import annotations

import math

import pytest

from teia.node.eval.compare._stats import is_paired, paired_delta, summarize, t_crit, welch_delta


@pytest.mark.parametrize(
    ("df", "confidence", "expected"),
    [(1, 0.95, 12.706), (2, 0.95, 4.303), (3, 0.95, 3.182), (4, 0.95, 2.776), (14, 0.95, 2.145), (29, 0.95, 2.045), (3, 0.99, 5.841), (9, 0.99, 3.250)],
)
def test_t_crit_matches_the_table(df: int, confidence: float, expected: float) -> None:
    assert t_crit(df, confidence) == pytest.approx(expected, abs=1e-3)


def test_summarize_uses_ddof_1_and_the_t_interval() -> None:
    s = summarize([0.70, 0.74, 0.72, 0.76, 0.78], interval="ci", confidence=0.95)
    assert s.mean == pytest.approx(0.74)
    assert s.std == pytest.approx(0.0316228, abs=1e-6)
    assert s.se == pytest.approx(s.std / math.sqrt(5))
    assert s.half == pytest.approx(2.776 * s.se, abs=1e-4)
    assert summarize([1.0, 3.0], interval="std", confidence=0.95).half == pytest.approx(math.sqrt(2))
    assert summarize([1.0, 3.0], interval="sem", confidence=0.95).half == pytest.approx(1.0)


def test_one_value_is_a_point_without_interval() -> None:
    s = summarize([0.5], interval="ci", confidence=0.95)
    assert s.mean == 0.5 and math.isnan(s.half) and s.n == 1


def test_invalid_input_raises() -> None:
    with pytest.raises(ValueError):
        summarize([], interval="ci", confidence=0.95)
    with pytest.raises(ValueError):
        summarize([1.0, 2.0], interval="ci95", confidence=0.95)
    with pytest.raises(ValueError):
        paired_delta([1.0], [1.0, 2.0], confidence=0.95)


def test_paired_delta_cancels_fold_difficulty() -> None:
    hard_to_easy = [0.50, 0.60, 0.70, 0.80, 0.90]
    a = [v + 0.05 for v in hard_to_easy]
    b = [v + 0.00 + 0.001 * i for i, v in enumerate(hard_to_easy)]
    paired = paired_delta(a, b, confidence=0.95)
    unpaired = welch_delta(a, b, confidence=0.95)
    assert paired.paired and not unpaired.paired
    assert paired.mean == pytest.approx(unpaired.mean)
    assert paired.low > 0.0 > unpaired.low
    assert paired.high - paired.low < unpaired.high - unpaired.low


def test_welch_with_one_value_has_no_interval() -> None:
    d = welch_delta([0.9], [0.7, 0.8], confidence=0.95)
    assert d.mean == pytest.approx(0.15) and math.isnan(d.low)


def test_pairing_needs_equal_folds_and_folds_tables() -> None:
    a = {0: frozenset({"aaaa"}), 1: frozenset({"aaaa"})}
    assert is_paired(a, dict(a))
    assert not is_paired(a, {0: frozenset({"bbbb"}), 1: frozenset({"bbbb"})})
    assert not is_paired(a, {**a, 2: frozenset({"aaaa"})})
    assert not is_paired({}, {})
