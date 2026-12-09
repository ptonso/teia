"""
Statistics of arm comparison.

Source: common knowledge

Description:
  Private infrastructure, not a component (specs/eval/reducer.md#arm-comparison). The sample of an arm is the
  list of its fold values, or of its replica values when it has no folds. Intervals are Student-t, differences
  are paired when the arms share their folds and Welch otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import math

import numpy as np

__all__ = ["Interval", "Delta", "t_crit", "summarize", "paired_delta", "welch_delta", "is_paired"]

_NAN = float("nan")


@dataclass(frozen=True, slots=True)
class Interval:
    """Mean and spread of one sample. ``half`` is the half-width the ``interval`` setting names, NaN for one value."""

    mean: float
    std: float
    se: float
    half: float
    n: int

    @property
    def low(self) -> float:
        return self.mean - self.half

    @property
    def high(self) -> float:
        return self.mean + self.half


@dataclass(frozen=True, slots=True)
class Delta:
    """Difference of two arms with its confidence interval. ``paired`` is False for the Welch difference."""

    mean: float
    low: float
    high: float
    paired: bool


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / (1.0 + aa * d if abs(1.0 + aa * d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / (1.0 + aa * d if abs(1.0 + aa * d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            return h
    raise RuntimeError("incomplete beta did not converge.")


def _betainc(a: float, b: float, x: float) -> float:
    if x in (0.0, 1.0):
        return x
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: int) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_crit(df: int, confidence: float) -> float:
    """Two-sided Student-t critical value for ``df`` degrees of freedom at ``confidence``."""
    if df < 1:
        raise ValueError(f"t_crit needs df >= 1, got {df}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    target = 0.5 + 0.5 * confidence
    low, high = 0.0, 1.0
    while _t_cdf(high, df) < target:
        high *= 2.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if _t_cdf(mid, df) < target else (low, mid)
    return 0.5 * (low + high)


def summarize(values: Sequence[float], *, interval: str, confidence: float) -> Interval:
    """Mean, sample std (ddof=1), standard error and the half-width named by ``interval`` (``std``, ``sem`` or ``ci``)."""
    if interval not in ("std", "sem", "ci"):
        raise ValueError(f"interval must be std, sem or ci, got {interval!r}.")
    if not len(values):
        raise ValueError("summarize needs at least one value.")
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 1:
        return Interval(mean=float(arr[0]), std=_NAN, se=_NAN, half=_NAN, n=1)
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    half = {"std": std, "sem": se, "ci": t_crit(n - 1, confidence) * se}[interval]
    return Interval(mean=float(arr.mean()), std=std, se=se, half=half, n=n)


def paired_delta(a: Sequence[float], b: Sequence[float], *, confidence: float) -> Delta:
    """Mean and t-interval of the per-fold differences ``a - b``."""
    if len(a) != len(b):
        raise ValueError(f"paired samples need equal length, got {len(a)} and {len(b)}.")
    diff = summarize(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), interval="ci", confidence=confidence)
    return Delta(mean=diff.mean, low=diff.low, high=diff.high, paired=True)


def welch_delta(a: Sequence[float], b: Sequence[float], *, confidence: float) -> Delta:
    """Difference of means ``a - b`` with the Welch t-interval; the degrees of freedom round down."""
    sa, sb = summarize(a, interval="sem", confidence=confidence), summarize(b, interval="sem", confidence=confidence)
    mean = sa.mean - sb.mean
    if sa.n == 1 or sb.n == 1:
        return Delta(mean=mean, low=_NAN, high=_NAN, paired=False)
    va, vb = sa.se**2, sb.se**2
    spread = math.sqrt(va + vb)
    if spread == 0.0:
        return Delta(mean=mean, low=mean, high=mean, paired=False)
    df = math.floor((va + vb) ** 2 / (va**2 / (sa.n - 1) + vb**2 / (sb.n - 1)))
    half = t_crit(max(df, 1), confidence) * spread
    return Delta(mean=mean, low=mean - half, high=mean + half, paired=False)


def is_paired(a: Mapping[int, Any], b: Mapping[int, Any]) -> bool:
    """Arms pair when they hold the same fold indices and every fold reads the same folds tables.

    Each mapping is ``{fold index: the content hashes of the fold's tables}``. An arm without folds is the empty mapping and never pairs.
    """
    return bool(a) and a == b
