"""Checks of the parts that every result depends on. They need neither data nor models:  python -m pytest tests"""
import numpy as np
import pytest

from genrecheck.analysis.common import NAMES, best_threshold, on_frontier
from genrecheck.common import SRC_BINS, bin_of
from genrecheck.verifiers.registry import CONFIGS


def test_every_analysed_configuration_is_registered():
    assert set(NAMES) <= set(CONFIGS)


def test_length_bins_include_their_upper_edge():
    assert [bin_of(n, SRC_BINS) for n in (512, 513, 8192, 8193)] == ["<=512", "512-1K", "4-8K", ">8K"]


def test_threshold_separates_classes():
    s, y = np.array([0.1, 0.2, 0.7, 0.9]), np.array([0, 0, 1, 1])
    assert best_threshold(s, y) == 0.7


def test_threshold_never_splits_ties():
    s, y = np.array([0.5, 0.5, 0.5, 0.9]), np.array([0, 1, 0, 1])
    assert best_threshold(s, y) == 0.9


def test_frontier_needs_quality_and_latency():
    quality, latency = [60, 70, 65, 72], [10, 100, 200, 1000]
    assert on_frontier(quality, latency).tolist() == [True, True, False, True]


def test_moving_keeps_every_segment():
    pytest.importorskip("tiktoken")
    from genrecheck.edits.moving import positions, rearrange
    lens, runs = [10] * 10, [[1], [8]]
    for spread in (False, True):
        order = rearrange(lens, runs, positions(50, [10, 10], 100, spread))
        assert sorted(order) == list(range(10))
    gathered = rearrange(lens, runs, positions(50, [10, 10], 100, spread=False))
    assert gathered.index(8) - gathered.index(1) == 1


def test_rewrite_must_keep_the_original_words():
    pytest.importorskip("tiktoken")
    from genrecheck.edits.moving import letters, parse_questions
    assert letters("He said “yes”.") == letters('He said  "yes".')
    assert letters("He left.") != letters("She left.")
    assert parse_questions("No questions.") == []
    assert parse_questions("- Who is he?\n- When?") == ["Who is he?", "When?"]
    assert parse_questions("unusable") is None


def test_scan_windows_cover_the_text():
    pytest.importorskip("spacy")
    from genrecheck.edits.padding import STRIDE, windows
    for n in (0, 1, 999, 1000, 1001, 2600):
        parts = windows("x" * n)
        assert sum(len(p) for p in parts[:1]) + sum(len(p) - 200 for p in parts[1:]) == n
        assert len(parts) == 1 or n > 1000 + STRIDE * (len(parts) - 2)
